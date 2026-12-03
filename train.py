"""Train a looped transformer on small mazes, then test it on bigger mazes with more passes.

    uv run python train.py                                  # train + evaluate
    uv run python train.py model.injection=concat           # ablation
    uv run python train.py model.tied=false train.alpha=0   # unlooped deep baseline
    uv run python train.py eval.ckpt_path=checkpoints/final.ckpt  # evaluate only

Outputs (per run) land in outputs/<date>/<time>/:
    checkpoints/, logs/ (Lightning CSV logger), eval.csv, accuracy_vs_passes.png, thinking.gif
"""

from __future__ import annotations

import math
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig, OmegaConf

from data import MazeDataModule
from model import LoopedTransformer, set_attn_logit_scale
from utils import make_gif, maze_metrics, pixel_ce, plot_accuracy_vs_passes, progressive_loss, write_csv


def load_lit(path) -> "LitLooped":
    """Load a LitLooped checkpoint (weights + the config it was trained with)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    lit = LitLooped(**ck["hyper_parameters"])
    lit.load_state_dict(ck["state_dict"])
    return lit


def attn_log_scale(n: int, cfg: DictConfig, model=None) -> float:
    """Eval-time log-length scaling: keep attention as peaked on n*n tokens as on the largest trained
    grid (train_size, or max(train_sizes)); never scale down sizes that were trained on.
    Off for models trained with ssmax: they already scale by log(T) themselves."""
    if not cfg.eval.get("attn_log_scale", False) or getattr(model, "ssmax", False):
        return 1.0
    ref = max(cfg.data.get("train_sizes") or [cfg.data.train_size])
    return max(1.0, math.log(n * n) / math.log(ref ** 2))


class QuickEval(Callback):
    """Every `every` epochs: a small extrapolation check on bigger mazes (exact match and cell
    accuracy after each pass count in `passes`), logged as xeval/<n>_exact_p<P> in metrics.csv."""

    def __init__(self, cfg: DictConfig):
        self.cfg, self.q = cfg, cfg.train.quick_eval

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, lit):
        q = self.q
        if trainer.sanity_checking or not q.every or (trainer.current_epoch + 1) % q.every:
            return
        model, dm = lit.model, trainer.datamodule
        passes = sorted(q.passes)
        parts = []
        for n in q.sizes:
            set_attn_logit_scale(model, attn_log_scale(n, self.cfg, model))
            exact, cell, count = torch.zeros(len(passes)), torch.zeros(len(passes)), 0
            for x, y in dm.eval_loader(n, q.num_mazes, q.batch_size):
                x, y = x.to(lit.device), y.to(lit.device)
                e, ctx = model.encode(x)
                h = torch.zeros_like(e)
                for t in range(passes[-1]):
                    h = model.step(e, h, ctx, t)
                    if t + 1 in passes:
                        m = maze_metrics(model.decode(h, ctx, n), y)
                        i = passes.index(t + 1)
                        exact[i] += m["exact"].sum().cpu()
                        cell[i] += m["cell_acc"].sum().cpu()
                count += x.shape[0]
            for i, p in enumerate(passes):
                lit.log(f"xeval/{n}_exact_p{p}", exact[i] / count)
                lit.log(f"xeval/{n}_cell_p{p}", cell[i] / count)
            parts.append(f"{n}x{n} " + "/".join(f"{exact[i] / count:.3f}" for i in range(len(passes))))
        set_attn_logit_scale(model, 1.0)
        print(f"\nquick eval epoch {trainer.current_epoch} (exact @{'/'.join(map(str, passes))} passes): "
              + " | ".join(parts), flush=True)


class LitLooped(L.LightningModule):
    def __init__(self, model_cfg: dict, train_cfg: dict):
        super().__init__()
        self.save_hyperparameters()
        self.train_cfg = train_cfg
        kwargs = dict(model_cfg)
        if not kwargs.get("tied", True):
            kwargs["max_untied_passes"] = train_cfg["max_passes"]
        self.model = LoopedTransformer(**kwargs)

    def training_step(self, batch, batch_idx):
        x, y = batch
        c = self.train_cfg
        loss, parts = progressive_loss(self.model, x, y, c["max_passes"], c["alpha"], c.get("full_grad_passes"))
        self.log("train/loss", loss, prog_bar=True)
        for name, value in parts.items():  # unweighted: CE after max_passes ("full"), after n+k passes ("prog")
            self.log(f"train/loss_{name}", value)
        return loss

    def on_before_optimizer_step(self, optimizer):
        # Lightning calls this after AMP unscaling and before clipping: the true gradient norm.
        if self.global_step % self.trainer.log_every_n_steps == 0:
            grads = [p.grad.detach().float().norm() for p in self.parameters() if p.grad is not None]
            self.log("train/grad_norm", torch.stack(grads).norm())
            inj = self.model.inject
            if inj.mode == "gated":  # gate output layers (start at exactly 0)
                self.log("train/gate_gain_weight_norm", inj.gain.weight.detach().float().norm())
                self.log("train/gate_forget_weight_norm", inj.forget.weight.detach().float().norm())
            if inj.mode == "gated_linear":  # gate parameters (both start at exactly 0)
                self.log("train/gate_up_weight_norm", inj.gain_up.weight.detach().float().norm())
                self.log("train/gate_up_bias_norm", inj.gain_up.bias.detach().float().norm())

    def val_pass_counts(self) -> list[int]:
        """Validate at the training budget and, if possible, beyond it (e.g. 30 and 60 passes)."""
        counts = [self.train_cfg["max_passes"], *self.train_cfg.get("val_extra_passes", [])]
        if self.model.max_passes is not None:  # untied baseline cannot run past its number of cores
            counts = [p for p in counts if p <= self.model.max_passes]
        return sorted(set(counts))

    def validation_step(self, batch, batch_idx):
        x, y = batch
        n, train_passes = x.shape[1], self.train_cfg["max_passes"]
        counts = self.val_pass_counts()
        # One run of the loop, decoding at each requested pass count.
        e, ctx = self.model.encode(x)
        h = torch.zeros_like(e)
        for t in range(max(counts)):
            h = self.model.step(e, h, ctx, t)
            if t + 1 in counts:
                logits = self.model.decode(h, ctx, n)
                m = maze_metrics(logits, y)
                # The training budget keeps the plain names (the checkpoint monitors val/exact).
                suffix = "" if t + 1 == train_passes else f"_p{t + 1}"
                main = t + 1 == train_passes
                self.log(f"val/loss{suffix}", pixel_ce(logits, y), prog_bar=main)
                self.log(f"val/exact{suffix}", m["exact"].mean(), prog_bar=True)
                self.log(f"val/cell_acc{suffix}", m["cell_acc"].mean())
                gain = self.model.inject.last_gain_abs
                if main and gain is not None:  # mean |gain| applied to the message going into pass 30
                    self.log("val/gate_abs", gain.float())
                forget = self.model.inject.last_forget_abs
                if main and forget is not None:  # mean |forget|: how much of e is suppressed
                    self.log("val/forget_abs", forget.float())

    def configure_optimizers(self):
        c = self.train_cfg
        # Weight decay on matrices only, not on norms / biases / gate vectors.
        # Relative-position tables (per-bucket scalars / vectors) get no weight decay.
        params = list(self.named_parameters())
        decay = [p for name, p in params if p.ndim >= 2 and ".rel_" not in name]
        no_decay = [p for name, p in params if p.ndim < 2 or ".rel_" in name]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": c["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
            lr=c["lr"],
            betas=(0.9, 0.95),
        )
        total = self.trainer.estimated_stepping_batches
        warmup = min(c["warmup_steps"], max(1, total // 10))
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt,
            [
                torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warmup),
                torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total - warmup), eta_min=c["lr"] * 0.05),
            ],
            milestones=[warmup],
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


def eval_autocast(precision: str, device: torch.device):
    """Match eval precision to the training precision (bf16 is not supported on pre-Ampere GPUs)."""
    if device.type != "cuda":
        return nullcontext()
    if str(precision).startswith("bf16"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if str(precision).startswith("16"):
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def print_summary(n: int, rows: list[dict], train_passes: int) -> None:
    """
    Exact-match at fixed pass counts: the training budget, a few multiples of it, and the max.
    "best" picks the best pass in hindsight (needs the labels), so it is shown last, for reference only.
    """
    by_pass = {r["passes"]: r["exact"] for r in rows}
    last = max(by_pass)
    checkpoints = sorted({p for p in (train_passes, 2 * train_passes, 4 * train_passes, last) if p <= last})
    parts = [f"@{p}{' (train)' if p == train_passes else ''} {by_pass[p]:.3f}" for p in checkpoints]
    best_p = max(by_pass, key=by_pass.get)
    parts.append(f"best {by_pass[best_p]:.3f} @ pass {best_p}")
    print(f"size {n:3d}: " + " | ".join(parts))


@torch.no_grad()
def run_eval(lit: LitLooped, dm: MazeDataModule, cfg: DictConfig, out_dir: Path) -> None:
    """
    For every maze size: run max_passes once, record accuracy after EVERY pass
    (the loop gives you all intermediate answers for free), save CSV + plot + GIF.
    """
    model = lit.model.eval()
    device = lit.device
    ec = cfg.eval
    max_passes = ec.max_passes if model.tied else model.max_passes
    autocast = eval_autocast(cfg.train.precision, device)
    train_passes = cfg.train.max_passes

    def attn_scale(n: int) -> float:
        return attn_log_scale(n, cfg, model)

    rows = []
    for n in ec.sizes:
        set_attn_logit_scale(model, attn_scale(n))
        if attn_scale(n) != 1.0:
            print(f"size {n:3d}: attention logits x {attn_scale(n):.3f}")
        sums = defaultdict(lambda: torch.zeros(max_passes))
        count = 0
        for x, y in dm.eval_loader(n, ec.num_mazes, ec.batch_size):
            x, y = x.to(device), y.to(device)
            with autocast:
                logits, deltas = model(x, n_passes=max_passes, return_all=True)  # [B, P, n, n], [B, P]
            m = maze_metrics(logits, y[:, None])                                  # each [B, P]
            sums["exact"] += m["exact"].sum(0).cpu()
            sums["cell_acc"] += m["cell_acc"].sum(0).cpu()
            sums["delta"] += deltas.float().sum(0).cpu()
            count += x.shape[0]
        for t in range(max_passes):
            rows.append({"size": n, "passes": t + 1, **{k: (v[t] / count).item() for k, v in sums.items()}})
        print_summary(n, [r for r in rows if r["size"] == n], train_passes)

    write_csv(rows, out_dir / "eval.csv")
    plot_accuracy_vs_passes(rows, out_dir / "accuracy_vs_passes.png", train_size=cfg.data.train_size,
                            train_passes=train_passes)

    # "Watch it think": one maze, one frame per pass.
    x, y = next(iter(dm.eval_loader(ec.gif_size, 1, 1)))
    x, y = x.to(device), y.to(device)
    gif_passes = min(ec.gif_passes, max_passes)
    set_attn_logit_scale(model, attn_scale(ec.gif_size))
    with autocast:
        logits, _ = model(x, n_passes=gif_passes, return_all=True)
    make_gif(x[0], y[0], logits[0], out_dir / "thinking.gif")
    set_attn_logit_scale(model, 1.0)
    print(f"saved results to {out_dir}")


@hydra.main(version_base="1.3", config_path="config", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    L.seed_everything(cfg.seed, workers=True)
    out_dir = Path(HydraConfig.get().runtime.output_dir)

    dm = MazeDataModule(**OmegaConf.to_container(cfg.data, resolve=True), seed=cfg.seed)
    dm.setup()

    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    train_cfg = OmegaConf.to_container(cfg.train, resolve=True)

    if cfg.eval.ckpt_path:
        lit = load_lit(cfg.eval.ckpt_path)
        use_cuda = cfg.train.accelerator in ("auto", "gpu", "cuda") and torch.cuda.is_available()
        lit.to("cuda" if use_cuda else "cpu")
    else:
        lit = LitLooped(model_cfg, train_cfg)
        n_params = sum(p.numel() for p in lit.parameters())
        print(f"parameters: {n_params / 1e6:.2f}M")
        ckpt = ModelCheckpoint(dirpath=out_dir / "checkpoints", monitor="val/exact", mode="max",
                               filename="best", enable_version_counter=False)
        # Separate callback for the latest epoch: Lightning's save_last=True only rewrites last.ckpt
        # when a new best is saved, so last.ckpt silently stayed a copy of best.ckpt.
        last = ModelCheckpoint(dirpath=out_dir / "checkpoints", monitor=None, save_top_k=1,
                               filename="last", every_n_epochs=1, enable_version_counter=False)
        trainer = L.Trainer(
            max_epochs=cfg.train.max_epochs,
            accelerator=cfg.train.accelerator,
            devices=cfg.train.devices,
            precision=cfg.train.precision,
            gradient_clip_val=cfg.train.grad_clip,
            limit_train_batches=cfg.train.limit_train_batches,
            logger=CSVLogger(out_dir, name="logs"),
            callbacks=[ckpt, last, LearningRateMonitor("step"), QuickEval(cfg)],
            log_every_n_steps=20,
        )
        trainer.fit(lit, datamodule=dm)
        # Evaluate the final weights (= last.ckpt): 9x9 val saturates at 100% long before training
        # ends, so best.ckpt would just be the first epoch that hit it. best.ckpt is kept for reference.
        lit.to(trainer.strategy.root_device)

    if cfg.eval.run:
        run_eval(lit, dm, cfg, out_dir)


if __name__ == "__main__":
    main()
