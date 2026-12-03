"""Looped transformer for mazes: prelude -> core x T -> coda.

    tokens (one per cell)
      -> embed -> prelude blocks                     = e   (computed once)
      -> for t in 1..T:  h = core(inject(e, h))            (same weights every pass)
      -> coda blocks -> per-cell logit                      (can be applied after any pass)

Design choices, all aimed at "train on small mazes, run longer on big ones":
  * No absolute position embeddings. Positions enter only through relative offsets, so the
    model works on any grid size. Default ("rope_clip", the final model): 2D RoPE whose relative
    offset is clipped to +-rel_bias_radius per axis (a 2D ReRoPE): exact offsets for the 3x3
    neighbourhood, the outer ring = "far, in this direction". A large maze then contains no
    offset that wasn't seen in training. Alternatives kept for ablations:
    "rope" (plain 2D RoPE: unseen angles on larger grids), "rel_bias" (a learned scalar bias per
    clipped offset, T5/Swin style) and "rel_q" (a learned vector per clipped offset, score +=
    q . a[bucket] / sqrt(d), Shaw et al. 2018).
  * Scalable-Softmax (`ssmax`, Nakanishi 2025): attention logits x s_h * log(T), s learned per
    head, so attention stays equally sharp on 81 and on 1089 tokens.
  * Optional local attention (each cell sees its neighbours within `local_radius`):
    information moves a bounded distance per layer, which pushes the model towards
    a local, iterative algorithm instead of size-specific global shortcuts.
  * Sandwich norm (norm before and after each sublayer) and QK-norm keep the state
    bounded when the same block is applied many times.
  * Input injection: every pass sees the prelude output e again, plus a message h from
    the previous pass. "gated" is a bounded tanh gain/forget gate: the gain on the message starts at
    exactly zero, so at init every pass computes the same thing as a 1-pass model.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch import nn


# ---------------------------------------------------------------------------
# Positional helpers: 2D RoPE and local attention mask
# ---------------------------------------------------------------------------

def grid_coords(n: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.arange(n, device=device)
    return r.repeat_interleave(n), r.repeat(n)  # row, col of each token (row-major)


def rope_2d(n: int, head_dim: int, base: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin of shape [n*n, head_dim//2]. First half of the angles encodes the row, second half the column."""
    assert head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
    rows, cols = grid_coords(n, device)
    freqs = base ** (-torch.arange(0, head_dim // 4, device=device, dtype=torch.float32) / (head_dim // 4))
    angles = torch.cat([rows[:, None] * freqs, cols[:, None] * freqs], dim=-1)  # [T, head_dim//2]
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D]. Rotates the pairs (x_i, x_{i+D/2})."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def rel_buckets(n: int, radius: int, device) -> torch.Tensor:
    """Long [T, T]: bucket id of the offset from query cell i to key cell j.
    Offsets with |drow| <= radius and |dcol| <= radius get their own bucket; all others share
    the last bucket ("far"). Number of buckets: (2*radius+1)**2 + 1."""
    rows, cols = grid_coords(n, device)
    dr = rows[None, :] - rows[:, None]
    dc = cols[None, :] - cols[:, None]
    side = 2 * radius + 1
    near = (dr.abs() <= radius) & (dc.abs() <= radius)
    return torch.where(near, (dr + radius) * side + (dc + radius), torch.full_like(dr, side * side))


def clipped_buckets(n: int, radius: int, device) -> torch.Tensor:
    """Long [T, T]: bucket of (clip(drow, +-radius), clip(dcol, +-radius)) from query i to key j.
    (2*radius+1)**2 buckets; offsets beyond the radius keep their direction but not their distance."""
    rows, cols = grid_coords(n, device)
    dr = (rows[None, :] - rows[:, None]).clamp(-radius, radius)
    dc = (cols[None, :] - cols[:, None]).clamp(-radius, radius)
    return (dr + radius) * (2 * radius + 1) + (dc + radius)


def rope_clip_tables(n: int, head_dim: int, base: float, radius: int, device) -> dict:
    """Clipped 2D RoPE (2D version of ReRoPE): the relative offset (key - query) on each axis is
    clipped to +-radius, so every rotation angle on any grid size was seen on 9x9. Returns the
    clipped offset index per axis [T, T] (0..2r) and cos/sin of offset*freq [2r+1, head_dim//4]."""
    rows, cols = grid_coords(n, device)
    dr = (rows[None, :] - rows[:, None]).clamp(-radius, radius) + radius
    dc = (cols[None, :] - cols[:, None]).clamp(-radius, radius) + radius
    freqs = base ** (-torch.arange(0, head_dim // 4, device=device, dtype=torch.float32) / (head_dim // 4))
    ang = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)[:, None] * freqs
    return {"idx": (dr, dc), "cos": ang.cos(), "sin": ang.sin()}


def clipped_rope_scores(q: torch.Tensor, k: torch.Tensor, t: dict, batched_max_tokens: int = 400) -> torch.Tensor:
    """q . R(clip(dr), clip(dc)) k for every pair, [B, H, T, T] (unscaled).
    Same channel layout as rope_2d/apply_rope: pairs (x_i, x_{i+D/2}); the first D/4 pairs
    rotate with the row offset, the last D/4 with the column offset. A clipped offset does not
    factor into per-token rotations, so per axis we compute one score map per clipped offset
    (2r+1 of them, each a matmul over D/2 channels) and pick the right one per pair."""
    D, T = q.shape[-1], q.shape[-2]
    Q, half = D // 4, D // 2
    if T <= batched_max_tokens:
        # Small grids (training): q . R(d) k = (R(-d) q) . k. Per axis, stack R(-d) q for all
        # 2r+1 clipped offsets along the token dim and do ONE matmul [B,H,O*T,D/2] x [B,H,D/2,T]
        # instead of O tiny ones (tiny 81x16x81 bmms are very slow on this GPU), then pick per pair.
        c, s = t["cos"].to(q.dtype)[:, None, :], t["sin"].to(q.dtype)[:, None, :]  # [O, 1, D/4]
        O = c.shape[0]
        B, H = q.shape[:2]
        total = None
        for axis, idx in enumerate(t["idx"]):
            a, b = slice(axis * Q, (axis + 1) * Q), slice(half + axis * Q, half + (axis + 1) * Q)
            q1, q2 = q[..., a].unsqueeze(2), q[..., b].unsqueeze(2)  # [B, H, 1, T, D/4]
            q_rot = torch.cat([q1 * c + q2 * s, q2 * c - q1 * s], dim=-1)  # [B, H, O, T, D/2]
            k_ax = torch.cat([k[..., a], k[..., b]], dim=-1)  # [B, H, T, D/2]
            sc = (q_rot.reshape(B, H, O * T, half) @ k_ax.transpose(-1, -2)).view(B, H, O, T, T)
            acc = sc.gather(2, idx.expand(B, H, 1, T, T)).squeeze(2)
            total = acc if total is None else total + acc
        return total
    total = None
    for axis, idx in enumerate(t["idx"]):
        a, b = slice(axis * Q, (axis + 1) * Q), slice(half + axis * Q, half + (axis + 1) * Q)
        q_ax = torch.cat([q[..., a], q[..., b]], dim=-1)
        k1, k2 = k[..., a], k[..., b]
        # Large grids (eval): one offset at a time to keep memory at a few [B, H, T, T] maps.
        acc = None
        for d in range(t["cos"].shape[0]):
            c, s = t["cos"][d].to(k.dtype), t["sin"][d].to(k.dtype)
            k_rot = torch.cat([k1 * c - k2 * s, k1 * s + k2 * c], dim=-1)
            sc = q_ax @ k_rot.transpose(-1, -2)
            acc = sc.masked_fill(idx != d, 0) if acc is None else torch.where(idx == d, sc, acc)
        total = acc if total is None else total + acc
    return total


def local_mask(n: int, radius: int, device) -> torch.Tensor:
    """Boolean [T, T] mask, True = may attend. Neighbourhood = Chebyshev distance <= radius."""
    rows, cols = grid_coords(n, device)
    dr = (rows[:, None] - rows[None, :]).abs()
    dc = (cols[:, None] - cols[None, :]).abs()
    return (dr <= radius) & (dc <= radius)


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rel_bias_radius: int | None = None, rel_mode: str = "rel_bias",
                 ssmax: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)  # QK-norm: bounds attention logits
        self.k_norm = nn.RMSNorm(self.head_dim)
        # Multiplier on the attention logits; 1.0 in training. Set at eval time by set_attn_logit_scale.
        self.logit_scale = 1.0
        self.rel_mode = rel_mode
        # Scalable-Softmax (Nakanishi 2025): logits x s_h * log(T), T = number of tokens, one learned s per
        # head, in training AND eval, so attention stays as peaked on big grids as on small ones.
        # Init s = 1/log(81): exactly the plain softmax on 9x9.
        self.ssmax = nn.Parameter(torch.full((n_heads,), 1 / math.log(81))) if ssmax else None
        # Clipped relative-position bias: one learned scalar per head per bucket, zero at init
        # (so attention starts purely content-based).
        self.rel_bias = self.rel_q = None
        if rel_bias_radius is not None and rel_mode == "rel_bias":
            self.rel_bias = nn.Parameter(torch.zeros(n_heads, (2 * rel_bias_radius + 1) ** 2 + 1))
        elif rel_bias_radius is not None and rel_mode == "rel_q":
            # One learned vector per head per bucket, zero at init (attention starts content-only).
            self.rel_q = nn.Parameter(torch.zeros(n_heads, (2 * rel_bias_radius + 1) ** 2, self.head_dim))

    def forward(self, x, cos, sin, mask, buckets):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.ssmax is not None:  # scaling q scales every logit (q.k and the q-dependent position terms)
            q = q * (self.ssmax * math.log(T)).to(q.dtype)[None, :, None, None]
        if self.rel_mode == "rope_clip":
            scores = clipped_rope_scores(q, k, buckets) * (self.logit_scale / self.head_dim**0.5)
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf"))
            o = torch.softmax(scores.float(), dim=-1).to(v.dtype) @ v
            return self.out(o.transpose(1, 2).reshape(B, T, D))
        if cos is not None:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        attn_mask = mask
        if self.rel_bias is not None:
            bias = self.rel_bias[:, buckets].to(q.dtype)  # [H, T, T], shared across the batch
            if mask is not None:
                bias = bias.masked_fill(~mask, float("-inf"))
            attn_mask = bias
        if self.rel_q is not None:
            # (q_i . a[bucket(i,j)]) / sqrt(d): q meets only the K bucket vectors, then gather per pair.
            qa = torch.einsum("bhtd,hkd->bhtk", q, self.rel_q.to(q.dtype))  # [B, H, T, K]
            idx = buckets.expand(B, self.n_heads, T, T)
            bias = qa.gather(-1, idx) * (self.logit_scale / self.head_dim**0.5)  # [B, H, T, T]
            if mask is not None:
                bias = bias.masked_fill(~mask, float("-inf"))
            attn_mask = bias
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.logit_scale / self.head_dim**0.5)
        return self.out(o.transpose(1, 2).reshape(B, T, D))


def set_attn_logit_scale(model: nn.Module, scale: float) -> None:
    """Multiply all attention logits by `scale` (eval-time length scaling; 1.0 = as trained)."""
    for m in model.modules():
        if isinstance(m, Attention):
            m.logit_scale = scale


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: int):
        super().__init__()
        hidden = mlp_ratio * d_model
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    """Sandwich-norm transformer block (as in Huginn): x = n2(x + attn(n1(x))); x = n4(x + mlp(n3(x)))."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int, rel_bias_radius: int | None = None,
                 rel_mode: str = "rel_bias", ssmax: bool = False):
        super().__init__()
        self.attn = Attention(d_model, n_heads, rel_bias_radius, rel_mode, ssmax)
        self.mlp = SwiGLU(d_model, mlp_ratio)
        self.n1, self.n2, self.n3, self.n4 = (nn.RMSNorm(d_model) for _ in range(4))

    def forward(self, x, cos, sin, mask, buckets):
        x = self.n2(x + self.attn(self.n1(x), cos, sin, mask, buckets))
        return self.n4(x + self.mlp(self.n3(x)))


class Injection(nn.Module):
    """Combine the prelude output e with the previous pass's state h into the core's input."""

    def __init__(self, d_model: int, mode: str, gate_rank: int):
        super().__init__()
        self.mode = mode
        self.last_gain_abs: torch.Tensor | None = None
        self.last_forget_abs: torch.Tensor | None = None
        if mode == "concat":
            self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        elif mode == "gated":
            # tanh gain/forget gate:  out = (1 - tanh(W_forget c)) * e + tanh(W_gain c) * m,
            # with m = message(h) and c = W_down [rms(e), rms(m)]. Both gates are bounded to (-1, 1).
            self.message = nn.Linear(d_model, d_model, bias=False)
            self.gate_down = nn.Linear(2 * d_model, gate_rank, bias=False)
            self.gain = nn.Linear(gate_rank, d_model)
            self.forget = nn.Linear(gate_rank, d_model)
            for lin in (self.gain, self.forget):  # gain = forget = 0 at init: out = e, message blocked
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        elif mode == "gated_linear":  # previous gate: out = e + (W_up W_down [e, h]) * message(h), unbounded
            self.message = nn.Linear(d_model, d_model, bias=False)
            self.gain_down = nn.Linear(2 * d_model, gate_rank, bias=False)
            self.gain_up = nn.Linear(gate_rank, d_model)
            nn.init.zeros_(self.gain_up.weight)  # gain starts at exactly 0:
            nn.init.zeros_(self.gain_up.bias)    # the message is fully blocked at init
        elif mode != "add":
            raise ValueError(f"unknown injection mode {mode!r}")

    def forward(self, e, h):
        if self.mode == "add":
            return e + h
        if self.mode == "concat":
            return self.proj(torch.cat([e, h], dim=-1))
        if self.mode == "gated_linear":
            gain = self.gain_up(self.gain_down(torch.cat([e, h], dim=-1)))  # per token, per channel
            self.last_gain_abs = gain.detach().abs().mean()  # for logging: how open the gate is (0 = loop ignored)
            return e + gain * self.message(h)
        m = self.message(h)
        # The merge runs in fp32: it is repeated every pass, so fp16 rounding would accumulate.
        with torch.autocast(device_type=e.device.type, enabled=False):
            e32, m32 = e.float(), m.float()
            rms = lambda v: F.rms_norm(v, (v.shape[-1],))
            c = self.gate_down(torch.cat([rms(e32), rms(m32)], dim=-1))
            gain, forget = torch.tanh(self.gain(c)), torch.tanh(self.forget(c))
            self.last_gain_abs = gain.detach().abs().mean()
            self.last_forget_abs = forget.detach().abs().mean()
            out = (1 - forget) * e32 + gain * m32
        return out.to(e.dtype)


# ---------------------------------------------------------------------------
# The looped model
# ---------------------------------------------------------------------------

class LoopedTransformer(nn.Module):
    def __init__(
        self,
        in_features: int = 6,
        d_model: int = 128,
        n_heads: int = 4,
        mlp_ratio: int = 3,
        n_prelude: int = 1,
        n_core: int = 2,
        n_coda: int = 1,
        local_radius: int | None = None,
        rope_base: float = 100.0,
        pos_encoding: str = "rope_clip",
        rel_bias_radius: int = 2,
        injection: str = "gated",
        gate_rank: int = 16,
        tied: bool = True,
        max_untied_passes: int | None = None,
        checkpoint_passes: bool = False,
        ssmax: bool = True,
    ):
        super().__init__()
        self.local_radius, self.rope_base, self.tied = local_radius, rope_base, tied
        self.head_dim = d_model // n_heads
        if pos_encoding not in ("rope", "rel_bias", "rel_q", "rope_clip"):
            raise ValueError(f"unknown pos_encoding {pos_encoding!r}")
        self.pos_encoding, self.rel_bias_radius = pos_encoding, rel_bias_radius
        radius = None if pos_encoding == "rope" else rel_bias_radius

        def stack(k):
            return nn.ModuleList(Block(d_model, n_heads, mlp_ratio, radius, pos_encoding, ssmax) for _ in range(k))

        self.embed = nn.Linear(in_features, d_model)
        self.prelude = stack(n_prelude)
        # tied=True: one core reused every pass (the looped model).
        # tied=False: a separate core per pass, i.e. an ordinary deep network with the same compute.
        n_stacks = 1 if tied else max_untied_passes
        assert n_stacks, "untied baseline needs max_untied_passes"
        self.cores = nn.ModuleList(stack(n_core) for _ in range(n_stacks))
        self.inject = Injection(d_model, injection, gate_rank)
        self.coda = stack(n_coda)
        self.head = nn.Linear(d_model, 1)
        self._ctx_cache: dict = {}
        self.checkpoint_passes = checkpoint_passes
        self.ssmax = ssmax

    @property
    def max_passes(self) -> int | None:
        return None if self.tied else len(self.cores)

    def context(self, n: int, device):
        """Positional tables and attention mask for an n x n grid (cached per size/device):
        (cos, sin, mask, buckets); cos/sin are None for rel_bias, buckets None for rope."""
        key = (n, str(device))
        if key not in self._ctx_cache:
            cos = sin = buckets = None
            if self.pos_encoding == "rope":
                cos, sin = rope_2d(n, self.head_dim, self.rope_base, device)
            elif self.pos_encoding == "rel_bias":
                buckets = rel_buckets(n, self.rel_bias_radius, device)
            elif self.pos_encoding == "rope_clip":
                buckets = rope_clip_tables(n, self.head_dim, self.rope_base, self.rel_bias_radius, device)
            else:
                buckets = clipped_buckets(n, self.rel_bias_radius, device)
            mask = None if self.local_radius is None else local_mask(n, self.local_radius, device)
            self._ctx_cache[key] = (cos, sin, mask, buckets)
        return self._ctx_cache[key]

    def encode(self, x: torch.Tensor):
        """x: [B, n, n, F] -> e: [B, n*n, d] plus the positional context."""
        B, n = x.shape[0], x.shape[1]
        ctx = self.context(n, x.device)
        e = self.embed(x.reshape(B, n * n, -1))
        for blk in self.prelude:
            e = blk(e, *ctx)
        return e, ctx

    def step(self, e, h, ctx, t: int = 0):
        """One pass of the loop. t only matters for the untied baseline.
        With grad enabled and self.checkpoint_passes, the pass is recomputed in backward instead of
        storing its activations (same math; needed to fit 30 backprop passes in fp32 in 4 GB)."""
        if self.checkpoint_passes and torch.is_grad_enabled():
            return checkpoint(self._step, e, h, ctx, t, use_reentrant=False)
        return self._step(e, h, ctx, t)

    def _step(self, e, h, ctx, t: int = 0):
        z = self.inject(e, h)
        for blk in self.cores[0 if self.tied else t]:
            z = blk(z, *ctx)
        return z

    def decode(self, h, ctx, n: int):
        for blk in self.coda:
            h = blk(h, *ctx)
        return self.head(h).view(h.shape[0], n, n)

    def forward(self, x: torch.Tensor, n_passes: int, return_all: bool = False):
        """
        return_all=False: logits [B, n, n] after n_passes.
        return_all=True:  logits after every pass [B, P, n, n] and the relative state
                          change ||h_t - h_{t-1}|| / ||h_{t-1}|| per pass [B, P].
        """
        if not self.tied:
            assert n_passes <= self.max_passes, "untied baseline cannot run more passes than it has cores"
        n = x.shape[1]
        e, ctx = self.encode(x)
        h = torch.zeros_like(e)
        logits, deltas = [], []
        for t in range(n_passes):
            h_new = self.step(e, h, ctx, t)
            if return_all:
                logits.append(self.decode(h_new, ctx, n))
                if t == 0:  # h_0 = 0, so the relative change is undefined on the first pass
                    deltas.append(torch.full((x.shape[0],), float("nan"), device=x.device))
                else:
                    denom = h.flatten(1).norm(dim=1).clamp_min(1e-6)
                    deltas.append((h_new - h).flatten(1).norm(dim=1) / denom)
            h = h_new
        if return_all:
            return torch.stack(logits, 1), torch.stack(deltas, 1)
        return self.decode(h, ctx, n)


if __name__ == "__main__":
    # Quick check: uv run python model.py
    model = LoopedTransformer()
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    for n in (9, 33):  # same weights, any grid size
        x = torch.rand(2, n, n, 6)
        logits, deltas = model(x, n_passes=5, return_all=True)
        print(f"n={n}: logits {tuple(logits.shape)}, deltas {tuple(deltas.shape)}")
