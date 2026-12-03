# Looped transformers on mazes: train small, solve big by thinking longer

A small looped transformer (0.88M parameters) trained on mazes of 5×5 to 12×12 with 30 passes
through its shared core. At test time it can loop longer, and that lets it solve much bigger mazes
than it was trained on:

| maze size | solved at 30 passes (trained) | at 1500 passes |
|---|---|---|
| 9×9 | 100% | 100% |
| 13×13 | 99.5% | 100% |
| 19×19 | 56% | 98% |
| 25×25 | 2% | 89.5% |
| 33×33 | 0% | 61.5% |

(200 test mazes per size; "solved" means every cell is predicted correctly.)

The write-up is in [WRITEUP.md](WRITEUP.md) (also on [my blog](https://moerlemans.github.io/2026/12/04/looped-transformer-mazes.html)).

## What's in the model

- **Looped transformer**: prelude (1 block) → core (2 shared blocks, applied T times) → coda
  (1 block). The encoded maze is fed back into the core at every pass through a gated injection.
- **Training**: loss after 30 passes with backprop through only the last 5 (stop-gradient before
  that), plus a progressive loss (Bansal et al., 2022): a random number of passes without
  gradient, then a random number with gradient.
- **Size independence**: 2D RoPE with relative offsets clipped to ±2 cells per axis (a 2D ReRoPE),
  Scalable-Softmax (attention logits × s·log T), and training on mixed sizes 5–12.
- **Harder training data**: for half the training mazes the goal is drawn from the 25% of cells
  farthest from the start, so long paths are well represented.

Each cell is one token with six features (four walls, is-start, is-goal); the model predicts for
every cell whether it is on the path.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (it also runs on CPU, very slowly).

```bash
uv sync
```

`pyproject.toml` pulls torch from the CUDA 12.6 wheel index (Linux and Windows only); change
`[[tool.uv.index]]` if your driver needs a different CUDA version. On macOS, remove the
`[[tool.uv.index]]` and `[tool.uv.sources]` sections and run `uv lock` to use PyPI's torch
(CPU / Apple GPU) instead.

## Reproduce

**Quick demo** (one new maze, error after 1-300 passes, drawn as ASCII; no data generation needed):

```bash
uv run python demo.py                      # a 25x25 maze
uv run python demo.py --size 33 --passes 1000 --seed 2   # path of 359 cells: 271 wrong at 30 passes, solved by 1000
```

**Evaluate the final model** (`checkpoints/final.ckpt`, 3.5 MB) on the test mazes, without training:

```bash
uv run python train.py eval.ckpt_path=checkpoints/final.ckpt          # 9-33, up to 500 passes
uv run python eval_passes.py --sizes 9,13,19,25 --passes 1500 --out my_eval_9to25.pt   # per-maze,
uv run python eval_passes.py --sizes 33 --passes 1500 --out my_eval_33.pt              # per-pass errors
```

The test mazes are generated deterministically from fixed seeds on first use and cached in
`data/`, so these reproduce the shipped results in `figures/data/` (the files the figures are made
from; write your own runs elsewhere, as above). `train.py` writes its results to `outputs/<date>/<time>/` (`eval.csv`, a plot and a GIF).
On a laptop GPU (Quadro T1000, 4 GB) the 500-pass sweep takes about an hour; `eval_passes.py` takes
about 1.2 hours for 9–25 and about 2 hours for 33×33 at 1500 passes.

**Train from scratch** with the final recipe (the defaults in `config/config.yaml`):

```bash
uv run python train.py                                     # 60 epochs, ~17 h on a Quadro T1000
uv run python train.py train.max_epochs=1 train.limit_train_batches=0.02 eval.run=false  # smoke test
```

Note: `train.py`'s final eval uses the weights at the end of training (the last epoch), not the
best validation epoch: 9×9 validation saturates at 100% long before the bigger sizes stop
improving.

**Figures** (in `figures/`):

```bash
uv run python figures/make_results.py       # results.png, from figures/data/
uv run python figures/make_infographic.py   # infographic.png
uv run python figures/make_hero.py          # hero.gif + stills (~15 min; uses a cached pass-by-pass prediction)
```

## Files

| file | what |
|---|---|
| `model.py` | the looped transformer (attention variants, clipped RoPE, Scalable-Softmax, injection gate) |
| `data.py` | maze generation (randomised DFS), solving (BFS), the Lightning data module |
| `utils.py` | progressive loss, metrics, plotting helpers |
| `train.py` | training (Lightning + Hydra) and the evaluation sweep over sizes × passes |
| `demo.py` | solve one new maze with the final model and print it |
| `eval_passes.py` | per-maze, per-pass errors for a checkpoint (data for the results figure) |
| `config/config.yaml` | all settings; defaults = the final model |
| `checkpoints/final.ckpt` | the final model (weights + config) |
| `figures/` | figure scripts, figures, and the eval data behind them |

## References

- Bansal, A. et al. (2022). End-to-end algorithm synthesis with recurrent networks: extrapolation
  without overthinking. NeurIPS 2022. [arXiv:2202.05826](https://arxiv.org/abs/2202.05826)
- Fan, Y. et al. (2025). Looped transformers for length generalization. ICLR 2025.
  [arXiv:2409.15647](https://arxiv.org/abs/2409.15647)
- Geiping, J. et al. (2025). Scaling up test-time compute with latent reasoning: a recurrent depth
  approach. NeurIPS 2025. [arXiv:2502.05171](https://arxiv.org/abs/2502.05171)
- Nakanishi, K. M. (2025). Scalable-Softmax is superior for attention.
  [arXiv:2501.19399](https://arxiv.org/abs/2501.19399)
- Schwarzschild, A. et al. (2021). Can you learn an algorithm? Generalizing from easy to hard
  problems with recurrent networks. NeurIPS 2021. [arXiv:2106.04537](https://arxiv.org/abs/2106.04537)
- Su, J. (2023). ReRoPE: rectified rotary position embeddings. [kexue.fm/archives/9708](https://kexue.fm/archives/9708)

## License

MIT, see [LICENSE](LICENSE).
