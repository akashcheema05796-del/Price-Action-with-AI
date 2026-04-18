# Price Action Pattern Recognition — Project Plan

> **Purpose of this document.** This is the single source of truth for the
> project. Upload it to a Claude Project (or drop it at the root of the repo
> as `CLAUDE.md`) so any Claude instance — chat, Code, or a fresh session —
> picks up full context without re-litigating design decisions.

---

## 1. Executive Summary

A 5-day Practical Deep Learning course project that compares two image
representations of stock price data for the task of structural pattern
classification. Instead of local candlestick patterns (Hammer, Doji,
Engulfing), we classify **structural price action patterns** that span many
candles: triangles, ranges, and "none." This avoids the circular-labeling
problem where a CNN only learns to approximate a closed-form rule, and gives
us a problem where the representation choice actually matters.

**Research question.** *Does visual chart rendering with a pretrained
ResNet-50 outperform multi-channel GAF encoding with a custom CNN for
structural price action pattern classification?* A 2×2 experiment matrix
(encoding × training paradigm) disentangles the two factors so the answer is
attributable, not confounded.

**Primary deliverable.** Reproducible PyTorch repo `price-action-cnn` with
unit + integration tests, 12 trained checkpoints (4 conditions × 3 seeds),
an evaluation suite, and a written analysis.

---

## 2. Requirements

### 2.1 Functional Requirements

| ID | Requirement |
|---|---|
| FR-01 | Fetch 5 years of daily OHLCV for 12 assets via yfinance; cache locally; verify completeness. |
| FR-02 | Sliding window extraction: size 60, stride 5. Target 2,000–2,500 windows after balancing. |
| FR-03 | Rule-based labeler producing 5 mutually exclusive classes via swing detection + trendline fitting. |
| FR-04 | Strict per-ticker temporal split 70/15/15 with 60-candle embargo between partitions. |
| FR-05 | Dual encoding from the same windows: visual charts (224×224 RGB) and 4-channel GAF (4×60×60). |
| FR-06 | Four training conditions — V·P, V·S, G·P, G·S — each run with 3 seeds. 12 runs total. |
| FR-07 | Evaluation: macro-F1 (headline), per-class metrics, confusion matrices, Grad-CAM, t-SNE. |
| FR-08 | Reproducible repo with CLAUDE.md, pytest suite (unit + integration + smoke), figures, writeup. |

### 2.2 Non-Functional Requirements

- **Reproducibility:** seeded RNGs, `cudnn.deterministic = True`, pinned dependencies.
- **Runtime:** full 12-run suite completes in <6 hours on a single T4.
- **Code quality:** type hints on public functions, Google-style docstrings, >70% pytest coverage on `src/`.
- **Observability:** per-run JSON logs, TensorBoard traces.
- **Portability:** runs on Colab and local Linux with identical behavior.

---

## 3. Data

### 3.1 Universe (12 assets)

| Category | Tickers |
|---|---|
| US equities | SPY, QQQ, AAPL, MSFT, NVDA, TSLA, AMZN, GOOGL, META, JPM |
| Crypto | BTC-USD, ETH-USD |

Chosen for liquidity, volatility diversity, and pattern frequency.

### 3.2 Coverage

- **Horizon:** 5 years of daily bars ending on the project start date.
- **Equities:** ~1,260 trading days per ticker.
- **Crypto:** continuous (no market closures).
- **Total raw candles:** ~13,000–16,000.

### 3.3 Windowing Budget

- Window size: 60 candles (long enough to contain a full triangle or channel).
- Stride: 5 (stride 1 would create 59-of-60 duplicate windows — leakage risk).
- Pre-balance total: ~3,130 windows.
- Post-balance (neutral capped at 2× next-largest class): ~2,000–2,500.

### 3.4 Classes (5, mutually exclusive)

| Label | Definition (geometric) |
|---|---|
| `ascending_triangle` | Flat-ish upper trendline (|slope| < ε) + rising lower trendline, minimum touches each. |
| `descending_triangle` | Declining upper trendline + flat-ish lower trendline, minimum touches each. |
| `symmetric_triangle` | Declining upper + rising lower, converging at comparable angles. |
| `horizontal_range` | Both trendlines flat-ish, bounded rectangle, ≥2 touches each side. |
| `none` | No pattern — sampled from windows that fail all the above rules. |

Thresholds (ε for "flat-ish", minimum touches, minimum R²) live in the config
and are tuned against the qualitative validation notebook before freezing.

### 3.5 Split Strategy

Per-ticker chronological split: first 70% → train, next 15% → val, last 15% →
test. A 60-candle embargo is dropped at each boundary so no single window
straddles partitions. **Class distributions are computed per split and
reported.** If any split is missing a class, thresholds are adjusted rather
than the split.

---

## 4. Methodological Invariants (Non-Negotiable)

These are the load-bearing decisions. Any code change that violates one of
these is a bug, regardless of what the tests say.

1. **Temporal split only.** Never shuffle time-series data randomly.
   Train/val/test are strict chronological partitions per ticker with a
   60-candle embargo between them.
2. **Per-window normalization for GAF.** Each GAF channel is normalized to
   `[-1, 1]` *inside each window*. Never normalize across windows or globally
   — absolute price levels must not leak between samples.
3. **No horizontal/vertical flip augmentation.** Both encodings are
   orientation-dependent; flipping changes the label. Same for rotation and
   hue-altering color jitter.
4. **Weighted cross-entropy.** Classes are imbalanced even after capping
   neutral. Use `nn.CrossEntropyLoss(weight=class_weights)` computed from the
   training split only.
5. **Deterministic everything.** `set_seeds()` at the top of every script,
   `cudnn.deterministic = True`, `cudnn.benchmark = False`, seeded DataLoader
   workers via `worker_init_fn`.
6. **Labeling is rule-based and deterministic.** Swing points via peak
   detection → linear regression trendlines → geometric rules. The labeler is
   the weakest link and gets dedicated qualitative validation (see §8).

---

## 5. Project Architecture

```
price-action-cnn/
├── CLAUDE.md                       # Invariants for Claude Code sessions
├── README.md                       # Human-facing docs
├── pyproject.toml                  # Package config, deps pinned
├── requirements.txt                # Backup pinned deps for Colab
├── .gitignore                      # data/, checkpoints/, __pycache__/
├── Makefile                        # make data, make train, make eval
│
├── configs/
│   ├── default.yaml                # Base config (data, paths, seeds)
│   └── conditions/
│       ├── V_P.yaml                # Visual + Pretrained ResNet
│       ├── V_S.yaml                # Visual + Scratch CNN
│       ├── G_P.yaml                # GAF + Pretrained ResNet (4-ch)
│       └── G_S.yaml                # GAF + Scratch CNN
│
├── src/price_action/
│   ├── __init__.py
│   ├── config.py                   # Load + merge YAML configs
│   │
│   ├── data/
│   │   ├── fetcher.py              # yfinance → cached CSV
│   │   ├── windowing.py            # Sliding window extraction
│   │   ├── swing.py                # Swing high/low detection
│   │   ├── trendline.py            # Regression-fit trendlines
│   │   ├── labeler.py              # Pattern classification rules
│   │   ├── splitter.py             # Temporal split with embargo
│   │   └── balancer.py             # Per-split class balancing
│   │
│   ├── encoding/
│   │   ├── visual.py               # mplfinance → 224×224 RGB PNG
│   │   ├── gaf.py                  # 4-ch OHLC GAF encoder
│   │   └── dataset.py              # PyTorch Dataset + DataLoader
│   │
│   ├── models/
│   │   ├── resnet_visual.py        # ResNet-50, 3-ch, custom head
│   │   ├── resnet_gaf.py           # ResNet-50 adapted for 4-ch
│   │   ├── custom_cnn_visual.py    # Scratch CNN for 224×224 RGB
│   │   └── custom_cnn_gaf.py       # Scratch CNN for 60×60×4
│   │
│   ├── training/
│   │   ├── loop.py                 # Unified fit() with phases
│   │   ├── losses.py               # Weighted CE, focal (optional)
│   │   ├── callbacks.py            # Early stopping, checkpointing
│   │   └── phases.py               # Freeze/unfreeze logic
│   │
│   ├── evaluation/
│   │   ├── metrics.py              # sklearn wrappers, mean±std
│   │   ├── confusion.py            # Confusion matrix plots
│   │   ├── curves.py               # Train/val curve plots
│   │   ├── gradcam.py              # Grad-CAM for visual models
│   │   └── embeddings.py           # Penultimate layer + t-SNE
│   │
│   └── utils/
│       ├── seed.py                 # Global seed setter
│       ├── logging.py              # JSON + TensorBoard
│       └── io.py                   # Checkpoint save/load
│
├── scripts/
│   ├── 01_fetch_data.py            # Idempotent data download
│   ├── 02_build_windows.py         # Label + split + balance
│   ├── 03_generate_images.py       # Both encodings, cached
│   ├── 04_train_condition.py       # One condition, one seed
│   ├── 05_train_all.py             # Orchestrates 4×3 = 12 runs
│   ├── 06_evaluate_all.py          # Metrics + figures for all
│   └── 07_compile_results.py       # Final tables + JSON
│
├── tests/
│   ├── unit/                       # ~40 tests, <30s
│   │   ├── test_windowing.py
│   │   ├── test_swing.py
│   │   ├── test_labeler.py         # Most important test in the project
│   │   ├── test_splitter.py
│   │   ├── test_gaf.py
│   │   └── test_models.py
│   ├── integration/                # ~5 tests, ~5 min
│   │   ├── test_data_pipeline.py
│   │   └── test_train_step.py
│   └── smoke/
│       └── test_full_pipeline.py   # 2 tickers, 1 epoch, all conditions
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_labeler_validation.ipynb  # Human visually verifies labels
│   ├── 03_encoding_samples.ipynb
│   └── 04_results_comparison.ipynb
│
├── data/                           # (gitignored)
├── checkpoints/                    # (gitignored)
└── results/
    ├── metrics.json
    ├── figures/
    └── logs/
```

### Why this layout

- `src/price_action/` is importable from scripts, notebooks, and tests without path hacks.
- Each subpackage has one responsibility. A change to labeling logic touches only `data/labeler.py` and its test.
- Scripts are thin orchestrators that *compose* library functions. No business logic lives in scripts.
- Configs are external, so the same code runs all four conditions by pointing at different YAMLs.

---

## 6. The 2×2 Experiment Matrix

|  | **Custom CNN (from scratch)** | **Pretrained ResNet-50** |
|---|---|---|
| **Visual chart (3-ch RGB)** | Condition **V·S** | Condition **V·P** |
| **Multi-channel GAF (4-ch)** | Condition **G·S** | Condition **G·P** |

### How to read the results

- **V·P vs V·S** → effect of ImageNet pretraining on visual charts.
- **G·P vs G·S** → effect of ImageNet pretraining on GAF (tests whether RGB priors transfer to a mathematical encoding).
- **V·S vs G·S** → effect of encoding when starting from scratch (cleanest representation comparison, no pretraining confound).
- **V·P vs G·P** → effect of encoding when both have ImageNet priors.

### Adapter detail (G·P condition)

ResNet-50's first conv expects 3 channels. For G·P we modify it to 4 and
initialize the fourth channel from the **mean** of the RGB weights — this
preserves pretrained feature detectors better than random init:

```python
def adapt_resnet_for_multichannel(resnet, in_channels=4):
    old_conv = resnet.conv1
    new_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        new_conv.weight[:, :3] = old_conv.weight
        new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True)
    resnet.conv1 = new_conv
    return resnet
```

---

## 7. Execution Plan (8 Phases for Claude Code)

Each phase is self-contained with an explicit definition of done. Claude
Code should complete a phase, run its tests, commit, and only then move on.
Each phase fits in a single session (~30 min to 3 hours), so context resets
between sessions don't cost progress.

### Phase 0 — Scaffolding (~30 min)

Init repo, write `CLAUDE.md`, pin deps, set up pytest + pre-commit.

**Exit criteria:** `pytest` runs (0 tests, passes). `python -c "import price_action"` works. Initial git commit.

### Phase 1 — Data Foundation (~3h)

Build and **unit-test** each of: `fetcher`, `windowing`, `swing`,
`trendline`, `labeler`, `splitter`, `balancer`.

**Test-first signal:** before implementing the labeler, write synthetic
OHLCV arrays that are obviously an ascending triangle, obviously a range,
obviously noise. Assert correct class on each. Only then write the labeler.
This forces the thresholds to be defensible.

**Exit criteria:**
- `scripts/01_fetch_data.py` → `data/raw/*.csv` for all 12 tickers.
- `scripts/02_build_windows.py` → `data/windows/{train,val,test}.parquet` with labels.
- Class distribution report per split; no split missing any class.
- `pytest tests/unit/test_labeler.py` passes with ≥12 canonical examples (≥3 per class).

### Phase 2 — Encoding Pipeline (~3h)

Build `encoding/visual.py` and `encoding/gaf.py` with aggressive disk
caching (generating 3,000 mplfinance charts takes ~20 min; caching keyed by
window hash makes the second run seconds).

**Critical tests:**
- `test_gaf::test_per_window_normalization` — two windows with identical shape but different price levels produce identical GAF tensors.
- `test_gaf::test_output_shape` — input `(60, 4)` → output `(4, 60, 60)`.
- `test_visual::test_color_encoding` — bullish candles have red channel mean > green; bearish vice versa.

**Exit criteria:** `scripts/03_generate_images.py` populates `data/visual/`
and `data/gaf/`. Integration test `test_data_pipeline.py` passes end-to-end.

### Phase 3 — Models (~2h)

Implement all four model factories. Each passes two tests: forward-pass
shape correctness, and gradient flow (single backward pass produces non-zero
gradients on all trainable parameters).

The ResNet-for-GAF adapter is the subtlest piece and gets its own test
verifying 4-channel input doesn't produce NaNs.

**Exit criteria:** `test_models.py` passes for all 4 models × {forward_shape, gradient_flow, parameter_count_sanity}.

### Phase 4 — Training Loop (~3h)

Unified `fit()` in `training/loop.py` + freeze/unfreeze phase logic for
ResNet conditions.

**Critical test — the overfitting test.** On a tiny synthetic dataset (50
samples, 5 classes), a correct model + loop must reach >95% training
accuracy in <50 epochs. This single test catches ~80% of training-loop bugs
before real training starts.

**Exit criteria:** overfitting test passes for all 4 models. Early stopping and checkpointing unit tests pass. `scripts/04_train_condition.py` runs one (condition, seed) end-to-end on real data (2-epoch smoke run acceptable).

### Phase 5 — Evaluation (~3h)

Metrics module, confusion matrix + training curve plots, Grad-CAM for
visual models, t-SNE on penultimate embeddings. Each function unit-tested
with known-input-known-output fixtures.

**Exit criteria:** `scripts/06_evaluate_all.py` runs cleanly on a single checkpoint and produces a complete `metrics.json` + `figures/`.

### Phase 6 — Full Training Run (~6h wall-clock)

`scripts/05_train_all.py` orchestrates the 12 runs. **Idempotent**: if a
checkpoint already exists for a (condition, seed) pair, skip it. Critical
because Colab will disconnect mid-run and we need to resume.

Do not babysit this phase — kick off the orchestrator and work on Phase 7 in parallel.

**Exit criteria:** 12 checkpoints in `checkpoints/`, 12 training histories in `results/logs/`.

### Phase 7 — Analysis & Writeup (~4h)

Populate `notebooks/04_results_comparison.ipynb`: comparison table, per-class
F1 bar chart, 2×2 confusion matrix grid, Grad-CAM examples for V·P and V·S,
t-SNE grid for all four conditions. Write `README.md` with setup instructions
and analysis.

**Exit criteria:** Notebook runs top-to-bottom without errors. README complete. Git tagged `v1.0`.

### Phase 8 — Fresh-Clone Smoke Test (~1h)

On a fresh clone of the repo:

```
make test && make data && make train CONDITION=V_P SEED=42 && make eval
```

Everything completes. This catches "works on my machine" bugs.

---

## 8. Pieces to Build and Test Independently

The whole plan hinges on these being testable in isolation.

| # | Piece | Key unit tests |
|---|---|---|
| 1 | `fetcher` | Mock yfinance; assert columns + date monotonicity. Real integration: fetch AAPL, assert row count. |
| 2 | `swing` detector | Synthetic sine wave → swings align with peaks/troughs ±1 index. Flat series → 0 swings. Monotonic → endpoints only. |
| 3 | `trendline` fitter | Collinear points → R² = 1.0. Noisy points → slope within tolerance of ground truth. |
| 4 | `labeler` | Hand-crafted windows for each class (12+ canonical examples). **Most important test in the project.** |
| 5 | `splitter` | Last train timestamp + embargo ≤ first val timestamp. Ratios approximately respected. |
| 6 | `balancer` | Post-balance counts respect cap. No class dropped entirely. Deterministic given seed. |
| 7 | `visual` encoder | PNG exists, is 224×224, has non-zero entropy. |
| 8 | `gaf` encoder | Correct shape. Per-window normalization invariance. GASF symmetry property. |
| 9 | 4 models | Forward shape, gradient flow, parameter count in reasonable range. |
| 10 | Training loop | Overfitting test on 50 synthetic samples — all 4 models must pass. |

---

## 9. Integration

Integration happens at the **script level**, not inside the library. Scripts
compose library functions; library functions don't cross-call between
subpackages. This keeps unit tests truly independent.

Integration tests verify the **joints**, not the pieces:

- **`test_data_pipeline.py`** — fetch → window → label → split → encode for 1 ticker, 3 months, ~5 windows. Asserts final tensors have correct shape and labels survive the pipeline. Catches column-renaming mismatches, dtype drift, silent NaN propagation.
- **`test_train_step.py`** — build a loader from integration fixtures, build each of the 4 models, one forward + backward pass. Asserts loss is finite and parameters changed. Catches channel-count mismatches and loss/target format bugs.
- **`test_full_pipeline.py`** (smoke) — 2 tickers, 1 epoch per condition, reduced model. Raw download → `metrics.json`. ~5 minutes. **The highest-leverage test in the project.** Run before every major commit.

---

## 10. Testing Strategy — Three Tiers

| Tier | When | What | Runtime |
|---|---|---|---|
| 1 — Unit | Every commit | ~40 tests across the 10 pieces | <30s |
| 2 — Integration + smoke | Before push | ~5 joint-tests on small data | ~5 min |
| 3 — Full reproduction | Once at end | Fresh clone → `make all` → bit-identical `metrics.json` | ~6h |

### Determinism checklist (for Tier 3 to actually reproduce)

- `set_seeds()` at the top of every script.
- `cudnn.deterministic = True`, `cudnn.benchmark = False`.
- DataLoader `worker_init_fn` seeds each worker from the base seed.
- No `set()` or `dict` iteration order assumed — use `sorted()` or fixed lists.
- Checkpoint names include the seed so parallel runs don't collide.

### Qualitative validation (not optional)

`notebooks/02_labeler_validation.ipynb`: draw 20 random windows from each
class with fitted trendlines overlaid, human visually confirms the labels
look right. Labeling is the weakest link — an hour flipping through chart
images catches issues no unit test can.

---

## 11. Reporting Template

Final comparison table (shape, not numbers):

| Condition | Trainable Params | Macro-F1 (mean ± std) | Accuracy | Epochs to Best | Wall-clock (min) |
|---|---|---|---|---|---|
| V·P | ~24M (phase 2) | — ± — | — | — | — |
| V·S | ~2M | — ± — | — | — | — |
| G·P | ~24M | — ± — | — | — | — |
| G·S | ~500K | — ± — | — | — | — |

Accompanying figures:

- Per-class F1 grouped bar chart (5 classes × 4 conditions).
- 2×2 grid of confusion matrices.
- 2×2 grid of t-SNE plots on test-set penultimate embeddings.
- Grad-CAM examples on correctly- and incorrectly-classified test samples (V·P and V·S only — GAF Grad-CAM is not meaningful to humans).

The interpretation section writes itself from this table.

---

## 12. Open Concerns to Acknowledge in the Writeup

These remain genuinely open and the writeup should address them honestly
rather than hide them.

1. **Labels are rule-derived.** The absolute F1 ceiling is 100% and every
   model is learning to approximate a deterministic function. This is a
   representation-learning experiment, not a pattern-discovery experiment.
   If outcome-based labels (forward-return bucketing) were added as a stretch
   goal, this concern largely disappears.
2. **Small ticker universe.** 12 assets is modest. Cross-ticker
   generalization (train on 11, test on 1) is worth a paragraph even if the
   experiment isn't run.
3. **Window size is a choice, not a truth.** A sensitivity sweep
   (W ∈ {30, 60, 120}) would be the first thing a reviewer asks about.
   Flag as future work.

---

## 13. Config Template (`configs/default.yaml`)

```yaml
data:
  tickers: [SPY, QQQ, AAPL, MSFT, NVDA, TSLA, AMZN, GOOGL, META, JPM, BTC-USD, ETH-USD]
  period: 5y
  window_size: 60
  stride: 5
  split: [0.70, 0.15, 0.15]
  split_strategy: temporal         # never "random"
  embargo: 60                      # equal to window_size
  classes: [ascending_triangle, descending_triangle, symmetric_triangle, horizontal_range, none]
  neutral_cap_ratio: 2.0           # cap none-class at 2× next-largest
  seeds: [42, 123, 2024]

labeling:
  swing_prominence: 0.02           # fraction of window range
  min_touches_per_trendline: 3
  flat_slope_epsilon: 0.001        # normalized slope threshold
  min_r_squared: 0.7

images:
  visual:
    size: 224
    channels: 3
    mpf_style: yahoo
  gaf:
    method: summation              # or "both" for GASF+GADF 8-ch
    channels: 4                    # one per OHLC
    image_size: null               # null => native window_size resolution

training:
  batch_size: 32
  patience: 5
  scheduler: {factor: 0.5, patience: 3}
  augmentation:
    image_space: none              # flips/hue-jitter are semantic-unsafe
    data_space_jitter: 0.001       # applied offline, OHLC-validity preserved

reproducibility:
  cudnn_deterministic: true
  cudnn_benchmark: false
```

Condition YAMLs (`V_P.yaml`, etc.) only override the model, encoding, and training-schedule fields.

---

## 14. Commands (Makefile Targets)

| Command | Effect |
|---|---|
| `make data` | Fetch + window + label + split + encode. Idempotent. |
| `make train` | Run all 12 training jobs. Resumable. |
| `make train CONDITION=V_P SEED=42` | Run one job. |
| `make eval` | Compile metrics and figures from checkpoints. |
| `make test` | Unit + integration tests. |
| `make smoke` | Run the full-pipeline smoke test. |
| `make clean` | Remove `data/`, `checkpoints/`, `results/`. |

---

## 15. Style Guide

- Type hints on all public functions. `from __future__ import annotations` at the top of every module.
- Google-style docstrings.
- No notebook → library imports. Library code lives under `src/`.
- Commit messages: `phase<N>: <short description>`. One phase per PR if working collaboratively.
- Use "Claude" as the author name when Claude Code makes commits on behalf of the user.

---

*End of plan. When in doubt, re-read §4 (Invariants) before writing code.*
