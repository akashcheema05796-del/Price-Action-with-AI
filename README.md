# Price Action Pattern Recognition (price-action-cnn)

A deep learning project that compares two image representations of stock
price data for **structural pattern classification**: visual candlestick
charts vs. multi-channel Gramian Angular Field (GAF) encoding.

## Research Question

> *Does visual chart rendering with a pretrained ResNet-50 outperform
> multi-channel GAF encoding with a custom CNN for structural price
> action pattern classification?*

A **2×2 experiment matrix** (encoding × training paradigm) disentangles
the two factors:

|  | Custom CNN (scratch) | Pretrained ResNet-50 |
|---|---|---|
| **Visual chart (3-ch RGB)** | V·S | V·P |
| **Multi-channel GAF (4-ch)** | G·S | G·P |

## Pattern Classes (5)

| Class | Description |
|---|---|
| `ascending_triangle` | Flat upper + rising lower trendline |
| `descending_triangle` | Declining upper + flat lower trendline |
| `symmetric_triangle` | Declining upper + rising lower (converging) |
| `horizontal_range` | Both trendlines flat (rectangle) |
| `none` | No pattern detected |

## Quick Start

### Prerequisites

- Python ≥ 3.9
- CUDA-capable GPU (optional, but recommended)

### Installation

```bash
pip install -e .[dev]
```

### Data Pipeline

```bash
# 1. Download OHLCV data (12 tickers, 5 years)
python scripts/01_fetch_data.py

# 2. Extract windows, label, split, balance
python scripts/02_build_windows.py

# 3. Generate visual charts and GAF encodings
python scripts/03_generate_images.py
```

### Training

```bash
# Train a single condition
python scripts/04_train_condition.py --condition V_P --seed 42

# Train all 12 runs (4 conditions × 3 seeds)
python scripts/05_train_all.py
```

### Evaluation

```bash
# Evaluate all checkpoints, generate metrics and figures
python scripts/06_evaluate_all.py

# Compile final results table
python scripts/07_compile_results.py
```

### Testing

```bash
# Unit + integration tests
pytest tests/unit tests/integration

# Full pipeline smoke test
pytest tests/smoke -s
```

## Project Structure

```
price-action-cnn/
├── configs/             # YAML configs (default + 4 conditions)
├── src/price_action/    # Library code
│   ├── data/            # Fetching, windowing, labeling, splitting
│   ├── encoding/        # Visual charts + GAF encoding
│   ├── models/          # 4 model architectures
│   ├── training/        # Training loop, losses, callbacks
│   ├── evaluation/      # Metrics, plots, Grad-CAM, t-SNE
│   └── utils/           # Seeding, logging, checkpoints
├── scripts/             # Thin orchestration scripts (01-07)
├── tests/               # Unit, integration, smoke tests
├── notebooks/           # Exploration and validation notebooks
└── results/             # Metrics, figures, logs
```

## Methodological Invariants

1. **Temporal split only** — never shuffle time-series data randomly.
2. **Per-window normalization for GAF** — normalize to [-1, 1] within each window.
3. **No horizontal/vertical flip augmentation** — orientation-dependent encodings.
4. **Weighted cross-entropy** — handle class imbalance.
5. **Deterministic everything** — seeded RNGs, cuDNN deterministic mode.
6. **Rule-based labeling** — deterministic and reproducible.

## Data

- **12 assets**: SPY, QQQ, AAPL, MSFT, NVDA, TSLA, AMZN, GOOGL, META, JPM, BTC-USD, ETH-USD
- **5 years** of daily OHLCV bars
- **Window size**: 60 candles, stride 5
- **Split**: 70/15/15 per-ticker temporal with 60-candle embargo

## License

MIT
