# HAR using Sliding Window + Self-Attention Transformer

This experiment implements a transformer-based model for human activity recognition using self-attention on windowed accelerometer data.

## Setup

1. Install dependencies:
```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn
```

2. Download WISDM dataset as in har-wisdm experiment.

## Usage

1. Run training:
```bash
python train.py
```

## Model

- Transformer encoder with self-attention layers
- Positional encoding for time series
- Classification head for activity prediction

## Output

- Classification accuracy comparison with CNN baseline
- Attention weight visualizations
- Training efficiency metrics