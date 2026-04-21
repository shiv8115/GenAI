# Running Large Language Models (LLMs) on Resource-Constrained Hardware

This experiment demonstrates deploying and running large language models efficiently on edge devices with limited resources.

## Setup

1. Install dependencies:
```bash
pip install transformers torch onnxruntime-gpu
```

2. Download a lightweight LLM (e.g., TinyLLaMA or DistilBERT).

## Usage

1. Run inference benchmarking:
```bash
python train.py
```

## Techniques

- Model quantization (8-bit, 4-bit)
- ONNX optimization
- Benchmarking latency and memory usage

## Output

- Inference latency measurements
- Memory usage statistics
- Task-specific accuracy metrics