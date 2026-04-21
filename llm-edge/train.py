import os
import torch
import numpy as np
from transformers import pipeline

from utils import load_config, load_model_and_tokenizer, measure_inference_time, measure_memory_usage, convert_to_onnx, load_onnx_model

def main():
    config = load_config('config.yaml')
    os.makedirs(config['paths']['outputs_dir'], exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load model
    model, tokenizer = load_model_and_tokenizer(config)

    # Sample texts for benchmarking
    sample_texts = [
        "This is a positive example.",
        "This is a negative example.",
        "The weather is nice today.",
        "I don't like this product."
    ] * (config['benchmark']['n_samples'] // 4)

    print("Benchmarking PyTorch model...")
    pytorch_time = measure_inference_time(model, tokenizer, sample_texts, device)
    pytorch_memory = measure_memory_usage()

    print(f'PyTorch - Avg inference time: {pytorch_time:.4f}s, Memory: {pytorch_memory:.2f}MB')

    # Test accuracy on a simple task
    classifier = pipeline("text-classification", model=model, tokenizer=tokenizer, device=device)
    predictions = classifier(sample_texts[:10])
    print("Sample predictions:", predictions[:3])

    # Convert to ONNX
    onnx_path = os.path.join(config['paths']['outputs_dir'], 'model.onnx')
    print("Converting to ONNX...")
    convert_to_onnx(model, tokenizer, onnx_path)

    # Load ONNX model
    onnx_session = load_onnx_model(onnx_path)

    # Benchmark ONNX
    print("Benchmarking ONNX model...")
    onnx_times = []
    for text in sample_texts[:10]:  # Smaller sample for ONNX
        inputs = tokenizer(text, return_tensors="np", padding=True, truncation=True, max_length=128)
        start_time = time.time()
        outputs = onnx_session.run(None, dict(inputs))
        end_time = time.time()
        onnx_times.append(end_time - start_time)

    onnx_avg_time = sum(onnx_times) / len(onnx_times)
    print(f'ONNX - Avg inference time: {onnx_avg_time:.4f}s')

    # Save results
    with open(os.path.join(config['paths']['outputs_dir'], 'benchmark_results.txt'), 'w') as f:
        f.write(f'PyTorch avg time: {pytorch_time:.4f}s\n')
        f.write(f'PyTorch memory: {pytorch_memory:.2f}MB\n')
        f.write(f'ONNX avg time: {onnx_avg_time:.4f}s\n')
        f.write(f'Speedup: {pytorch_time/onnx_avg_time:.2f}x\n')

    print("Benchmarking complete. Results saved to outputs/benchmark_results.txt")

if __name__ == '__main__':
    main()