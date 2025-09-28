# Python ML Inference Project

A collection of Python scripts for running and benchmarking various language models, with a focus on Mistral-7B inference using llama-cpp-python.

## Architecture

![Architecture Diagram](architecture-diagram.png)

## Features

- **Mistral-7B Inference**: Run inference with the Mistral-7B-Instruct model using GGUF format
- **Model Benchmarking**: Performance testing and comparison across different models
- **Automated Model Download**: Easy setup with Hugging Face model downloads

## Project Structure

```
py-ml/
├── models/                              # Model storage directory
│   └── mistral-7b-instruct-v0.1.Q4_K_M.gguf
├── download_mistral.py                  # Download Mistral model from HF
├── run_mistral_inference.py             # Basic Mistral inference
├── mistral_benchmark.py                 # Detailed Mistral benchmarking
└── bench.py                            # Multi-model comparison
```

## Setup

1. Install dependencies:
```bash
pip install llama-cpp-python transformers huggingface-hub
```

2. Download the Mistral model:
```bash
python download_mistral.py
```

## Usage

### Basic Inference
```bash
python run_mistral_inference.py
```

### Benchmark Mistral Model
```bash
python mistral_benchmark.py
```
- Runs 5 inference cycles with performance metrics
- Provides average inference time and throughput

### Compare Multiple Models
```bash
python bench.py
```
- Benchmarks GPT-2, DistilGPT-2, OPT-1.3B, and TinyLlama models
- Uses MPS acceleration when available

## Requirements

- Python 3.8+
- macOS with MPS support (for GPU acceleration)
- ~4GB disk space for Mistral model

## Model Details

- **Mistral-7B-Instruct-v0.1**: 7B parameter instruction-tuned model
- **Format**: GGUF Q4_K_M quantization for efficient inference
- **Context Length**: 512 tokens
- **Threading**: Optimized for 6 threads

## Performance

Typical performance on Apple Silicon:
- Inference time: ~2-5 seconds for 50 tokens
- Throughput: ~10-25 tokens/second