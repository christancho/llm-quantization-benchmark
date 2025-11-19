# Educative Model Training

A Python project for loading and testing large language models (LLMs) with different quantization strategies across various hardware platforms.

## Features

- **Multi-platform support**: Automatically detects and uses the appropriate device (CUDA, MPS, CPU)
- **Model quantization**: Demonstrates 8-bit quantization (CUDA) and FP16 precision (MPS/CPU)
- **Memory profiling**: Includes utilities for tracking model memory footprint
- **Hugging Face integration**: Uses transformers and accelerate for efficient model loading

## Requirements

- **Python 3.12** (exact version; 3.14+ has compatibility issues with PyO3)
- PyTorch
- Transformers
- Accelerate
- BitsAndBytes
- Hugging Face CLI
- Hugging Face account with access to Meta-Llama-3.1-8B-Instruct

### Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Authenticate with Hugging Face:
```bash
huggingface-cli login
```

You'll need a Hugging Face token from https://huggingface.co/settings/tokens (requires accepting the model's license on the model card).

## Usage

### Quantized Model
```bash
python quantization.py
```

Loads the Llama 3.1 8B model with adaptive quantization:
- **CUDA devices**: Uses 8-bit quantization via BitsAndBytes
- **MPS (Apple Silicon)**: Falls back to FP16 precision
- **CPU**: Uses FP16 precision

Generates text based on the prompt "Portugal is".

## Project Structure

```
.
├── quantization.py      # Quantized model loading and inference
├── utils.py             # Helper utilities (byte humanization)
├── requirements.txt     # Project dependencies
└── README.md           # This file
```

## Utilities

### `humanize_bytes()`
Converts byte counts to human-readable format:
```python
from utils import humanize_bytes

humanize_bytes(1048576)   # "1.00 MB"
humanize_bytes(1234567890)  # "1.15 GB"
```

## Hardware Notes

### Apple Silicon (M1/M2/M3)
- Uses MPS (Metal Performance Shaders) for GPU acceleration
- **Limitation**: 8-bit quantization not supported; BitsAndBytes only works with CUDA
- Falls back to FP16 precision (~50% memory savings compared to FP32)
- Recommended for 8B models with 16GB+ RAM
- Requires Python 3.12 for optimal compatibility

### NVIDIA GPUs
- Uses CUDA with full 8-bit quantization support (75% memory savings)
- Faster inference compared to other platforms
- Requires NVIDIA-compiled PyTorch and CUDA toolkit

## License

Educative purposes only.
