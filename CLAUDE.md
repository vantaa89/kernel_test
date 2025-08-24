# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a GPTQModel-Compatible Triton Kernel project that implements high-performance matrix multiplication between full-precision inputs and quantized weights. The kernel performs on-the-fly dequantization during computation, supporting 2, 3, 4, and 8-bit quantization with flexible group sizes.

## Development Commands

### Installation and Setup
```bash
# Install the project with dependencies
uv sync

# Install specific dependencies
uv add torch>=2.0.0 triton>=2.0.0 numpy pytest
```

### Testing
```bash
# Basic functionality test
uv run python gptq_triton_kernel.py

# Comprehensive test suite
uv run python test_gptq_kernel.py

# Usage examples
uv run python example_usage.py

# Run pytest if available
pytest
```

### Running the Project
```bash
# Run the main script
python main.py
```

## Architecture

### Core Components
- **Triton Kernel**: The main quantized matrix multiplication implementation using GPU-optimized Triton code. Specifically, it takes an input activation x in BF16 or FP16, with shape [N, K], and qweights, qzeros, scales, and g_idx of a QuantLinear object. You can refer to https://github.com/ModelCloud/GPTQModel/blob/main/gptqmodel/__init__.py to investigate the structure of QuantLinear module. You may want to focus on the implementation of the method dequantize_weight(), which is in line 437 of the link, since your implementation will perform an operation equivalent to x @ quant_linear.dequantize_weight(). You only need to support 2, 4, and 8-bit quantization.
- **PyTorch Module**: `GPTQModelQuantLinearTriton` class wrapper for integration into PyTorch models

## Development Notes

### Dependencies
- Python >= 3.11
- PyTorch >= 2.7.1 (with CUDA support)
- Triton >= 3.3.1
- NumPy >= 2.3.2
- Pytest >= 8.4.1

### Performance Considerations
- Optimized for NVIDIA GPUs
- Group sizes should be divisors of K dimension for optimal performance
- Memory bandwidth optimized through packed weight operations

### Testing Strategy
The test suite covers:
- Different quantization bit widths
- Various group sizes and matrix dimensions
- Numerical accuracy validation
- Input validation and error handling

Note that you do not have to test backward kernel result.