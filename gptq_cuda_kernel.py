import torch
import torch.nn.functional as F
import os
import subprocess
import sys
from pathlib import Path

try:
    from torch.utils.cpp_extension import load
except ImportError:
    raise ImportError("torch.utils.cpp_extension is required for CUDA kernel compilation")

def _load_cuda_kernels():
    """
    Load or compile CUDA kernels for GPTQ operations.
    Returns the loaded CUDA extension module.
    """
    current_dir = Path(__file__).parent
    cuda_dir = current_dir / "cuda"
    
    # CUDA source files
    sources = [
        str(cuda_dir / "gptq_cuda.cpp"),
        str(cuda_dir / "gptq_cuda_kernel.cu")
    ]
    
    # Check if source files exist
    for src in sources:
        if not Path(src).exists():
            raise FileNotFoundError(f"CUDA source file not found: {src}")
    
    # Compilation flags
    extra_cuda_cflags = [
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "--extended-lambda",
        "--expt-relaxed-constexpr"
    ]
    
    extra_cflags = ["-O3", "-std=c++17"]
    
    # Load/compile the extension
    try:
        cuda_kernels = load(
            name="gptq_cuda_kernels",
            sources=sources,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_cflags=extra_cflags,
            verbose=True
        )
        return cuda_kernels
    except Exception as e:
        raise RuntimeError(f"Failed to load CUDA kernels: {e}")

# Global variable to cache the loaded CUDA kernels
_cuda_kernels = None

def get_cuda_kernels():
    """Get the CUDA kernels module, loading it if necessary."""
    global _cuda_kernels
    if _cuda_kernels is None:
        _cuda_kernels = _load_cuda_kernels()
    return _cuda_kernels


def gptq_plus_delta_backward(grad_output, x, qweight, qzeros, scales, delta_w, bits, group_size):
    """
    Backward pass for GPTQ + delta weight operation.
    Computes gradients with respect to both x and delta_w in full precision.
    
    Args:
        grad_output: Gradient w.r.t. output [M, N]
        x: Input tensor [M, K]
        qweight, qzeros, scales: GPTQ quantization parameters
        delta_w: Delta weights [N, K]
        bits, group_size: Quantization parameters
        
    Returns:
        grad_x: Gradient w.r.t. x [M, K]
        grad_delta_w: Gradient w.r.t. delta_w [N, K]
    """
    grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    
    # Convert to FP32 for full precision backward computation
    grad_output_fp32 = grad_output_2d.to(torch.float32)
    x_fp32 = x_2d.to(torch.float32)
    delta_w_fp32 = delta_w.to(torch.float32)
    
    # Compute grad_delta_w = grad_output.T @ x in full precision
    grad_delta_w = torch.mm(grad_output_fp32.T, x_fp32)
    
    # For grad_x, we need fused_weight = dequantized_weight + delta_w
    # Use the same dequantization logic as in our forward kernel, but simpler
    pack_factor = 32 // bits
    max_val = (1 << bits) - 1
    
    K, N = x.shape[-1], qweight.shape[1]
    
    # Vectorized dequantization using tensor operations
    # This is much faster than the nested loop approach
    k_indices = torch.arange(K, device=qweight.device)
    group_indices = k_indices // group_size  # [K] - calculate group index directly
    
    # Get pack indices and bit offsets for weights
    pack_indices = k_indices // pack_factor  # [K]
    bit_offsets = (k_indices % pack_factor) * bits  # [K]
    
    # Extract quantized weights for all K positions
    # qweight[pack_indices, :] gives us [K, N] (broadcasting pack_indices)
    packed_weights = qweight[pack_indices]  # [K, N]
    qweights = (packed_weights.unsqueeze(-1) >> bit_offsets.unsqueeze(-1).unsqueeze(-1)) & max_val  # [K, N, 1]
    qweights = qweights.squeeze(-1).to(torch.float32)  # [K, N]
    
    # Extract scales for all positions
    scales_expanded = scales[group_indices]  # [K, N]
    scales_fp32 = scales_expanded.to(torch.float32)
    
    # Extract zero points (more complex due to packing)
    n_indices = torch.arange(N, device=qweight.device)
    zero_pack_indices = n_indices // pack_factor  # [N]
    zero_bit_offsets = (n_indices % pack_factor) * bits  # [N]
    
    # Get qzeros for all group and n combinations
    qzeros_expanded = qzeros[group_indices[:, None], zero_pack_indices[None, :]]  # [K, N]
    qzeros_shifted = (qzeros_expanded >> zero_bit_offsets[None, :]) & max_val  # [K, N]
    qzeros_fp32 = qzeros_shifted.to(torch.float32)
    
    # Dequantize: (qweight - qzero) * scale
    dequantized_weight = (qweights - qzeros_fp32) * scales_fp32  # [K, N]
    
    # Add delta weights
    fused_weight = dequantized_weight + delta_w_fp32.T  # [K, N]
    
    # grad_x = grad_output @ fused_weight.T = grad_output @ [N, K]
    grad_x = torch.mm(grad_output_fp32, fused_weight.T)
    
    # Convert gradients back to original input precision for mixed precision training
    # grad_x should match x's original dtype, grad_delta_w should match delta_w's dtype
    grad_x = grad_x.to(x.dtype)
    grad_delta_w = grad_delta_w.to(delta_w.dtype)
    
    return grad_x, grad_delta_w


def gptq_plus_delta_matmul(x, qweight, qzeros, scales, delta_w, bits=4, group_size=128):
    """
    Fused GPTQ quantized matrix multiplication + delta weight addition using CUDA kernel.
    
    Computes: x @ (dequantize(qweight, qzeros, scales) + delta_w).T
    Equivalent to: triton_layer(x) + F.linear(x, delta_w)
    
    Args:
        x: Input tensor [M, K] in BF16/FP16
        qweight: Quantized weights [K_packed, N] (GPTQModel format)
        qzeros: Zero points [num_groups, N_packed] packed (GPTQModel format)
        scales: Scales [num_groups, N] (GPTQModel format)
        delta_w: Delta weights [N, K] in FP16/BF16 
        bits: Number of quantization bits (2, 4, 8)
        group_size: Size of quantization groups
        
    Returns:
        output: Result tensor [M, N]
    """
    # Input validation
    assert x.dtype == torch.bfloat16, f"Input must be BF16, got {x.dtype}"
    assert delta_w.dtype == torch.bfloat16, f"Delta weights must be BF16, got {delta_w.dtype}"
    assert scales.dtype == torch.float16, f"Scales must be FP16, got {scales.dtype}"
    assert bits in [2, 4, 8], f"Only 2, 4, 8 bit quantization supported, got {bits}"
    assert x.is_contiguous(), "Input x must be contiguous"
    assert qweight.is_contiguous(), "qweight must be contiguous"
    assert delta_w.is_contiguous(), "delta_w must be contiguous"
    
    M, K = x.shape
    N, K_delta = delta_w.shape
    assert K == K_delta, f"K dimension mismatch: x has {K}, delta_w has {K_delta}"
    
    pack_factor = 32 // bits
    num_groups = K // group_size
    
    # Validate dimensions for GPTQModel format
    expected_packed_k = K // pack_factor
    expected_packed_n = N // pack_factor
    
    assert qweight.shape[0] == expected_packed_k, f"qweight shape {qweight.shape} inconsistent with K={K}, pack_factor={pack_factor}"
    assert qweight.shape[1] == N, f"qweight shape {qweight.shape} inconsistent with N={N}"
    
    expected_scales_shape = (num_groups, N)
    expected_qzeros_shape = (num_groups, expected_packed_n)
    assert scales.shape == expected_scales_shape, f"scales shape {scales.shape} must be {expected_scales_shape}"
    assert qzeros.shape == expected_qzeros_shape, f"qzeros shape {qzeros.shape} must be {expected_qzeros_shape}"
    
    # Allocate output
    output = torch.zeros((M, N), device=x.device, dtype=x.dtype)
    
    # Get CUDA kernels
    cuda_kernels = get_cuda_kernels()
    
    # Call the CUDA kernel
    cuda_kernels.gptq_plus_delta_forward(
        x, qweight, qzeros, scales, delta_w, output,
        M, N, K, bits, group_size
    )
    
    return output


class GPTQQuantLinearWithDelta(torch.autograd.Function):
    """
    PyTorch module wrapper for GPTQ quantized linear layer with delta weights using CUDA kernel.
    Performs fused computation of GPTQ quantized weights + delta weights.
    Compatible with GPTQModel's QuantLinear interface.
    """
    
    @staticmethod
    def forward(ctx, x, qweight, qzeros, scales, delta_w, bits=4, group_size=128):
        original_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])
        
        ctx.save_for_backward(x_2d, qweight, qzeros, scales, delta_w)
        ctx.original_x_shape = original_shape
        out_features = qweight.shape[1]
        ctx.bits = bits
        ctx.group_size = group_size

        output = gptq_plus_delta_matmul(x_2d, qweight, qzeros, scales, delta_w, bits, group_size)
        return output.reshape(original_shape[:-1] + (out_features,))
    
    @staticmethod
    def backward(ctx, grad_output):
        x, qweight, qzeros, scales, delta_w = ctx.saved_tensors
        bits = ctx.bits
        group_size = ctx.group_size
        
        # Reshape grad_output to match the reshaped x used in forward pass
        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
        
        # Compute gradients for both x and delta_w in full precision
        grad_x, grad_delta_w = gptq_plus_delta_backward(
            grad_output_2d, x, qweight, qzeros, scales, delta_w, bits, group_size
        )
        
        # Reshape grad_x back to original input shape
        # grad_x is 2D, need to reshape to match original input shape
        grad_x = grad_x.reshape(ctx.original_x_shape)
        
        return grad_x, None, None, None, grad_delta_w, None, None


# Convenience function for testing
def test_cuda_kernel():
    """Test function to verify CUDA kernel functionality."""
    try:
        # Load kernels
        kernels = get_cuda_kernels()
        print("CUDA kernels loaded successfully!")
        return True
    except Exception as e:
        print(f"Failed to load CUDA kernels: {e}")
        return False


if __name__ == "__main__":
    # Test loading
    success = test_cuda_kernel()
    if success:
        print("CUDA kernel implementation ready!")
    else:
        print("CUDA kernel implementation failed to load.")
        sys.exit(1)