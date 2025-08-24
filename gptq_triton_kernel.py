import torch
import triton
import triton.language as tl
import time
import os

os.environ['TRITON_CACHE_AUTOTUNING'] = '0'
os.environ['TRITON_PRINT_AUTOTUNING'] = '1'    

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128}, num_stages=1, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64}, num_stages=1, num_warps=8),
    ],
    key=['M', 'N', 'K', 'bits', 'GROUP_SIZE'],
    reset_to_zero=['output_ptr']
)
@triton.jit
def gptq_plus_delta_kernel(
    x_ptr, qweight_ptr, qzeros_ptr, scales_ptr, g_idx_ptr, delta_w_t_ptr, output_ptr,
    M, N, K,
    bits: tl.constexpr, GROUP_SIZE: tl.constexpr, 
    stride_xm, stride_xk,
    stride_qwk, stride_qwn,  # qweight: (in_packed, out)
    stride_qzg, stride_qzn,  # qzeros: (groups, out_packed)
    stride_sg, stride_sn,    # scales: (groups, out)
    stride_dwk, stride_dwn,  # delta_w_t: (in, out)
    stride_om, stride_on,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, 
):
    """
    Fused kernel for GPTQ quantized matmul + delta weight addition.
    Computes: x @ (dequantize(qweight, qzeros, scales, g_idx) + delta_w).T
    """
        # x: Input tensor [M, K] in BF16
        # qweight: Quantized weights [K_packed, N] (GPTQModel format)
        # qzeros: Zero points [num_groups, N_packed] packed (GPTQModel format)
        # scales: Scales [num_groups, N] (GPTQModel format)
        # g_idx: Group indices [K] mapping each K position to its group
        # delta_w: Delta weights [N, K] in FP16/BF16 
        # bits: Number of quantization bits (2, 4, 8)
        # group_size: Size of quantization groups

    pack_factor: tl.constexpr = 32 // bits
    max_val: tl.constexpr = (1 << bits) - 1
    pid_m, pid_n = tl.program_id(axis=0), tl.program_id(axis=1)
    base_m = pid_m * BLOCK_SIZE_M
    base_n = pid_n * BLOCK_SIZE_N

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for base_k in range(0, K, GROUP_SIZE): # since BLOCK_SIZE_K is equal to group size, each iteration processes one group
        # TODO: remove unncessary bound check
        x_ptrs = x_ptr \
            + (base_m + tl.arange(0, BLOCK_SIZE_M)[:, None]) * stride_xm \
            + (base_k + tl.arange(0, GROUP_SIZE))[None, :] * stride_xk
        x_block = tl.load(
            x_ptrs, 
            mask=(base_m + tl.arange(0, BLOCK_SIZE_M)[:, None] < M) & (base_k + tl.arange(0, GROUP_SIZE)[None, :] < K))

        # Load qweight directly for each K position (with replication)
        k_indices = tl.arange(0, GROUP_SIZE)
        pack_indices = k_indices // pack_factor
        bit_offsets = (k_indices % pack_factor) * bits

        qweight_ptrs = qweight_ptr \
            + (base_k // pack_factor + pack_indices[:, None]) * stride_qwk \
            + (base_n + tl.arange(0, BLOCK_SIZE_N))[None, :] * stride_qwn
        replicated_packed_weights = tl.load(
            qweight_ptrs,
            mask=(base_n + tl.arange(0, BLOCK_SIZE_N)[None, :] < N))

        unpacked_qweight_block = (replicated_packed_weights >> (bit_offsets[:, None])) & max_val

        # Load qzeros directly for each N position (with replication)
        n_indices = tl.arange(0, BLOCK_SIZE_N)
        zero_pack_indices = n_indices // pack_factor
        zero_bit_offsets = (n_indices % pack_factor) * bits
        qzeros_ptrs = qzeros_ptr \
            + (base_k // GROUP_SIZE) * stride_qzg \
            + (base_n // pack_factor + zero_pack_indices) * stride_qzn
        replicated_packed_zeros = tl.load(
            qzeros_ptrs,
            mask=(base_n // pack_factor + zero_pack_indices < N // pack_factor))
        unpacked_qzeros = (replicated_packed_zeros >> zero_bit_offsets) & max_val
        
        scales_ptrs = scales_ptr \
            + (base_k // GROUP_SIZE) * stride_sg \
            + (base_n + tl.arange(0, BLOCK_SIZE_N)) * stride_sn
        scales_block = tl.load(
            scales_ptrs,
            mask=(base_n + tl.arange(0, BLOCK_SIZE_N) < N))

        # 올바른 포인터 계산
# delta_w_t_ptr는 [K, N] 형태를 가리킴
        delta_w_t_ptrs = delta_w_t_ptr \
            + (base_k + tl.arange(0, GROUP_SIZE)[:, None]) * stride_dwk \
            + (base_n + tl.arange(0, BLOCK_SIZE_N))[None, :] * stride_dwn 

        delta_w_t_block = tl.load(
            delta_w_t_ptrs,
            mask=(base_n + tl.arange(0, BLOCK_SIZE_N)[None, :] < N) & (base_k + tl.arange(0, GROUP_SIZE)[:, None] < K))
        
        # Dequantize - convert all to bf16 for consistent precision
        dequantized_weights = (unpacked_qweight_block - unpacked_qzeros[None, :]).to(tl.bfloat16) * scales_block[None, :].to(tl.bfloat16)
        fused_weights = dequantized_weights + delta_w_t_block
        accumulator = tl.dot(x_block, fused_weights, accumulator)
    
    output_ptrs = output_ptr \
        + (base_m + tl.arange(0, BLOCK_SIZE_M)[:, None]) * stride_om \
        + (base_n + tl.arange(0, BLOCK_SIZE_N))[None, :] * stride_on
    output_mask = (base_m + tl.arange(0, BLOCK_SIZE_M)[:, None] < M) & (base_n + tl.arange(0, BLOCK_SIZE_N)[None, :] < N)
    tl.store(output_ptrs, accumulator, mask=output_mask)

def gptq_plus_delta_backward(grad_output, x, qweight, qzeros, scales, g_idx, delta_w, bits, group_size):
    """
    Backward pass for GPTQ + delta weight operation.
    Computes gradients with respect to both x and delta_w in full precision.
    
    Args:
        grad_output: Gradient w.r.t. output [M, N]
        x: Input tensor [M, K]
        qweight, qzeros, scales, g_idx: GPTQ quantization parameters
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
    group_indices = g_idx[k_indices]  # [K]
    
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


def gptq_plus_delta_matmul(x, qweight, qzeros, scales, g_idx, delta_w_t, bits=4, group_size=128):
    """
    Fused GPTQ quantized matrix multiplication + delta weight addition.
    
    Computes: x @ (dequantize(qweight, qzeros, scales, g_idx) + delta_w).T
    Equivalent to: triton_layer(x) + F.linear(x, delta_w)
    
    Args:
        x: Input tensor [M, K] in BF16
        qweight: Quantized weights [K_packed, N] (GPTQModel format)
        qzeros: Zero points [num_groups, N_packed] packed (GPTQModel format)
        scales: Scales [num_groups, N] (GPTQModel format)
        g_idx: Group indices [K] mapping each K position to its group
        delta_w: Delta weights [N, K] in FP16/BF16 
        bits: Number of quantization bits (2, 4, 8)
        group_size: Size of quantization groups
        
    Returns:
        output: Result tensor [M, N]
    """
    # Input validation
    assert x.dtype in [torch.float16, torch.bfloat16], f"Input must be FP16 or BF16, got {x.dtype}"
    assert delta_w_t.dtype in [torch.float16, torch.bfloat16], f"Delta weights must be FP16 or BF16, got {delta_w_t.dtype}"
    assert bits in [2, 4, 8], f"Only 2, 4, 8 bit quantization supported, got {bits}"
    assert x.is_contiguous(), "Input x must be contiguous"
    assert qweight.is_contiguous(), "qweight must be contiguous"
    assert delta_w_t.is_contiguous(), "delta_w must be contiguous"
    
    M, K = x.shape
    K_delta, N = delta_w_t.shape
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
    
    # Calculate grid dimensions for kernel launch
    def grid_fn(META):
        return (triton.cdiv(M, META['BLOCK_SIZE_M']), triton.cdiv(N, META['BLOCK_SIZE_N']))
    
    gptq_plus_delta_kernel[grid_fn](
        x, qweight, qzeros, scales, g_idx, delta_w_t, output,
        M, N, K,
        bits, group_size,
        x.stride(0), x.stride(1),
        qweight.stride(0), qweight.stride(1),  # [K_packed, N] format
        qzeros.stride(0), qzeros.stride(1),    # [num_groups, N_packed] format
        scales.stride(0), scales.stride(1),    # [num_groups, N] format
        delta_w_t.stride(0), delta_w_t.stride(1),  # [N, K] format
        output.stride(0), output.stride(1),
    )
    return output


class GPTQQuantLinearWithDelta(torch.autograd.Function):
    """
    PyTorch module wrapper for GPTQ quantized linear layer with delta weights using Triton kernel.
    Performs fused computation of GPTQ quantized weights + delta weights.
    Compatible with GPTQModel's QuantLinear interface.
    """
    
    @staticmethod
    def forward(ctx, x, qweight, qzeros, scales, g_idx, delta_w_t, bits=4, group_size=128):
        original_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])
        
        ctx.save_for_backward(x_2d, qweight, qzeros, scales, g_idx, delta_w_t)
        ctx.original_x_shape = original_shape
        out_features = qweight.shape[1]
        ctx.bits = bits
        ctx.group_size = group_size

        output = gptq_plus_delta_matmul(x_2d, qweight, qzeros, scales, g_idx, delta_w_t, bits, group_size)
        return output.reshape(original_shape[:-1] + (out_features,))
    
    @staticmethod
    def backward(ctx, grad_output):
        x, qweight, qzeros, scales, g_idx, delta_w = ctx.saved_tensors
        bits = ctx.bits
        group_size = ctx.group_size
        
        # Reshape grad_output to match the reshaped x used in forward pass
        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
        
        # Compute gradients for both x and delta_w in full precision
        grad_x, grad_delta_w = gptq_plus_delta_backward(
            grad_output_2d, x, qweight, qzeros, scales, g_idx, delta_w, bits, group_size
        )
        
        # Reshape grad_x back to original input shape
        # grad_x is 2D, need to reshape to match original input shape
        grad_x = grad_x.reshape(ctx.original_x_shape)
        
        return grad_x, None, None, None, None, grad_delta_w, None, None