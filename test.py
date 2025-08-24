#!/usr/bin/env python3
"""
Test case for GPTQ Triton kernel using real quantized Llama 3.2-1B model.
Compares our kernel output with the official GPTQModel implementation.
"""

import os
import torch
import torch._dynamo
import numpy as np
import time

# Set environment variables for profiling
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['TRITON_INTERPRET'] = '0'  # Ensure kernels are compiled, not interpreted
from gptqmodel import GPTQModel
from transformers import AutoTokenizer, AutoModelForCausalLM, GPTQConfig

from gptq_triton_kernel import GPTQQuantLinearWithDelta
# from gptq_cuda_kernel import GPTQQuantLinearWithDelta

# Disable TF32 for higher precision in numerical comparisons
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def load_quantized_llama():
    """Load and quantize Llama model using GPTQModel."""
    quantized_model = AutoModelForCausalLM.from_pretrained("/SHARE_ST/vlsi/fourierft/gptq_models/meta-llama/Llama-3.2-3B-4bits-g64")
    print("✓ Model quantized successfully")
    return quantized_model
    

def extract_up_projection_layer(model):
    """Extract the first up-projection layer from the model for testing."""
    print("Extracting first up-projection layer...")
    
    # Common paths for up-projection layers in different architectures
    possible_paths = [
        "model.layers.0.mlp.up_proj",      # Llama
    ]
    
    up_proj_layer = None
    for path in possible_paths:
        try:
            # Navigate the path
            current = model
            for attr in path.split('.'):
                if attr.isdigit():
                    current = current[int(attr)]
                else:
                    current = getattr(current, attr)
            up_proj_layer = current
            print(f"✓ Found up-projection layer at: {path}")
            break
        except (AttributeError, IndexError, TypeError):
            continue
    
    if up_proj_layer is None:
        # Print model structure to help debug
        print("Model structure:")
        for name, module in model.named_modules():
            if 'mlp' in name.lower() and ('up' in name.lower() or 'gate' in name.lower()):
                print(f"  {name}: {type(module)}")
                up_proj_layer = module
                break
    
    if up_proj_layer is None:
        raise RuntimeError("Could not find up-projection layer in model")
    
    print(f"Up-projection layer type: {type(up_proj_layer)}")
    print(f"In features: {up_proj_layer.in_features}")
    print(f"Out features: {up_proj_layer.out_features}")
    print(f"Bits: {up_proj_layer.bits}")
    print(f"Group size: {up_proj_layer.group_size}")
    
    return up_proj_layer


import torch
import torch.nn.functional as F

def test_fused_kernel_integration(gptq_layer, test_input):
    """Test the fused GPTQ + delta kernel with real Llama layers."""
    print("\n" + "="*60)
    print("🚀 Testing Fused GPTQ + Delta Kernel Integration")
    print("="*60)
    
    device = test_input.device
    gptq_layer = gptq_layer.to(device)
    gptq_layer.wf_unsqueeze_zero = gptq_layer.wf_unsqueeze_zero.to(device)
    gptq_layer.wf_unsqueeze_neg_one = gptq_layer.wf_unsqueeze_neg_one.to(device)
    
    in_features = gptq_layer.in_features
    out_features = gptq_layer.out_features
    delta_w = torch.randn(out_features, in_features,
                          dtype=torch.bfloat16, device=device) * 0.02


    # 1. Compute GPTQ + delta output (torch)
    fused_weight = gptq_layer.dequantize_weight().T + delta_w
    gptq_result = F.linear(test_input, fused_weight.to(test_input.dtype), bias=None)

    # 2. Warmup run to ensure kernel compilation for profiling
    print("Warming up kernel for profiling...")
    for _ in range(3):
        _ = GPTQQuantLinearWithDelta.apply(
            test_input[:100],  # Smaller batch for warmup
            gptq_layer.qweight,
            gptq_layer.qzeros,
            gptq_layer.scales,
            gptq_layer.g_idx,
            delta_w.T.contiguous(),
            gptq_layer.bits,
            gptq_layer.group_size
        )
    torch.cuda.synchronize()
    print("Warmup complete.")
    # 3. Compute using our Triton kernel
    n_iters = 100
    start_time = time.time()
    torch.cuda.synchronize()  # Ensure clean start for profiling
    for _ in range(n_iters):
        triton_result = GPTQQuantLinearWithDelta.apply(
            test_input,
            gptq_layer.qweight,
            gptq_layer.qzeros,
            gptq_layer.scales,
            gptq_layer.g_idx,
            delta_w.T.contiguous(),
            gptq_layer.bits,
            gptq_layer.group_size
        )
    torch.cuda.synchronize()  # Ensure kernel completion for profiling
    end_time = time.time()

    # 4. Compare forward results
    print(f"\nKernel execution time: {(end_time - start_time) / n_iters:.6f} seconds per iteration")
    print("Comparing forward results...")
    if torch.allclose(gptq_result, triton_result, rtol=5e-3, atol=4e-2):
        print("✅ Forward match")
        forward_correct = True
    else:
        print("❌ Forward mismatch")
        print(f"Max diff: {torch.max(torch.abs(gptq_result - triton_result)):.6f}")
        print(f"Mean diff: {torch.mean(torch.abs(gptq_result - triton_result)):.6f}")
        forward_correct = False

    print("\nSummary:")
    print(f"  Forward correct : {forward_correct}")

    return forward_correct


def main():
    """Main test function."""
    print("=== GPTQ Triton Kernel Integration Test ===\n")
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("Warning: CUDA not available. Test will run on CPU (slower).")
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
        print(f"Using device: {device}")
    
    try:
        model = load_quantized_llama()
        gptq_layer = extract_up_projection_layer(model)
        
        # Create test input - realistic Llama 8B fine-tuning scenario
        batch_size = 16
        seq_len = 1024  # More realistic sequence length for fine-tuning
        hidden_size = gptq_layer.in_features
        
        print(f"\nCreating test input: [{batch_size}, {seq_len}, {hidden_size}] -> [{batch_size * seq_len}, {hidden_size}]")
        test_input = torch.randn(
            batch_size, 
            seq_len, 
            hidden_size, 
            dtype=torch.bfloat16, 
            device=device
        )
        
        # Test fused kernel if basic test passes
        fused_success = test_fused_kernel_integration(gptq_layer, test_input)
        
        print("\n" + "="*60)
        print("📋 FINAL TEST RESULTS")
        print("="*60)
        print(f"🚀 Fused GPTQ+Delta:      {'PASSED' if fused_success else 'FAILED'}")
        
        return fused_success 
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    main()