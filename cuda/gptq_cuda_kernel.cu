#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <torch/extension.h>

using namespace nvcuda;

#define BLOCK_SIZE_M 32
#define BLOCK_SIZE_N 32

// 'Work Per Thread' in N dimension (for host-side launch configuration)
// This is not used inside the kernel itself, but kept for context if needed in the host code.

template<int BITS, int GROUP_SIZE>
__global__ void gptq_plus_delta_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, K]
    const int* __restrict__ qweight,           // [K_packed, N]
    const int* __restrict__ qzeros,            // [num_groups, N_packed]
    const __half* __restrict__ scales,         // [num_groups, N]
    const __nv_bfloat16* __restrict__ delta_w, // [N, K]
    __nv_bfloat16* __restrict__ output,        // [M, N]
    const int M, const int N, const int K
) {
    constexpr int PACK_FACTOR = 32 / BITS;
    constexpr int MAX_VAL = (1 << BITS) - 1;

    const int global_row = blockIdx.x * BLOCK_SIZE_M + threadIdx.x;
    const int global_col = blockIdx.y * BLOCK_SIZE_N + threadIdx.y;

    __shared__ __nv_bfloat16 x_block[BLOCK_SIZE_M][GROUP_SIZE];
    __shared__ __nv_bfloat16 w_fused_block[GROUP_SIZE][BLOCK_SIZE_N];

    float acc = 0.0f;
    const int num_tiles = (K + GROUP_SIZE - 1) / GROUP_SIZE;

    for (int t = 0; t < num_tiles; ++t) {
        const int k_base = t * GROUP_SIZE;

        // --- Coalesced Loading of x_block ---
        for (int k_offset = 0; k_offset < GROUP_SIZE; k_offset += BLOCK_SIZE_N) {
            const int local_k = k_offset + threadIdx.y;
            const int global_k = k_base + local_k;
            if (global_row < M && global_k < K) {
                x_block[threadIdx.x][local_k] = x[global_row * K + global_k];
            } else {
                x_block[threadIdx.x][local_k] = __float2bfloat16(0.0f);
            }
        }
        
        // --- Coalesced Loading and Fusing of w_fused_block ---
        // One thread processes one packed_weight (int) at a time.
        const int num_packed_iters = (GROUP_SIZE / PACK_FACTOR + BLOCK_SIZE_M - 1) / BLOCK_SIZE_M;

        for (int packed_iter = 0; packed_iter < num_packed_iters; ++packed_iter) {
            const int packed_k_local = packed_iter * BLOCK_SIZE_M + threadIdx.x;
            const int global_k_packed = (k_base / PACK_FACTOR) + packed_k_local;
            
            if (global_k_packed < K / PACK_FACTOR && global_col < N) {
                const int group_idx = (global_k_packed * PACK_FACTOR) / GROUP_SIZE;
                
                // 1. Load packed_weight
                const int packed_weight = qweight[global_k_packed * N + global_col];
                
                // 2. Load packed_zero and scale once
                const int zero_pack_idx = global_col / PACK_FACTOR;
                const int N_packed = (N + PACK_FACTOR - 1) / PACK_FACTOR;
                const int packed_zero = qzeros[group_idx * N_packed + zero_pack_idx];
                const float scale = __half2float(scales[group_idx * N + global_col]);

                // 3. Extract the single zero-point value needed for this packed_zero
                const int zero_bit_offset = (global_col % PACK_FACTOR) * BITS;
                const int qz = (packed_zero >> zero_bit_offset) & MAX_VAL;

                // 4. Unpack, dequantize, and fuse in a loop
                #pragma unroll
                for (int i = 0; i < PACK_FACTOR; ++i) {
                    const int local_k = packed_k_local * PACK_FACTOR + i;
                    if (local_k >= GROUP_SIZE) continue;

                    const int global_k = k_base + local_k;
                    if (global_k >= K) {
                         w_fused_block[local_k][threadIdx.y] = __float2bfloat16(0.0f);
                         continue;
                    }
                    
                    const int bit_offset = i * BITS;
                    const int qw = (packed_weight >> bit_offset) & MAX_VAL;
                    
                    const float dequant_w = (static_cast<float>(qw) - static_cast<float>(qz)) * scale;

                    const __nv_bfloat16 delta_val = delta_w[global_col * K + global_k];
                    
                    w_fused_block[local_k][threadIdx.y] = __float2bfloat16(dequant_w) + delta_val;
                }
            } else {
                // Pad out-of-bounds areas in shared memory
                #pragma unroll
                for (int i = 0; i < PACK_FACTOR; ++i) {
                    const int local_k = packed_k_local * PACK_FACTOR + i;
                    if (local_k < GROUP_SIZE) {
                        w_fused_block[local_k][threadIdx.y] = __float2bfloat16(0.0f);
                    }
                }
            }
        }
        
        __syncthreads();

        // --- Matrix Multiplication ---
        for (int k = 0; k < GROUP_SIZE; ++k) {
            acc += __bfloat162float(x_block[threadIdx.x][k]) * __bfloat162float(w_fused_block[k][threadIdx.y]);
        }

        __syncthreads();
    }

    // --- Store result ---
    if (global_row < M && global_col < N) {
        output[global_row * N + global_col] = __float2bfloat16(acc);
    }
}

// Macro to launch kernel with given template parameters
#define LAUNCH_KERNEL(BITS, GROUP_SIZE, grid, block) \
    gptq_plus_delta_kernel<BITS, GROUP_SIZE><<<grid, block>>>( \
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), \
        qweight.data_ptr<int>(), \
        qzeros.data_ptr<int>(), \
        reinterpret_cast<const __half*>(scales.data_ptr()), \
        reinterpret_cast<const __nv_bfloat16*>(delta_w.data_ptr()), \
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), \
        M, N, K \
    )

// Macro to dispatch bits for a given group size
#define DISPATCH_BITS(GROUP_SIZE, grid, block) \
    switch(bits) { \
        case 2: LAUNCH_KERNEL(2, GROUP_SIZE, grid, block); break; \
        case 4: LAUNCH_KERNEL(4, GROUP_SIZE, grid, block); break; \
        case 8: LAUNCH_KERNEL(8, GROUP_SIZE, grid, block); break; \
        default: throw std::runtime_error("Unsupported bits: " + std::to_string(bits)); \
    }

void gptq_plus_delta_cuda_forward(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor qzeros,
    torch::Tensor scales,
    torch::Tensor delta_w,
    torch::Tensor output,
    int M, int N, int K,
    int bits, int GROUP_SIZE
) {
    
    dim3 block(BLOCK_SIZE_M, BLOCK_SIZE_N);
    dim3 grid((M + BLOCK_SIZE_M - 1) / BLOCK_SIZE_M, (N + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N);
    
    // Dispatch based on GROUP_SIZE, then bits. 
    switch(GROUP_SIZE) {
        case 64:  DISPATCH_BITS(64, grid, block);  break;
        case 128: DISPATCH_BITS(128, grid, block); break;
        default: 
            throw std::runtime_error("Unsupported GROUP_SIZE: " + std::to_string(GROUP_SIZE) + 
                                     ". Supported values: 64, 128");
    }
    
    // Check for CUDA errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA kernel launch failed: " + std::string(cudaGetErrorString(err)));
    }
}

#undef LAUNCH_KERNEL
#undef DISPATCH_BITS