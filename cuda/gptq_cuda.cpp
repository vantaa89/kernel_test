#include <torch/extension.h>
#include <vector>

// CUDA kernel declarations
void gptq_plus_delta_cuda_forward(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor qzeros,
    torch::Tensor scales,
    torch::Tensor delta_w,
    torch::Tensor output,
    int M, int N, int K,
    int bits, int group_size
);

// Python interface
void gptq_plus_delta_forward(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor qzeros,
    torch::Tensor scales,
    torch::Tensor delta_w,
    torch::Tensor output,
    int M, int N, int K,
    int bits, int group_size
) {
    // Input validation
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(qweight.is_cuda(), "qweight must be a CUDA tensor");
    TORCH_CHECK(qzeros.is_cuda(), "qzeros must be a CUDA tensor");
    TORCH_CHECK(scales.is_cuda(), "scales must be a CUDA tensor");
    TORCH_CHECK(delta_w.is_cuda(), "delta_w must be a CUDA tensor");
    TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");
    
    TORCH_CHECK(x.dtype() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(delta_w.dtype() == torch::kBFloat16, "delta_w must be bfloat16");
    TORCH_CHECK(qweight.dtype() == torch::kInt32, "qweight must be int32");
    TORCH_CHECK(qzeros.dtype() == torch::kInt32, "qzeros must be int32");
    TORCH_CHECK(scales.dtype() == torch::kFloat16, "scales must be float16"); // The only quantity that is required to be FP16
    
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(qweight.is_contiguous(), "qweight must be contiguous");
    TORCH_CHECK(qzeros.is_contiguous(), "qzeros must be contiguous");
    TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
    TORCH_CHECK(delta_w.is_contiguous(), "delta_w must be contiguous");
    TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
    
    TORCH_CHECK(bits == 2 || bits == 4 || bits == 8, "Only 2, 4, 8 bit quantization supported");
    
    // Call CUDA kernel
    gptq_plus_delta_cuda_forward(
        x, qweight, qzeros, scales, delta_w, output,
        M, N, K, bits, group_size
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gptq_plus_delta_forward", &gptq_plus_delta_forward, "GPTQ plus delta forward");
}