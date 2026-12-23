# cuda-triton-llm-kernels
A C++/CUDA and OpenAI Triton repository implementing core LLM operations from scratch (Naive -> Shared-Memory Tiled -> Register-Blocked / Bank-Conflict-Free) GEMM in CUDA C++, plus a fused RMSNorm + Residual and W4A16 Quantized MatMul in Triton), wrapped as PyTorch ops and profiled with NVIDIA Nsight Compute (ncu).
