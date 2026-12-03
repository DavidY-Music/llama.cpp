#ifndef GGML_SYCL_FWHT_HPP
#define GGML_SYCL_FWHT_HPP

#include "common.hpp"

// Fast Walsh-Hadamard transform, the fast path for a MUL_MAT whose src0 ggml has
// tagged GGML_HINT_SRC0_IS_HADAMARD. src0 is not read at all. Returns false if the
// shape is not one this can serve, in which case the caller must fall through to the
// ordinary mat-mul dispatch.
bool ggml_sycl_op_fwht(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

// Fused FWHT (N = 64) + per-row SoA Q8_1 quantization matching quantize_and_reorder_q8_1_soa.
// Writes both F32 dst and 16-byte aligned q8_1_dst; returns false if unsupported.
bool ggml_sycl_op_fwht_q8_1(
    ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
    void * q8_1_dst, int64_t ncols, int64_t kx_padded);

// Fused FWHT (N = 64) + F16 write. Always writes dst_f16; writes F32 dst only when write_f32 is true.
bool ggml_sycl_op_fwht_f16(
    ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
    sycl::half * dst_f16, bool write_f32);

#endif  // GGML_SYCL_FWHT_HPP
