#ifndef GGML_SYCL_FATTN_DPAS_PREFILL_HPP
#define GGML_SYCL_FATTN_DPAS_PREFILL_HPP

#include "common.hpp"

// q8_0 K/V prefill flash attention on Xe2 ESIMD XMX (dpas.hf.hf.8.8)
bool ggml_sycl_flash_attn_ext_dpas_prefill_supported(int device, const ggml_tensor * dst);
void ggml_sycl_flash_attn_ext_dpas_prefill(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#endif // GGML_SYCL_FATTN_DPAS_PREFILL_HPP
