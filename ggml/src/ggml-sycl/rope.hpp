//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_ROPE_HPP
#define GGML_SYCL_ROPE_HPP

#include "common.hpp"

void ggml_sycl_rope(ggml_backend_sycl_context & ctx, ggml_tensor *dst);

void ggml_sycl_rope_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_rope_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

void ggml_sycl_rms_norm_mul_rope_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * rms_norm, const ggml_tensor * mul, ggml_tensor * rope);

void ggml_sycl_rms_norm_mul_rope_set_rows_q8_0_fused(ggml_backend_sycl_context & ctx,
                                                     ggml_tensor * rms_norm,
                                                     ggml_tensor * mul,
                                                     ggml_tensor * rope,
                                                     ggml_tensor * view_2d,
                                                     ggml_tensor * set_rows);

void ggml_sycl_rms_norm_mul_rope_fwht_fused(ggml_backend_sycl_context & ctx,
                                            ggml_tensor * rms_norm,
                                            ggml_tensor * mul,
                                            ggml_tensor * rope,
                                            ggml_tensor * mm_had,
                                            ggml_tensor * reshape_out);

void ggml_sycl_rms_norm_mul_rope_fwht_set_rows_q8_0_fused(ggml_backend_sycl_context & ctx,
                                                          ggml_tensor * rms_norm,
                                                          ggml_tensor * mul,
                                                          ggml_tensor * rope,
                                                          ggml_tensor * mm_had,
                                                          ggml_tensor * reshape_out,
                                                          ggml_tensor * view_2d,
                                                          ggml_tensor * set_rows);

#endif // GGML_SYCL_ROPE_HPP
