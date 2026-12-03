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

#ifndef GGML_SYCL_NORM_HPP
#define GGML_SYCL_NORM_HPP

#include "common.hpp"

void ggml_sycl_op_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

void ggml_sycl_op_rms_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

void ggml_sycl_op_rms_norm_fused(ggml_backend_sycl_context& ctx, ggml_tensor* dst, ggml_tensor* mul);

void ggml_sycl_op_rms_norm_scale_fused(ggml_backend_sycl_context& ctx, ggml_tensor* dst, ggml_tensor* scale_tensor);

void ggml_sycl_op_rms_norm_fused_add(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                     ggml_tensor * mul_tensor, ggml_tensor * add_tensor,
                                     ggml_tensor * scale_mul_tensor = nullptr);

void ggml_sycl_rms_norm_set_rows_q8_0_fused(ggml_backend_sycl_context & ctx,
                                            ggml_tensor * rms_norm,
                                            ggml_tensor * view_2d,
                                            ggml_tensor * set_rows);

void ggml_sycl_rms_norm_fwht_set_rows_q8_0_fused(ggml_backend_sycl_context & ctx,
                                                 ggml_tensor * rms_norm,
                                                 ggml_tensor * mm_had,
                                                 ggml_tensor * reshape_out,
                                                 ggml_tensor * view_2d,
                                                 ggml_tensor * set_rows);

bool ggml_sycl_op_add_rms_norm_fused(ggml_backend_sycl_context & ctx,
                                     ggml_tensor *               add,
                                     ggml_tensor *               rms,
                                     ggml_tensor *               mul);

bool ggml_sycl_op_rms_norm_add_rms_norm_fused(
    ggml_backend_sycl_context & ctx,
    ggml_tensor * rms1,
    ggml_tensor * mul1,
    ggml_tensor * add,
    ggml_tensor * scale_mul,
    ggml_tensor * rms2,
    ggml_tensor * mul2);

void ggml_sycl_op_rms_norm_back(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

void ggml_sycl_op_group_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

void ggml_sycl_op_l2_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

#define GGML_SYCL_L2_BATCH_MAX 8
void ggml_sycl_l2_norm_batch(ggml_backend_sycl_context & ctx, ggml_tensor ** nodes, int count);

#endif // GGML_SYCL_NORM_HPP
