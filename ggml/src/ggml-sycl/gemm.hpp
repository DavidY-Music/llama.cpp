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

#ifndef GGML_SYCL_GEMM_HPP
#define GGML_SYCL_GEMM_HPP

#include "ggml-sycl.h"

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"

#include <cstring>

class DnnlGemmWrapper {
public:
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    template<typename T>
    static constexpr dt to_dt() {
        if constexpr (std::is_same_v<T, float>) return dt::f32;
        else if constexpr (std::is_same_v<T, sycl::half>) return dt::f16;
#ifdef GGML_SYCL_HAS_BF16
        else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) return dt::bf16;
#endif
        else static_assert(0);
    }

    static void gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b) {

        exec_gemm(ctx, m, n, k, a, at, stra0, stra1, stra2, b, bt, strb0, strb1, strb2,
            c, ct, q, batches_a, batches_b, 0, dnnl::algorithm::undef, 0.0f, 0.0f, dt::undef,
            [](std::unordered_map<int, dnnl::memory> &, const dnnl::engine &, const dnnl::memory::desc &) {});
    }

    static void row_gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q) {

        gemm(ctx, m, n, k, a, at, 1, k, static_cast<dnnl_dim_t>(k) * m,
            b, bt, 1, k, static_cast<dnnl_dim_t>(n) * k, c, ct, q, 1, 1);
    }

    static void row_gemm_eltwise(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q,
        dnnl::algorithm alg, float alpha = 0.0f, float beta = 0.0f) {

        exec_gemm(ctx, m, n, k, a, at, 1, k, static_cast<dnnl_dim_t>(k) * m,
            b, bt, 1, k, static_cast<dnnl_dim_t>(n) * k, c, ct, q, 1, 1,
            1, alg, alpha, beta, dt::undef,
            [](std::unordered_map<int, dnnl::memory> &, const dnnl::engine &, const dnnl::memory::desc &) {});
    }

    static void row_gemm_binary_mul(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q,
        const void * bin_src, dt bin_dt) {

        exec_gemm(ctx, m, n, k, a, at, 1, k, static_cast<dnnl_dim_t>(k) * m,
            b, bt, 1, k, static_cast<dnnl_dim_t>(n) * k, c, ct, q, 1, 1,
            2, dnnl::algorithm::undef, 0.0f, 0.0f, bin_dt,
            [&](std::unordered_map<int, dnnl::memory> & args, const dnnl::engine & eng, const dnnl::memory::desc & bin_md) {
                auto bin_mem = dnnl::memory(bin_md, eng, const_cast<void *>(bin_src));
                args.insert({ DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, bin_mem });
            });
    }

private:
    template <typename ConfigureArgsFn>
    static void exec_gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b,
        int post_op_kind, dnnl::algorithm elt_alg, float alpha, float beta, dt bin_dt,
        ConfigureArgsFn && configure_args) {

        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        dnnl_matmul_cache_key key;
        key.eng          = eng.get();
        key.m            = m;
        key.n            = n;
        key.k            = k;
        key.at           = static_cast<int>(at);
        key.bt           = static_cast<int>(bt);
        key.ct           = static_cast<int>(ct);
        key.stra0        = stra0;
        key.stra1        = stra1;
        key.stra2        = stra2;
        key.strb0        = strb0;
        key.strb1        = strb1;
        key.strb2        = strb2;
        key.batches_a    = batches_a;
        key.batches_b    = batches_b;
        key.post_op_kind = post_op_kind;
        if (post_op_kind == 1) {
            key.elt_alg = static_cast<int>(elt_alg);
            std::memcpy(&key.alpha_bits, &alpha, sizeof(alpha));
            std::memcpy(&key.beta_bits,  &beta,  sizeof(beta));
        } else if (post_op_kind == 2) {
            key.bin_dt = static_cast<int>(bin_dt);
        }

        auto build_entry = [&]() {
            dnnl_matmul_cache_entry entry;

            dnnl::memory::dims a_dims    = { batches_a, m, k };
            dnnl::memory::dims a_strides = { stra2, stra1, stra0 };
            entry.a_md = dnnl::memory::desc(a_dims, at, a_strides);

            dnnl::memory::dims b_dims    = { batches_b, k, n };
            dnnl::memory::dims b_strides = { strb2, strb0, strb1 };
            entry.b_md = dnnl::memory::desc(b_dims, bt, b_strides);

            dnnl::memory::dims c_dims    = { std::max(batches_a, batches_b), m, n };
            dnnl::memory::dims c_strides = { static_cast<dnnl_dim_t>(m) * n, 1, m };
            entry.c_md = dnnl::memory::desc(c_dims, ct, c_strides);

            dnnl::primitive_attr primitive_attr;
            primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
#ifdef GGML_SYCL_F16
            primitive_attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
#endif
            if (post_op_kind == 1) {
                dnnl::post_ops po;
                po.append_eltwise(elt_alg, alpha, beta);
                primitive_attr.set_post_ops(po);
            } else if (post_op_kind == 2) {
                entry.bin_md = dnnl::memory::desc(
                    { 1, m, n }, bin_dt, { static_cast<dnnl_dim_t>(m) * n, 1, m });
                dnnl::post_ops po;
                po.append_binary(dnnl::algorithm::binary_mul, entry.bin_md);
                primitive_attr.set_post_ops(po);
            }

            entry.pd   = dnnl::matmul::primitive_desc(eng, entry.a_md, entry.b_md, entry.c_md, primitive_attr);
            entry.prim = dnnl::matmul(entry.pd);
            return entry;
        };

        dnnl_matmul_cache_entry   uncached_entry;
        dnnl_matmul_cache_entry * entry_ptr = nullptr;
        auto it = ctx.matmul_cache.find(key);
        if (it != ctx.matmul_cache.end()) {
            entry_ptr = &it->second;
        } else if (ctx.matmul_cache.size() < ggml_backend_sycl_context::SYCL_DNNL_MATMUL_CACHE_MAX_ENTRIES) {
            it        = ctx.matmul_cache.emplace(key, build_entry()).first;
            entry_ptr = &it->second;
        } else {
            bool is_recording = false;
#ifdef GGML_SYCL_GRAPH
            is_recording = q->ext_oneapi_get_state() == sycl_ex::queue_state::recording;
#endif
            if (!is_recording) {
                q->wait();
                ctx.matmul_cache.clear();
                it        = ctx.matmul_cache.emplace(key, build_entry()).first;
                entry_ptr = &it->second;
            } else {
                uncached_entry = build_entry();
                entry_ptr      = &uncached_entry;
            }
        }

        auto a_mem = dnnl::memory(entry_ptr->a_md, eng, const_cast<void *>(a));
        auto b_mem = dnnl::memory(entry_ptr->b_md, eng, const_cast<void *>(b));
        auto c_mem = dnnl::memory(entry_ptr->pd.dst_desc(), eng, c);

        const auto scratchpad_md = entry_ptr->pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = scratchpad_md.get_size() > 0 ? scratchpad.alloc(scratchpad_md.get_size()) : nullptr;
        auto scratchpad_mem = dnnl::memory(scratchpad_md, eng, scratchpad_ptr);

        std::unordered_map<int, dnnl::memory> matmul_args;
        matmul_args.insert({ DNNL_ARG_SRC, a_mem });
        matmul_args.insert({ DNNL_ARG_WEIGHTS, b_mem });
        matmul_args.insert({ DNNL_ARG_DST, c_mem });
        matmul_args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });
        configure_args(matmul_args, eng, entry_ptr->bin_md);

        entry_ptr->prim.execute(stream, matmul_args);
    }
};

#endif

#endif // GGML_SYCL_GEMM_HPP
