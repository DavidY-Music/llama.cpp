#include "fusion.hpp"
#include "binbcast.hpp"

#include <algorithm>
#include <limits>

#if GGML_SYCL_DNNL && defined(GGML_SYCL_F16)
// Weight formats accepted by DnnlGemmWrapper::row_gemm F16 prefill path via ggml_get_to_fp16_sycl().
static bool ggml_sycl_dnnl_glu_supports_weight_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return true;
        default:
            return false;
    }
}
#endif

// mul_mat(gate) + mul_mat(up) + GLU: graph shape and tensor properties only. Backend state
// (weight layout, split buffers, DMMV) is checked by ggml_sycl_mul_mat_glu_fused().
static bool ggml_sycl_should_fuse_mul_mat_glu(const ggml_tensor * gate, const ggml_tensor * up,
                                              const ggml_tensor * glu) {
    // the fused epilogue implements these two; the rest fall back to the standalone GLU kernels
    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }

    // the kernel always treats src[0] as the activated operand and src[1] as the multiplier
    if (ggml_get_op_params_i32(glu, 1) /* swapped */) {
        return false;
    }

    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * wg  = gate->src[0];
    const ggml_tensor * act = up->src[1];

    // one activation and one output indexing must serve both weights; the block types
    // may differ, since the plain-layout fused kernel runs each operand's own vec_dot
    // (different types then imply different byte strides, so only the shape must agree)
    if (!ggml_are_same_shape(wu, wg)) {
        return false;
    }
    if (act != gate->src[1]) {
        return false;
    }

    // one 2D matrix in, a plain column stride out: no broadcast or padding
    if (!ggml_is_contiguous(wu) || !ggml_is_contiguous(wg) || !ggml_is_contiguous(act) ||
        !ggml_is_contiguous(glu)) {
        return false;
    }
    if (act->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (act->ne[2] != 1 || act->ne[3] != 1 || wu->ne[2] != 1 || wu->ne[3] != 1) {
        return false;
    }
    // the kernel writes rows [0, wu->ne[1]) of each glu column, strided by glu->ne[0]
    if (glu->ne[0] != wu->ne[1] || glu->ne[1] != act->ne[1]) {
        return false;
    }

#if GGML_SYCL_DNNL && defined(GGML_SYCL_F16)
    // Prefill path via oneDNN row_gemm post_ops; runtime backend guards are checked in ggml_sycl_mul_mat_glu_dnnl().
    if (act->ne[1] >= 64) {
        return gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 &&
               ggml_sycl_dnnl_glu_supports_weight_type(wu->type) &&
               ggml_sycl_dnnl_glu_supports_weight_type(wg->type);
    }
#endif

    // fused K-quant GEMVs walk whole QK_K super-blocks: the reorder kernel covers same-type
    // q4_K, the plain-layout kernel covers q5_K / iq4_xs pairs incl. mixed gate/up types
    const bool reorder_pair = wu->type == GGML_TYPE_Q4_K && wg->type == GGML_TYPE_Q4_K;
    const bool plain_pair   = (wu->type == GGML_TYPE_Q5_K || wu->type == GGML_TYPE_IQ4_XS) &&
                            (wg->type == GGML_TYPE_Q5_K || wg->type == GGML_TYPE_IQ4_XS);
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    // XMX kernels cover same-type pairs and mixed Q4_K/Q6_K pairs (weights walk whole QK_K super-blocks).
    const bool xmx_mixed = (wu->type == GGML_TYPE_Q4_K && wg->type == GGML_TYPE_Q6_K) ||
                           (wu->type == GGML_TYPE_Q6_K && wg->type == GGML_TYPE_Q4_K);
    const bool xmx_pair = (((wu->type == wg->type) && ggml_sycl_xmx_supports_type(wu->type)) || xmx_mixed) &&
                          wu->ne[0] % QK_K == 0;
#else
    const bool xmx_pair = false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
    // the ESIMD kernel covers same-type q2_K..q6_K and q8_0, single column only (as unfused DMMV)
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    const bool esimd_pair   = g_ggml_sycl_enable_esimd && wu->type == wg->type && act->ne[1] == 1 &&
                            (wu->type == GGML_TYPE_Q2_K || wu->type == GGML_TYPE_Q3_K || wu->type == GGML_TYPE_Q4_K ||
                             wu->type == GGML_TYPE_Q5_K || wu->type == GGML_TYPE_Q6_K || wu->type == GGML_TYPE_Q8_0);
#else
    const bool esimd_pair   = false;
#endif
    // q8_0 rows are walked in 32-wide blocks, so they only need to be a multiple of QK8_0
    const int64_t row_align = esimd_pair && wu->type == GGML_TYPE_Q8_0 ? QK8_0 : QK_K;
    if ((!reorder_pair && !plain_pair && !xmx_pair && !esimd_pair) || wu->ne[0] % row_align != 0) {
        return false;
    }

    // mat-vec only: one column per decoded token, up to the batch the reorder kernels cover
    const int max_cols = xmx_pair ? std::max(MMVQ_MAX_BATCH_SIZE, g_ggml_sycl_xmx_glu_max_cols) : MMVQ_MAX_BATCH_SIZE;
    if (act->ne[1] > max_cols) {
        return false;
    }

    return true;
}

// the unary ops the fused unary chains in element_wise.cpp have a functor for
static bool ggml_sycl_fused_unary_has_kernel(ggml_unary_op unary_op) {
    return unary_op == GGML_UNARY_OP_SILU || unary_op == GGML_UNARY_OP_SIGMOID ||
           unary_op == GGML_UNARY_OP_SOFTPLUS;
}

bool ggml_sycl_can_fuse(const ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                        std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    if (!g_ggml_sycl_enable_fusion) {
        return false;
    }

    // gate and up are siblings, not a chain, so ggml_can_fuse cannot express this: use the
    // subgraph form with the GLU as the only materialised output.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_MUL_MAT && ops.begin()[1] == GGML_OP_MUL_MAT &&
        ops.begin()[2] == GGML_OP_GLU) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
            return false;
        }

        const ggml_tensor * glu  = cgraph->nodes[node_idx + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];

        // don't assume which of the two mat-muls is the gate; infer it from the GLU's operands
        const bool ok = (gate == cgraph->nodes[node_idx] && up == cgraph->nodes[node_idx + 1]) ||
                        (gate == cgraph->nodes[node_idx + 1] && up == cgraph->nodes[node_idx]);
        if (!ok) {
            return false;
        }

        return ggml_sycl_should_fuse_mul_mat_glu(gate, up, glu);
    }

    // the residual sum stays materialised (a later residual add reads it), so ggml_can_fuse cannot
    // express this either: the add and the mul are the subgraph's outputs
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_RMS_NORM &&
        ops.begin()[2] == GGML_OP_MUL) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx, node_idx + 2 })) {
            return false;
        }

        const ggml_tensor * add = cgraph->nodes[node_idx];
        if (cgraph->nodes[node_idx + 1]->src[0] != add) {
            return false;
        }

        // the fused kernel does not broadcast the add
        if (add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(add->src[0], add) || !ggml_are_same_shape(add->src[1], add)) {
            return false;
        }

        return ggml_sycl_can_fuse(cgraph, node_idx + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {});
    }

    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data) {
            return false;
        }
        return ggml_backend_sycl_context::ranges_overlap(
            a->data, ggml_backend_sycl_context::tensor_span_bytes(a),
            b->data, ggml_backend_sycl_context::tensor_span_bytes(b));
    };
    const auto overlaps_target = [&](const ggml_tensor * dst, const ggml_tensor * src) {
        return overlaps(dst, src) || (dst && dst->view_src != nullptr && overlaps(dst->view_src, src));
    };
    const auto same_layout = [](const ggml_tensor * a, const ggml_tensor * b) {
        return a && b && a->data == b->data &&
               a->nb[0] == b->nb[0] && a->nb[1] == b->nb[1] &&
               a->nb[2] == b->nb[2] && a->nb[3] == b->nb[3];
    };
    const auto kv_view_set_rows_q8_0_ok = [&](const ggml_tensor * prev,
                                              const ggml_tensor * view_2d,
                                              const ggml_tensor * set_rows) {
        if (!prev || !view_2d || !set_rows) {
            return false;
        }
        if (prev->type != GGML_TYPE_F32 || prev->nb[0] != sizeof(float) || !ggml_is_contiguous(prev) ||
            prev->ne[0] <= 0 || prev->ne[0] > 512 || (prev->ne[0] % 32) != 0 || prev->ne[3] != 1) {
            return false;
        }
        // ggml_view_2d unwraps prev->view_src (e.g. mm_had when prev is a reshape view)
        const ggml_tensor * expected_view_src  = prev->view_src ? prev->view_src : prev;
        const size_t        expected_view_offs = prev->view_src ? prev->view_offs : 0;
        if (view_2d->src[0] != prev || view_2d->view_src != expected_view_src || view_2d->view_offs != expected_view_offs ||
            view_2d->type != GGML_TYPE_F32 ||
            view_2d->ne[0] != prev->ne[0] * prev->ne[1] ||
            view_2d->ne[1] != prev->ne[2] ||
            view_2d->ne[2] != 1 || view_2d->ne[3] != 1 ||
            !ggml_is_contiguous(view_2d)) {
            return false;
        }
        const ggml_tensor * idxs = set_rows->src[1];
        if (set_rows->type != GGML_TYPE_Q8_0 || set_rows->src[0] != view_2d ||
            !idxs || idxs->type != GGML_TYPE_I64 || !ggml_is_contiguous(idxs) ||
            set_rows->ne[0] != view_2d->ne[0] || set_rows->ne[2] != 1 || set_rows->ne[3] != 1 ||
            set_rows->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) || !ggml_is_contiguous_rows(set_rows) ||
            prev->ne[1] <= 0 || prev->ne[2] < 0 ||
            prev->ne[1] * prev->ne[2] > std::numeric_limits<int32_t>::max() ||
            idxs->ne[0] != prev->ne[2] || idxs->ne[1] != 1 || idxs->ne[2] != 1 || idxs->ne[3] != 1) {
            return false;
        }
        if (!set_rows->data || !idxs->data || overlaps_target(set_rows, idxs)) {
            return false;
        }
        return true;
    };
    const auto hadamard_chain_ok = [](const ggml_tensor * prev,
                                      const ggml_tensor * reshape_in,
                                      const ggml_tensor * mm_had,
                                      const ggml_tensor * reshape_out) {
        if (!prev || !reshape_in || !mm_had || !reshape_out) {
            return false;
        }
        if (prev->type != GGML_TYPE_F32 || prev->nb[0] != sizeof(float) ||
            prev->ne[3] != 1 || prev->ne[0] <= 0 || prev->ne[0] > 512 || (prev->ne[0] % 32) != 0 ||
            !ggml_is_contiguous(prev)) {
            return false;
        }
        const ggml_tensor * expected_in_view_src  = prev->view_src ? prev->view_src : prev;
        const size_t        expected_in_view_offs = prev->view_src ? prev->view_offs : 0;
        if (reshape_in->op != GGML_OP_RESHAPE || reshape_in->src[0] != prev ||
            reshape_in->view_src != expected_in_view_src || reshape_in->view_offs != expected_in_view_offs ||
            reshape_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(reshape_in)) {
            return false;
        }
        const int64_t n_rot = reshape_in->ne[0];
        if (n_rot != 64 && n_rot != 128 && n_rot != 256 && n_rot != 512) {
            return false;
        }
        if ((prev->ne[0] % n_rot) != 0 ||
            reshape_in->ne[1] != ggml_nelements(prev) / n_rot ||
            reshape_in->ne[2] != 1 || reshape_in->ne[3] != 1) {
            return false;
        }
        if (mm_had->op != GGML_OP_MUL_MAT ||
            ggml_get_op_params_i32(mm_had, 1) != GGML_HINT_SRC0_IS_HADAMARD ||
            mm_had->type != GGML_TYPE_F32 ||
            mm_had->src[1] != reshape_in || mm_had->src[0] == nullptr ||
            mm_had->src[0]->type != GGML_TYPE_F32 ||
            mm_had->src[0]->ne[0] != n_rot || mm_had->src[0]->ne[1] != n_rot ||
            mm_had->src[0]->ne[2] != 1 || mm_had->src[0]->ne[3] != 1 ||
            !ggml_is_contiguous(mm_had) || !ggml_are_same_shape(reshape_in, mm_had)) {
            return false;
        }
        if (reshape_out->op != GGML_OP_RESHAPE || reshape_out->src[0] != mm_had ||
            reshape_out->view_src != mm_had || reshape_out->view_offs != 0 ||
            reshape_out->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(prev, reshape_out) || !ggml_is_contiguous(reshape_out)) {
            return false;
        }
        if (!mm_had->data || !reshape_out->data) {
            return false;
        }
        return true;
    };
    const auto rms_norm_mul_rope_params_ok = [](const ggml_tensor * rms_norm,
                                                const ggml_tensor * mul,
                                                const ggml_tensor * rope,
                                                bool                require_neox_q8_0_align) {
        const ggml_tensor * x = rms_norm->src[0];
        if (!x || x->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
            mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 || rope->src[0] != mul) {
            return false;
        }
        if ((mul->src[0] == rms_norm) == (mul->src[1] == rms_norm)) {
            return false;
        }
        if (x->nb[0] != sizeof(float) || rope->nb[0] != sizeof(float) ||
            !ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(rope)) {
            return false;
        }

        const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
        if (!mul_w || !ggml_are_same_shape(x, rms_norm) || !ggml_are_same_shape(x, mul) ||
            mul_w->ne[0] != x->ne[0] || ggml_nrows(mul_w) != 1 || !ggml_is_contiguous(mul_w)) {
            return false;
        }

        if (!rope->src[1] || rope->src[1]->type != GGML_TYPE_I32 || !ggml_is_contiguous(rope->src[1]) ||
            rope->src[1]->ne[0] < rope->ne[2] ||
            (rope->src[2] != nullptr && (rope->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope->src[2])))) {
            return false;
        }

        const int mode   = ((const int32_t *) rope->op_params)[2];
        const int n_dims = ((const int32_t *) rope->op_params)[1];
        const int n_offs = ((const int32_t *) rope->op_params)[15];
        if ((mode != 0 && mode != GGML_ROPE_TYPE_NEOX) ||
            x->ne[0] <= 0 || x->ne[0] > 512 || (x->ne[0] % 2) != 0 ||
            n_offs < 0 || n_dims < 0 || (n_dims % 2) != 0 || (n_offs % 2) != 0 ||
            n_offs + n_dims > x->ne[0] || !ggml_are_same_shape(x, rope)) {
            return false;
        }
        if (rope->src[2] != nullptr && rope->src[2]->ne[0] < n_dims / 2) {
            return false;
        }
        if (require_neox_q8_0_align) {
            float eps = 0.0f;
            memcpy(&eps, rms_norm->op_params, sizeof(float));
            if (!(eps >= 0.0f) || mode != GGML_ROPE_TYPE_NEOX ||
                (n_offs % 32) != 0 || ((n_dims / 2) % 32) != 0) {
                return false;
            }
        }
        return true;
    };

    // ggml_can_fuse rejects GGML_OP_VIEW, GGML_OP_RESHAPE, and shape changes, so use subgraph checks
    if (ops.size() == 8 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL &&
        ops.begin()[2] == GGML_OP_ROPE && ops.begin()[3] == GGML_OP_RESHAPE &&
        ops.begin()[4] == GGML_OP_MUL_MAT && ops.begin()[5] == GGML_OP_RESHAPE &&
        ops.begin()[6] == GGML_OP_VIEW && ops.begin()[7] == GGML_OP_SET_ROWS) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 7 })) {
            return false;
        }

        const ggml_tensor * rms_norm    = cgraph->nodes[node_idx];
        const ggml_tensor * mul         = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * reshape_in  = cgraph->nodes[node_idx + 3];
        const ggml_tensor * mm_had      = cgraph->nodes[node_idx + 4];
        const ggml_tensor * reshape_out = cgraph->nodes[node_idx + 5];
        const ggml_tensor * view_2d     = cgraph->nodes[node_idx + 6];
        const ggml_tensor * set_rows    = cgraph->nodes[node_idx + 7];

        if (!rms_norm_mul_rope_params_ok(rms_norm, mul, rope, true)) {
            return false;
        }

        const ggml_tensor * x = rms_norm->src[0];
        if (x->ne[3] != 1 || x->ne[0] <= 0 || x->ne[0] > 512 || (x->ne[0] % 32) != 0 ||
            (x->nb[1] % sizeof(float)) != 0 || (x->nb[2] % sizeof(float)) != 0) {
            return false;
        }
        if (!hadamard_chain_ok(rope, reshape_in, mm_had, reshape_out) ||
            !kv_view_set_rows_q8_0_ok(reshape_out, view_2d, set_rows)) {
            return false;
        }

        const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
        if (!x->data || !mul_w->data || !rope->src[1]->data ||
            (rope->src[2] != nullptr && !rope->src[2]->data)) {
            return false;
        }
        if (overlaps_target(set_rows, x) || overlaps_target(set_rows, mul_w) ||
            overlaps_target(set_rows, rope->src[1]) || overlaps_target(set_rows, rope->src[2])) {
            return false;
        }
        return true;
    }

    if (ops.size() == 6 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL &&
        ops.begin()[2] == GGML_OP_ROPE && ops.begin()[3] == GGML_OP_RESHAPE &&
        ops.begin()[4] == GGML_OP_MUL_MAT && ops.begin()[5] == GGML_OP_RESHAPE) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 5 })) {
            return false;
        }

        const ggml_tensor * rms_norm    = cgraph->nodes[node_idx];
        const ggml_tensor * mul         = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * reshape_in  = cgraph->nodes[node_idx + 3];
        const ggml_tensor * mm_had      = cgraph->nodes[node_idx + 4];
        const ggml_tensor * reshape_out = cgraph->nodes[node_idx + 5];

        if (!rms_norm_mul_rope_params_ok(rms_norm, mul, rope, true)) {
            return false;
        }

        const ggml_tensor * x = rms_norm->src[0];
        if (x->ne[3] != 1 || x->ne[0] <= 0 || x->ne[0] > 512 || (x->ne[0] % 32) != 0 ||
            (x->nb[1] % sizeof(float)) != 0 || (x->nb[2] % sizeof(float)) != 0) {
            return false;
        }
        if (!hadamard_chain_ok(rope, reshape_in, mm_had, reshape_out) ||
            !ggml_are_same_shape(x, reshape_out)) {
            return false;
        }

        const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
        if (!x->data || !mul_w->data || !rope->src[1]->data ||
            (rope->src[2] != nullptr && !rope->src[2]->data)) {
            return false;
        }
        const bool safe_inplace_x = same_layout(reshape_out, x);
        if ((!safe_inplace_x && overlaps_target(reshape_out, x)) ||
            overlaps_target(reshape_out, mul_w) ||
            overlaps_target(reshape_out, rope->src[1]) ||
            overlaps_target(reshape_out, rope->src[2])) {
            return false;
        }
        return true;
    }

    if (ops.size() == 5 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL &&
        ops.begin()[2] == GGML_OP_ROPE && ops.begin()[3] == GGML_OP_VIEW &&
        ops.begin()[4] == GGML_OP_SET_ROWS) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
            return false;
        }

        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view_2d  = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (!rms_norm_mul_rope_params_ok(rms_norm, mul, rope, true) ||
            !kv_view_set_rows_q8_0_ok(rope, view_2d, set_rows)) {
            return false;
        }

        const ggml_tensor * x     = rms_norm->src[0];
        const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
        if (!x->data || !mul_w->data || !rope->src[1]->data) {
            return false;
        }
        if (overlaps_target(set_rows, x) || overlaps_target(set_rows, mul_w) ||
            overlaps_target(set_rows, rope->src[1]) || overlaps_target(set_rows, rope->src[2])) {
            return false;
        }
        return true;
    }

    if (ops.size() == 6 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_RESHAPE &&
        ops.begin()[2] == GGML_OP_MUL_MAT && ops.begin()[3] == GGML_OP_RESHAPE &&
        ops.begin()[4] == GGML_OP_VIEW && ops.begin()[5] == GGML_OP_SET_ROWS) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 5 })) {
            return false;
        }

        const ggml_tensor * rms_norm    = cgraph->nodes[node_idx];
        const ggml_tensor * reshape_in  = cgraph->nodes[node_idx + 1];
        const ggml_tensor * mm_had      = cgraph->nodes[node_idx + 2];
        const ggml_tensor * reshape_out = cgraph->nodes[node_idx + 3];
        const ggml_tensor * view_2d     = cgraph->nodes[node_idx + 4];
        const ggml_tensor * set_rows    = cgraph->nodes[node_idx + 5];
        const ggml_tensor * x           = rms_norm->src[0];
        float eps = 0.0f;
        memcpy(&eps, rms_norm->op_params, sizeof(float));

        if (!x || !x->data || x->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
            !(eps >= 0.0f) || x->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(x) ||
            (x->nb[1] % sizeof(float)) != 0 || (x->nb[2] % sizeof(float)) != 0 ||
            !ggml_are_same_shape(x, rms_norm) ||
            x->ne[3] != 1 || x->ne[0] <= 0 || x->ne[0] > 512 || (x->ne[0] % 32) != 0) {
            return false;
        }
        if (!hadamard_chain_ok(rms_norm, reshape_in, mm_had, reshape_out) ||
            !kv_view_set_rows_q8_0_ok(reshape_out, view_2d, set_rows)) {
            return false;
        }
        if (overlaps_target(set_rows, x)) {
            return false;
        }
        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_RMS_NORM &&
        ops.begin()[1] == GGML_OP_VIEW && ops.begin()[2] == GGML_OP_SET_ROWS) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
            return false;
        }

        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * view_2d  = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];
        const ggml_tensor * x        = rms_norm->src[0];
        float eps = 0.0f;
        memcpy(&eps, rms_norm->op_params, sizeof(float));

        if (!x || !x->data || x->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
            !(eps >= 0.0f) || x->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(x) ||
            !ggml_are_same_shape(x, rms_norm) ||
            !kv_view_set_rows_q8_0_ok(rms_norm, view_2d, set_rows)) {
            return false;
        }
        if (overlaps_target(set_rows, x)) {
            return false;
        }
        return true;
    }

    // rms1 -> mul1 -> add -> (scalar mul) -> rms2 -> mul2; materialize both the residual sum and final mul
    const bool is_rms_add_rms_5 =
        ops.size() == 5 &&
        ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL &&
        ops.begin()[2] == GGML_OP_ADD && ops.begin()[3] == GGML_OP_RMS_NORM &&
        ops.begin()[4] == GGML_OP_MUL;
    const bool is_rms_add_rms_6 =
        ops.size() == 6 &&
        ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL &&
        ops.begin()[2] == GGML_OP_ADD && ops.begin()[3] == GGML_OP_MUL &&
        ops.begin()[4] == GGML_OP_RMS_NORM && ops.begin()[5] == GGML_OP_MUL;
    if (is_rms_add_rms_5 || is_rms_add_rms_6) {
        if (is_rms_add_rms_5) {
            if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2, node_idx + 4 })) {
                return false;
            }
        } else {
            if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3, node_idx + 5 })) {
                return false;
            }
        }

        const ggml_tensor * rms1      = cgraph->nodes[node_idx];
        const ggml_tensor * mul1      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * add       = cgraph->nodes[node_idx + 2];
        const ggml_tensor * scale_mul = is_rms_add_rms_6 ? cgraph->nodes[node_idx + 3] : nullptr;
        const ggml_tensor * rms2      = cgraph->nodes[is_rms_add_rms_6 ? node_idx + 4 : node_idx + 3];
        const ggml_tensor * mul2      = cgraph->nodes[is_rms_add_rms_6 ? node_idx + 5 : node_idx + 4];

        const ggml_tensor * x = rms1->src[0];
        if (!x || (mul1->src[0] == rms1) == (mul1->src[1] == rms1) ||
            (add->src[0] == mul1) == (add->src[1] == mul1)) {
            return false;
        }
        const ggml_tensor * w1  = (mul1->src[0] == rms1) ? mul1->src[1] : mul1->src[0];
        const ggml_tensor * res = (add->src[0] == mul1) ? add->src[1] : add->src[0];
        if (!w1 || !res) {
            return false;
        }

        const ggml_tensor * scale_src = nullptr;
        if (scale_mul != nullptr) {
            if ((scale_mul->src[0] == add) == (scale_mul->src[1] == add)) {
                return false;
            }
            scale_src = (scale_mul->src[0] == add) ? scale_mul->src[1] : scale_mul->src[0];
            if (!scale_src || scale_mul->type != GGML_TYPE_F32 || scale_src->type != GGML_TYPE_F32 ||
                ggml_nelements(scale_src) != 1 || !ggml_is_contiguous(scale_src)) {
                return false;
            }
        }

        const ggml_tensor * h_out = (scale_mul != nullptr) ? scale_mul : add;
        if (rms2->src[0] != h_out || (mul2->src[0] == rms2) == (mul2->src[1] == rms2)) {
            return false;
        }
        const ggml_tensor * w2 = (mul2->src[0] == rms2) ? mul2->src[1] : mul2->src[0];
        if (!w2) {
            return false;
        }

        if (x->type != GGML_TYPE_F32 || rms1->type != GGML_TYPE_F32 || mul1->type != GGML_TYPE_F32 ||
            w1->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 ||
            h_out->type != GGML_TYPE_F32 || rms2->type != GGML_TYPE_F32 || mul2->type != GGML_TYPE_F32 ||
            w2->type != GGML_TYPE_F32) {
            return false;
        }

        if (!ggml_are_same_shape(x, rms1) || !ggml_are_same_shape(x, mul1) ||
            !ggml_are_same_shape(x, res)  || !ggml_are_same_shape(x, add)  ||
            !ggml_are_same_shape(x, h_out)|| !ggml_are_same_shape(x, rms2) ||
            !ggml_are_same_shape(x, mul2)) {
            return false;
        }

        if (w1->ne[0] != x->ne[0] || ggml_nrows(w1) != 1 || !ggml_is_contiguous(w1) || w1->nb[0] != sizeof(float) ||
            w2->ne[0] != x->ne[0] || ggml_nrows(w2) != 1 || !ggml_is_contiguous(w2) || w2->nb[0] != sizeof(float)) {
            return false;
        }

        float eps1 = 0.0f;
        float eps2 = 0.0f;
        memcpy(&eps1, rms1->op_params, sizeof(float));
        memcpy(&eps2, rms2->op_params, sizeof(float));
        if (!(eps1 >= 0.0f) || !(eps2 >= 0.0f)) {
            return false;
        }

        if (WARP_SIZE != 16 || x->ne[0] < 1024 || x->ne[0] > 8192 || (x->ne[0] % 4) != 0 ||
            x->ne[1] <= 0 || x->ne[2] <= 0 || x->ne[3] <= 0 ||
            x->ne[1] > std::numeric_limits<int>::max() ||
            x->ne[2] > std::numeric_limits<int>::max() ||
            x->ne[3] > std::numeric_limits<int>::max()) {
            return false;
        }

        if (x->nb[0] != sizeof(float) || res->nb[0] != sizeof(float) ||
            h_out->nb[0] != sizeof(float) || mul2->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(res) ||
            !ggml_is_contiguous(h_out) || !ggml_is_contiguous(mul2)) {
            return false;
        }

        if (!x->data || !w1->data || !res->data || !h_out->data || !w2->data || !mul2->data ||
            (scale_src != nullptr && !scale_src->data)) {
            return false;
        }

        if ((uintptr_t) x->data % 16 != 0 || (uintptr_t) w1->data % 16 != 0 ||
            (uintptr_t) res->data % 16 != 0 || (uintptr_t) h_out->data % 16 != 0 ||
            (uintptr_t) w2->data % 16 != 0 || (uintptr_t) mul2->data % 16 != 0) {
            return false;
        }

        if (overlaps(h_out, mul2) ||
            overlaps(h_out, w1) || overlaps(h_out, w2) || (scale_src != nullptr && overlaps(h_out, scale_src)) ||
            overlaps(mul2, w1)  || overlaps(mul2, w2)  || (scale_src != nullptr && overlaps(mul2, scale_src)) ||
            (overlaps(h_out, x) && !same_layout(h_out, x)) ||
            (overlaps(h_out, res) && !same_layout(h_out, res)) ||
            (overlaps(mul2, x) && !same_layout(mul2, x)) ||
            (overlaps(mul2, res) && !same_layout(mul2, res))) {
            return false;
        }
        return true;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_RMS_NORM &&
        ops.begin()[1] == GGML_OP_MUL && ops.begin()[2] == GGML_OP_ROPE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (!rms_norm_mul_rope_params_ok(rms_norm, mul, rope, false)) {
            return false;
        }

        const ggml_tensor * x              = rms_norm->src[0];
        const ggml_tensor * mul_w          = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
        const bool          safe_inplace_x = same_layout(rope, x);
        if ((!safe_inplace_x && overlaps(rope, x)) ||
            overlaps(rope, mul_w) || overlaps(rope, rope->src[1]) || overlaps(rope, rope->src[2])) {
            return false;
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3 || ops.size() == 4) &&
        ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        if (ops.size() >= 3 && ops.begin()[2] != GGML_OP_ADD) {
            return false;
        }
        if (ops.size() == 4 && ops.begin()[3] != GGML_OP_MUL) {
            return false;
        }

        const ggml_tensor * rms_norm  = cgraph->nodes[node_idx];
        const ggml_tensor * mul       = cgraph->nodes[node_idx + 1];
        const ggml_tensor * add       = ops.size() >= 3 ? cgraph->nodes[node_idx + 2] : nullptr;
        const ggml_tensor * scale_mul = ops.size() == 4 ? cgraph->nodes[node_idx + 3] : nullptr;

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        // if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
        // the fused kernel indexes the weight as mul[col], so it must span ncols contiguously
        if (mul_w->ne[0] != rms_norm->ne[0] || mul_w->nb[0] != ggml_type_size(mul_w->type)) {
            return false;
        }

        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add != nullptr) {
            if (add->src[0]->type != GGML_TYPE_F32 ||
                add->src[1]->type != GGML_TYPE_F32 ||
                add->type != GGML_TYPE_F32) {
                return false;
            }

            // the fused kernel indexes the residual as add[col] and does not broadcast it
            const ggml_tensor * add_w = (add->src[0] == mul) ? add->src[1] : add->src[0];
            if (!ggml_are_same_shape(add_w, add)) {
                return false;
            }

            if (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1])) {
                return false;
            }

            if (scale_mul != nullptr) {
                if (scale_mul->src[0] != add && scale_mul->src[1] != add) {
                    return false;
                }
                const ggml_tensor * scale_src = (scale_mul->src[0] == add) ? scale_mul->src[1] : scale_mul->src[0];
                if (scale_mul->type != GGML_TYPE_F32 || !scale_src || scale_src->type != GGML_TYPE_F32 ||
                    ggml_nelements(scale_src) != 1 || !ggml_is_contiguous(scale_src) ||
                    !ggml_are_same_shape(add, scale_mul) || !ggml_is_contiguous_rows(scale_mul) ||
                    !scale_mul->data || !scale_src->data) {
                    return false;
                }
                const ggml_tensor * x = rms_norm->src[0];
                if (overlaps(scale_mul, scale_src) || overlaps(scale_mul, mul_w) ||
                    (!same_layout(scale_mul, x) && overlaps(scale_mul, x)) ||
                    (!same_layout(scale_mul, add_w) && overlaps(scale_mul, add_w))) {
                    return false;
                }
            }
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_ADD) {
        const ggml_tensor * add0 = cgraph->nodes[node_idx];
        const ggml_tensor * add1 = cgraph->nodes[node_idx + 1];
        // ggml_can_fuse already guarantees add1 consumes add0 and that add0 has a single use.
        // Keep the CUDA association: the running sum is src0 of the next ADD so the fused
        // float fold matches two sequential add() launches.
        if (add1->src[0] != add0) {
            return false;
        }

        const ggml_tensor * c = add1->src[1];
        if (!ggml_sycl_add_kernel_supports(add0->src[0]->type, add0->src[1]->type, add0->type) ||
            !ggml_sycl_add_kernel_supports(add0->type, c->type, add1->type)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL &&
        unary_ops.size() == 1) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx + 1];

        const ggml_unary_op unary_op = ggml_get_unary_op(unary);
        if (unary_op != unary_ops.begin()[0]) {
            return false;
        }

        if (!ggml_sycl_fused_unary_has_kernel(unary_op)) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }

        // one row stride per source comes from nb[1], so rows must be contiguous and equally
        // shaped; the destination is written flat, so it must be fully contiguous
        if (!ggml_is_contiguous_1(unary->src[0]) || !ggml_is_contiguous_1(other) ||
            !ggml_are_same_shape(other, unary) || !ggml_is_contiguous(mul)) {
            return false;
        }

        // the 32-bit fastdiv is inexact past 2^31; decline, the unfused path handles it
        if (ggml_nelements(mul) >= ((int64_t) 1 << 31)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY &&
        unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx + 1];

        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }
        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }
        // the fused kernel writes the SiLU output with dense strides, so it must be contiguous
        if (!ggml_is_contiguous(silu)) {
            return false;
        }

        return true;
    }

    // ADD(bias) + UNARY + MUL(scale): the delta-net alpha gate, softplus(alpha + dt) * a.
    // The broadcast is what stops the same-shape UNARY + MUL branch above firing past one token.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_UNARY &&
        ops.begin()[2] == GGML_OP_MUL && unary_ops.size() == 1) {
        const ggml_tensor * add   = cgraph->nodes[node_idx];
        const ggml_tensor * unary = cgraph->nodes[node_idx + 1];
        const ggml_tensor * mul   = cgraph->nodes[node_idx + 2];

        const ggml_unary_op unary_op = ggml_get_unary_op(unary);
        if (unary_op != unary_ops.begin()[0]) {
            return false;
        }

        if (!ggml_sycl_fused_unary_has_kernel(unary_op)) {
            return false;
        }

        // ggml_can_fuse() has already pinned the chain: unary consumes add, mul consumes
        // unary, add and unary have one use each, and all three have the same shape
        const ggml_tensor * a     = add->src[0];
        const ggml_tensor * bias  = add->src[1];
        const ggml_tensor * scale = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];

        if (a->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
            return false;
        }

        // the activation and the destination are indexed flat
        if (!ggml_is_contiguous(a) || !ggml_is_contiguous(mul) || !ggml_are_same_shape(a, mul)) {
            return false;
        }

        // the kernel reads the bias and the scale as v[col], so each must be a single
        // contiguous row spanning ne0
        if (bias->ne[0] != a->ne[0] || scale->ne[0] != a->ne[0] ||
            ggml_nrows(bias) != 1 || ggml_nrows(scale) != 1 ||
            !ggml_is_contiguous(bias) || !ggml_is_contiguous(scale)) {
            return false;
        }

        // the 32-bit fastdiv is inexact past 2^31; decline, the unfused path handles it
        if (ggml_nelements(mul) >= ((int64_t) 1 << 31)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD &&
        ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx + 2];

        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }
        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }
        // the fused kernel writes the SiLU output with dense strides, so it must be contiguous
        if (!ggml_is_contiguous(silu)) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx + 1];
        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }
        // the fused kernel reads/writes rows flat like the unfused pair
        if (!ggml_is_contiguous_rows(rms_norm) || !ggml_is_contiguous_rows(scale)) {
            return false;
        }
        return true;
    }
    return false;
}
