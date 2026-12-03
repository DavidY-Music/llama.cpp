#include "rope.hpp"
#include "convert.hpp"
#include "cpy.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml.h"

struct rope_corr_dims {
    float v[2];
};

struct mrope_sections {
    int v[4];
};

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / sycl::max(0.001f, high - low);
    return 1.0f - sycl::min(1.0f, sycl::max(0.0f, y));
}

template <bool forward>
static void rope_yarn(const float theta_extrap, const float freq_scale,
                      const rope_corr_dims corr_dims, const int64_t i0,
                      const float ext_factor, float mscale, float &cos_theta,
                      float &sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix =
            rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        mscale *= 1.0f + 0.1f * sycl::log(1.0f / freq_scale);
    }
    cos_theta = sycl::cos(theta) * mscale;
    sin_theta = sycl::sin(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static void rope_norm(const T *x, D *dst, const int ne00, const int ne01,
                      const int ne02, const int s01, const int s02,
                      const int s03, const int s1, const int s2, const int s3,
                      const int n_dims, const int n_offs, const int32_t *pos,
                      const float freq_scale, const float ext_factor,
                      const float attn_factor, const rope_corr_dims corr_dims,
                      const float theta_scale, const float *freq_factors,
                      const int64_t *row_indices, const int set_rows_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int idst = i0 + i1 * s1 + i2 * s2 + i3 * s3;
    const int ix = i0 + i1 * s01 + i2 * s02 + i3 * s03;

    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0;
        idst += row_indices[i2] * set_rows_stride;
    }

    const auto &store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            sycl::float2 v = sycl::float2(x0, x1);
            ggml_sycl_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<sycl::half, D>) {
            sycl::half2 v = sycl::half2(x0, x1);
            ggml_sycl_memcpy_1<4>(dst + idst, &v);
        }
    };
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        store_coaelsced(x[ix + 0], x[ix + 1]);
        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2] * dpct::pow(theta_scale, iw / 2.0f);

    const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, iw,
                       ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + 1];

    store_coaelsced(x0 * cos_theta - x1 * sin_theta,
                    x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static void rope_neox(const T *x, D *dst, const int ne00, const int ne01,
                      const int ne02, const int s01, const int s02,
                      const int s03, const int s1, const int s2, const int s3,
                      const int n_dims, const int n_offs, const int32_t *pos,
                      const float freq_scale, const float ext_factor,
                      const float attn_factor, const rope_corr_dims corr_dims,
                      const float theta_scale, const float *freq_factors,
                      const int64_t *row_indices, const int set_rows_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int idst = i0 / 2 + i1 * s1 + i2 * s2 + i3 * s3;
    const int ix = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        dst[idst + i0 / 2 + 0] = ggml_sycl_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_sycl_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2] * dpct::pow(theta_scale, iw / 2.0f);

    const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, iw,
                       ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = x[ix + n_offs / 2 + 0];
    const float x1 = x[ix + n_offs / 2 + n_dims / 2];

    dst[idst + n_offs / 2 + 0] = ggml_sycl_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_offs / 2 + n_dims / 2] = ggml_sycl_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T>
static void rope_multi(const T *x, T *dst, const int ne00, const int ne01,
                       const int ne02, const int s01, const int s02,
                       const int s03, const int s1, const int s2, const int s3,
                       const int n_dims, const int n_offs, const int32_t *pos,
                       const float freq_scale, const float ext_factor,
                       const float attn_factor, const rope_corr_dims corr_dims,
                       const float theta_scale, const float *freq_factors,
                       const mrope_sections sections, const bool is_imrope) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int idst = i0 / 2 + i1 * s1 + i2 * s2 + i3 * s3;
    const int ix = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        dst[idst + i0 / 2 + 0] = x[ix + i0 / 2 + 0];
        dst[idst + i0 / 2 + 1] = x[ix + i0 / 2 + 1];

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const int sect_dims =
        sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (iw / 2) % sect_dims;

    float theta_base = 0.0;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) { // h
            theta_base = pos[i2 + ne02 * 1] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) { // w
            theta_base = pos[i2 + ne02 * 2] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) { // t
            theta_base = pos[i2] * dpct::pow(theta_scale, iw / 2.0f);
        } else {
            theta_base = pos[i2 + ne02 * 3] * dpct::pow(theta_scale, iw / 2.0f);
        }
    } else {
        if (sector < sections.v[0]) {
            theta_base = pos[i2] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector >= sections.v[0] && sector < sec_w) {
            theta_base = pos[i2 + ne02 * 1] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector >= sec_w && sector < sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 2] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector >= sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 3] * dpct::pow(theta_scale, iw / 2.0f);
        }
    }

    const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, iw,
                       ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = x[ix + n_offs / 2 + 0];
    const float x1 = x[ix + n_offs / 2 + n_dims / 2];

    dst[idst + n_offs / 2 + 0] = x0 * cos_theta - x1 * sin_theta;
    dst[idst + n_offs / 2 + n_dims / 2] = x0 * sin_theta + x1 * cos_theta;
}

template <bool forward, bool has_ff, typename T>
static void rope_vision(const T *x, T *dst, const int ne00, const int ne01,
                        const int ne02, const int s01, const int s02,
                        const int s03, const int s1, const int s2, const int s3,
                        const int n_dims, const int32_t *pos,
                        const float freq_scale, const float ext_factor,
                        const float attn_factor, const rope_corr_dims corr_dims,
                        const float theta_scale, const float *freq_factors,
                        const mrope_sections sections) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int idst = i0 / 2 + i1 * s1 + i2 * s2 + i3 * s3;
    const int ix = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base = pos[i2] * dpct::pow(theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base = pos[i2 + ne02] * dpct::pow(theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0 / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, i0,
                       ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims];

    dst[idst + 0] = x0 * cos_theta - x1 * sin_theta;
    dst[idst + n_dims] = x0 * sin_theta + x1 * cos_theta;
}

template <bool forward, typename T, typename D>
static void
rope_norm_sycl(const T *x, D *dst, const int ne00, const int ne01,
               const int ne02, const int s01, const int s02, const int s03,
               const int s1, const int s2, const int s3, const int n_dims,
               const int n_offs, const int nr, const int32_t *pos, const float freq_scale,
               const float freq_base, const float ext_factor,
               const float attn_factor, const rope_corr_dims corr_dims,
               const float *freq_factors, const int64_t *row_indices,
               const int set_rows_stride, dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_norm<forward, false>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, row_indices, set_rows_stride);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_norm<forward, true>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, row_indices, set_rows_stride);
            });
    }
}

template <bool forward, typename T, typename D>
static void
rope_neox_sycl(const T *x, D *dst, const int ne00, const int ne01,
               const int ne02, const int s01, const int s02, const int s03,
               const int s1, const int s2, const int s3, const int n_dims,
               const int n_offs, const int nr, const int32_t *pos, const float freq_scale,
               const float freq_base, const float ext_factor,
               const float attn_factor, const rope_corr_dims corr_dims,
               const float *freq_factors, const int64_t *row_indices,
               const int set_rows_stride, dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_neox<forward, false>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, row_indices, set_rows_stride);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_neox<forward, true>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, row_indices, set_rows_stride);
            });
    }
}

template <bool forward, typename T>
static void
rope_multi_sycl(const T *x, T *dst, const int ne00, const int ne01,
                const int ne02, const int s01, const int s02, const int s03,
                const int s1, const int s2, const int s3, const int n_dims,
                const int n_offs, const int nr, const int32_t *pos, const float freq_scale,
                const float freq_base, const float ext_factor,
                const float attn_factor, const rope_corr_dims corr_dims,
                const float *freq_factors, const mrope_sections sections,
                const bool is_imrope, dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_multi<forward, false, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, sections, is_imrope);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_multi<forward, true, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, sections, is_imrope);
            });
    }
}

template <bool forward, typename T>
static void
rope_vision_sycl(const T *x, T *dst, const int ne00, const int ne01,
                 const int ne02, const int s01, const int s02, const int s03,
                 const int s1, const int s2, const int s3, const int n_dims,
                 const int nr, const int32_t *pos, const float freq_scale,
                 const float freq_base, const float ext_factor,
                 const float attn_factor, const rope_corr_dims corr_dims,
                 const float *freq_factors, const mrope_sections sections,
                 dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_vision<forward, false, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, sections);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_vision<forward, true, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, sections);
            });
    }
}

template <bool forward>
void ggml_sycl_op_rope_impl(ggml_backend_sycl_context &ctx, ggml_tensor *dst,
                            const ggml_tensor *set_rows = nullptr) {
    const ggml_tensor *src0 = dst->src[0];
    const ggml_tensor *src1 = dst->src[1];
    const ggml_tensor *src2 = dst->src[2];

    const float *src0_d = (const float *)src0->data;
    const float *src1_d = (const float *)src1->data;

    void *dst_d = dst->data;
    const int64_t *row_indices = nullptr;
    ggml_type dst_type = dst->type;
    int set_rows_stride = 0;

    if (set_rows != nullptr) {
        GGML_ASSERT(forward);
        dst_d = set_rows->data;
        row_indices = (const int64_t *)set_rows->src[1]->data;
        dst_type = set_rows->type;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }
    dpct::queue_ptr stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type ||
                (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    const int n_dims = ((int32_t *)dst->op_params)[1];
    const int mode = ((int32_t *)dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *)dst->op_params)[4];
    const int n_offs = ((int32_t *)dst->op_params)[15];
    mrope_sections sections;

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base, (int32_t *)dst->op_params + 5, sizeof(float));
    memcpy(&freq_scale, (int32_t *)dst->op_params + 6, sizeof(float));
    memcpy(&ext_factor, (int32_t *)dst->op_params + 7, sizeof(float));
    memcpy(&attn_factor, (int32_t *)dst->op_params + 8, sizeof(float));
    memcpy(&beta_fast, (int32_t *)dst->op_params + 9, sizeof(float));
    memcpy(&beta_slow, (int32_t *)dst->op_params + 10, sizeof(float));
    memcpy(&sections.v, (int32_t *)dst->op_params + 11, sizeof(int) * 4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 ||
                    sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00 / 2);
        GGML_ASSERT(n_offs == 0); // offset not supported for vision, as the rotated pairs span the whole row
    }

    const int32_t *pos = (const int32_t *)src1_d;

    const float *freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *)src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast,
                             beta_slow, ggml_rope_get_truncate(dst), corr_dims.v);

    // compute
    if (is_neox) {
        GGML_SYCL_DEBUG("%s: neox path\n", __func__);
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_sycl<forward, float, float>(
                (const float *)src0_d, (float *)dst_d, ne00, ne01, ne02, s01,
                s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_sycl<forward, float, sycl::half>(
                (const float *)src0_d, (sycl::half *)dst_d, ne00, ne01, ne02,
                s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_sycl<forward, sycl::half, sycl::half>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    } else if (is_mrope && !is_vision) {
        GGML_SYCL_DEBUG("%s: mrope path\n", __func__);
        if (src0->type == GGML_TYPE_F32) {
            rope_multi_sycl<forward>((const float *)src0_d, (float *)dst_d,
                                     ne00, ne01, ne02, s01, s02, s03, s1, s2,
                                     s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                     ext_factor, attn_factor, corr_dims,
                                     freq_factors, sections, is_imrope, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_multi_sycl<forward>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                sections, is_imrope, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    } else if (is_vision) {
        GGML_SYCL_DEBUG("%s: vision path\n", __func__);
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_sycl<forward>(
                (const float *)src0_d, (float *)dst_d, ne00, ne01, ne02, s01,
                s02, s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                ext_factor, attn_factor, corr_dims, freq_factors, sections,
                stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_sycl<forward>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                sections, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    } else {
        GGML_SYCL_DEBUG("%s: norm path\n", __func__);
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_sycl<forward, float, float>(
                (const float *)src0_d, (float *)dst_d, ne00, ne01, ne02, s01,
                s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_sycl<forward, float, sycl::half>(
                (const float *)src0_d, (sycl::half *)dst_d, ne00, ne01, ne02,
                s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_sycl<forward, sycl::half, sycl::half>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    }
}

void ggml_sycl_rope(ggml_backend_sycl_context &ctx, ggml_tensor *dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

    ggml_sycl_op_rope_impl<true>(ctx, dst);
}

void ggml_sycl_rope_back(ggml_backend_sycl_context &ctx, ggml_tensor *dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    ggml_sycl_op_rope_impl<false>(ctx, dst);
}

void ggml_sycl_rope_fused(ggml_backend_sycl_context &ctx, ggml_tensor *rope,
                          ggml_tensor *set_rows) {
    scope_op_debug_print scope_dbg_print(__func__, rope, /*num_src=*/3);
    ggml_sycl_op_rope_impl<true>(ctx, rope, set_rows);
}

template <int MAX_P, bool is_neox, bool has_ff, int ROWS_PER_WG>
static void rms_norm_mul_rope_sg16_sycl(
    const float * x, const float * mul_w, float * dst,
    const int ne00, const int ne01, const int ne02,
    const int64_t s01, const int64_t s02, const int64_t s03,
    const int64_t s1,  const int64_t s2,  const int64_t s3,
    const int64_t nr, const float eps,
    const int n_dims, const int n_offs, const int32_t * pos,
    const float freq_scale, const float freq_base,
    const float ext_factor, const float attn_factor,
    const rope_corr_dims corr_dims, const float * freq_factors,
    dpct::queue_ptr stream) {
    constexpr int WG_SIZE     = ROWS_PER_WG * 16;
    const int64_t n_wg        = (nr + ROWS_PER_WG - 1) / ROWS_PER_WG;
    const int     n_pairs     = ne00 / 2;
    const float   theta_scale = n_dims > 0 ? powf(freq_base, -2.0f / n_dims) : 1.0f;

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * WG_SIZE), sycl::range<1>(WG_SIZE)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto    sg    = item.get_sub_group();
                const int     sg_id = (int) sg.get_group_linear_id();
                const int     lane  = (int) sg.get_local_linear_id();
                const int64_t row   = (int64_t) item.get_group(0) * ROWS_PER_WG + sg_id;
                if (row >= nr) {
                    return;
                }

                const int64_t rows_per_sample = (int64_t) ne01 * ne02;
                const int64_t i3 = row / rows_per_sample;
                const int64_t i2 = (row - i3 * rows_per_sample) / ne01;
                const int64_t i1 = row - i3 * rows_per_sample - i2 * ne01;

                const float * x_row = x   + i1 * s01 + i2 * s02 + i3 * s03;
                float *       d_row = dst + i1 * s1  + i2 * s2  + i3 * s3;

                float x0_reg[MAX_P];
                float x1_reg[MAX_P];
                float tmp = 0.0f;
#pragma unroll
                for (int k = 0; k < MAX_P; ++k) {
                    const int pair = lane + k * 16;
                    if (pair < n_pairs) {
                        const int i0 = 2 * pair;
                        int c0, c1;
                        if (!is_neox || i0 < n_offs || i0 >= n_offs + n_dims) {
                            c0 = i0;
                            c1 = i0 + 1;
                        } else {
                            const int iw = i0 - n_offs;
                            c0 = n_offs + iw / 2;
                            c1 = c0 + n_dims / 2;
                        }
                        const float v0 = x_row[c0];
                        const float v1 = x_row[c1];
                        x0_reg[k] = v0;
                        x1_reg[k] = v1;
                        tmp += v0 * v0 + v1 * v1;
                    }
                }

                tmp = sycl::reduce_over_group(sg, tmp, sycl::plus<float>());
                const float   scale  = sycl::rsqrt(tmp / (float) ne00 + eps);
                const int32_t pos_i2 = pos[i2];

#pragma unroll
                for (int k = 0; k < MAX_P; ++k) {
                    const int pair = lane + k * 16;
                    if (pair < n_pairs) {
                        const int i0 = 2 * pair;
                        if (i0 < n_offs || i0 >= n_offs + n_dims) {
                            d_row[i0 + 0] = scale * x0_reg[k] * mul_w[i0 + 0];
                            d_row[i0 + 1] = scale * x1_reg[k] * mul_w[i0 + 1];
                            continue;
                        }

                        const int   iw          = i0 - n_offs;
                        const float theta_base  = pos_i2 * dpct::pow(theta_scale, iw / 2.0f);
                        const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

                        float cos_theta;
                        float sin_theta;
                        rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, iw,
                                        ext_factor, attn_factor, cos_theta, sin_theta);

                        const int c0 = is_neox ? (n_offs + iw / 2) : (i0 + 0);
                        const int c1 = is_neox ? (c0 + n_dims / 2) : (i0 + 1);
                        const float u0 = scale * x0_reg[k] * mul_w[c0];
                        const float u1 = scale * x1_reg[k] * mul_w[c1];
                        d_row[c0] = u0 * cos_theta - u1 * sin_theta;
                        d_row[c1] = u0 * sin_theta + u1 * cos_theta;
                    }
                }
            });
    });
}

template <int MAX_P, bool is_neox, bool has_ff>
static void dispatch_rms_norm_mul_rope_sg16_p(
    const float * x, const float * mul_w, float * dst,
    const int ne00, const int ne01, const int ne02,
    const int64_t s01, const int64_t s02, const int64_t s03,
    const int64_t s1,  const int64_t s2,  const int64_t s3,
    const int64_t nr, const float eps,
    const int n_dims, const int n_offs, const int32_t * pos,
    const float freq_scale, const float freq_base,
    const float ext_factor, const float attn_factor,
    const rope_corr_dims corr_dims, const float * freq_factors,
    dpct::queue_ptr stream) {
    // 1 row per work-group raises CU occupancy on small decode/verify batches
    if (nr <= 512) {
        rms_norm_mul_rope_sg16_sycl<MAX_P, is_neox, has_ff, 1>(
            x, mul_w, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, nr, eps,
            n_dims, n_offs, pos, freq_scale, freq_base, ext_factor, attn_factor,
            corr_dims, freq_factors, stream);
    } else {
        rms_norm_mul_rope_sg16_sycl<MAX_P, is_neox, has_ff, 4>(
            x, mul_w, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, nr, eps,
            n_dims, n_offs, pos, freq_scale, freq_base, ext_factor, attn_factor,
            corr_dims, freq_factors, stream);
    }
}

template <bool is_neox, bool has_ff>
static void dispatch_rms_norm_mul_rope_sg16(
    const float * x, const float * mul_w, float * dst,
    const int ne00, const int ne01, const int ne02,
    const int64_t s01, const int64_t s02, const int64_t s03,
    const int64_t s1,  const int64_t s2,  const int64_t s3,
    const int64_t nr, const float eps,
    const int n_dims, const int n_offs, const int32_t * pos,
    const float freq_scale, const float freq_base,
    const float ext_factor, const float attn_factor,
    const rope_corr_dims corr_dims, const float * freq_factors,
    dpct::queue_ptr stream) {
    if (ne00 <= 256) {
        dispatch_rms_norm_mul_rope_sg16_p<8, is_neox, has_ff>(
            x, mul_w, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, nr, eps,
            n_dims, n_offs, pos, freq_scale, freq_base, ext_factor, attn_factor,
            corr_dims, freq_factors, stream);
    } else {
        dispatch_rms_norm_mul_rope_sg16_p<16, is_neox, has_ff>(
            x, mul_w, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, nr, eps,
            n_dims, n_offs, pos, freq_scale, freq_base, ext_factor, attn_factor,
            corr_dims, freq_factors, stream);
    }
}

void ggml_sycl_rms_norm_mul_rope_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * rms_norm, const ggml_tensor * mul, ggml_tensor * rope) {
    scope_op_debug_print scope_dbg_print(__func__, rope, /*num_src=*/3);

    const ggml_tensor * src0  = rms_norm->src[0];
    const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
    const ggml_tensor * src1  = rope->src[1];
    const ggml_tensor * src2  = rope->src[2];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t nr   = ggml_nrows(src0);

    const size_t ts0  = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(rope->type);
    const int64_t s01 = src0->nb[1] / ts0;
    const int64_t s02 = src0->nb[2] / ts0;
    const int64_t s03 = src0->nb[3] / ts0;
    const int64_t s1  = rope->nb[1] / tdst;
    const int64_t s2  = rope->nb[2] / tdst;
    const int64_t s3  = rope->nb[3] / tdst;

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    const int n_offs     = ((const int32_t *) rope->op_params)[15];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                             ggml_rope_get_truncate(rope), corr_dims.v);

    const float *   x_dd         = static_cast<const float *>(src0->data);
    const float *   mul_w_dd     = static_cast<const float *>(mul_w->data);
    float *         dst_dd       = static_cast<float *>(rope->data);
    const int32_t * pos          = static_cast<const int32_t *>(src1->data);
    const float *   freq_factors = src2 ? static_cast<const float *>(src2->data) : nullptr;
    const bool      is_neox      = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    dpct::queue_ptr stream       = ctx.stream();

    if (is_neox) {
        if (freq_factors != nullptr) {
            dispatch_rms_norm_mul_rope_sg16<true, true>(
                x_dd, mul_w_dd, dst_dd, (int) ne00, (int) ne01, (int) ne02,
                s01, s02, s03, s1, s2, s3, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
        } else {
            dispatch_rms_norm_mul_rope_sg16<true, false>(
                x_dd, mul_w_dd, dst_dd, (int) ne00, (int) ne01, (int) ne02,
                s01, s02, s03, s1, s2, s3, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, nullptr, stream);
        }
    } else {
        if (freq_factors != nullptr) {
            dispatch_rms_norm_mul_rope_sg16<false, true>(
                x_dd, mul_w_dd, dst_dd, (int) ne00, (int) ne01, (int) ne02,
                s01, s02, s03, s1, s2, s3, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
        } else {
            dispatch_rms_norm_mul_rope_sg16<false, false>(
                x_dd, mul_w_dd, dst_dd, (int) ne00, (int) ne01, (int) ne02,
                s01, s02, s03, s1, s2, s3, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, nullptr, stream);
        }
    }
}

template <typename SubGroup>
static __dpct_inline__ void quantize_q8_0_sg16(
    const SubGroup & sg, const int lane, const float v0, const float v1,
    block_q8_0 * __restrict__ blk) {
    float amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
    amax       = sycl::reduce_over_group(sg, amax, sycl::maximum<>());

    const float d  = div_correctly_rounded(amax, 127.0f);
    const float id = amax != 0.0f ? div_correctly_rounded(127.0f, amax) : 0.0f;
    if (lane == 0) {
        blk->d = d;
    }
    blk->qs[lane]      = static_cast<int8_t>(static_cast<int>(sycl::rint(v0 * id)));
    blk->qs[lane + 16] = static_cast<int8_t>(static_cast<int>(sycl::rint(v1 * id)));
}

template <bool has_ff>
static __dpct_inline__ sycl::float2 apply_rope_neox_pair(
    const float x0_val,
    const float x1_val,
    const float * __restrict__ mul_w,
    const int k,
    const int lane,
    const int n_offs,
    const int half_dims,
    const float inv_rms,
    const int32_t pos_tok,
    const float theta_scale,
    const float freq_scale,
    const float ext_factor,
    const float attn_factor,
    const rope_corr_dims corr_dims,
    const float * __restrict__ freq_factors) {
    const int   j           = k * 16 + lane;
    const int   iw          = 2 * j;
    const int   c0          = n_offs + j;
    const int   c1          = c0 + half_dims;
    const float theta_base  = pos_tok * dpct::pow(theta_scale, iw / 2.0f);
    const float freq_factor = has_ff ? freq_factors[j] : 1.0f;

    float cos_theta;
    float sin_theta;
    rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, iw,
                    ext_factor, attn_factor, cos_theta, sin_theta);

    const float u0 = inv_rms * x0_val * mul_w[c0];
    const float u1 = inv_rms * x1_val * mul_w[c1];
    return sycl::float2(u0 * cos_theta - u1 * sin_theta,
                        u0 * sin_theta + u1 * cos_theta);
}

template <int MAX_HALF_P, bool has_ff, int ROWS_PER_WG>
static void rms_norm_mul_rope_set_rows_q8_0_sg16_sycl(
    const float * __restrict__ x,
    const float * __restrict__ mul_w,
    const char * __restrict__ idxs_d,
    block_q8_0 * __restrict__ dst_d,
    const int D,
    const int n_head_kv,
    const int64_t s01,
    const int64_t s02,
    const size_t idx_nb10,
    const size_t dst_nb1,
    const int64_t dst_ne1,
    const int64_t nr,
    const float eps,
    const int n_dims,
    const int n_offs,
    const int32_t * __restrict__ pos,
    const float freq_scale,
    const float freq_base,
    const float ext_factor,
    const float attn_factor,
    const rope_corr_dims corr_dims,
    const float * __restrict__ freq_factors,
    dpct::queue_ptr stream) {
    static_assert(MAX_HALF_P % 2 == 0);
    constexpr int SG_SIZE     = 16;
    constexpr int WG_SIZE     = ROWS_PER_WG * SG_SIZE;
    const int64_t n_wg        = (nr + ROWS_PER_WG - 1) / ROWS_PER_WG;
    const int     half_dims   = n_dims / 2;
    const int     half_p      = half_dims / SG_SIZE;
    const int     n_blocks    = D / QK8_0;
    const float   theta_scale = n_dims > 0 ? powf(freq_base, -2.0f / n_dims) : 1.0f;
    const sycl::uint3 n_head_kv_fd = init_fastdiv_values(static_cast<uint64_t>(n_head_kv));

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * WG_SIZE), sycl::range<1>(WG_SIZE)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const auto    sg       = item.get_sub_group();
                const int     sg_id    = (int) sg.get_group_linear_id();
                const int     lane     = (int) sg.get_local_linear_id();
                const int64_t head_row = (int64_t) item.get_group(0) * ROWS_PER_WG + sg_id;
                if (head_row >= nr) {
                    return;
                }

                const sycl::uint2 tok_head = fast_div_modulo(static_cast<uint32_t>(head_row), n_head_kv_fd);
                const int64_t     tok      = static_cast<int64_t>(tok_head.x());
                const int64_t     head     = static_cast<int64_t>(tok_head.y());

                const int64_t dst_row = *reinterpret_cast<const int64_t *>(idxs_d + (size_t) tok * idx_nb10);
                if (dst_row < 0 || dst_row >= dst_ne1) {
                    return;
                }

                const float * x_row = x + (size_t) head * s01 + (size_t) tok * s02;

                // only the rotated range is held in registers; unrotated blocks re-read L1 on pass 2
                float x0_reg[MAX_HALF_P];
                float x1_reg[MAX_HALF_P];
                float sum_sq = 0.0f;

                for (int c = 0; c < n_offs; c += QK8_0) {
                    const float v0 = x_row[c + lane];
                    const float v1 = x_row[c + 16 + lane];
                    sum_sq += v0 * v0 + v1 * v1;
                }

#pragma unroll
                for (int k = 0; k < MAX_HALF_P; ++k) {
                    if (k < half_p) {
                        const int   c0 = n_offs + k * 16 + lane;
                        const int   c1 = c0 + half_dims;
                        const float v0 = x_row[c0];
                        const float v1 = x_row[c1];
                        x0_reg[k] = v0;
                        x1_reg[k] = v1;
                        sum_sq += v0 * v0 + v1 * v1;
                    }
                }

                for (int c = n_offs + n_dims; c < D; c += QK8_0) {
                    const float v0 = x_row[c + lane];
                    const float v1 = x_row[c + 16 + lane];
                    sum_sq += v0 * v0 + v1 * v1;
                }

                sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
                const float   inv_rms = sycl::rsqrt(sum_sq / (float) D + eps);
                const int32_t pos_tok = pos[tok];

                block_q8_0 * dst_head = reinterpret_cast<block_q8_0 *>(
                    reinterpret_cast<char *>(dst_d) + (size_t) dst_row * dst_nb1) + head * n_blocks;

                for (int c = 0; c < n_offs; c += QK8_0) {
                    const float v0 = inv_rms * x_row[c + lane]      * mul_w[c + lane];
                    const float v1 = inv_rms * x_row[c + 16 + lane] * mul_w[c + 16 + lane];
                    quantize_q8_0_sg16(sg, lane, v0, v1, dst_head + (c / QK8_0));
                }

                const int blk_off0 = n_offs / QK8_0;
                const int blk_off1 = (n_offs + half_dims) / QK8_0;
#pragma unroll
                for (int m = 0; m < MAX_HALF_P / 2; ++m) {
                    if (m < half_p / 2) {
                        const sycl::float2 r_a = apply_rope_neox_pair<has_ff>(
                            x0_reg[2 * m], x1_reg[2 * m], mul_w, 2 * m, lane, n_offs, half_dims,
                            inv_rms, pos_tok, theta_scale, freq_scale, ext_factor, attn_factor,
                            corr_dims, freq_factors);
                        const sycl::float2 r_b = apply_rope_neox_pair<has_ff>(
                            x0_reg[2 * m + 1], x1_reg[2 * m + 1], mul_w, 2 * m + 1, lane, n_offs, half_dims,
                            inv_rms, pos_tok, theta_scale, freq_scale, ext_factor, attn_factor,
                            corr_dims, freq_factors);
                        quantize_q8_0_sg16(sg, lane, r_a.x(), r_b.x(), dst_head + blk_off0 + m);
                        quantize_q8_0_sg16(sg, lane, r_a.y(), r_b.y(), dst_head + blk_off1 + m);
                    }
                }

                for (int c = n_offs + n_dims; c < D; c += QK8_0) {
                    const float v0 = inv_rms * x_row[c + lane]      * mul_w[c + lane];
                    const float v1 = inv_rms * x_row[c + 16 + lane] * mul_w[c + 16 + lane];
                    quantize_q8_0_sg16(sg, lane, v0, v1, dst_head + (c / QK8_0));
                }
            });
    });
}

template <int MAX_HALF_P, bool has_ff>
static void dispatch_rms_norm_mul_rope_set_rows_q8_0_sg16_p(
    const float * x, const float * mul_w, const char * idxs_d, block_q8_0 * dst_d,
    const int D, const int n_head_kv, const int64_t s01, const int64_t s02,
    const size_t idx_nb10, const size_t dst_nb1, const int64_t dst_ne1,
    const int64_t nr, const float eps, const int n_dims, const int n_offs,
    const int32_t * pos, const float freq_scale, const float freq_base,
    const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims,
    const float * freq_factors, dpct::queue_ptr stream) {
    if (nr <= 512) {
        rms_norm_mul_rope_set_rows_q8_0_sg16_sycl<MAX_HALF_P, has_ff, 1>(
            x, mul_w, idxs_d, dst_d, D, n_head_kv, s01, s02,
            idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
    } else {
        rms_norm_mul_rope_set_rows_q8_0_sg16_sycl<MAX_HALF_P, has_ff, 4>(
            x, mul_w, idxs_d, dst_d, D, n_head_kv, s01, s02,
            idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
    }
}

template <bool has_ff>
static void dispatch_rms_norm_mul_rope_set_rows_q8_0_sg16(
    const float * x, const float * mul_w, const char * idxs_d, block_q8_0 * dst_d,
    const int D, const int n_head_kv, const int64_t s01, const int64_t s02,
    const size_t idx_nb10, const size_t dst_nb1, const int64_t dst_ne1,
    const int64_t nr, const float eps, const int n_dims, const int n_offs,
    const int32_t * pos, const float freq_scale, const float freq_base,
    const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims,
    const float * freq_factors, dpct::queue_ptr stream) {
    if (n_dims <= 256) {
        dispatch_rms_norm_mul_rope_set_rows_q8_0_sg16_p<8, has_ff>(
            x, mul_w, idxs_d, dst_d, D, n_head_kv, s01, s02,
            idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
    } else {
        dispatch_rms_norm_mul_rope_set_rows_q8_0_sg16_p<16, has_ff>(
            x, mul_w, idxs_d, dst_d, D, n_head_kv, s01, s02,
            idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
    }
}

void ggml_sycl_rms_norm_mul_rope_set_rows_q8_0_fused(ggml_backend_sycl_context & ctx,
                                                     ggml_tensor * rms_norm,
                                                     ggml_tensor * mul,
                                                     ggml_tensor * rope,
                                                     ggml_tensor * view_2d,
                                                     ggml_tensor * set_rows) {
    scope_op_debug_print scope_dbg_print(__func__, set_rows, /*num_src=*/2);

    const ggml_tensor * src0  = rms_norm->src[0];
    const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
    const ggml_tensor * src1  = rope->src[1];
    const ggml_tensor * src2  = rope->src[2];
    const ggml_tensor * idxs  = set_rows->src[1];

    GGML_ASSERT(rms_norm->op == GGML_OP_RMS_NORM);
    GGML_ASSERT(mul->op == GGML_OP_MUL);
    GGML_ASSERT(mul->src[0] == rms_norm || mul->src[1] == rms_norm);
    GGML_ASSERT(rope->op == GGML_OP_ROPE);
    GGML_ASSERT(rope->src[0] == mul);
    GGML_ASSERT(view_2d->op == GGML_OP_VIEW);
    GGML_ASSERT(set_rows->op == GGML_OP_SET_ROWS);

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(mul->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_w->type == GGML_TYPE_F32);
    GGML_ASSERT(rope->type == GGML_TYPE_F32);
    GGML_ASSERT(view_2d->type == GGML_TYPE_F32);
    GGML_ASSERT(set_rows->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(idxs->type == GGML_TYPE_I64);
    GGML_ASSERT(src2 == nullptr || src2->type == GGML_TYPE_F32);

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int64_t D         = src0->ne[0];
    const int64_t n_head_kv = src0->ne[1];
    const int64_t n_tokens  = src0->ne[2];
    const int64_t nr        = n_head_kv * n_tokens;

    GGML_ASSERT(src0->ne[3] == 1);
    GGML_ASSERT(D > 0 && D <= 512 && (D % QK8_0) == 0);
    GGML_ASSERT(n_head_kv > 0 && n_tokens >= 0);
    GGML_ASSERT(nr <= std::numeric_limits<int32_t>::max());
    GGML_ASSERT(view_2d->view_src == rope && view_2d->view_offs == 0);
    GGML_ASSERT(view_2d->ne[0] == D * n_head_kv && view_2d->ne[1] == n_tokens);
    GGML_ASSERT(view_2d->ne[2] == 1 && view_2d->ne[3] == 1);
    GGML_ASSERT(rope->nb[0] == sizeof(float) && rope->nb[1] == (size_t) D * sizeof(float));
    GGML_ASSERT(view_2d->nb[0] == sizeof(float) && view_2d->nb[1] == rope->nb[2]);
    GGML_ASSERT(set_rows->ne[0] == view_2d->ne[0] && set_rows->ne[2] == 1 && set_rows->ne[3] == 1);
    GGML_ASSERT(idxs->ne[0] == n_tokens && idxs->ne[1] == 1 && idxs->ne[2] == 1 && idxs->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(mul_w) && mul_w->ne[0] == D && ggml_nrows(mul_w) == 1);
    GGML_ASSERT(ggml_is_contiguous(src1));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(src0->nb[0] == ts0);
    GGML_ASSERT(src0->nb[1] % ts0 == 0 && src0->nb[2] % ts0 == 0);
    const int64_t s01 = src0->nb[1] / ts0;
    const int64_t s02 = src0->nb[2] / ts0;

    GGML_ASSERT(set_rows->nb[0] == sizeof(block_q8_0));
    const size_t  dst_nb1  = set_rows->nb[1];
    const int64_t dst_ne1  = set_rows->ne[1];
    const size_t  idx_nb10 = idxs->nb[0];

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    const int n_offs     = ((const int32_t *) rope->op_params)[15];
    GGML_ASSERT(mode == GGML_ROPE_TYPE_NEOX);
    GGML_ASSERT(n_offs >= 0 && (n_offs % QK8_0) == 0);
    GGML_ASSERT(n_dims >= 0 && (n_dims % (2 * QK8_0)) == 0);
    GGML_ASSERT(n_offs + n_dims <= D);
    GGML_ASSERT(src2 == nullptr || (ggml_is_contiguous(src2) && src2->ne[0] >= n_dims / 2));

    if (nr <= 0) {
        return;
    }

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                             ggml_rope_get_truncate(rope), corr_dims.v);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const float *   x_dd         = static_cast<const float *>(src0->data);
    const float *   mul_w_dd     = static_cast<const float *>(mul_w->data);
    const char *    idxs_d       = static_cast<const char *>(idxs->data);
    block_q8_0 *    dst_d        = static_cast<block_q8_0 *>(set_rows->data);
    const int32_t * pos          = static_cast<const int32_t *>(src1->data);
    const float *   freq_factors = src2 != nullptr ? static_cast<const float *>(src2->data) : nullptr;

    if (freq_factors != nullptr) {
        dispatch_rms_norm_mul_rope_set_rows_q8_0_sg16<true>(
            x_dd, mul_w_dd, idxs_d, dst_d, (int) D, (int) n_head_kv, s01, s02,
            idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
    } else {
        dispatch_rms_norm_mul_rope_set_rows_q8_0_sg16<false>(
            x_dd, mul_w_dd, idxs_d, dst_d, (int) D, (int) n_head_kv, s01, s02,
            idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, nullptr, stream);
    }
}

template <typename SubGroup>
static __dpct_inline__ void quantize_q8_0_sg32(
    const SubGroup & sg, const int lane, const float v,
    block_q8_0 * __restrict__ blk) {
    static_assert(QK8_0 == 32);
    float amax = sycl::fabs(v);
    amax       = sycl::reduce_over_group(sg, amax, sycl::maximum<>());

    const float d  = div_correctly_rounded(amax, 127.0f);
    const float id = amax != 0.0f ? div_correctly_rounded(127.0f, amax) : 0.0f;
    if (lane == 0) {
        blk->d = d;
    }
    blk->qs[lane] = static_cast<int8_t>(static_cast<int>(sycl::rint(v * id)));
}

// Keep reg[] indices compile-time constant so LLVM scalarizes the array into GRF registers.
template <int MAX_EL>
static __dpct_inline__ float reg_load_at(const float (&reg)[MAX_EL], const int target) {
    float out = 0.0f;
#pragma unroll
    for (int idx = 0; idx < MAX_EL; ++idx) {
        if (idx == target) {
            out = reg[idx];
        }
    }
    return out;
}

template <int MAX_EL>
static __dpct_inline__ void reg_store_at(float (&reg)[MAX_EL], const int target, const float val) {
#pragma unroll
    for (int idx = 0; idx < MAX_EL; ++idx) {
        if (idx == target) {
            reg[idx] = val;
        }
    }
}

template <int MAX_EL, int N_ROT, bool HAS_FF, typename SubGroup>
static __dpct_inline__ void rms_norm_mul_rope_fwht_sg32_core(
    const SubGroup & sg,
    const int lane,
    const int64_t tok,
    const int64_t head,
    const float * __restrict__ x,
    const float * __restrict__ mul_w,
    const int D,
    const int64_t s01,
    const int64_t s02,
    const float eps,
    const int n_dims,
    const int n_offs,
    const int32_t * __restrict__ pos,
    const float freq_scale,
    const float theta_scale,
    const float ext_factor,
    const float attn_factor,
    const rope_corr_dims corr_dims,
    const float * __restrict__ freq_factors,
    const float fwht_scale,
    float (&reg)[MAX_EL]) {
    static_assert(MAX_EL == 8 || MAX_EL == 16);
    static_assert(N_ROT == 64 || N_ROT == 128 || N_ROT == 256 || N_ROT == 512);
    static_assert(N_ROT <= MAX_EL * 32);

    constexpr int rot_el   = N_ROT / 32;
    const int     el       = D / 32;
    const int     off_blk  = n_offs / 32;
    const int     half_blk = (n_dims / 2) / 32;
    const int     end_blk  = (n_offs + n_dims) / 32;

    const float * x_row  = x + (size_t) head * s01 + (size_t) tok * s02;
    float         sum_sq = 0.0f;

#pragma unroll
    for (int i = 0; i < MAX_EL; ++i) {
        if (i < el) {
            const float v = x_row[i * 32 + lane];
            reg[i] = v;
            sum_sq += v * v;
        }
    }

    sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
    const float   inv_rms = sycl::rsqrt(sum_sq / (float) D + eps);
    const int32_t pos_tok = pos[tok];

#pragma unroll
    for (int i = 0; i < MAX_EL; ++i) {
        if (i < el && (i < off_blk || i >= end_blk)) {
            reg[i] = (inv_rms * reg[i] * mul_w[i * 32 + lane]) * fwht_scale;
        }
    }

#pragma unroll
    for (int j_blk = 0; j_blk < MAX_EL / 2; ++j_blk) {
        if (j_blk < half_blk) {
            const int   i0          = off_blk + j_blk;
            const int   i1          = i0 + half_blk;
            const int   j           = j_blk * 32 + lane;
            const int   iw          = 2 * j;
            const int   c0          = i0 * 32 + lane;
            const int   c1          = i1 * 32 + lane;
            const float theta_base  = pos_tok * dpct::pow(theta_scale, iw / 2.0f);
            const float freq_factor = HAS_FF ? freq_factors[j] : 1.0f;

            float cos_theta;
            float sin_theta;
            rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, iw,
                            ext_factor, attn_factor, cos_theta, sin_theta);

            const float u0 = inv_rms * reg_load_at(reg, i0) * mul_w[c0];
            const float u1 = inv_rms * reg_load_at(reg, i1) * mul_w[c1];
            reg_store_at(reg, i0, (u0 * cos_theta - u1 * sin_theta) * fwht_scale);
            reg_store_at(reg, i1, (u0 * sin_theta + u1 * cos_theta) * fwht_scale);
        }
    }

#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int i = 0; i < MAX_EL; ++i) {
            if (i < el) {
                const float val  = reg[i];
                const float val2 = dpct::permute_sub_group_by_xor(sg, val, h, 32);
                reg[i] = (lane & h) == 0 ? val + val2 : val2 - val;
            }
        }
    }

#pragma unroll
    for (int b = 0; b < MAX_EL; b += rot_el) {
        if (b < el) {
#pragma unroll
            for (int step = 1; step < rot_el; step *= 2) {
#pragma unroll
                for (int j = 0; j < rot_el; j += 2 * step) {
#pragma unroll
                    for (int k = 0; k < step; ++k) {
                        const float a = reg[b + j + k];
                        const float c = reg[b + j + k + step];
                        reg[b + j + k]        = a + c;
                        reg[b + j + k + step] = a - c;
                    }
                }
            }
        }
    }
}

template <int MAX_EL, int N_ROT, bool HAS_FF, int ROWS_PER_WG>
static void rms_norm_mul_rope_fwht_f32_sg32_sycl(
    const float * __restrict__ x,
    const float * __restrict__ mul_w,
    float * __restrict__ dst_f32,
    const int D,
    const int n_head,
    const int64_t s01,
    const int64_t s02,
    const int64_t d1,
    const int64_t d2,
    const int64_t nr,
    const float eps,
    const int n_dims,
    const int n_offs,
    const int32_t * __restrict__ pos,
    const float freq_scale,
    const float freq_base,
    const float ext_factor,
    const float attn_factor,
    const rope_corr_dims corr_dims,
    const float * __restrict__ freq_factors,
    dpct::queue_ptr stream) {
    constexpr int SG_SIZE     = 32;
    constexpr int WG_SIZE     = ROWS_PER_WG * SG_SIZE;
    const int64_t n_wg        = (nr + ROWS_PER_WG - 1) / ROWS_PER_WG;
    const int     el          = D / SG_SIZE;
    const float   theta_scale = n_dims > 0 ? powf(freq_base, -2.0f / n_dims) : 1.0f;
    const float   fwht_scale  = 1.0f / sqrtf((float) N_ROT);
    const sycl::uint3 n_head_fd = init_fastdiv_values(static_cast<uint64_t>(n_head));

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * WG_SIZE), sycl::range<1>(WG_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            const auto    sg       = item.get_sub_group();
            const int     sg_id    = (int) sg.get_group_linear_id();
            const int     lane     = (int) sg.get_local_linear_id();
            const int64_t head_row = (int64_t) item.get_group(0) * ROWS_PER_WG + sg_id;
            if (head_row >= nr) {
                return;
            }

            int64_t tok, head;
            if (n_head == 1) {
                tok  = head_row;
                head = 0;
            } else {
                const sycl::uint2 tok_head = fast_div_modulo(static_cast<uint32_t>(head_row), n_head_fd);
                tok  = static_cast<int64_t>(tok_head.x());
                head = static_cast<int64_t>(tok_head.y());
            }

            float reg[MAX_EL];
            rms_norm_mul_rope_fwht_sg32_core<MAX_EL, N_ROT, HAS_FF>(
                sg, lane, tok, head, x, mul_w, D, s01, s02, eps, n_dims, n_offs, pos,
                freq_scale, theta_scale, ext_factor, attn_factor, corr_dims, freq_factors,
                fwht_scale, reg);

            float * d_row = dst_f32 + (size_t) head * d1 + (size_t) tok * d2;
#pragma unroll
            for (int i = 0; i < MAX_EL; ++i) {
                if (i < el) {
                    d_row[i * 32 + lane] = reg[i];
                }
            }
        });
}

template <int MAX_EL, int N_ROT, bool HAS_FF, int ROWS_PER_WG>
static void rms_norm_mul_rope_fwht_set_rows_q8_0_sg32_sycl(
    const float * __restrict__ x,
    const float * __restrict__ mul_w,
    const char * __restrict__ idxs_d,
    block_q8_0 * __restrict__ dst_q8,
    const int D,
    const int n_head,
    const int64_t s01,
    const int64_t s02,
    const size_t idx_nb10,
    const size_t dst_nb1,
    const int64_t dst_ne1,
    const int64_t nr,
    const float eps,
    const int n_dims,
    const int n_offs,
    const int32_t * __restrict__ pos,
    const float freq_scale,
    const float freq_base,
    const float ext_factor,
    const float attn_factor,
    const rope_corr_dims corr_dims,
    const float * __restrict__ freq_factors,
    dpct::queue_ptr stream) {
    constexpr int SG_SIZE     = 32;
    constexpr int WG_SIZE     = ROWS_PER_WG * SG_SIZE;
    const int64_t n_wg        = (nr + ROWS_PER_WG - 1) / ROWS_PER_WG;
    const int     el          = D / SG_SIZE;
    const float   theta_scale = n_dims > 0 ? powf(freq_base, -2.0f / n_dims) : 1.0f;
    const float   fwht_scale  = 1.0f / sqrtf((float) N_ROT);
    const sycl::uint3 n_head_fd = init_fastdiv_values(static_cast<uint64_t>(n_head));

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * WG_SIZE), sycl::range<1>(WG_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            const auto    sg       = item.get_sub_group();
            const int     sg_id    = (int) sg.get_group_linear_id();
            const int     lane     = (int) sg.get_local_linear_id();
            const int64_t head_row = (int64_t) item.get_group(0) * ROWS_PER_WG + sg_id;
            if (head_row >= nr) {
                return;
            }

            int64_t tok, head;
            if (n_head == 1) {
                tok  = head_row;
                head = 0;
            } else {
                const sycl::uint2 tok_head = fast_div_modulo(static_cast<uint32_t>(head_row), n_head_fd);
                tok  = static_cast<int64_t>(tok_head.x());
                head = static_cast<int64_t>(tok_head.y());
            }

            const int64_t dst_row = *reinterpret_cast<const int64_t *>(idxs_d + (size_t) tok * idx_nb10);
            if (dst_row < 0 || dst_row >= dst_ne1) {
                return;
            }

            float reg[MAX_EL];
            rms_norm_mul_rope_fwht_sg32_core<MAX_EL, N_ROT, HAS_FF>(
                sg, lane, tok, head, x, mul_w, D, s01, s02, eps, n_dims, n_offs, pos,
                freq_scale, theta_scale, ext_factor, attn_factor, corr_dims, freq_factors,
                fwht_scale, reg);

            block_q8_0 * dst_head = reinterpret_cast<block_q8_0 *>(
                reinterpret_cast<char *>(dst_q8) + (size_t) dst_row * dst_nb1) + head * el;

#pragma unroll
            for (int i = 0; i < MAX_EL; ++i) {
                if (i < el) {
                    quantize_q8_0_sg32(sg, lane, reg[i], dst_head + i);
                }
            }
        });
}

template <int MAX_EL, int N_ROT, bool HAS_FF, bool SET_ROWS_Q8_0>
static void dispatch_rms_norm_mul_rope_fwht_sg32_rows(
    const float * x, const float * mul_w, float * dst_f32, const char * idxs_d, block_q8_0 * dst_q8,
    const int D, const int n_head, const int64_t s01, const int64_t s02,
    const int64_t d1, const int64_t d2, const size_t idx_nb10, const size_t dst_nb1, const int64_t dst_ne1,
    const int64_t nr, const float eps, const int n_dims, const int n_offs,
    const int32_t * pos, const float freq_scale, const float freq_base,
    const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims,
    const float * freq_factors, dpct::queue_ptr stream) {
    if (nr <= 512) {
        if constexpr (SET_ROWS_Q8_0) {
            rms_norm_mul_rope_fwht_set_rows_q8_0_sg32_sycl<MAX_EL, N_ROT, HAS_FF, 1>(
                x, mul_w, idxs_d, dst_q8, D, n_head, s01, s02,
                idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
        } else {
            rms_norm_mul_rope_fwht_f32_sg32_sycl<MAX_EL, N_ROT, HAS_FF, 1>(
                x, mul_w, dst_f32, D, n_head, s01, s02, d1, d2, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
        }
    } else {
        if constexpr (SET_ROWS_Q8_0) {
            rms_norm_mul_rope_fwht_set_rows_q8_0_sg32_sycl<MAX_EL, N_ROT, HAS_FF, 4>(
                x, mul_w, idxs_d, dst_q8, D, n_head, s01, s02,
                idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
        } else {
            rms_norm_mul_rope_fwht_f32_sg32_sycl<MAX_EL, N_ROT, HAS_FF, 4>(
                x, mul_w, dst_f32, D, n_head, s01, s02, d1, d2, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
        }
    }
}

template <int MAX_EL, bool HAS_FF, bool SET_ROWS_Q8_0>
static void dispatch_rms_norm_mul_rope_fwht_sg32_nrot(
    const float * x, const float * mul_w, float * dst_f32, const char * idxs_d, block_q8_0 * dst_q8,
    const int D, const int n_rot, const int n_head, const int64_t s01, const int64_t s02,
    const int64_t d1, const int64_t d2, const size_t idx_nb10, const size_t dst_nb1, const int64_t dst_ne1,
    const int64_t nr, const float eps, const int n_dims, const int n_offs,
    const int32_t * pos, const float freq_scale, const float freq_base,
    const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims,
    const float * freq_factors, dpct::queue_ptr stream) {
    switch (n_rot) {
        case 64:
            dispatch_rms_norm_mul_rope_fwht_sg32_rows<MAX_EL, 64, HAS_FF, SET_ROWS_Q8_0>(
                x, mul_w, dst_f32, idxs_d, dst_q8, D, n_head, s01, s02, d1, d2,
                idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
            break;
        case 128:
            dispatch_rms_norm_mul_rope_fwht_sg32_rows<MAX_EL, 128, HAS_FF, SET_ROWS_Q8_0>(
                x, mul_w, dst_f32, idxs_d, dst_q8, D, n_head, s01, s02, d1, d2,
                idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
            break;
        case 256:
            dispatch_rms_norm_mul_rope_fwht_sg32_rows<MAX_EL, 256, HAS_FF, SET_ROWS_Q8_0>(
                x, mul_w, dst_f32, idxs_d, dst_q8, D, n_head, s01, s02, d1, d2,
                idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
                freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
            break;
        case 512:
            if constexpr (512 <= MAX_EL * 32) {
                dispatch_rms_norm_mul_rope_fwht_sg32_rows<MAX_EL, 512, HAS_FF, SET_ROWS_Q8_0>(
                    x, mul_w, dst_f32, idxs_d, dst_q8, D, n_head, s01, s02, d1, d2,
                    idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
                    freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
            } else {
                GGML_ABORT("unsupported n_rot > MAX_EL * 32");
            }
            break;
        default:
            GGML_ABORT("unsupported n_rot");
    }
}

template <bool HAS_FF, bool SET_ROWS_Q8_0>
static void dispatch_rms_norm_mul_rope_fwht_sg32(
    const float * x, const float * mul_w, float * dst_f32, const char * idxs_d, block_q8_0 * dst_q8,
    const int D, const int n_rot, const int n_head, const int64_t s01, const int64_t s02,
    const int64_t d1, const int64_t d2, const size_t idx_nb10, const size_t dst_nb1, const int64_t dst_ne1,
    const int64_t nr, const float eps, const int n_dims, const int n_offs,
    const int32_t * pos, const float freq_scale, const float freq_base,
    const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims,
    const float * freq_factors, dpct::queue_ptr stream) {
    if (D <= 256) {
        dispatch_rms_norm_mul_rope_fwht_sg32_nrot<8, HAS_FF, SET_ROWS_Q8_0>(
            x, mul_w, dst_f32, idxs_d, dst_q8, D, n_rot, n_head, s01, s02, d1, d2,
            idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
    } else {
        dispatch_rms_norm_mul_rope_fwht_sg32_nrot<16, HAS_FF, SET_ROWS_Q8_0>(
            x, mul_w, dst_f32, idxs_d, dst_q8, D, n_rot, n_head, s01, s02, d1, d2,
            idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
    }
}

template <bool SET_ROWS_Q8_0>
static void rms_norm_mul_rope_fwht_fused_impl(
    ggml_backend_sycl_context & ctx,
    ggml_tensor * rms_norm,
    ggml_tensor * mul,
    ggml_tensor * rope,
    ggml_tensor * mm_had,
    ggml_tensor * reshape_out,
    ggml_tensor * view_2d,
    ggml_tensor * set_rows) {
    GGML_ASSERT(rms_norm != nullptr && mul != nullptr && rope != nullptr && mm_had != nullptr && reshape_out != nullptr);

    const ggml_tensor * src0    = rms_norm->src[0];
    GGML_ASSERT(rms_norm->op == GGML_OP_RMS_NORM);
    GGML_ASSERT(mul->op == GGML_OP_MUL);
    GGML_ASSERT((mul->src[0] == rms_norm) != (mul->src[1] == rms_norm));
    const ggml_tensor * mul_w   = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
    const ggml_tensor * src1    = rope->src[1];
    const ggml_tensor * src2    = rope->src[2];
    const ggml_tensor * had_src = mm_had->src[1];

    GGML_ASSERT(rope->op == GGML_OP_ROPE);
    GGML_ASSERT(rope->src[0] == mul);
    GGML_ASSERT(mm_had->op == GGML_OP_MUL_MAT);
    GGML_ASSERT(ggml_get_op_params_i32(mm_had, 1) == GGML_HINT_SRC0_IS_HADAMARD);
    GGML_ASSERT(mm_had->src[0] != nullptr && had_src != nullptr);
    GGML_ASSERT(had_src == rope ||
                (had_src->op == GGML_OP_RESHAPE && had_src->view_src == rope &&
                 had_src->view_offs == 0 && ggml_is_contiguous(had_src)));
    GGML_ASSERT(reshape_out->op == GGML_OP_RESHAPE);
    GGML_ASSERT(reshape_out->view_src == mm_had && reshape_out->view_offs == 0);

    GGML_ASSERT(src0 != nullptr && src1 != nullptr && mul_w != nullptr);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && rms_norm->type == GGML_TYPE_F32 &&
                mul->type == GGML_TYPE_F32 && mul_w->type == GGML_TYPE_F32);
    GGML_ASSERT(rope->type == GGML_TYPE_F32 && mm_had->type == GGML_TYPE_F32 &&
                had_src->type == GGML_TYPE_F32 && reshape_out->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(src2 == nullptr || src2->type == GGML_TYPE_F32);

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int64_t D        = src0->ne[0];
    const int64_t n_head   = src0->ne[1];
    const int64_t n_tokens = src0->ne[2];
    const int64_t nr       = n_head * n_tokens;

    GGML_ASSERT(src0->ne[3] == 1);
    GGML_ASSERT(D > 0 && D <= 512 && (D % 32) == 0);
    GGML_ASSERT(n_head > 0 && n_tokens >= 0);
    GGML_ASSERT(nr <= std::numeric_limits<int32_t>::max());

    const int64_t n_rot = mm_had->src[0]->ne[0];
    GGML_ASSERT(n_rot == 64 || n_rot == 128 || n_rot == 256 || n_rot == 512);
    GGML_ASSERT(mm_had->src[0]->ne[1] == n_rot && mm_had->src[0]->ne[2] == 1 && mm_had->src[0]->ne[3] == 1);
    GGML_ASSERT((D % n_rot) == 0 && n_rot <= D);

    GGML_ASSERT(ggml_are_same_shape(src0, rms_norm) && ggml_are_same_shape(src0, mul) && ggml_are_same_shape(src0, rope));
    GGML_ASSERT(ggml_is_contiguous(rope) && ggml_is_contiguous(mm_had) && ggml_are_same_shape(had_src, mm_had));
    GGML_ASSERT(ggml_nelements(had_src) == ggml_nelements(src0));
    GGML_ASSERT(ggml_is_contiguous(reshape_out) && ggml_are_same_shape(reshape_out, src0));
    GGML_ASSERT(ggml_is_contiguous(mul_w) && mul_w->ne[0] == D && ggml_nrows(mul_w) == 1);
    GGML_ASSERT(ggml_is_contiguous(src1) && src1->ne[0] >= n_tokens);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(src0->nb[0] == ts0 && src0->nb[1] % ts0 == 0 && src0->nb[2] % ts0 == 0);
    const int64_t s01 = src0->nb[1] / ts0;
    const int64_t s02 = src0->nb[2] / ts0;

    const size_t tdst = ggml_type_size(reshape_out->type);
    GGML_ASSERT(reshape_out->nb[0] == tdst && reshape_out->nb[1] % tdst == 0 && reshape_out->nb[2] % tdst == 0);
    const int64_t d1 = reshape_out->nb[1] / tdst;
    const int64_t d2 = reshape_out->nb[2] / tdst;

    const char * idxs_d   = nullptr;
    block_q8_0 * dst_q8   = nullptr;
    size_t       idx_nb10 = 0;
    size_t       dst_nb1  = 0;
    int64_t      dst_ne1  = 0;
    if constexpr (SET_ROWS_Q8_0) {
        GGML_ASSERT(view_2d != nullptr && set_rows != nullptr);
        const ggml_tensor * idxs = set_rows->src[1];
        GGML_ASSERT(view_2d->op == GGML_OP_VIEW && view_2d->type == GGML_TYPE_F32);
        // ggml_view_2d unwraps reshape_out->view_src to mm_had when built with ggml_reshape_4d
        GGML_ASSERT((view_2d->view_src == reshape_out ||
                     (view_2d->src[0] == reshape_out && view_2d->view_src == mm_had)) &&
                    view_2d->view_offs == 0);
        GGML_ASSERT(view_2d->ne[0] == D * n_head && view_2d->ne[1] == n_tokens);
        GGML_ASSERT(view_2d->ne[2] == 1 && view_2d->ne[3] == 1);
        GGML_ASSERT(ggml_is_contiguous(view_2d));
        GGML_ASSERT(set_rows->op == GGML_OP_SET_ROWS && set_rows->src[0] == view_2d);
        GGML_ASSERT(set_rows->type == GGML_TYPE_Q8_0);
        GGML_ASSERT(set_rows->ne[0] == view_2d->ne[0] && set_rows->ne[2] == 1 && set_rows->ne[3] == 1);
        GGML_ASSERT(set_rows->nb[0] == sizeof(block_q8_0));
        GGML_ASSERT(set_rows->nb[1] >= (size_t) (set_rows->ne[0] / QK8_0) * sizeof(block_q8_0));
        GGML_ASSERT(idxs != nullptr && idxs->type == GGML_TYPE_I64);
        GGML_ASSERT(idxs->ne[0] == n_tokens && idxs->ne[1] == 1 && idxs->ne[2] == 1 && idxs->ne[3] == 1);

        idxs_d   = static_cast<const char *>(idxs->data);
        dst_q8   = static_cast<block_q8_0 *>(set_rows->data);
        idx_nb10 = idxs->nb[0];
        dst_nb1  = set_rows->nb[1];
        dst_ne1  = set_rows->ne[1];
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    const int n_offs     = ((const int32_t *) rope->op_params)[15];
    GGML_ASSERT(mode == GGML_ROPE_TYPE_NEOX);
    GGML_ASSERT(n_offs >= 0 && (n_offs % 32) == 0);
    GGML_ASSERT(n_dims >= 0 && (n_dims % 64) == 0);
    GGML_ASSERT(n_offs + n_dims <= D);
    GGML_ASSERT(src2 == nullptr || (ggml_is_contiguous(src2) && src2->ne[0] >= n_dims / 2));

    if (nr <= 0) {
        return;
    }

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                             ggml_rope_get_truncate(rope), corr_dims.v);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const float *   x_dd         = static_cast<const float *>(src0->data);
    const float *   mul_w_dd     = static_cast<const float *>(mul_w->data);
    float *         dst_f32      = SET_ROWS_Q8_0 ? nullptr : static_cast<float *>(reshape_out->data);
    const int32_t * pos          = static_cast<const int32_t *>(src1->data);
    const float *   freq_factors = src2 != nullptr ? static_cast<const float *>(src2->data) : nullptr;

    if (freq_factors != nullptr) {
        dispatch_rms_norm_mul_rope_fwht_sg32<true, SET_ROWS_Q8_0>(
            x_dd, mul_w_dd, dst_f32, idxs_d, dst_q8, (int) D, (int) n_rot, (int) n_head,
            s01, s02, d1, d2, idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors, stream);
    } else {
        dispatch_rms_norm_mul_rope_fwht_sg32<false, SET_ROWS_Q8_0>(
            x_dd, mul_w_dd, dst_f32, idxs_d, dst_q8, (int) D, (int) n_rot, (int) n_head,
            s01, s02, d1, d2, idx_nb10, dst_nb1, dst_ne1, nr, eps, n_dims, n_offs, pos,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, nullptr, stream);
    }
}

void ggml_sycl_rms_norm_mul_rope_fwht_fused(ggml_backend_sycl_context & ctx,
                                            ggml_tensor * rms_norm,
                                            ggml_tensor * mul,
                                            ggml_tensor * rope,
                                            ggml_tensor * mm_had,
                                            ggml_tensor * reshape_out) {
    scope_op_debug_print scope_dbg_print(__func__, reshape_out, /*num_src=*/1);
    rms_norm_mul_rope_fwht_fused_impl<false>(ctx, rms_norm, mul, rope, mm_had, reshape_out, nullptr, nullptr);
}

void ggml_sycl_rms_norm_mul_rope_fwht_set_rows_q8_0_fused(ggml_backend_sycl_context & ctx,
                                                          ggml_tensor * rms_norm,
                                                          ggml_tensor * mul,
                                                          ggml_tensor * rope,
                                                          ggml_tensor * mm_had,
                                                          ggml_tensor * reshape_out,
                                                          ggml_tensor * view_2d,
                                                          ggml_tensor * set_rows) {
    scope_op_debug_print scope_dbg_print(__func__, set_rows, /*num_src=*/2);
    rms_norm_mul_rope_fwht_fused_impl<true>(ctx, rms_norm, mul, rope, mm_had, reshape_out, view_2d, set_rows);
}
