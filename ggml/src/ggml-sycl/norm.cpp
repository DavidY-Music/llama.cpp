#include "norm.hpp"

#include "fusion.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/presets.hpp"

static void norm_f32(const float* x, float* dst, const int ncols,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const sycl::nd_item<3>& item_ct1, sycl::float2* s_sum, int block_size) {

    const int nthreads = item_ct1.get_local_range(2);
    const int sample  = item_ct1.get_group(0);
    const int channel = item_ct1.get_group(1);
    const int row     = item_ct1.get_group(2);

    const int tid = item_ct1.get_local_id(2);
    const int nwarps = nthreads / WARP_SIZE;

    const auto src_offset = calculate_offset<3>({src_stride_sample, src_stride_channel, src_stride_row}, {sample, channel, row});
    const auto dst_offset = calculate_offset<3>({dst_stride_sample, dst_stride_channel, dst_stride_row}, {sample, channel, row});

    x += src_offset;
    dst += dst_offset;

    sycl::float2 mean_var = sycl::float2(0.f, 0.f);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col * src_stride_col];
        mean_var.x() += xi;
        mean_var.y() += xi * xi;
    }

    // sum up partial sums
    mean_var = warp_reduce_sum(mean_var, item_ct1);
    if  (block_size > WARP_SIZE) {
        const auto sub_group = item_ct1.get_sub_group();
        const auto sg_id = sub_group.get_group_linear_id();
        const auto wi_in_sg = sub_group.get_local_linear_id();
        if (wi_in_sg == 0) {
            s_sum[sg_id] = mean_var;
        }
        item_ct1.barrier(sycl::access::fence_space::local_space);
        mean_var = 0.f;
        const size_t nreduce = ceil_div(nwarps, WARP_SIZE);
        for (size_t i = 0; i < nreduce; i += 1)
        {
            mean_var += s_sum[wi_in_sg + i * WARP_SIZE];
        }
        mean_var = warp_reduce_sum(mean_var, item_ct1);
    }

    const float mean = mean_var.x() / ncols;
    const float var = mean_var.y() / ncols - mean * mean;
    const float inv_std = sycl::rsqrt(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col * dst_stride_col] = (x[col * src_stride_col] - mean) * inv_std;
    }
}

static void group_norm_f32(const float* x, float* dst, const int group_size, const int ne_elements, const float eps,
    const sycl::nd_item<3>& item_ct1, float* s_sum, int block_size) {
    int start = item_ct1.get_group(2) * group_size;
    int end = start + group_size;
    const int nthreads = item_ct1.get_local_range(2);
    const int nwarps = nthreads / WARP_SIZE;
    start += item_ct1.get_local_id(2);
    size_t nreduce = nwarps / WARP_SIZE;

    if (end >= ne_elements) {
        end = ne_elements;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    tmp = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {

        int warp_id = item_ct1.get_local_id(2) / WARP_SIZE;
        int lane_id = item_ct1.get_local_id(2) % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        /*
        DPCT1118:1: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:54: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        tmp = 0.f;
        for (size_t i = 0; i < nreduce; i += 1)
        {
            tmp += s_sum[lane_id + i * WARP_SIZE];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {

        int warp_id = item_ct1.get_local_id(2) / WARP_SIZE;
        int lane_id = item_ct1.get_local_id(2) % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        /*
        DPCT1118:2: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:55: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        tmp = 0.f;
        for (size_t i = 0; i < nreduce; i += 1)
        {
            tmp += s_sum[lane_id + i * WARP_SIZE];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    float variance = tmp / group_size;
    float scale = sycl::rsqrt(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <bool do_multiply = false, bool do_add = false, bool dual_f16 = false>
static void rms_norm_f32(const float* x, float* dst, const int ncols,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const sycl::nd_item<3>& item_ct1, float* s_sum, int block_size,
    const float* mul = nullptr, const int64_t mul_stride_row = 0, const int64_t mul_stride_channel = 0,
    const int64_t mul_stride_sample = 0, const int mul_nrows = 0, const int mul_nchannels = 0, const int mul_nsamples = 0,
    const float* add = nullptr, const int64_t add_stride_row = 0, const int64_t add_stride_channel = 0,
    const int64_t add_stride_sample = 0, const int add_nrows = 0, const int add_nchannels = 0, const int add_nsamples = 0,
    const float scale_mul = 1.0f, sycl::half* dst_f16 = nullptr) {

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");

    const int sample  = item_ct1.get_group(0);
    const int channel = item_ct1.get_group(1);
    const int row     = item_ct1.get_group(2);

    const int nthreads = item_ct1.get_local_range(2);

    const int tid = item_ct1.get_local_id(2);
    const int nwarps = nthreads / WARP_SIZE;

    const auto src_offset = calculate_offset<3>({src_stride_sample, src_stride_channel, src_stride_row}, {sample, channel, row});
    const auto dst_offset = calculate_offset<3>({dst_stride_sample, dst_stride_channel, dst_stride_row}, {sample, channel, row});

    x   += src_offset;
    dst += dst_offset;
    if constexpr (dual_f16) {
        dst_f16 += dst_offset;
    }

    if constexpr (do_multiply) {
        const int mul_row     = row     % mul_nrows;
        const int mul_channel = channel % mul_nchannels;
        const int mul_sample  = sample  % mul_nsamples;
        mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
    }

    if constexpr (do_add) {
        const int add_row     = row     % add_nrows;
        const int add_channel = channel % add_nchannels;
        const int add_sample  = sample  % add_nsamples;
        add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    // float4 path for contiguous, 16-byte aligned rows (decode), views and odd lengths stay strided
    bool contig = src_stride_col == 1 && dst_stride_col == 1 && ncols % 4 == 0 && (uintptr_t) x % 16 == 0 &&
                  (uintptr_t) dst % 16 == 0;
    if constexpr (do_multiply) {
        contig = contig && (uintptr_t) mul % 16 == 0;
    }
    if constexpr (do_add) {
        contig = contig && (uintptr_t) add % 16 == 0;
    }
    if constexpr (dual_f16) {
        contig = contig && (uintptr_t) dst_f16 % 16 == 0;
    }
    const int n4 = ncols / 4;

    if (contig) {
        const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
        for (int i = tid; i < n4; i += block_size) {
            const sycl::float4 v = x4[i];
            tmp += sycl::dot(v, v);
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = x[col * src_stride_col];
            tmp += xi * xi;
        }
    }

    // sum up partial sums
    const auto sub_group = item_ct1.get_sub_group();
    tmp = sycl::reduce_over_group(sub_group, tmp, sycl::plus<float>());
    if (block_size > WARP_SIZE) {
        const auto sg_id = sub_group.get_group_linear_id();
        const auto wi_in_sg = sub_group.get_local_linear_id();
        if (wi_in_sg == 0) {
            s_sum[sg_id] = tmp;
        }

        item_ct1.barrier(sycl::access::fence_space::local_space);
        const size_t nreduce = ceil_div(nwarps, WARP_SIZE);
        tmp = 0.f;
        for (size_t i = 0; i < nreduce; i += 1) {
            const size_t idx = wi_in_sg + i * WARP_SIZE;
            if (idx < (size_t) nwarps) {
                tmp += s_sum[idx];
            }
        }
        tmp = sycl::reduce_over_group(sub_group, tmp, sycl::plus<float>());
    }

    const float mean = tmp / ncols;
    const float scale = sycl::rsqrt(mean + eps);

    if (contig) {
        const sycl::float4 * x4   = reinterpret_cast<const sycl::float4 *>(x);
        sycl::float4 *       d4   = reinterpret_cast<sycl::float4 *>(dst);
        sycl::half4 *        df16 = dual_f16 ? reinterpret_cast<sycl::half4 *>(dst_f16) : nullptr;
        const sycl::float4 * m4   = reinterpret_cast<const sycl::float4 *>(mul);
        const sycl::float4 * a4   = reinterpret_cast<const sycl::float4 *>(add);
        for (int i = tid; i < n4; i += block_size) {
            const sycl::float4 v = x4[i];
            sycl::float4 u;
            if constexpr (do_multiply && do_add) {
                const sycl::float4 m = m4[i];
                const sycl::float4 a = a4[i];
                u                    = scale * v * m + a;
            } else if constexpr (do_multiply) {
                const sycl::float4 m = m4[i];
                u                    = scale * v * m;
            } else {
                u = scale * v * scale_mul;
            }
            d4[i] = u;
            if constexpr (dual_f16) {
                df16[i] = u.template convert<sycl::half, sycl::rounding_mode::rte>();
            }
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            float u;
            if constexpr (do_multiply && do_add) {
                u = scale * x[col * src_stride_col] * mul[col] + add[col];
            } else if constexpr (do_multiply) {
                u = scale * x[col * src_stride_col] * mul[col];
            } else {
                // folded epilogue of a fused GGML_OP_SCALE consumer (qwen35 GDN l2 norms);
                // the explicit temporary keeps the float evaluation order identical to
                // running rms_norm and scale as two separate kernels
                const float v = scale * x[col * src_stride_col];
                u             = v * scale_mul;
            }
            dst[col * dst_stride_col] = u;
            if constexpr (dual_f16) {
                dst_f16[col * dst_stride_col] = sycl::half(u);
            }
        }
    }
}

template<int warp_size>
static void l2_norm_f32(const float * x, float * dst, const int ncols,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel,
    const int64_t src_stride_sample, const int64_t dst_stride_col, const int64_t dst_stride_row,
    const int64_t dst_stride_channel, const int64_t dst_stride_sample, const float eps,
    const sycl::nd_item<3>& item_ct1, float* s_sum, const int block_size) {

    const int row     = item_ct1.get_group(2);
    const int channel = item_ct1.get_group(1);
    const int sample  = item_ct1.get_group(0);
    const int tid     = item_ct1.get_local_id(2);

    x   += sample*src_stride_sample + channel*src_stride_channel + row*src_stride_row;
    dst += sample*dst_stride_sample + channel*dst_stride_channel + row*dst_stride_row;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col * src_stride_col];
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, warp_size>(tmp, s_sum, block_size);
    const float scale = sycl::rsqrt(sycl::fmax(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col * dst_stride_col] = scale * x[col * src_stride_col];
    }
}

static void norm_f32_sycl(const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const float eps, queue_ptr stream, int device) {

    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        /*
        DPCT1049:17: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<sycl::float2, 1> s_sum_acc_ct1(
                            sycl::range<1>(work_group_size / WARP_SIZE), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

static void group_norm_f32_sycl(const float* x, float* dst,
    const int num_groups, const float eps, const int group_size,
    const int ne_elements, queue_ptr stream, int device) {
    if (group_size < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            const float eps_ct4 = eps;
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, num_groups) * block_dims,
                    block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    group_norm_f32(
                        x, dst, group_size, ne_elements, eps_ct4, item_ct1,
                        nullptr, WARP_SIZE);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        /*
        DPCT1049:18: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */

        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE),
                cgh);

            const float eps_ct4 = eps;

            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, 1, num_groups) * block_dims,
                    block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    group_norm_f32(x, dst, group_size, ne_elements,
                        eps_ct4, item_ct1,
                        get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

static inline bool is_norm_layout_packed(
    int64_t ncols, int nrows, int nchannels, int nsamples,
    int64_t stride_col, int64_t stride_row, int64_t stride_channel, int64_t stride_sample) {
    if (stride_col != 1) {
        return false;
    }
    const int64_t total_rows = (int64_t) nrows * nchannels * nsamples;
    if (total_rows <= 1) {
        return true;
    }
    if (nrows > 1 && stride_row != ncols) {
        return false;
    }
    if (nchannels > 1 && stride_channel != (int64_t) nrows * ncols) {
        return false;
    }
    if (nsamples > 1 && stride_sample != (int64_t) nchannels * nrows * ncols) {
        return false;
    }
    return true;
}

template <int N_SG, typename SubGroup>
static __dpct_inline__ float wg_reduce_sum_sg16(
    const sycl::nd_item<1> & it, const SubGroup & sg, float * s_sum, float tmp) {
    tmp = sycl::reduce_over_group(sg, tmp, sycl::plus<float>());
    if constexpr (N_SG > 1) {
        const int sg_id = (int) sg.get_group_linear_id();
        const int lane  = (int) sg.get_local_linear_id();
        if (lane == 0) {
            s_sum[sg_id] = tmp;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            float acc = (lane < N_SG) ? s_sum[lane] : 0.0f;
            if constexpr (N_SG > 16) {
                acc += (lane + 16 < N_SG) ? s_sum[lane + 16] : 0.0f;
            }
            if constexpr (N_SG > 32) {
                acc += (lane + 32 < N_SG) ? s_sum[lane + 32] : 0.0f;
            }
            if constexpr (N_SG > 48) {
                acc += (lane + 48 < N_SG) ? s_sum[lane + 48] : 0.0f;
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
                s_sum[0] = acc;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        tmp = s_sum[0];
    }
    return tmp;
}

// register-cached wg=512 kernel for 1024 <= ncols <= 8192 (packed float4, optional residual add/dual f16)
template <int WG_SIZE, int MAX_K, bool DO_MUL, bool DO_ADD, bool ADD_AB, bool DUAL_F16>
static void opt_rms_norm_regcache(
    queue_ptr q,
    const float * x, const float * b, float * sum,
    const float * mul, const float * add,
    float * dst, sycl::half * dst_f16,
    int ncols, int64_t total_rows, float eps, float scale_mul) {
    static_assert(WG_SIZE % 16 == 0);
    static_assert(!ADD_AB || (!DO_ADD && DO_MUL));
    constexpr int N_SG = WG_SIZE / 16;
    static_assert(N_SG <= 64);
    const int n4 = ncols / 4;

    q->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum_acc(sycl::range<1>(N_SG), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) total_rows * WG_SIZE), sycl::range<1>(WG_SIZE)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                float *       s_sum = get_pointer(s_sum_acc);
                const int64_t row   = (int64_t) it.get_group(0);
                const int     tid   = (int) it.get_local_id(0);
                const auto    sg    = it.get_sub_group();

                const size_t         row_off = (size_t) row * ncols;
                const sycl::float4 * x4      = reinterpret_cast<const sycl::float4 *>(x + row_off);
                const sycl::float4 * b4      = ADD_AB ? reinterpret_cast<const sycl::float4 *>(b + row_off) : nullptr;

                sycl::float4 vx[MAX_K];
                float        tmp = 0.0f;
#pragma unroll
                for (int k = 0; k < MAX_K; ++k) {
                    const int i = tid + k * WG_SIZE;
                    if (i < n4) {
                        vx[k] = ADD_AB ? (x4[i] + b4[i]) : x4[i];
                        tmp += sycl::dot(vx[k], vx[k]);
                    }
                }

                tmp = wg_reduce_sum_sg16<N_SG>(it, sg, s_sum, tmp);

                const float          scale  = sycl::rsqrt(tmp / float(ncols) + eps);
                sycl::float4 *       s4     = ADD_AB ? reinterpret_cast<sycl::float4 *>(sum + row_off) : nullptr;
                sycl::float4 *       d4     = reinterpret_cast<sycl::float4 *>(dst + row_off);
                sycl::half4 *        df16   = DUAL_F16 ? reinterpret_cast<sycl::half4 *>(dst_f16 + row_off) : nullptr;
                const sycl::float4 * m4     = DO_MUL ? reinterpret_cast<const sycl::float4 *>(mul) : nullptr;
                const sycl::float4 * a4_add = DO_ADD ? reinterpret_cast<const sycl::float4 *>(add + row_off) : nullptr;

#pragma unroll
                for (int k = 0; k < MAX_K; ++k) {
                    const int i = tid + k * WG_SIZE;
                    if (i < n4) {
                        if constexpr (ADD_AB) {
                            s4[i] = vx[k];
                        }
                        sycl::float4 u = scale * vx[k];
                        if constexpr (DO_MUL) {
                            u *= m4[i];
                        } else if (scale_mul != 1.0f) {
                            u *= scale_mul;
                        }
                        if constexpr (DO_ADD) {
                            u += a4_add[i];
                        }
                        d4[i] = u;
                        if constexpr (DUAL_F16) {
                            df16[i] = u.template convert<sycl::half, sycl::rounding_mode::rte>();
                        }
                    }
                }
            });
    });
}

template <bool DO_MUL, bool DO_ADD, bool ADD_AB, bool DUAL_F16>
static void dispatch_opt_rms_norm_regcache(
    queue_ptr q,
    const float * x, const float * b, float * sum,
    const float * mul, const float * add,
    float * dst, sycl::half * dst_f16,
    int ncols, int64_t total_rows, float eps, float scale_mul) {
    const int n4 = ncols / 4;
    if (n4 <= 512) {
        opt_rms_norm_regcache<512, 1, DO_MUL, DO_ADD, ADD_AB, DUAL_F16>(
            q, x, b, sum, mul, add, dst, dst_f16, ncols, total_rows, eps, scale_mul);
    } else if (n4 <= 1024) {
        opt_rms_norm_regcache<512, 2, DO_MUL, DO_ADD, ADD_AB, DUAL_F16>(
            q, x, b, sum, mul, add, dst, dst_f16, ncols, total_rows, eps, scale_mul);
    } else if (n4 <= 1536) {
        opt_rms_norm_regcache<512, 3, DO_MUL, DO_ADD, ADD_AB, DUAL_F16>(
            q, x, b, sum, mul, add, dst, dst_f16, ncols, total_rows, eps, scale_mul);
    } else {
        opt_rms_norm_regcache<512, 4, DO_MUL, DO_ADD, ADD_AB, DUAL_F16>(
            q, x, b, sum, mul, add, dst, dst_f16, ncols, total_rows, eps, scale_mul);
    }
}

// packed multi-row sg16 kernel for head norms (ncols < 1024, ncols % 4 == 0)
template <int ROWS_PER_WG, int MAX_K, bool DO_MUL, int NCOLS_STATIC = 0>
static void opt_rms_norm_head_sg16(
    queue_ptr q, const float * x, const float * mul, float * dst,
    int ncols, int64_t total_rows, float eps, float scale_mul) {
    constexpr int WG_SIZE = ROWS_PER_WG * 16;
    const size_t  n_wg    = ceil_div((size_t) total_rows, (size_t) ROWS_PER_WG);
    const int     c       = (NCOLS_STATIC > 0) ? NCOLS_STATIC : ncols;
    const int     n4      = c / 4;

    q->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_wg * WG_SIZE), sycl::range<1>(WG_SIZE)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto    sg    = it.get_sub_group();
            const int64_t r_idx = (int64_t) it.get_group(0) * ROWS_PER_WG + (int64_t) sg.get_group_linear_id();
            if (r_idx >= total_rows) {
                return;
            }
            const int lane = (int) sg.get_local_linear_id();

            const size_t         row_off = (size_t) r_idx * c;
            const sycl::float4 * x4      = reinterpret_cast<const sycl::float4 *>(x + row_off);
            const sycl::float4 * m4      = DO_MUL ? reinterpret_cast<const sycl::float4 *>(mul) : nullptr;
            sycl::float4 *       d4      = reinterpret_cast<sycl::float4 *>(dst + row_off);

            sycl::float4 vx[MAX_K];
            float        tmp = 0.0f;
#pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                const int i = lane + k * 16;
                if constexpr (NCOLS_STATIC > 0 && NCOLS_STATIC == MAX_K * 64) {
                    vx[k] = x4[i];
                    tmp += sycl::dot(vx[k], vx[k]);
                } else if (i < n4) {
                    vx[k] = x4[i];
                    tmp += sycl::dot(vx[k], vx[k]);
                }
            }
            const float sum_sq = sycl::reduce_over_group(sg, tmp, sycl::plus<float>());
            const float scale  = sycl::rsqrt(sum_sq / float(c) + eps);

#pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                const int i = lane + k * 16;
                if constexpr (NCOLS_STATIC > 0 && NCOLS_STATIC == MAX_K * 64) {
                    sycl::float4 u = scale * vx[k];
                    if constexpr (DO_MUL) {
                        u *= m4[i];
                    } else if (scale_mul != 1.0f) {
                        u *= scale_mul;
                    }
                    d4[i] = u;
                } else if (i < n4) {
                    sycl::float4 u = scale * vx[k];
                    if constexpr (DO_MUL) {
                        u *= m4[i];
                    } else if (scale_mul != 1.0f) {
                        u *= scale_mul;
                    }
                    d4[i] = u;
                }
            }
        });
}

template <bool DO_MUL>
static void dispatch_opt_rms_norm_head_sg16(
    queue_ptr q, const float * x, const float * mul, float * dst,
    int ncols, int64_t total_rows, float eps, float scale_mul) {
    if (ncols == 64) {
        opt_rms_norm_head_sg16<8, 1, DO_MUL, 64>(q, x, mul, dst, ncols, total_rows, eps, scale_mul);
    } else if (ncols == 128) {
        opt_rms_norm_head_sg16<8, 2, DO_MUL, 128>(q, x, mul, dst, ncols, total_rows, eps, scale_mul);
    } else if (ncols == 256) {
        opt_rms_norm_head_sg16<4, 4, DO_MUL, 256>(q, x, mul, dst, ncols, total_rows, eps, scale_mul);
    } else if (ncols == 512) {
        opt_rms_norm_head_sg16<8, 8, DO_MUL, 512>(q, x, mul, dst, ncols, total_rows, eps, scale_mul);
    } else if (ncols <= 256) {
        opt_rms_norm_head_sg16<4, 4, DO_MUL, 0>(q, x, mul, dst, ncols, total_rows, eps, scale_mul);
    } else if (ncols <= 512) {
        opt_rms_norm_head_sg16<4, 8, DO_MUL, 0>(q, x, mul, dst, ncols, total_rows, eps, scale_mul);
    } else {
        opt_rms_norm_head_sg16<4, 16, DO_MUL, 0>(q, x, mul, dst, ncols, total_rows, eps, scale_mul);
    }
}

// fused decode kernel: (optional residual add) + rms_norm_mul -> dst_f32 + reordered q8_1_soa
template <int WG_SIZE, int MAX_BLKS, bool ADD_AB>
static void opt_fused_rms_norm_mul_q8_1(
    queue_ptr q,
    const float * x, const float * b, float * sum_out,
    const float * mul, float * dst, void * vy,
    int ncols, int nrows, int kx_padded, float eps) {
    static_assert(WG_SIZE % 16 == 0);
    static_assert(sizeof(block_q8_1) == 36);
    constexpr int N_SG         = WG_SIZE / 16;
    static_assert(N_SG <= 64);
    const int    n_qblks      = ncols / QK8_1;
    const size_t row_q_stride = (size_t) (kx_padded / QK8_1) * sizeof(block_q8_1);

    q->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum_acc(sycl::range<1>(N_SG), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) nrows * WG_SIZE), sycl::range<1>(WG_SIZE)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                float *    s_sum = get_pointer(s_sum_acc);
                const int  row   = (int) it.get_group(0);
                const auto sg    = it.get_sub_group();
                const int  sg_id = (int) sg.get_group_linear_id();
                const int  lane  = (int) sg.get_local_linear_id();

                const size_t  row_off = (size_t) row * ncols;
                const float * xr      = x + row_off;
                const float * br      = ADD_AB ? (b + row_off) : nullptr;
                sycl::float2  vx[MAX_BLKS];
                float         tmp = 0.0f;
#pragma unroll
                for (int k = 0; k < MAX_BLKS; ++k) {
                    const int blk = sg_id + k * N_SG;
                    if (blk < n_qblks) {
                        const int          off = blk * QK8_1 + 2 * lane;
                        const sycl::float2 va  = *reinterpret_cast<const sycl::float2 *>(xr + off);
                        const sycl::float2 v   = ADD_AB ? (va + *reinterpret_cast<const sycl::float2 *>(br + off)) : va;
                        vx[k] = v;
                        tmp += v.x() * v.x() + v.y() * v.y();
                    }
                }

                tmp = wg_reduce_sum_sg16<N_SG>(it, sg, s_sum, tmp);

                const float scale = sycl::rsqrt(tmp / float(ncols) + eps);
                float *     sr    = ADD_AB ? (sum_out + row_off) : nullptr;
                float *     dr    = dst + row_off;
                char *      q_row = (char *) vy + (size_t) row * row_q_stride;

#pragma unroll
                for (int k = 0; k < MAX_BLKS; ++k) {
                    const int blk = sg_id + k * N_SG;
                    if (blk < n_qblks) {
                        const int off = blk * QK8_1 + 2 * lane;
                        if constexpr (ADD_AB) {
                            *reinterpret_cast<sycl::float2 *>(sr + off) = vx[k];
                        }
                        const sycl::float2 m2 = *reinterpret_cast<const sycl::float2 *>(mul + off);
                        const sycl::float2 u  = scale * vx[k] * m2;
                        *reinterpret_cast<sycl::float2 *>(dr + off) = u;

                        float sum  = u.x() + u.y();
                        float amax = sycl::fmax(sycl::fabs(u.x()), sycl::fabs(u.y()));
                        sum        = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                        amax       = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                        const float d_div = (amax == 0.0f) ? 1.0f : (amax / 127.0f);
                        const float d_out = (amax == 0.0f) ? 0.0f : d_div;

                        sycl::vec<int8_t, 2> qvals;
                        qvals[0] = (int8_t) sycl::round(u.x() / d_div);
                        qvals[1] = (int8_t) sycl::round(u.y() / d_div);
                        *reinterpret_cast<sycl::vec<int8_t, 2> *>(q_row + QK8_1 * blk + 2 * lane) = qvals;
                        if (lane == 0) {
                            *reinterpret_cast<sycl::half2 *>(q_row + ncols + blk * sizeof(sycl::half2)) =
                                sycl::half2(sycl::half(d_out), sycl::half(sum));
                        }
                    }
                }
            });
    });
}

template <bool ADD_AB>
static void dispatch_opt_fused_rms_norm_mul_q8_1(
    queue_ptr q,
    const float * x, const float * b, float * sum_out,
    const float * mul, float * dst, void * vy,
    int ncols, int nrows, int kx_padded, float eps) {
    const int n_qblks = ncols / QK8_1;
    if (n_qblks <= 32) {
        opt_fused_rms_norm_mul_q8_1<512, 1, ADD_AB>(q, x, b, sum_out, mul, dst, vy, ncols, nrows, kx_padded, eps);
    } else if (n_qblks <= 64) {
        opt_fused_rms_norm_mul_q8_1<512, 2, ADD_AB>(q, x, b, sum_out, mul, dst, vy, ncols, nrows, kx_padded, eps);
    } else if (n_qblks <= 128) {
        opt_fused_rms_norm_mul_q8_1<512, 4, ADD_AB>(q, x, b, sum_out, mul, dst, vy, ncols, nrows, kx_padded, eps);
    } else if (n_qblks <= 192) {
        opt_fused_rms_norm_mul_q8_1<512, 6, ADD_AB>(q, x, b, sum_out, mul, dst, vy, ncols, nrows, kx_padded, eps);
    } else {
        opt_fused_rms_norm_mul_q8_1<512, 8, ADD_AB>(q, x, b, sum_out, mul, dst, vy, ncols, nrows, kx_padded, eps);
    }
}

template <bool do_multiply = false, bool do_add = false, bool dual_f16 = false>
static void rms_norm_launch(
    const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, queue_ptr stream, int device,
    const float * mul = nullptr, const int64_t mul_stride_row = 0, const int64_t mul_stride_channel = 0,
    const int64_t mul_stride_sample = 0, const int mul_nrows = 0, const int mul_nchannels = 0, const int mul_nsamples = 0,
    const float * add = nullptr, const int64_t add_stride_row = 0, const int64_t add_stride_channel = 0,
    const int64_t add_stride_sample = 0, const int add_nrows = 0, const int add_nchannels = 0, const int add_nsamples = 0,
    const float scale_mul = 1.0f, sycl::half * dst_f16 = nullptr) {
    const int64_t total_rows = (int64_t) nrows * nchannels * nsamples;
    if (ncols <= 0 || total_rows <= 0) {
        return;
    }

    const int  max_wg = ggml_sycl_info().max_work_group_sizes[device];
    const bool packed = is_norm_layout_packed(ncols, nrows, nchannels, nsamples,
                            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample) &&
                        is_norm_layout_packed(ncols, nrows, nchannels, nsamples,
                            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample) &&
                        (uintptr_t) x % 16 == 0 && (uintptr_t) dst % 16 == 0 && (ncols % 4) == 0;
    bool packed_args = packed;
    if constexpr (do_multiply) {
        packed_args = packed_args && mul_nrows == 1 && mul_nchannels == 1 && mul_nsamples == 1 &&
                      (uintptr_t) mul % 16 == 0;
    }
    if constexpr (do_add) {
        packed_args = packed_args && add_nrows == nrows && add_nchannels == nchannels && add_nsamples == nsamples &&
                      is_norm_layout_packed(ncols, nrows, nchannels, nsamples,
                          1, add_stride_row, add_stride_channel, add_stride_sample) &&
                      (uintptr_t) add % 16 == 0;
    }
    if constexpr (dual_f16) {
        packed_args = packed_args && dst_f16 != nullptr && (uintptr_t) dst_f16 % 16 == 0;
    }

    if constexpr (!do_add && !dual_f16) {
        if (WARP_SIZE == 16 && max_wg >= 128 && packed_args && ncols < 1024 && total_rows >= 4) {
            dispatch_opt_rms_norm_head_sg16<do_multiply>(
                stream, x, mul, dst, ncols, total_rows, eps, scale_mul);
            return;
        }
    }

    if (WARP_SIZE == 16 && max_wg >= 512 && packed_args && ncols >= 1024 && ncols <= 8192) {
        dispatch_opt_rms_norm_regcache<do_multiply, do_add, false, dual_f16>(
            stream, x, nullptr, nullptr, mul, add, dst, dst_f16, ncols, total_rows, eps, scale_mul);
        return;
    }

    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32<do_multiply, do_add, dual_f16>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
                        scale_mul, dst_f16);
                });
        });
    } else {
        const int work_group_size = (WARP_SIZE == 16 && max_wg >= 512) ? 512 : max_wg;
        assert(work_group_size % WARP_SIZE == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32<do_multiply, do_add, dual_f16>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
                        scale_mul, dst_f16);
                });
        });
    }
}

static void rms_norm_f32_sycl(const float* x, float* dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, queue_ptr stream, int device) {
    rms_norm_launch<false, false, false>(x, dst, ncols, nrows, nchannels, nsamples,
        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
        eps, stream, device);
}

static void rms_norm_scale_f32_sycl(const float* x, float* dst, const int ncols, const int nrows,
    const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const float scale_mul, queue_ptr stream, int device) {
    rms_norm_launch<false, false, false>(x, dst, ncols, nrows, nchannels, nsamples,
        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
        eps, stream, device,
        nullptr, 0, 0, 0, 0, 0, 0,
        nullptr, 0, 0, 0, 0, 0, 0,
        scale_mul);
}

static void rms_norm_mul_f32_sycl(const float* x, const float* mul, float* dst, const int ncols, const int nrows,
        const int nchannels, const int nsamples,
        const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
        const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const float eps, queue_ptr stream, int device, sycl::half* dst_f16 = nullptr) {
    if (dst_f16 != nullptr) {
        rms_norm_launch<true, false, true>(x, dst, ncols, nrows, nchannels, nsamples,
            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
            eps, stream, device,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
            nullptr, 0, 0, 0, 0, 0, 0,
            1.0f, dst_f16);
    } else {
        rms_norm_launch<true, false, false>(x, dst, ncols, nrows, nchannels, nsamples,
            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
            eps, stream, device,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples);
    }
}

static void rms_norm_mul_add_f32_sycl(const float* x, const float* mul, const float* add, float* dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
        const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const int add_nrows, const int add_nchannels, const int add_nsamples,
        const float eps, queue_ptr stream, int device, sycl::half* dst_f16 = nullptr) {
    if (dst_f16 != nullptr) {
        rms_norm_launch<true, true, true>(x, dst, ncols, nrows, nchannels, nsamples,
            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
            eps, stream, device,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
            add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
            1.0f, dst_f16);
    } else {
        rms_norm_launch<true, true, false>(x, dst, ncols, nrows, nchannels, nsamples,
            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
            eps, stream, device,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
            add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples);
    }
}

template<int warp_size>
static void l2_norm_f32_sycl(const float *   x,
                             float *         dst,
                             const int       ncols,
                             const int       nrows,
                             const int       nchannels,
                             const int       nsamples,
                             const int64_t   src_stride_col,
                             const int64_t   src_stride_row,
                             const int64_t   src_stride_channel,
                             const int64_t   src_stride_sample,
                             const int64_t   dst_stride_col,
                             const int64_t   dst_stride_row,
                             const int64_t   dst_stride_channel,
                             const int64_t   dst_stride_sample,
                             const float     eps,
                             queue_ptr       stream,
                             int             device) {
    const dpct::dim3 blocks_num(nrows, nchannels, nsamples);

    if (ncols < 1024) {
        const dpct::dim3 block_dims(warp_size, 1, 1);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(blocks_num * block_dims,
                    block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(warp_size)]] {
                    l2_norm_f32<warp_size>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1,
                        nullptr, warp_size);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (warp_size * warp_size) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        int lsm_size =  block_dims[2] > warp_size ? work_group_size / warp_size * sizeof(float): 0;
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(lsm_size),
                cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(blocks_num * block_dims,
                    block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(warp_size)]] {
                    l2_norm_f32<warp_size>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

// Batched L2 norm: N independent same-shape F32 tensors in one launch; the tensor
// index is folded into grid dim0 and each row's reduction is identical to the
// single-tensor kernel, so the result is bit-exact.
struct l2_batch_ptrs {
    const float * src[GGML_SYCL_L2_BATCH_MAX];
    float *       dst[GGML_SYCL_L2_BATCH_MAX];
};

// One stride set shared by the whole batch: the caller only groups tensors whose nb[]
// all match, so per-tensor state stays two pointers.
struct l2_batch_strides {
    int     ne1, ne2;
    int64_t ss0, ss1, ss2, ss3;
    int64_t ds0, ds1, ds2, ds3;
};

template <int warp_size>
static void l2_norm_f32_batch(l2_batch_ptrs p, l2_batch_strides st, const int ncols, const float eps,
                              const sycl::nd_item<3> & item_ct1) {
    const int t   = item_ct1.get_group(0);  // tensor index
    const int r   = item_ct1.get_group(2);  // flattened row over ne1*ne2*ne3
    const int tid = item_ct1.get_local_id(2);

    const int i1 = r % st.ne1;
    const int i2 = (r / st.ne1) % st.ne2;
    const int i3 = r / (st.ne1 * st.ne2);

    const float * x   = p.src[t] + i3 * st.ss3 + i2 * st.ss2 + i1 * st.ss1;
    float *       dst = p.dst[t] + i3 * st.ds3 + i2 * st.ds2 + i1 * st.ds1;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += warp_size) {
        const float xi = x[col * st.ss0];
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, warp_size>(tmp, (float *) nullptr, warp_size);
    const float scale = sycl::rsqrt(sycl::fmax(tmp, eps * eps));
    for (int col = tid; col < ncols; col += warp_size) {
        dst[col * st.ds0] = scale * x[col * st.ss0];
    }
}

template <int warp_size>
static void l2_norm_f32_batch_sycl(l2_batch_ptrs p, l2_batch_strides st, const int n_tensors,
                                   const int ncols, const int nrows_total, const float eps,
                                   queue_ptr stream) {
    const dpct::dim3 blocks_num(nrows_total, 1, n_tensors);
    const dpct::dim3 block_dims(warp_size, 1, 1);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(blocks_num * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(warp_size)]] {
                l2_norm_f32_batch<warp_size>(p, st, ncols, eps, item_ct1);
            });
    });
}

void ggml_sycl_op_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(dst->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(nb0 % tdst == 0 && nb1 % tdst == 0 && nb2 % tdst == 0 && nb3 % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = nb0 / tdst;
    const int64_t ds1 = nb1 / tdst;
    const int64_t ds2 = nb2 / tdst;
    const int64_t ds3 = nb3 / tdst;

    norm_f32_sycl(src0_dd, dst_dd, ne00, ne01, ne02, ne03,
        ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, main_stream, ctx.device);
}

void ggml_sycl_op_group_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst) {

    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    int group_size = dst->src[0]->ne[0] * dst->src[0]->ne[1] * ((dst->src[0]->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_sycl(src0_dd, dst_dd, num_groups, eps, group_size, dst->src[0]->ne[0] * dst->src[0]->ne[1] * dst->src[0]->ne[2], main_stream, ctx.device);
}

void ggml_sycl_op_rms_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(dst->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(nb0 % tdst == 0 && nb1 % tdst == 0 && nb2 % tdst == 0 && nb3 % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = nb0 / tdst;
    const int64_t ds1 = nb1 / tdst;
    const int64_t ds2 = nb2 / tdst;
    const int64_t ds3 = nb3 / tdst;
    rms_norm_f32_sycl(src0_dd, dst_dd, ne00, ne01, ne02, ne03,
        ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, main_stream, ctx.device);
}

// Fused rms_norm + scale (the qwen35 GDN l2-norm pair build_gdn_l2_norm emits):
// the scale factor is a host scalar in the GGML_OP_SCALE node's op_params, so
// unlike the mul variants there is no second device tensor to wire up.
void ggml_sycl_op_rms_norm_scale_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                       ggml_tensor * scale_tensor) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    float *       dst_dd  = static_cast<float *>(scale_tensor->data);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    float scale_mul;
    memcpy(&scale_mul, scale_tensor->op_params, sizeof(float));
    GGML_ASSERT(scale_mul >= 0.0f);

    GGML_TENSOR_UNARY_OP_LOCALS
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(scale_tensor->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(scale_tensor->nb[0] % tdst == 0 && scale_tensor->nb[1] % tdst == 0 &&
                scale_tensor->nb[2] % tdst == 0 && scale_tensor->nb[3] % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = scale_tensor->nb[0] / tdst;
    const int64_t ds1 = scale_tensor->nb[1] / tdst;
    const int64_t ds2 = scale_tensor->nb[2] / tdst;
    const int64_t ds3 = scale_tensor->nb[3] / tdst;
    rms_norm_scale_f32_sycl(src0_dd, dst_dd, ne00, ne01, ne02, ne03,
        ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, scale_mul, main_stream, ctx.device);
}

void ggml_sycl_op_rms_norm_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = dst->src[0];
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_dd = static_cast<const float *>(rms_norm_src->data);
    const float *       mul_dd  = nullptr;
    const ggml_tensor * mul_src = nullptr;
    if (mul_tensor->src[0] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[1]->data);
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[0]->data);
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }
    float * dst_dd = static_cast<float *>(mul_tensor->data);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s00 = rms_norm_src->nb[0] / ts0;
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t tdst = ggml_type_size(mul_tensor->type);
    GGML_ASSERT(mul_tensor->nb[0] == tdst);
    const int64_t d00 = mul_tensor->nb[0] / tdst;
    const int64_t d01 = mul_tensor->nb[1] / tdst;
    const int64_t d02 = mul_tensor->nb[2] / tdst;
    const int64_t d03 = mul_tensor->nb[3] / tdst;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t n_elems = (size_t) ne00 * (size_t) ne01 * (size_t) ne02 * (size_t) ne03;
    const bool packed_norm =
        ggml_are_same_shape(rms_norm_src, mul_tensor) &&
        mul_nrows == 1 && mul_nchannels == 1 && mul_nsamples == 1 &&
        is_norm_layout_packed(ne00, ne01, ne02, ne03, s00, s01, s02, s03) &&
        is_norm_layout_packed(ne00, ne01, ne02, ne03, d00, d01, d02, d03) &&
        (uintptr_t) src0_dd % 16 == 0 && (uintptr_t) mul_dd % 16 == 0 && (uintptr_t) dst_dd % 16 == 0;

    if (packed_norm && ne02 == 1 && ne03 == 1 && ne00 >= 1024 && ne00 <= 8192 && (ne00 % QK8_1) == 0 &&
        WARP_SIZE == 16 && ggml_sycl_info().max_work_group_sizes[ctx.device] >= 512) {
        int64_t kx_padded = 0;
        void *  q8_1_ptr  = ctx.try_claim_pending_src1_q8_1(mul_tensor, ne00, ne01, &kx_padded);
        if (q8_1_ptr != nullptr && (uintptr_t) q8_1_ptr % 16 == 0) {
            dispatch_opt_fused_rms_norm_mul_q8_1<false>(
                main_stream, src0_dd, nullptr, nullptr, mul_dd, dst_dd, q8_1_ptr,
                (int) ne00, (int) ne01, (int) kx_padded, eps);
            ctx.mark_pending_src1_q8_1_populated(mul_tensor, ne00, ne01, kx_padded);
            return;
        }
    }

    if (packed_norm && ne00 >= 1024 && (ne00 % 4) == 0) {
        sycl::half * dst_f16 = ctx.try_claim_pending_src1_f16(mul_tensor, n_elems);
        if (dst_f16 != nullptr && (uintptr_t) dst_f16 % 16 == 0) {
            rms_norm_mul_f32_sycl(src0_dd, mul_dd, dst_dd, ne00, ne01, ne02, ne03,
                s00, s01, s02, s03, d00, d01, d02, d03,
                mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples, eps, main_stream, ctx.device, dst_f16);
            ctx.mark_pending_src1_f16_populated(mul_tensor, n_elems);
            return;
        }
    }

    rms_norm_mul_f32_sycl(src0_dd, mul_dd, dst_dd, ne00, ne01, ne02, ne03,
        s00, s01, s02, s03, d00, d01, d02, d03,
        mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples, eps, main_stream, ctx.device);
}

void ggml_sycl_op_rms_norm_fused_add(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                     ggml_tensor * mul_tensor, ggml_tensor * add_tensor) {
    const ggml_tensor * rms_norm_src = dst->src[0];
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_dd = static_cast<const float *>(rms_norm_src->data);
    const float *       mul_dd  = nullptr;
    const ggml_tensor * mul_src = nullptr;
    if (mul_tensor->src[0] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[1]->data);
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[0]->data);
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_dd  = nullptr;
    const ggml_tensor * add_src = nullptr;
    if (add_tensor->src[0] == mul_tensor) {
        add_dd  = static_cast<const float *>(add_tensor->src[1]->data);
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_dd  = static_cast<const float *>(add_tensor->src[0]->data);
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_dd = static_cast<float *>(add_tensor->data);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s00 = rms_norm_src->nb[0] / ts0;
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t tdst = ggml_type_size(add_tensor->type);
    GGML_ASSERT(add_tensor->nb[0] == tdst);
    const int64_t d00 = add_tensor->nb[0] / tdst;
    const int64_t d01 = add_tensor->nb[1] / tdst;
    const int64_t d02 = add_tensor->nb[2] / tdst;
    const int64_t d03 = add_tensor->nb[3] / tdst;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    const size_t n_elems = (size_t) ne00 * (size_t) ne01 * (size_t) ne02 * (size_t) ne03;
    if (ggml_are_same_shape(rms_norm_src, add_tensor) && ne00 >= 1024 && (ne00 % 4) == 0 &&
        mul_nrows == 1 && mul_nchannels == 1 && mul_nsamples == 1 &&
        add_nrows == ne01 && add_nchannels == ne02 && add_nsamples == ne03 &&
        is_norm_layout_packed(ne00, ne01, ne02, ne03, s00, s01, s02, s03) &&
        is_norm_layout_packed(ne00, ne01, ne02, ne03, d00, d01, d02, d03) &&
        is_norm_layout_packed(ne00, ne01, ne02, ne03, 1, add_s01, add_s02, add_s03) &&
        (uintptr_t) src0_dd % 16 == 0 && (uintptr_t) mul_dd % 16 == 0 &&
        (uintptr_t) add_dd % 16 == 0 && (uintptr_t) dst_dd % 16 == 0) {
        sycl::half * dst_f16 = ctx.try_claim_pending_src1_f16(add_tensor, n_elems);
        if (dst_f16 != nullptr && (uintptr_t) dst_f16 % 16 == 0) {
            rms_norm_mul_add_f32_sycl(src0_dd, mul_dd, add_dd, dst_dd, ne00, ne01, ne02, ne03,
                s00, s01, s02, s03, d00, d01, d02, d03,
                mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples,
                add_s01, add_s02, add_s03, add_nrows, add_nchannels, add_nsamples, eps, main_stream, ctx.device, dst_f16);
            ctx.mark_pending_src1_f16_populated(add_tensor, n_elems);
            return;
        }
    }

    rms_norm_mul_add_f32_sycl(src0_dd, mul_dd, add_dd, dst_dd, ne00, ne01, ne02, ne03,
        s00, s01, s02, s03, d00, d01, d02, d03,
        mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples,
        add_s01, add_s02, add_s03, add_nrows, add_nchannels, add_nsamples, eps, main_stream, ctx.device);
}

// ADD(a, b) -> RMS_NORM -> MUL(w) in one launch. The sum (read by a later residual add) and
// normed * w are written after a barrier, as mul->data may alias a.
static void add_rms_norm_mul_f32(const float *            a,
                                 const float *            b,
                                 float *                  sum,
                                 const float *            mul,
                                 float *                  dst,
                                 const int                ncols,
                                 const float              eps,
                                 const sycl::nd_item<3> & item_ct1,
                                 float *                  s_sum,
                                 const int                block_size) {
    const int    row = item_ct1.get_group(2);
    const size_t off = (size_t) row * ncols;
    const int    tid = item_ct1.get_local_id(2);
    const int    n4  = ncols / 4;

    const sycl::float4 * a4 = reinterpret_cast<const sycl::float4 *>(a + off);
    const sycl::float4 * b4 = reinterpret_cast<const sycl::float4 *>(b + off);

    sycl::float4 v[2];
    float        tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * block_size;
        if (i < n4) {
            const sycl::float4 va = a4[i];
            const sycl::float4 vb = b4[i];
            v[k]                  = va + vb;
            tmp += sycl::dot(v[k], v[k]);
        }
    }

    const int nwarps = block_size / WARP_SIZE;
    tmp              = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {
        const auto sub_group = item_ct1.get_sub_group();
        if (sub_group.get_local_linear_id() == 0) {
            s_sum[sub_group.get_group_linear_id()] = tmp;
        }
        item_ct1.barrier(sycl::access::fence_space::local_space);
        const size_t nreduce = ceil_div(nwarps, WARP_SIZE);
        tmp                  = 0.0f;
        for (size_t i = 0; i < nreduce; i += 1) {
            tmp += s_sum[sub_group.get_local_linear_id() + i * WARP_SIZE];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    const float mean  = tmp / ncols;
    const float scale = sycl::rsqrt(mean + eps);

    sycl::float4 *       s4 = reinterpret_cast<sycl::float4 *>(sum + off);
    sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dst + off);
    const sycl::float4 * m4 = reinterpret_cast<const sycl::float4 *>(mul);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * block_size;
        if (i < n4) {
            const sycl::float4 m = m4[i];
            const sycl::float4 u = scale * v[k] * m;
            s4[i]                = v[k];
            d4[i]                = u;
        }
    }
}

static void add_rms_norm_mul_f32_sycl(const float * a,
                                      const float * b,
                                      float *       sum,
                                      const float * mul,
                                      float *       dst,
                                      const int     ncols,
                                      const int     nrows,
                                      const float   eps,
                                      queue_ptr     stream,
                                      int           device) {
    const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
    GGML_ASSERT(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
    const sycl::range<3> global_dims(1, 1, nrows);
    const sycl::range<3> block_dims(1, 1, work_group_size);
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(work_group_size / WARP_SIZE), cgh);
        cgh.parallel_for(sycl::nd_range<3>(global_dims * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             add_rms_norm_mul_f32(a, b, sum, mul, dst, ncols, eps, item_ct1, get_pointer(s_sum),
                                                  work_group_size);
                         });
    });
}

bool ggml_sycl_op_add_rms_norm_fused(ggml_backend_sycl_context & ctx,
                                     ggml_tensor *               add,
                                     ggml_tensor *               rms,
                                     ggml_tensor *               mul) {
    ggml_tensor * a      = add->src[0];
    ggml_tensor * b      = add->src[1];
    ggml_tensor * w      = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t ncols  = add->ne[0];
    const int64_t nrows  = add->ne[1];
    const int     max_wg = ggml_sycl_info().max_work_group_sizes[ctx.device];
    const bool    use_opt_sg16 = WARP_SIZE == 16 && max_wg >= 512 && ncols <= 8192;
    // whole rows of float4, at most two per work-item (or register-cached sg16), from 16-byte aligned contiguous tensors
    if (add->ne[2] != 1 || add->ne[3] != 1 || ncols < 1024 || ncols % 4 != 0 ||
        (!use_opt_sg16 && ncols > 8 * (int64_t) max_wg) ||
        w->ne[0] != ncols || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    for (const ggml_tensor * t : { a, b, add, mul, w }) {
        if (!ggml_is_contiguous(t) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return false;
    }

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * a_dd   = (const float *) a->data;
    const float * b_dd   = (const float *) b->data;
    float *       add_dd = (float *) add->data;
    const float * w_dd   = (const float *) w->data;
    float *       mul_dd = (float *) mul->data;

    if (use_opt_sg16) {
        if ((ncols % QK8_1) == 0) {
            int64_t kx_padded = 0;
            void *  q8_1_ptr  = ctx.try_claim_pending_src1_q8_1(mul, ncols, nrows, &kx_padded);
            if (q8_1_ptr != nullptr && (uintptr_t) q8_1_ptr % 16 == 0) {
                dispatch_opt_fused_rms_norm_mul_q8_1<true>(
                    main_stream, a_dd, b_dd, add_dd, w_dd, mul_dd, q8_1_ptr,
                    (int) ncols, (int) nrows, (int) kx_padded, eps);
                ctx.mark_pending_src1_q8_1_populated(mul, ncols, nrows, kx_padded);
                return true;
            }
        }
        const size_t n_elems = (size_t) ncols * (size_t) nrows;
        sycl::half * dst_f16 = ctx.try_claim_pending_src1_f16(mul, n_elems);
        if (dst_f16 != nullptr && (uintptr_t) dst_f16 % 16 == 0) {
            dispatch_opt_rms_norm_regcache<true, false, true, true>(
                main_stream, a_dd, b_dd, add_dd, w_dd, nullptr, mul_dd, dst_f16,
                (int) ncols, nrows, eps, 1.0f);
            ctx.mark_pending_src1_f16_populated(mul, n_elems);
            return true;
        }
        dispatch_opt_rms_norm_regcache<true, false, true, false>(
            main_stream, a_dd, b_dd, add_dd, w_dd, nullptr, mul_dd, nullptr,
            (int) ncols, nrows, eps, 1.0f);
        return true;
    }

    add_rms_norm_mul_f32_sycl(a_dd, b_dd, add_dd, w_dd, mul_dd, (int) ncols, (int) nrows, eps,
                              main_stream, ctx.device);
    return true;
}

void ggml_sycl_op_rms_norm_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);

    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32); // dz
    GGML_ASSERT(dst->src[1]->type == GGML_TYPE_F32); // x
    GGML_ASSERT(dst->type         == GGML_TYPE_F32);

    float eps = 1e-5f;
    std::memcpy(&eps, dst->op_params, sizeof(float));
    if (!(eps > 0.0f) || !std::isfinite(eps)) eps = 1e-5f;

    const float * g_base  = static_cast<const float *>(dst->src[0]->data); // dz
    const float * x_base  = static_cast<const float *>(dst->src[1]->data); // x
          float * dx_base = static_cast<      float *>(dst->data);

    const int64_t D  = dst->ne[0];
    const int64_t n1 = dst->ne[1], n2 = dst->ne[2], n3 = dst->ne[3]; (void) n3;
    const int64_t N  = ggml_nrows(dst);
    if (D == 0 || N == 0) return;

    const ggml_tensor *G = dst->src[0];
    const ggml_tensor *X = dst->src[1];
    const int ts = (int) ggml_type_size(X->type);
    GGML_ASSERT((size_t) X->nb[0]   == (size_t) ts);
    GGML_ASSERT((size_t) G->nb[0]   == (size_t) ts);
    GGML_ASSERT((size_t) dst->nb[0] == (size_t) ts);

    const int64_t xs1 = X->nb[1] / ts, xs2 = X->nb[2] / ts, xs3 = X->nb[3] / ts;
    const int64_t gs1 = G->nb[1] / ts, gs2 = G->nb[2] / ts, gs3 = G->nb[3] / ts;
    const int64_t ds1 = dst->nb[1] / ts, ds2 = dst->nb[2] / ts, ds3 = dst->nb[3] / ts;

    dpct::queue_ptr q = ctx.stream();

    // work-group size: multiple of WARP_SIZE, capped by device and 256, and not larger than D
    const int device_max_wg = ggml_sycl_info().max_work_group_sizes[ctx.device];
    auto roundup = [](int v, int m) { return ((v + m - 1) / m) * m; };
    int wg_cap = 256;
    if (device_max_wg > 0) wg_cap = std::min(wg_cap, device_max_wg);
    int WG = std::max(WARP_SIZE, std::min(roundup((int)std::min<int64_t>(D, wg_cap), WARP_SIZE), wg_cap));

    // FP32 path: per-thread compensated accumulation + hierarchical reduction
    q->submit([&](sycl::handler &cgh) {
        const int nwarps_loc = std::max(1, WG / WARP_SIZE);
        // store one partial value per warp (xx and xg) for cross-warp reduction
        auto l_xx   = sycl::local_accessor<sycl::float2, 1>(sycl::range<1>(nwarps_loc), cgh);
        auto l_xg   = sycl::local_accessor<sycl::float2, 1>(sycl::range<1>(nwarps_loc), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, N) * sycl::range<3>(1, 1, WG),
                              sycl::range<3>(1, 1, WG)),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int row = item_ct1.get_group(2);
                const int tid = item_ct1.get_local_id(2);

                const int64_t i1 = row % n1;
                const int64_t i2 = (row / n1) % n2;
                const int64_t i3 = row / (n1 * n2);

                const float *__restrict x_row = x_base + i3 * xs3 + i2 * xs2 + i1 * xs1;
                const float *__restrict g_row = g_base + i3 * gs3 + i2 * gs2 + i1 * gs1;
                float *__restrict d_row       = dx_base + i3 * ds3 + i2 * ds2 + i1 * ds1;

                // per-thread accumulation (compensated by default)
                float sum_xx = 0.f, sum_xg = 0.f;
#ifndef GGML_SYCL_RMS_BACK_FAST
                float c_xx = 0.f, c_xg = 0.f;
#endif
                for (int64_t col = tid; col < D; col += WG) {
                    const float xv = x_row[col];
                    const float gv = g_row[col];
#ifdef GGML_SYCL_RMS_BACK_FAST
                    sum_xx += xv * xv;
                    sum_xg += xv * gv;
#else
                    float y1 = xv * xv - c_xx;
                    float t1 = sum_xx + y1;
                    c_xx = (t1 - sum_xx) - y1;
                    sum_xx = t1;

                    float y2 = xv * gv - c_xg;
                    float t2 = sum_xg + y2;
                    c_xg = (t2 - sum_xg) - y2;
                    sum_xg = t2;
#endif
                }

                // warp-level reduction
                sycl::float2 xx = sycl::float2(sum_xx,
#ifndef GGML_SYCL_RMS_BACK_FAST
                    c_xx
#else
                    0.f
#endif
                );
                sycl::float2 xg = sycl::float2(sum_xg,
#ifndef GGML_SYCL_RMS_BACK_FAST
                    c_xg
#else
                    0.f
#endif
                );
                xx = warp_reduce_sum(xx, item_ct1);
                xg = warp_reduce_sum(xg, item_ct1);

                // cross-warp reduction using local memory (single barrier)
                const auto sub_group = item_ct1.get_sub_group();
                const auto sg_id     = sub_group.get_group_linear_id();
                const auto wi_in_sg  = sub_group.get_local_linear_id();
                const int nthreads   = item_ct1.get_local_range(2);
                const int nwarps     = nthreads / WARP_SIZE;

                sycl::float2 xx_total = xx;
                sycl::float2 xg_total = xg;
                if (nwarps > 1) {
                    if (wi_in_sg == 0) {
                        l_xx[sg_id] = xx;
                        l_xg[sg_id] = xg;
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        const unsigned wi_u = wi_in_sg;
                        sycl::float2 xx_first = (wi_u < static_cast<unsigned>(nwarps)) ? l_xx[wi_u] : sycl::float2(0.f, 0.f);
                        sycl::float2 xg_first = (wi_u < static_cast<unsigned>(nwarps)) ? l_xg[wi_u] : sycl::float2(0.f, 0.f);
                        xx_total = warp_reduce_sum(xx_first, item_ct1);
                        xg_total = warp_reduce_sum(xg_first, item_ct1);
                    } else {
                        // other subgroups keep their local totals; they'll be ignored
                        xx_total = xx;
                        xg_total = xg;
                    }
                    // ensure all threads see the first-subgroup result via broadcast below
                }

                // compute inv_r and coeff once per row and broadcast to the whole work-group
                float inv_r = 0.f;
                float coeff = 0.f;
                if (tid == 0) {
                    const float sum_xx_f  = xx_total.x() + xx_total.y();
                    const float sum_xdz_f = xg_total.x() + xg_total.y();
                    const float mean_eps  = sum_xx_f / (float) D + eps;
                    const float sum_eps   = sum_xx_f + eps * (float) D;
                    inv_r = sycl::rsqrt(mean_eps);
                    coeff = -sum_xdz_f / sum_eps;
                }
                inv_r = sycl::group_broadcast(item_ct1.get_group(), inv_r);
                coeff = sycl::group_broadcast(item_ct1.get_group(), coeff);

                for (int64_t col = tid; col < D; col += WG) {
                    d_row[col] = (g_row[col] + coeff * x_row[col]) * inv_r;
                }
            });
    });

}

void ggml_sycl_op_l2_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    dpct::queue_ptr     stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(dst->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(nb0 % tdst == 0 && nb1 % tdst == 0 && nb2 % tdst == 0 && nb3 % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = nb0 / tdst;
    const int64_t ds1 = nb1 / tdst;
    const int64_t ds2 = nb2 / tdst;
    const int64_t ds3 = nb3 / tdst;

    /*support both WARP_SIZE or WARP_32_SIZE in code
      choose by hardware for better performance
    */
    l2_norm_f32_sycl<WARP_SIZE>(src0_d, dst_d, ne00, ne01, ne02, ne03,
            ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, stream, ctx.device);
}

// nodes[0..count) are independent, same-shape, same-eps, same-nb L2_NORM ops validated
// by the caller; requires ncols < 1024 (the warp reduction path).
void ggml_sycl_l2_norm_batch(ggml_backend_sycl_context & ctx, ggml_tensor ** nodes, int count) {
    const ggml_tensor * s0 = nodes[0]->src[0];
    const int ncols       = (int) s0->ne[0];
    const int nrows_total = (int) ggml_nrows(s0);
    float eps;
    memcpy(&eps, nodes[0]->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    l2_batch_ptrs p{};
    for (int t = 0; t < count; ++t) {
        p.src[t] = (const float *) nodes[t]->src[0]->data;
        p.dst[t] = (float *) nodes[t]->data;
    }

    const ggml_tensor * d0 = nodes[0];
    const size_t        ts = ggml_type_size(GGML_TYPE_F32);
    l2_batch_strides    st{};
    st.ne1 = (int) s0->ne[1];
    st.ne2 = (int) s0->ne[2];
    st.ss0 = s0->nb[0] / ts; st.ss1 = s0->nb[1] / ts; st.ss2 = s0->nb[2] / ts; st.ss3 = s0->nb[3] / ts;
    st.ds0 = d0->nb[0] / ts; st.ds1 = d0->nb[1] / ts; st.ds2 = d0->nb[2] / ts; st.ds3 = d0->nb[3] / ts;

    l2_norm_f32_batch_sycl<WARP_SIZE>(p, st, count, ncols, nrows_total, eps, ctx.stream());
}
