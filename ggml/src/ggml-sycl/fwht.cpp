#include "fwht.hpp"

#include <cmath>
#define P 1.0f
#define N -1.0f

// constant Hadamard matrix via Paley I construction
static constexpr float H12[12][12] = {
    { P, P, P, P, P, P, P, P, P, P, P, P },
    { P, N, P, N, P, P, P, N, N, N, P, N },
    { P, N, N, P, N, P, P, P, N, N, N, P },
    { P, P, N, N, P, N, P, P, P, N, N, N },
    { P, N, P, N, N, P, N, P, P, P, N, N },
    { P, N, N, P, N, N, P, N, P, P, P, N },
    { P, N, N, N, P, N, N, P, N, P, P, P },
    { P, P, N, N, N, P, N, N, P, N, P, P },
    { P, P, P, N, N, N, P, N, N, P, N, P },
    { P, P, P, P, N, N, N, P, N, N, P, N },
    { P, N, P, P, P, N, N, N, P, N, N, P },
    { P, P, N, P, P, P, N, N, N, P, N, N }
};

static constexpr float H20[20][20] = {
    { P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P },
    { P, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N },
    { P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P },
    { P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P },
    { P, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N },
    { P, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N },
    { P, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N },
    { P, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N },
    { P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P },
    { P, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N },
    { P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P },
    { P, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N },
    { P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P },
    { P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P },
    { P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P },
    { P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P },
    { P, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N },
    { P, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N },
    { P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P },
    { P, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N }
};

#undef P
#undef N

static inline sycl::nd_range<2> fwht_nd_range(const int64_t n_rows) {
    constexpr int rows_per_block = 4;
    const int64_t num_blocks     = (n_rows + rows_per_block - 1) / rows_per_block;

    // dim 1 is the fastest-varying, so a sub-group is exactly one row's WARP_SIZE lanes.
    const sycl::range<2> global(num_blocks * rows_per_block, WARP_SIZE);
    const sycl::range<2> local(rows_per_block, WARP_SIZE);
    return sycl::nd_range<2>(global, local);
}

template <int N, typename T>
__dpct_inline__ static void fwht_load_and_transform(const T * src, float (&reg)[N / WARP_SIZE], const float scale,
                                                    const sycl::sub_group & sg, const int lane) {
    constexpr int el_w = N / WARP_SIZE;
    static_assert(el_w >= 1 && N % WARP_SIZE == 0, "row must be a whole number of sub-group widths");

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = static_cast<float>(src[i * WARP_SIZE + lane]) * scale;
    }

    // Butterflies inside the sub-group. The partner of a lane with bit h clear is the
    // lower index of the pair, so it takes the sum and the upper takes lower - upper.
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = dpct::permute_sub_group_by_xor(sg, val, h, WARP_SIZE);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // Butterflies across registers: h is a multiple of WARP_SIZE, so the partner of
    // element i*WARP_SIZE + lane lives in reg[i + h/WARP_SIZE] on the same lane.
#pragma unroll
    for (int h = WARP_SIZE; h < N; h *= 2) {
        const int step = h / WARP_SIZE;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

template <int N, typename T>
static void fwht_kernel(const T * __restrict__ src, float * __restrict__ dst, const int64_t n_rows,
                        const float scale, const sycl::nd_item<2> & item) {
    const sycl::sub_group sg = item.get_sub_group();

    const int64_t r = item.get_global_id(0);
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    constexpr int el_w = N / WARP_SIZE;
    static_assert(el_w >= 1 && N % WARP_SIZE == 0, "row must be a whole number of sub-group widths");

    float     reg[el_w];
    const int lane = sg.get_local_linear_id();

    fwht_load_and_transform<N, T>(src, reg, scale, sg, lane);

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * WARP_SIZE + lane] = reg[i];
    }
}

template <int N, typename T>
static void launch_fwht(const T * src, float * dst, const int64_t n_rows, const float scale,
                        dpct::queue_ptr stream) {
    stream->parallel_for(fwht_nd_range(n_rows),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             fwht_kernel<N, T>(src, dst, n_rows, scale, item);
                         });
}

template <int N>
static void fwht_kernel_q8_1(const float * src, float * dst, void * q8_1_dst, const int64_t n_rows,
                             const int64_t ncols, const int64_t kx_padded, const float scale,
                             const sycl::nd_item<2> & item) {
    static_assert(N == 64 && WARP_SIZE == 16, "fwht_kernel_q8_1 requires N == 64 and WARP_SIZE == 16");
    static_assert(QK8_1 == 32, "fwht_kernel_q8_1 requires QK8_1 == 32");
    static_assert(sizeof(block_q8_1) == 36, "unexpected block_q8_1 size");
    static_assert(sizeof(sycl::half2) == 4, "unexpected sycl::half2 size");

    const sycl::sub_group sg = item.get_sub_group();

    const int64_t r = item.get_global_id(0);
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    constexpr int el_w = N / WARP_SIZE;
    float         reg[el_w];
    const int     lane = sg.get_local_linear_id();

    fwht_load_and_transform<N, float>(src, reg, scale, sg, lane);

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * WARP_SIZE + lane] = reg[i];
    }

    const int64_t n_blk64_per_row = ncols / N;
    const int64_t tok_row         = r / n_blk64_per_row;
    const int64_t blk64           = r % n_blk64_per_row;
    const size_t  row_q_stride    = (size_t) (kx_padded / QK8_1) * sizeof(block_q8_1);
    char *        q_row           = static_cast<char *>(q8_1_dst) + (size_t) tok_row * row_q_stride;

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const size_t col = (size_t) blk64 * 2 + (size_t) b;
        const float  v0  = reg[2 * b];
        const float  v1  = reg[2 * b + 1];

        const float sum  = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
        float       amax = sycl::fmax(0.0f, sycl::fabs(v0));
        amax             = sycl::fmax(amax, sycl::fabs(v1));
        amax             = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());

        const float d_div = (amax == 0.0f) ? 1.0f : (amax / 127.0f);
        const float d_out = (amax == 0.0f) ? 0.0f : d_div;

        // reg[2*b] holds element lane and reg[2*b+1] holds element 16+lane of block col
        int8_t * qp   = reinterpret_cast<int8_t *>(q_row + QK8_1 * col);
        qp[lane]      = static_cast<int8_t>(sycl::round(v0 / d_div));
        qp[lane + 16] = static_cast<int8_t>(sycl::round(v1 / d_div));

        if (lane == 0) {
            *reinterpret_cast<sycl::half2 *>(q_row + (size_t) ncols + col * sizeof(sycl::half2)) =
                sycl::half2(sycl::half(d_out), sycl::half(sum));
        }
    }
}

template <int N>
static void launch_fwht_q8_1(const float * src, float * dst, void * q8_1_dst, const int64_t n_rows,
                             const int64_t ncols, const int64_t kx_padded, const float scale,
                             dpct::queue_ptr stream) {
    stream->parallel_for(fwht_nd_range(n_rows),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             fwht_kernel_q8_1<N>(src, dst, q8_1_dst, n_rows, ncols, kx_padded, scale, item);
                         });
}

template <int N, bool WRITE_F32>
static void fwht_kernel_f16(const float * src, float * dst, sycl::half * dst_f16, const int64_t n_rows,
                            const float scale, const sycl::nd_item<2> & item) {
    static_assert(N == 64, "fwht_kernel_f16 requires N == 64");

    const sycl::sub_group sg = item.get_sub_group();

    const int64_t r = item.get_global_id(0);
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    if constexpr (WRITE_F32) {
        dst += r * N;
    }
    dst_f16 += r * N;

    constexpr int el_w = N / WARP_SIZE;
    static_assert(el_w >= 1 && N % WARP_SIZE == 0, "row must be a whole number of sub-group widths");

    float     reg[el_w];
    const int lane = sg.get_local_linear_id();

    fwht_load_and_transform<N, float>(src, reg, scale, sg, lane);

    if constexpr (WRITE_F32) {
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            dst[i * WARP_SIZE + lane] = reg[i];
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst_f16[i * WARP_SIZE + lane] = sycl::half(reg[i]);
    }
}

template <int N, bool WRITE_F32>
static void launch_fwht_f16(const float * src, float * dst, sycl::half * dst_f16, const int64_t n_rows,
                            const float scale, dpct::queue_ptr stream) {
    stream->parallel_for(fwht_nd_range(n_rows),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             fwht_kernel_f16<N, WRITE_F32>(src, dst, dst_f16, n_rows, scale, item);
                         });
}

// Wide blocks: one row per work-group instead of per sub-group, so each work-item
// keeps N/NT values rather than N/WARP_SIZE. Butterflies below the sub-group width
// still shuffle; those up to NT go through work-group local memory; the rest stay
// in registers.
template <int N, int NT, typename T>
static void fwht_kernel_wide(const T * __restrict__ src,
                             float * __restrict__ dst,
                             const int64_t            n_rows,
                             const float              scale,
                             const sycl::nd_item<2> & item,
                             float *                  smem) {
    const int64_t r = item.get_global_id(0);
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    constexpr int el_w = N / NT;
    static_assert(el_w >= 1 && N % NT == 0, "row must be a whole number of work-group widths");

    const int tid = item.get_local_id(1);

    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = static_cast<float>(src[i * NT + tid]) * scale;
    }

    const sycl::sub_group sg   = item.get_sub_group();
    const int             lane = sg.get_local_linear_id();

    // Butterflies inside the sub-group, same pattern as the narrow kernel.
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = dpct::permute_sub_group_by_xor(sg, val, h, WARP_SIZE);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // Butterflies from the sub-group width up to NT: the partner lane is outside
    // this sub-group, so it goes through work-group local memory instead of a shuffle.
    for (int h = WARP_SIZE; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            smem[j * NT + tid] = reg[j];
        }
        item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = smem[j * NT + (tid ^ h)];
            reg[j]           = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        item.barrier(sycl::access::fence_space::local_space);
    }

    // Butterflies across registers: h is a multiple of NT, so the partner of element
    // i*NT + tid lives in reg[i + h/NT] on the same work-item.
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
        for (int j = 0; j < el_w; j += 2 * step) {
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * NT + tid] = reg[i];
    }
}

template <int N, int NT, typename T>
static void launch_fwht_wide(const T *       src,
                             float *         dst,
                             const int64_t   n_rows,
                             const float     scale,
                             dpct::queue_ptr stream) {
    const sycl::range<2> global(n_rows, NT);
    const sycl::range<2> local(1, NT);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(N), cgh);
        cgh.parallel_for(sycl::nd_range<2>(global, local),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             fwht_kernel_wide<N, NT, T>(src, dst, n_rows, scale, item, get_pointer(smem));
                         });
    });
}

template <int N, int m, typename T>
static void kronecker_kernel(const T * __restrict__ src,
                             float * __restrict__ dst,
                             const int64_t            n_rows,
                             const float              scale,
                             const sycl::nd_item<2> & item) {
    static_assert(m == 12 || m == 20, "block size has to be 12 or 20.");

    const sycl::sub_group sg = item.get_sub_group();

    const int64_t r = item.get_global_id(0);
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    constexpr int blocks_per_group = N / m;
    constexpr int el_w             = blocks_per_group / WARP_SIZE;
    static_assert(el_w >= 1 && blocks_per_group % WARP_SIZE == 0, "blocks_per_group must be a multiple of WARP_SIZE");
    float     reg[el_w * m];
    const int lane = sg.get_local_linear_id();

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int b_idx = i * WARP_SIZE + lane;

#pragma unroll
        for (int j = 0; j < m; ++j) {
            reg[i * m + j] = static_cast<float>(src[b_idx * m + j]) * scale;
        }
    }

#pragma unroll
    for (int b = 0; b < el_w; ++b) {
        float z[m] = { 0.0f };

#pragma unroll
        for (int i = 0; i < m; ++i) {
#pragma unroll
            for (int j = 0; j < m; ++j) {
                const float h = (m == 12 ? H12[j][i] : H20[j][i]);
                z[i] += reg[b * m + j] * h;
            }
        }

#pragma unroll
        for (int i = 0; i < m; ++i) {
            reg[b * m + i] = z[i];
        }
    }

#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
#pragma unroll
            for (int k = 0; k < m; ++k) {
                const float val  = reg[j * m + k];
                const float val2 = dpct::permute_sub_group_by_xor(sg, val, h, WARP_SIZE);

                reg[j * m + k] = (lane & h) == 0 ? val + val2 : val2 - val;
            }
        }
    }

#pragma unroll
    for (int h = WARP_SIZE; h < blocks_per_group; h *= 2) {
        const int step = h / WARP_SIZE;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int s = 0; s < step; ++s) {
#pragma unroll
                for (int k = 0; k < m; ++k) {
                    const float x = reg[(j + s) * m + k];
                    const float y = reg[(j + s + step) * m + k];

                    reg[(j + s) * m + k]        = x + y;
                    reg[(j + s + step) * m + k] = x - y;
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int b_idx = i * WARP_SIZE + lane;
#pragma unroll
        for (int k = 0; k < m; ++k) {
            dst[b_idx * m + k] = reg[i * m + k];
        }
    }
}

template <int N, int m, typename T>
static void launch_kronecker(const T *       src,
                             float *         dst,
                             const int64_t   n_rows,
                             const float     scale,
                             dpct::queue_ptr stream) {
    constexpr int rows_per_block = 4;

    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;

    // dim 1 is the fastest-varying, so a sub-group is exactly one row's WARP_SIZE lanes.
    const sycl::range<2> global(num_blocks * rows_per_block, WARP_SIZE);
    const sycl::range<2> local(rows_per_block, WARP_SIZE);

    stream->parallel_for(sycl::nd_range<2>(global, local),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             kronecker_kernel<N, m, T>(src, dst, n_rows, scale, item);
                         });
}

template <typename T>
static bool ggml_sycl_op_fwht_impl(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    const int     n    = (int) src->ne[0];
    const int64_t rows = ggml_nrows(src);

    const T *       src_d  = (const T *) src->data;
    float *         dst_d  = (float *) dst->data;
    dpct::queue_ptr stream = ctx.stream();

    const float scale = 1.0f / std::sqrt((float) n);

    switch (n) {
        case 64:
            launch_fwht<64>(src_d, dst_d, rows, scale, stream);
            return true;
        case 128:
            launch_fwht<128>(src_d, dst_d, rows, scale, stream);
            return true;
        case 256:
            launch_fwht<256>(src_d, dst_d, rows, scale, stream);
            return true;
        case 512:
            launch_fwht<512>(src_d, dst_d, rows, scale, stream);
            return true;
        case 384:
            launch_kronecker<384, 12>(src_d, dst_d, rows, scale, stream);
            return true;
        case 768:
            launch_kronecker<768, 12>(src_d, dst_d, rows, scale, stream);
            return true;
        case 640:
            launch_kronecker<640, 20>(src_d, dst_d, rows, scale, stream);
            return true;
        case 1280:
            launch_kronecker<1280, 20>(src_d, dst_d, rows, scale, stream);
            return true;
        case 1024:
            launch_fwht_wide<1024, 256>(src_d, dst_d, rows, scale, stream);
            return true;
        case 2048:
            launch_fwht_wide<2048, 256>(src_d, dst_d, rows, scale, stream);
            return true;
        case 4096:
            launch_fwht_wide<4096, 256>(src_d, dst_d, rows, scale, stream);
            return true;
        case 8192:
            launch_fwht_wide<8192, 256>(src_d, dst_d, rows, scale, stream);
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_op_fwht(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(src, dst)) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_sycl_op_fwht_impl<float>(ctx, src, dst);
        case GGML_TYPE_F16:
            return ggml_sycl_op_fwht_impl<sycl::half>(ctx, src, dst);
        default:
            return false;
    }
}

static bool fwht_valid_f32_n64(const ggml_tensor * src, const ggml_tensor * dst) {
    return src != nullptr && dst != nullptr &&
           src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src->ne[0] == 64 && ggml_are_same_shape(src, dst) &&
           ggml_is_contiguous(src) && ggml_is_contiguous(dst);
}

template <int WarpSize = WARP_SIZE>
static bool ggml_sycl_op_fwht_q8_1_impl(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
                                        void * q8_1_dst, int64_t ncols, int64_t kx_padded) {
    if constexpr (WarpSize != 16) {
        return false;
    } else {
        if (!fwht_valid_f32_n64(src, dst) || q8_1_dst == nullptr) {
            return false;
        }
        if (ncols < 64 || (ncols % 64) != 0) {
            return false;
        }
        if (kx_padded < ncols || (kx_padded % QK8_1) != 0) {
            return false;
        }
        const int64_t nelems = ggml_nelements(src);
        if (nelems < 0 || (nelems % ncols) != 0) {
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(q8_1_dst) % 16) != 0) {
            return false;
        }
        if (nelems == 0) {
            return true;
        }
        if (src->data == nullptr || dst->data == nullptr) {
            return false;
        }

        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        dpct::queue_ptr stream = ctx.stream();
        if (!stream->get_device().has(sycl::aspect::fp16)) {
            return false;
        }

        const int64_t rows  = ggml_nrows(src);
        const float   scale = 1.0f / std::sqrt(64.0f);
        launch_fwht_q8_1<64>(static_cast<const float *>(src->data), static_cast<float *>(dst->data), q8_1_dst, rows,
                             ncols, kx_padded, scale, stream);
        return true;
    }
}

bool ggml_sycl_op_fwht_q8_1(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
                            void * q8_1_dst, int64_t ncols, int64_t kx_padded) {
    return ggml_sycl_op_fwht_q8_1_impl(ctx, src, dst, q8_1_dst, ncols, kx_padded);
}

bool ggml_sycl_op_fwht_f16(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
                           sycl::half * dst_f16, bool write_f32) {
    if (!fwht_valid_f32_n64(src, dst) || dst_f16 == nullptr) {
        return false;
    }
    const int64_t rows = ggml_nrows(src);
    if (rows < 0) {
        return false;
    }
    if (rows == 0) {
        return true;
    }
    if (src->data == nullptr || (write_f32 && dst->data == nullptr)) {
        return false;
    }
    if (!write_f32 &&
        ggml_backend_sycl_context::ranges_overlap(src->data, ggml_nbytes(src), dst_f16,
                                                  (size_t) ggml_nelements(dst) * sizeof(sycl::half))) {
        return false;
    }

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();
    if (!stream->get_device().has(sycl::aspect::fp16)) {
        return false;
    }

    const float   scale = 1.0f / std::sqrt(64.0f);
    const float * src_d = static_cast<const float *>(src->data);
    float *       dst_d = write_f32 ? static_cast<float *>(dst->data) : nullptr;

    if (write_f32) {
        launch_fwht_f16<64, true>(src_d, dst_d, dst_f16, rows, scale, stream);
    } else {
        launch_fwht_f16<64, false>(src_d, dst_d, dst_f16, rows, scale, stream);
    }
    return true;
}
