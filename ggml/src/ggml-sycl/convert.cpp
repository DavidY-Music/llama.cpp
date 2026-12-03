#include "convert.hpp"
#include "dequantize.hpp"
#include "presets.hpp"

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k,
                             const sycl::nd_item<3> &item_ct1) {
    const int64_t i = 2 * (item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                       item_ct1.get_local_id(2));

    if (i >= k) {
        return;
    }

    const int64_t ib = i/qk; // block index
    const int64_t iqs = (i%qk)/qr; // quant index
    const int64_t iybs = i - i%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    dfloat2 v;
    dequantize_kernel(vx, ib, iqs, v);

    y[iybs + iqs + 0] = v.x();
    y[iybs + iqs + y_offset] = v.y();
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_sycl(const void *__restrict__ vx,
                                  dst_t *__restrict__ y, const int64_t k,
                                  dpct::queue_ptr stream) {
    const int64_t num_blocks = (k + 2*SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2*SYCL_DEQUANTIZE_BLOCK_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});
        stream->parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>(1, 1, num_blocks) *
                    sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block<qk, qr, dequantize_kernel>(vx, y, k, item_ct1);
            });
    }
}

template <typename dst_t>
static void dequantize_row_q2_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q2_K_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                             dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_q2_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb);
        });
}

template <typename dst_t>
static void dequantize_row_q3_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#endif
}

template <typename dst_t>
static void dequantize_row_q3_K_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                             dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_q3_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb);
        });
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_0(vx, y, nb32, item_ct1);
                             });
    }
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    // flat range<1>, four qs bytes (8 outputs) per item: two vectorized stores.
    // k % QK4_0 == 0 gives whole 32-element blocks, so the k/8 launch covers every row exactly.
    GGML_ASSERT(k % QK4_0 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_q4_0_reorder_wide(vx, y, k, idx);
        });
}

// zero-SLM sg16 kernel: 4 blocks per subgroup, 8 int8 -> half8 stores per lane
template <int WG_SIZE>
static void opt_dequant_q8_0_sg16_h8(dpct::queue_ptr stream, const void * vx, sycl::half * y, int64_t k) {
    static_assert(WG_SIZE % 16 == 0);
    const int64_t nb32       = k / QK8_0;
    constexpr int BLK_PER_SG = 4;
    constexpr int BLK_PER_WG = (WG_SIZE / 16) * BLK_PER_SG;
    const size_t  n_wg       = ceil_div((size_t) nb32, (size_t) BLK_PER_WG);
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_wg * WG_SIZE), sycl::range<1>(WG_SIZE)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto    sg        = it.get_sub_group();
            const int     lane      = (int) sg.get_local_linear_id();
            const int64_t sg_global = (int64_t) it.get_group(0) * (WG_SIZE / 16) + (int64_t) sg.get_group_linear_id();
            const int64_t ib        = sg_global * BLK_PER_SG + (lane >> 2);
            if (ib >= nb32) {
                return;
            }
            const int     in_blk = (lane & 3) * 8;
            const int64_t elem   = ib * QK8_0 + in_blk;

            const int8_t *     qs    = (const int8_t *) vx;
            const sycl::half * d_ptr = (const sycl::half *) ((const uint8_t *) vx + k);
            const float        d     = float(d_ptr[ib]);

            const sycl::vec<int8_t, 8> q8 = *reinterpret_cast<const sycl::vec<int8_t, 8> *>(qs + elem);
            sycl::vec<float, 8>        p;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                p[j] = d * (float) q8[j];
            }
            *reinterpret_cast<sycl::vec<sycl::half, 8> *>(y + elem) =
                p.convert<sycl::half, sycl::rounding_mode::automatic>();
        });
}

template <typename dst_t>
static void dequantize_row_q8_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    // flat range<1>, two pairs (4 elements) per item: no nd_range/group math, one vectorized store.
    // k % QK8_0 == 0 implies k % 4 == 0, so the wide launch covers the row exactly (no tail).
    GGML_ASSERT(k % QK8_0 == 0);
    if constexpr (std::is_same_v<dst_t, sycl::half> && WARP_SIZE == 16) {
        if (k > 0 && (reinterpret_cast<uintptr_t>(vx) & 7u) == 0 && (reinterpret_cast<uintptr_t>(y) & 15u) == 0) {
            opt_dequant_q8_0_sg16_h8<128>(stream, vx, y, k);
            return;
        }
    }
    stream->parallel_for(sycl::range<1>((size_t) (k / 4)),
        [=](sycl::id<1> idx) {
            dequantize_block_q8_0_reorder_wide(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_q4_1_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_1(vx, y, nb32, item_ct1);
                             });
    }
}


template <typename dst_t>
static void dequantize_row_q4_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * SYCL_DEQK_WI_PER_BLOCK),
                                           sycl::range<1>((size_t) SYCL_DEQK_WI_PER_BLOCK)),
                         [=](sycl::nd_item<1> it) { dequantize_block_q4_K_wide(vx, y, nb, it); });
}

static inline void get_scale_min_k4_reg(int j, uint32_t s0, uint32_t s1, uint32_t s2, uint8_t & sc, uint8_t & m) {
    if (j < 4) {
        sc = (s0 >> (8 * j)) & 63u;
        m  = (s1 >> (8 * j)) & 63u;
    } else {
        const int      k    = j - 4;
        const uint32_t b_lo = (s2 >> (8 * k)) & 0xFFu;
        const uint32_t b_sc = (s0 >> (8 * k)) & 0xFFu;
        const uint32_t b_mn = (s1 >> (8 * k)) & 0xFFu;
        sc = (uint8_t) ((b_lo & 0xFu) | ((b_sc >> 6) << 4));
        m  = (uint8_t) ((b_lo >> 4)   | ((b_mn >> 6) << 4));
    }
}

// zero-SLM sg16 kernel: 16 lanes per block, two half8 stores per lane
template <int WG_SIZE>
static void opt_dequant_q4_K_sg16_h8(dpct::queue_ptr stream, const void * vx, sycl::half * y, int64_t k) {
    static_assert(WG_SIZE % 16 == 0);
    const int64_t nb        = k / QK_K;
    constexpr int SG_PER_WG = WG_SIZE / 16;
    const size_t  n_wg      = ceil_div((size_t) nb, (size_t) SG_PER_WG);
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_wg * WG_SIZE), sycl::range<1>(WG_SIZE)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto    sg = it.get_sub_group();
            const int64_t ib = (int64_t) it.get_group(0) * SG_PER_WG + (int64_t) sg.get_group_linear_id();
            if (ib >= nb) {
                return;
            }
            const int lane = (int) sg.get_local_linear_id();
            const int il   = lane >> 2;
            const int ir   = lane & 3;

            const uint8_t *    base = static_cast<const uint8_t *>(vx);
            const uint32_t *   sc32 = reinterpret_cast<const uint32_t *>(base + (size_t) nb * 128 + (size_t) ib * 12);
            const uint32_t     s0 = sc32[0], s1 = sc32[1], s2 = sc32[2];
            const sycl::half2  dm   = *reinterpret_cast<const sycl::half2 *>(base + (size_t) nb * 128 + (size_t) nb * 12 + (size_t) ib * 4);
            const float        dall = dm.x();
            const float        dmin = dm.y();

            uint8_t sc, m;
            get_scale_min_k4_reg(2 * il + 0, s0, s1, s2, sc, m);
            const float d1 = dall * sc;
            const float m1 = dmin * m;
            get_scale_min_k4_reg(2 * il + 1, s0, s1, s2, sc, m);
            const float d2 = dall * sc;
            const float m2 = dmin * m;

            const sycl::vec<uint8_t, 8> q8 = *reinterpret_cast<const sycl::vec<uint8_t, 8> *>(base + (size_t) ib * 128 + 32 * il + 8 * ir);
            sycl::vec<sycl::half, 8>    lo, hi;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                lo[l] = d1 * (q8[l] & 0xF) - m1;
                hi[l] = d2 * (q8[l] >> 4)  - m2;
            }
            sycl::half * out = y + ib * QK_K + 64 * il + 8 * ir;
            *reinterpret_cast<sycl::vec<sycl::half, 8> *>(out + 0)  = lo;
            *reinterpret_cast<sycl::vec<sycl::half, 8> *>(out + 32) = hi;
        });
}

template <typename dst_t>
static void dequantize_row_q4_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    if constexpr (std::is_same_v<dst_t, sycl::half> && WARP_SIZE == 16 && QK_K == 256) {
        if (nb > 0 && (k % QK_K) == 0 &&
            (reinterpret_cast<uintptr_t>(vx) & 7u) == 0 &&
            (reinterpret_cast<uintptr_t>(y) & 15u) == 0) {
            opt_dequant_q4_K_sg16_h8<128>(stream, vx, y, k);
            return;
        }
    }

    const size_t  local_size  = 32;
    const size_t  global_size = nb * local_size;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(12), cgh);

        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                         [=](sycl::nd_item<1> item_ct1) {
                             dequantize_block_q4_K_reorder(vx, y + item_ct1.get_group(0) * QK_K, item_ct1.get_group(0), get_pointer(scale_local_acc), item_ct1, nb);
                         });
    });
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * SYCL_DEQK_WI_PER_BLOCK),
                                           sycl::range<1>((size_t) SYCL_DEQK_WI_PER_BLOCK)),
                         [=](sycl::nd_item<1> it) { dequantize_block_q5_K_wide(vx, y, nb, it); });
}

// zero-SLM sg16 kernel: 16 lanes per block, two half8 stores per lane
template <int WG_SIZE>
static void opt_dequant_q5_K_sg16_h8(dpct::queue_ptr stream, const void * vx, sycl::half * y, int64_t k) {
    static_assert(WG_SIZE % 16 == 0);
    const int64_t nb        = k / QK_K;
    constexpr int SG_PER_WG = WG_SIZE / 16;
    const size_t  n_wg      = ceil_div((size_t) nb, (size_t) SG_PER_WG);
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_wg * WG_SIZE), sycl::range<1>(WG_SIZE)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto    sg = it.get_sub_group();
            const int64_t ib = (int64_t) it.get_group(0) * SG_PER_WG + (int64_t) sg.get_group_linear_id();
            if (ib >= nb) {
                return;
            }
            const int lane = (int) sg.get_local_linear_id();
            const int il   = lane >> 2;
            const int ir   = lane & 3;

            const uint8_t * base    = static_cast<const uint8_t *>(vx);
            const size_t    qh_base = (size_t) nb * 128;
            const size_t    sc_base = qh_base + (size_t) nb * 32;
            const size_t    dm_base = sc_base + (size_t) nb * 12;

            const uint32_t *  sc32 = reinterpret_cast<const uint32_t *>(base + sc_base + (size_t) ib * 12);
            const uint32_t    s0 = sc32[0], s1 = sc32[1], s2 = sc32[2];
            const sycl::half2 dm   = *reinterpret_cast<const sycl::half2 *>(base + dm_base + (size_t) ib * 4);
            const float       dall = dm.x();
            const float       dmin = dm.y();

            uint8_t sc, m;
            get_scale_min_k4_reg(2 * il + 0, s0, s1, s2, sc, m);
            const float d1 = dall * sc;
            const float m1 = dmin * m;
            get_scale_min_k4_reg(2 * il + 1, s0, s1, s2, sc, m);
            const float d2 = dall * sc;
            const float m2 = dmin * m;

            const sycl::vec<uint8_t, 8> ql8   = *reinterpret_cast<const sycl::vec<uint8_t, 8> *>(base + (size_t) ib * 128 + 32 * il + 8 * ir);
            const sycl::vec<uint8_t, 8> qh8   = *reinterpret_cast<const sycl::vec<uint8_t, 8> *>(base + qh_base + (size_t) ib * 32 + 8 * ir);
            const uint8_t               hm_lo = 1 << (2 * il);
            const uint8_t               hm_hi = 1 << (2 * il + 1);

            sycl::vec<sycl::half, 8> lo, hi;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo[j] = d1 * ((ql8[j] & 0xF) + (qh8[j] & hm_lo ? 16 : 0)) - m1;
                hi[j] = d2 * ((ql8[j] >> 4)  + (qh8[j] & hm_hi ? 16 : 0)) - m2;
            }
            sycl::half * out = y + ib * QK_K + 64 * il + 8 * ir;
            *reinterpret_cast<sycl::vec<sycl::half, 8> *>(out + 0)  = lo;
            *reinterpret_cast<sycl::vec<sycl::half, 8> *>(out + 32) = hi;
        });
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    if constexpr (std::is_same_v<dst_t, sycl::half> && WARP_SIZE == 16 && QK_K == 256) {
        if (nb > 0 && (k % QK_K) == 0 &&
            (reinterpret_cast<uintptr_t>(vx) & 7u) == 0 &&
            (reinterpret_cast<uintptr_t>(y) & 15u) == 0) {
            opt_dequant_q5_K_sg16_h8<128>(stream, vx, y, k);
            return;
        }
    }

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(K_SCALE_SIZE), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block_q5_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), get_pointer(scale_local_acc), item_ct1, nb);
            });
    });
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) { dequantize_block_q6_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb); });
}

template <typename dst_t>
static void dequantize_row_iq1_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_s(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq1_m_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_m(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xxs(
                                     vx, y, item_ct1, iq2xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xs(
                                     vx, y, item_ct1, iq2xs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                      dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_s(vx, y, item_ct1);
                             });
        });
    }
}


template <typename dst_t>
static void dequantize_row_iq3_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_xxs(
                                     vx, y, item_ct1, iq3xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq3_xxs_sycl_reorder(const void * vx, dst_t * y, const int64_t k,
                                                dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_iq3_xxs_reorder(
                vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb,
                iq3xxs_grid, ksigns_iq2xs, kmask_iq2xs);
        });
}

template <typename dst_t>
static void dequantize_row_iq3_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_s(
                                     vx, y, item_ct1, kmask_iq2xs, iq3s_grid);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq3_s_sycl_reorder(const void * vx, dst_t * y, const int64_t k,
                                              dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_iq3_s_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2),
                                           item_ct1, nb, kmask_iq2xs, iq3s_grid);
        });
}

template <typename dst_t>
static void dequantize_row_iq4_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = (k + QK_K - 1) / QK_K;
#if QK_K == 64
    dequantize_row_iq4_nl_sycl(vx, y, k, stream);
#else
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, 32),
                                        sycl::range<3>(1, 1, 32)),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_xs(vx, y, item_ct1);
                      });
            });
      }
#endif
}

template <typename dst_t>
static void dequantize_row_iq4_nl_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = (k + QK_K - 1) / QK_K;
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, 32),
                                        sycl::range<3>(1, 1, 32)),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_nl(vx, y, item_ct1);
                      });
            });
      }
}

template <ggml_type type, typename dst_t>
static void dequantize_row_iq4_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    // flat range<1>, four qs bytes (8 outputs) per item
    GGML_ASSERT(k % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_iq4_reorder_wide<type>(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_mxfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_mxfp4(vx, y, item_ct1);
        });
}

template <typename dst_t>
static void dequantize_row_mxfp4_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    // flat range<1>, four qs bytes (8 outputs) per item: two vectorized stores.
    // Each 32-element block holds QK_MXFP4/2 = 16 qs bytes = 4 items, so the
    // k/8 launch covers the row exactly (k % QK_MXFP4 == 0 asserted).
    GGML_ASSERT(k % QK_MXFP4 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_mxfp4_reorder_wide(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_nvfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> /*item_ct1*/) {
            dequantize_block_nvfp4(vx, y, k);
        });
}


template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_nc(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i00 = 2 * (int64_t(item_ct1.get_local_range(2)) * item_ct1.get_group(2) + item_ct1.get_local_id(2));

    if (i00 >= ne00) {
        return;
    }

    const int64_t i01 = item_ct1.get_group(1);
    const int64_t i02 = item_ct1.get_group(0) % ne02;
    const int64_t i03 = item_ct1.get_group(0) / ne02;

    const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

    const int64_t ib = ibx0 + i00/qk; // block index
    const int64_t iqs = (i00%qk)/qr; // quant index
    const int64_t iybs = i00 - i00%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    #ifdef GGML_SYCL_F16
        sycl::half2 v;
    #else
        sycl::float2 v;
    #endif

    dequantize_kernel(vx, ib, iqs, v);

    const int64_t iy0 = ((i03*ne02 + i02)*ne01 + i01)*ne00 + iybs + iqs;
    y[iy0 + 0]        = ggml_sycl_cast<dst_t>(v.x());
    y[iy0 + y_offset] = ggml_sycl_cast<dst_t>(v.y());
}


template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_nc_sycl(const void *    vx,
                                  dst_t *         y,
                                  const int64_t   ne00,
                                  const int64_t   ne01,
                                  const int64_t   ne02,
                                  const int64_t   ne03,
                                  const int64_t   s01,
                                  const int64_t   s02,
                                  const int64_t   s03,
                                  dpct::queue_ptr stream) {
    const dpct::dim3 num_blocks((ne00 + 2 * SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2 * SYCL_DEQUANTIZE_BLOCK_SIZE), ne01,
                                ne02 * ne03);
    stream->parallel_for(sycl::nd_range<3>(num_blocks * sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) {
                             GGML_UNUSED(item_ct1);
                             dequantize_block_nc<qk, qr, dequantize_kernel>(vx, y, ne00, ne01, ne02, s01, s02, s03);
                         });
}

static void dequantize_q8_0_nc_sycl(const void *    vx,
                                    sycl::half *    y,
                                    const int64_t   ne00,
                                    const int64_t   ne01,
                                    const int64_t   ne02,
                                    const int64_t   ne03,
                                    const int64_t   s01,
                                    const int64_t   s02,
                                    const int64_t   s03,
                                    dpct::queue_ptr stream) {
    if (ne00 <= 0 || ne01 <= 0 || ne02 <= 0 || ne03 <= 0) {
        return;
    }

    if ((ne00 % QK8_0) != 0 || ((reinterpret_cast<uintptr_t>(y) & 3) != 0) ||
        ((reinterpret_cast<uintptr_t>(vx) & 1) != 0) ||
        static_cast<uint64_t>(ne02) > std::numeric_limits<uint32_t>::max() ||
        ne01 > INT32_MAX ||
        static_cast<uint64_t>(ne02) * static_cast<uint64_t>(ne03) > INT32_MAX ||
        (ne00 / QK8_0) > INT32_MAX) {
        dequantize_block_nc_sycl<QK8_0, QR8_0, dequantize_q8_0>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, stream);
        return;
    }

    // each 16-lane subgroup processes up to two Q8_0 blocks to keep two loads in flight
    const int64_t n_blocks_row = ne00 / QK8_0;
    const int64_t pairs_row    = (n_blocks_row + 1) / 2;
    const int64_t wg_pairs     = pairs_row >= 8 ? 8 : (pairs_row >= 4 ? 4 : pairs_row);
    const size_t  wg_x         = static_cast<size_t>(wg_pairs * 16);
    const size_t  grid_x       = ceil_div(static_cast<size_t>(pairs_row), static_cast<size_t>(wg_pairs)) * wg_x;

    const bool        has_batch = ne03 > 1;
    const sycl::uint3 ne02_fd   = has_batch ? init_fastdiv_values(static_cast<uint64_t>(ne02)) : sycl::uint3(0, 0, 1);

    stream->parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(static_cast<size_t>(ne02 * ne03), static_cast<size_t>(ne01), grid_x),
            sycl::range<3>(1, 1, wg_x)),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
            const auto     sg           = item.get_sub_group();
            const uint32_t lane         = sg.get_local_linear_id();
            const int64_t  block_in_row = (static_cast<int64_t>(item.get_group(2)) * wg_pairs + static_cast<int64_t>(sg.get_group_linear_id())) * 2;
            if (block_in_row >= n_blocks_row) {
                return;
            }

            const int64_t i01 = static_cast<int64_t>(item.get_group(1));
            int64_t       i02 = static_cast<int64_t>(item.get_group(0));
            int64_t       i03 = 0;
            if (has_batch) {
                const sycl::uint2 dm = fast_div_modulo(static_cast<uint32_t>(i02), ne02_fd);
                i03 = static_cast<int64_t>(dm.x());
                i02 = static_cast<int64_t>(dm.y());
            }

            const int64_t ib0 = i03 * s03 + i02 * s02 + i01 * s01 + block_in_row;
            const int64_t iy0 = ((i03 * ne02 + i02) * ne01 + i01) * ne00 + block_in_row * QK8_0 + 2 * static_cast<int64_t>(lane);

            const block_q8_0 * blk0 = static_cast<const block_q8_0 *>(vx) + ib0;
            const sycl::half   d0   = blk0->d;
            const uint16_t     q2_0 = reinterpret_cast<const uint16_t *>(blk0->qs)[lane];
            sycl::half2        v0(static_cast<sycl::half>(static_cast<int8_t>(q2_0 & 0xFF)), static_cast<sycl::half>(static_cast<int8_t>(q2_0 >> 8)));
            v0 *= sycl::half2(d0, d0);
            *reinterpret_cast<sycl::half2 *>(y + iy0) = v0;

            if (block_in_row + 1 < n_blocks_row) {
                const block_q8_0 * blk1 = blk0 + 1;
                const sycl::half   d1   = blk1->d;
                const uint16_t     q2_1 = reinterpret_cast<const uint16_t *>(blk1->qs)[lane];
                sycl::half2        v1(static_cast<sycl::half>(static_cast<int8_t>(q2_1 & 0xFF)), static_cast<sycl::half>(static_cast<int8_t>(q2_1 >> 8)));
                v1 *= sycl::half2(d1, d1);
                *reinterpret_cast<sycl::half2 *>(y + iy0 + QK8_0) = v1;
            }
        });
}
template <typename src_t, typename dst_t>
static void convert_unary_nc(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
                          const int64_t ne02, const int64_t s01, const int64_t s02, const int64_t s03,
                          const sycl::nd_item<3> & item_ct1) {

    const int64_t work_group_size = item_ct1.get_local_range(2);
    const int64_t global_id       = item_ct1.get_local_id(2) + work_group_size * item_ct1.get_group(2);

    const int64_t i01 = item_ct1.get_group(1);
    const int64_t i02 = item_ct1.get_group(0) % ne02;
    const int64_t i03 = item_ct1.get_group(0) / ne02;

    // make each work-item deal with more elements since sycl global range can not exceed max int
    const src_t * x = static_cast<const src_t *>(vx);
    const int64_t ix = i03 * s03 + i02 * s02 + i01 * s01;
    const int64_t iy = ((i03 * ne02 + i02) * ne01 + i01) * ne00;

#pragma unroll
    for (int64_t i00 = global_id; i00 < ne00; i00 += work_group_size * item_ct1.get_group_range(2)) {
        y[iy + i00] = ggml_sycl_cast<dst_t>(x[ix + i00]);
    }
}

template <typename src_t, typename dst_t>
static void convert_unary_nc_sycl(const void * __restrict__ vx, dst_t * __restrict__ y,
                                  const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
                                  const int64_t s01, const int64_t s02, const int64_t s03, dpct::queue_ptr queue) {
    if (ne00 <= 0 || ne01 <= 0 || ne02 <= 0 || ne03 <= 0) {
        return;
    }

    dpct::has_capability_or_fail(queue->get_device(), { sycl::aspect::fp16 });

    if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, sycl::half>) {
        const uintptr_t vx_addr = reinterpret_cast<uintptr_t>(vx);
        const uintptr_t y_addr  = reinterpret_cast<uintptr_t>(y);

        if (ne01 == 1 && ne02 == 1 && ne03 == 1) {
            constexpr size_t local_size = SYCL_DEQUANTIZE_BLOCK_SIZE;
            constexpr size_t max_blocks = static_cast<size_t>(std::numeric_limits<int>::max() / SYCL_DEQUANTIZE_BLOCK_SIZE);

            if (ne00 >= 8 && (vx_addr & 31) == 0 && (y_addr & 15) == 0) {
                const size_t n_vec      = static_cast<size_t>(ne00 / 8);
                const size_t tail       = static_cast<size_t>(ne00 % 8);
                const size_t tail_start = n_vec * 8;
                const size_t num_blocks = std::min<size_t>(ceil_div(n_vec, local_size), max_blocks);
                const float * x         = static_cast<const float *>(vx);
                queue->parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(num_blocks * local_size), sycl::range<1>(local_size)),
                    [=](sycl::nd_item<1> item) {
                        const size_t gid    = item.get_global_id(0);
                        const size_t stride = item.get_global_range(0);
                        const sycl::vec<float, 8> * xv = reinterpret_cast<const sycl::vec<float, 8> *>(x);
                        sycl::vec<sycl::half, 8> *  yv = reinterpret_cast<sycl::vec<sycl::half, 8> *>(y);
                        for (size_t i = gid; i < n_vec; i += stride) {
                            yv[i] = xv[i].template convert<sycl::half, sycl::rounding_mode::rte>();
                        }
                        if (gid < tail) {
                            y[tail_start + gid] = ggml_sycl_cast<sycl::half>(x[tail_start + gid]);
                        }
                    });
                return;
            }

            if (ne00 >= 4 && (vx_addr & 15) == 0 && (y_addr & 7) == 0) {
                const size_t n_vec      = static_cast<size_t>(ne00 / 4);
                const size_t tail       = static_cast<size_t>(ne00 % 4);
                const size_t tail_start = n_vec * 4;
                const size_t num_blocks = std::min<size_t>(ceil_div(n_vec, local_size), max_blocks);
                const float * x         = static_cast<const float *>(vx);
                queue->parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(num_blocks * local_size), sycl::range<1>(local_size)),
                    [=](sycl::nd_item<1> item) {
                        const size_t gid    = item.get_global_id(0);
                        const size_t stride = item.get_global_range(0);
                        const sycl::float4 * xv = reinterpret_cast<const sycl::float4 *>(x);
                        sycl::half4 *        yv = reinterpret_cast<sycl::half4 *>(y);
                        for (size_t i = gid; i < n_vec; i += stride) {
                            yv[i] = xv[i].template convert<sycl::half, sycl::rounding_mode::rte>();
                        }
                        if (gid < tail) {
                            y[tail_start + gid] = ggml_sycl_cast<sycl::half>(x[tail_start + gid]);
                        }
                    });
                return;
            }
        } else if (ne00 >= 4 && (vx_addr & 15) == 0 && (y_addr & 7) == 0 &&
                   (s01 % 4 == 0) && (s02 % 4 == 0) && (s03 % 4 == 0) && (ne00 % 4 == 0) &&
                   ne01 <= std::numeric_limits<int>::max() &&
                   ne02 <= std::numeric_limits<int>::max() / ne03) {
            const int64_t ne00_vec = ne00 / 4;
            const int64_t s01_vec  = s01 / 4;
            const int64_t s02_vec  = s02 / 4;
            const int64_t s03_vec  = s03 / 4;
            constexpr size_t local_size   = SYCL_DEQUANTIZE_BLOCK_SIZE;
            constexpr size_t max_blocks_x = static_cast<size_t>(std::numeric_limits<int>::max() / SYCL_DEQUANTIZE_BLOCK_SIZE);
            const size_t num_blocks_x     = std::min<size_t>(ceil_div(static_cast<size_t>(ne00_vec), local_size), max_blocks_x);
            sycl::range<3> global_size(static_cast<size_t>(ne02 * ne03), static_cast<size_t>(ne01), num_blocks_x * local_size);
            sycl::range<3> workgroup_size(1, 1, local_size);
            const sycl::float4 * xv = static_cast<const sycl::float4 *>(vx);
            sycl::half4 *        yv = reinterpret_cast<sycl::half4 *>(y);
            queue->parallel_for(
                sycl::nd_range<3>(global_size, workgroup_size),
                [=](sycl::nd_item<3> item_ct1) {
                    const int64_t work_group_size = item_ct1.get_local_range(2);
                    const int64_t global_id       = item_ct1.get_local_id(2) + work_group_size * item_ct1.get_group(2);
                    const int64_t i01             = item_ct1.get_group(1);
                    const int64_t i02             = item_ct1.get_group(0) % ne02;
                    const int64_t i03             = item_ct1.get_group(0) / ne02;
                    const int64_t ix              = i03 * s03_vec + i02 * s02_vec + i01 * s01_vec;
                    const int64_t iy              = ((i03 * ne02 + i02) * ne01 + i01) * ne00_vec;
                    for (int64_t i00 = global_id; i00 < ne00_vec; i00 += work_group_size * item_ct1.get_group_range(2)) {
                        yv[iy + i00] = xv[ix + i00].template convert<sycl::half, sycl::rounding_mode::rte>();
                    }
                });
            return;
        }
    }

    sycl::range<3> global_size(ne02 * ne03, ne01, ceil_div(ne00, SYCL_DEQUANTIZE_BLOCK_SIZE));

    // decrease global range when it exceeds the max int
    // TODO: Downsample logic is separated from the kernel, a rewrite is desirable
    int64_t        downsized_workgroup = downsample_sycl_global_range(global_size[0], SYCL_DEQUANTIZE_BLOCK_SIZE);
    sycl::range<3> workgroup_size(1, 1, downsized_workgroup);

    queue->parallel_for(sycl::nd_range<3>(global_size * workgroup_size, workgroup_size), [=](sycl::nd_item<3> item_ct1) {
        convert_unary_nc<src_t>(vx, y, ne00, ne01, ne02, s01, s02, s03, item_ct1);
    });
}

template <typename src_t, typename dst_t>
static void convert_unary_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr queue) {
    convert_unary_nc_sycl<src_t>(vx, y, k, 1, 1, 1, k, k, k, queue);
}


static bool is_reordered_src0(const ggml_tensor * dst) {
    return dst->src[0]->extra &&
           ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder;
}

template <typename dst_t>
static to_t_sycl_t<dst_t> ggml_get_dequant_sycl(ggml_type type, ggml_tensor * dst) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_sycl<QK1_0, QR1_0, dequantize_q1_0, dst_t>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_sycl<QK2_0, QR2_0, dequantize_q2_0, dst_t>;
        case GGML_TYPE_Q4_0:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q4_0_sycl_reorder;
            } else if constexpr (std::is_same_v<dst_t, float>) {
                return dequantize_row_q4_0_sycl;
            } else {
                return dequantize_block_sycl<QK4_0, QR4_0, dequantize_q4_0, dst_t>;
            }
        case GGML_TYPE_Q4_1:
            if constexpr (std::is_same_v<dst_t, float>) {
                return dequantize_row_q4_1_sycl;
            } else {
                return dequantize_block_sycl<QK4_1, QR4_1, dequantize_q4_1, dst_t>;
            }
        case GGML_TYPE_Q5_0:
            return dequantize_block_sycl<QK5_0, QR5_0, dequantize_q5_0, dst_t>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_sycl<QK5_1, QR5_1, dequantize_q5_1, dst_t>;
        case GGML_TYPE_Q8_0:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q8_0_sycl_reorder;
            } else {
                return dequantize_block_sycl<QK8_0, QR8_0, dequantize_q8_0, dst_t>;
            }
        case GGML_TYPE_Q2_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q2_K_sycl_reorder;
            } else {
                return dequantize_row_q2_K_sycl;
            }
        case GGML_TYPE_Q3_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q3_K_sycl_reorder;
            } else {
                return dequantize_row_q3_K_sycl;
            }
        case GGML_TYPE_Q4_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q4_K_sycl_reorder;
            } else {
                return dequantize_row_q4_K_sycl;
            }
        case GGML_TYPE_Q5_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q5_K_sycl_reorder;
            } else {
                return dequantize_row_q5_K_sycl;
            }
        case GGML_TYPE_Q6_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q6_K_sycl_reorder;
            } else {
                return dequantize_row_q6_K_sycl;
            }
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_sycl;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_sycl;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_sycl;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_sycl;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_sycl;
        case GGML_TYPE_IQ3_XXS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq3_xxs_sycl_reorder;
            } else {
                return dequantize_row_iq3_xxs_sycl;
            }
        case GGML_TYPE_IQ3_S:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq3_s_sycl_reorder;
            } else {
                return dequantize_row_iq3_s_sycl;
            }
        case GGML_TYPE_IQ4_XS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq4_sycl_reorder<GGML_TYPE_IQ4_XS>;
            } else {
                return dequantize_row_iq4_xs_sycl;
            }
        case GGML_TYPE_IQ4_NL:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq4_sycl_reorder<GGML_TYPE_IQ4_NL>;
            } else {
                return dequantize_row_iq4_nl_sycl;
            }
        case GGML_TYPE_MXFP4:
            if (is_reordered_src0(dst)) {
                return dequantize_row_mxfp4_sycl_reorder;
            }
            return dequantize_row_mxfp4_sycl;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_sycl;
        case GGML_TYPE_F32:
            if constexpr (std::is_same_v<dst_t, sycl::half>) {
                return convert_unary_sycl<float>;
            }
            break;
        case GGML_TYPE_F16:
            if constexpr (std::is_same_v<dst_t, float>) {
                return convert_unary_sycl<sycl::half>;
            }
            break;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        case GGML_TYPE_F8_E4M3:
            return convert_unary_sycl<ggml_fp8_e4m3_t>;
        default:
            break;
    }
    GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
}

to_fp16_sycl_t ggml_get_to_fp16_sycl(ggml_type type, ggml_tensor * dst) {
    return ggml_get_dequant_sycl<sycl::half>(type, dst);
}

to_fp32_sycl_t ggml_get_to_fp32_sycl(ggml_type type, ggml_tensor *dst) {
    return ggml_get_dequant_sycl<float>(type, dst);
}


#ifdef GGML_SYCL_HAS_BF16
to_bf16_sycl_t ggml_get_to_bf16_sycl(ggml_type type, ggml_tensor * /*dst*/) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_sycl<float>;
        case GGML_TYPE_F16:
            return convert_unary_sycl<sycl::half>;
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
        default:
            GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
    }
}
#endif

to_fp16_nc_sycl_t ggml_get_to_fp16_nc_sycl(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_nc_sycl<float>;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_nc_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        case GGML_TYPE_Q1_0:
            return dequantize_block_nc_sycl<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_nc_sycl<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_nc_sycl<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_nc_sycl<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_nc_sycl<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_q8_0_nc_sycl;
        default:
            return nullptr;
    }
}
