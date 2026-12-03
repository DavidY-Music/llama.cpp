#include "fattn-dpas-prefill.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

// GGML_SYCL_SUPPORT_XMX=OFF builds skip ESIMD DPAS prefill, as do spir64_gen builds
// for sub-group 8 targets or compilers without ESIMD XMX headers.
#if !defined(GGML_SYCL_SUPPORT_XMX) || (defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16) || !defined(GGML_SYCL_MMVQ_HAS_XMX)
#define GGML_SYCL_FA_DPAS_PREFILL_BUILD 0
#else
#define GGML_SYCL_FA_DPAS_PREFILL_BUILD 1
#endif

#if GGML_SYCL_FA_DPAS_PREFILL_BUILD

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace ggml_sycl_fa_dpas_prefill {

namespace esimd  = sycl::ext::intel::esimd;
namespace syclex = sycl::ext::oneapi::experimental;

struct prefill_fa_params {
    const char * Q;
    const char * K;
    const char * V;
    float *      dst;
    sycl::half * dst_f16;
    float        scale;
    int          G;
    int          bq;
    int          nqc;
    int          ne01;
    int          ne02;
    int          ne11;
    int          n_active;
    int          shift;
    int          swa_window;
    int          ring_head;
    int          causal;
    int64_t      nb01, nb02;
    int64_t      nb11, nb12;
    int64_t      nb21, nb22;
    int64_t      dst_nb1, dst_nb2;
};

static bool support_arch(gpu_arch arch) {
    return arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31 ||
           arch == gpu_arch::intel_gpu_lnl_m   || arch == gpu_arch::intel_gpu_ptl_h   ||
           arch == gpu_arch::intel_gpu_ptl_u   || arch == gpu_arch::intel_gpu_wcl;
}

static bool dpas_prefill_enabled() {
    static const int val = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_PREFILL", 1);
    return val != 0;
}

// Load 256 dims (8 q8_0 blocks = 272 bytes contiguous, 16B aligned) as raw uint16_t[136].
static inline esimd::simd<uint16_t, 136> esimd_load_raw_272(const char * ptr) {
    auto w0 = esimd::block_load<uint32_t, 64>((const uint32_t *) ptr, esimd::overaligned_tag<16>{});
    auto w1 = esimd::block_load<uint32_t, 4>((const uint32_t *) (ptr + 256), esimd::overaligned_tag<16>{});
    esimd::simd<uint16_t, 136> hw;
    hw.select<128, 1>(0) = w0.bit_cast_view<uint16_t>();
    hw.select<8, 1>(128) = w1.bit_cast_view<uint16_t>();
    return hw;
}

// Stage K [BK x D] into VNNI SLM layout with cyclic ring wrap for SWA_BR.
template <int D, int BK, int NSG, uint32_t SK_BLK_BYTES>
static inline void esimd_stage_k_whole(
        uint32_t sK_base,
        const char * Kh,
        int64_t nb11,
        int t0,
        int k_end,
        int ring_head,
        int ne11,
        int tid) {
    static_assert(D % 256 == 0, "D must be multiple of 256");
    constexpr int NB2 = D / 16;
    constexpr int NCHUNKS = D / 256;
    for (int task = tid; task < BK; task += NSG) {
        const int  kg    = task >> 4;
        const int  k_loc = task & 15;
        const int  j     = t0 + task;
        const bool valid = (j < k_end);
        int k_phys = j + ring_head;
        if (k_phys >= ne11) {
            k_phys -= ne11;
        }
        const char * kptr = Kh + (int64_t) k_phys * nb11;

#pragma unroll
        for (int ch = 0; ch < NCHUNKS; ++ch) {
            esimd::simd<uint32_t, 128> k_dw(0);
            if (valid) {
                esimd::simd<uint16_t, 136> hw = esimd_load_raw_272(kptr + ch * 272);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const sycl::half dk = sycl::bit_cast<sycl::half>((uint16_t) hw[b * 17]);
                    esimd::simd<uint16_t, 16> qs16 = hw.select<16, 1>(b * 17 + 1);
                    esimd::simd<sycl::half, 32> vf = qs16.bit_cast_view<int8_t>();
                    vf *= dk;
                    k_dw.select<16, 1>(b * 16) = vf.bit_cast_view<uint32_t>();
                }
            }
            const uint32_t base_k = sK_base + (uint32_t) ((kg * NB2 + ch * 16) * SK_BLK_BYTES + k_loc * 4);
            esimd::simd<uint32_t, 16> offs(base_k, SK_BLK_BYTES);
            {
                esimd::simd<uint32_t, 64> E0 = k_dw.select<64, 2>(0);
                esimd::simd<uint32_t, 32> EE = E0.select<32, 2>(0);
                esimd::slm_scatter<uint32_t>(offs + 0u,   esimd::simd<uint32_t, 16>(EE.select<16, 2>(0)));
                esimd::slm_scatter<uint32_t>(offs + 256u, esimd::simd<uint32_t, 16>(EE.select<16, 2>(1)));
                esimd::simd<uint32_t, 32> EO = E0.select<32, 2>(1);
                esimd::slm_scatter<uint32_t>(offs + 128u, esimd::simd<uint32_t, 16>(EO.select<16, 2>(0)));
                esimd::slm_scatter<uint32_t>(offs + 384u, esimd::simd<uint32_t, 16>(EO.select<16, 2>(1)));
            }
            {
                esimd::simd<uint32_t, 64> O0 = k_dw.select<64, 2>(1);
                esimd::simd<uint32_t, 32> OE = O0.select<32, 2>(0);
                esimd::slm_scatter<uint32_t>(offs + 64u,  esimd::simd<uint32_t, 16>(OE.select<16, 2>(0)));
                esimd::slm_scatter<uint32_t>(offs + 320u, esimd::simd<uint32_t, 16>(OE.select<16, 2>(1)));
                esimd::simd<uint32_t, 32> OO = O0.select<32, 2>(1);
                esimd::slm_scatter<uint32_t>(offs + 192u, esimd::simd<uint32_t, 16>(OO.select<16, 2>(0)));
                esimd::slm_scatter<uint32_t>(offs + 448u, esimd::simd<uint32_t, 16>(OO.select<16, 2>(1)));
            }
        }
    }
}

// Stage V [BK x D] into VNNI SLM layout with cyclic ring wrap for SWA_BR.
template <int D, int BK, int NSG, uint32_t SV_BLK_BYTES>
static inline void esimd_stage_v_whole(
        uint32_t sV_base,
        const char * Vh,
        int64_t nb21,
        int t0,
        int k_end,
        int ring_head,
        int ne11,
        int tid) {
    static_assert(D % 256 == 0, "D must be multiple of 256");
    constexpr int NB2 = D / 16;
    constexpr int KG = BK / 16;
    constexpr int NTASKS = KG * 8;
    constexpr int NCHUNKS = D / 256;
    for (int task = tid; task < NTASKS; task += NSG) {
        const int  kg  = task >> 3;
        const int  kp  = task & 7;
        const int  j0  = t0 + kg * 16 + 2 * kp;
        const int  j1  = j0 + 1;
        const bool ok0 = (j0 < k_end);
        const bool ok1 = (j1 < k_end);
        int kp0 = j0 + ring_head;
        if (kp0 >= ne11) {
            kp0 -= ne11;
        }
        int kp1 = j1 + ring_head;
        if (kp1 >= ne11) {
            kp1 -= ne11;
        }
        const char * p0 = Vh + (int64_t) kp0 * nb21;
        const char * p1 = Vh + (int64_t) kp1 * nb21;

#pragma unroll
        for (int ch = 0; ch < NCHUNKS; ++ch) {
            esimd::simd<uint16_t, 136> hw0(0);
            esimd::simd<uint16_t, 136> hw1(0);
            if (ok0) {
                hw0 = esimd_load_raw_272(p0 + ch * 272);
            }
            if (ok1) {
                hw1 = esimd_load_raw_272(p1 + ch * 272);
            }

#pragma unroll
            for (int b = 0; b < 8; ++b) {
                esimd::simd<sycl::half, 32> vf0(0);
                esimd::simd<sycl::half, 32> vf1(0);
                if (ok0) {
                    const sycl::half dk0 = sycl::bit_cast<sycl::half>((uint16_t) hw0[b * 17]);
                    esimd::simd<uint16_t, 16> qs0 = hw0.select<16, 1>(b * 17 + 1);
                    vf0 = qs0.bit_cast_view<int8_t>();
                    vf0 *= dk0;
                }
                if (ok1) {
                    const sycl::half dk1 = sycl::bit_cast<sycl::half>((uint16_t) hw1[b * 17]);
                    esimd::simd<uint16_t, 16> qs1 = hw1.select<16, 1>(b * 17 + 1);
                    vf1 = qs1.bit_cast_view<int8_t>();
                    vf1 *= dk1;
                }
                esimd::simd<sycl::half, 32> pk0, pk1;
                pk0.select<16, 2>(0) = vf0.select<16, 1>(0);
                pk0.select<16, 2>(1) = vf1.select<16, 1>(0);
                pk1.select<16, 2>(0) = vf0.select<16, 1>(16);
                pk1.select<16, 2>(1) = vf1.select<16, 1>(16);

                const uint32_t off0 = sV_base + (uint32_t) ((kg * NB2 + ch * 16 + 2 * b + 0) * SV_BLK_BYTES + kp * 64);
                const uint32_t off1 = sV_base + (uint32_t) ((kg * NB2 + ch * 16 + 2 * b + 1) * SV_BLK_BYTES + kp * 64);
                esimd::simd<uint32_t, 16> d0 = pk0.bit_cast_view<uint32_t>();
                esimd::simd<uint32_t, 16> d1 = pk1.bit_cast_view<uint32_t>();
                esimd::slm_block_store<uint32_t, 16>(off0, d0, esimd::overaligned_tag<16>{});
                esimd::slm_block_store<uint32_t, 16>(off1, d1, esimd::overaligned_tag<16>{});
            }
        }
    }
}

// Vectorized 8-row online softmax + O rescale + P->half conversion.
template <int MR, int KG, int NB2_ACC>
static inline void esimd_softmax_rescale_pack_p(
        esimd::simd<uint32_t, KG * 128> & sp_buf,
        esimd::simd<float, 128> (&O_reg)[NB2_ACC],
        esimd::simd<float, MR> & m_old,
        esimd::simd<float, MR> & l_old) {
    static_assert(MR == 8, "MR=8 vectorized reduction");
    auto S_all = sp_buf.template bit_cast_view<float>();
    esimd::simd<float, 8> m_new;
    {
        esimd::simd<float, 128> smax = S_all.template select<128, 1>(0);
#pragma unroll
        for (int kg = 1; kg < KG; ++kg) {
            smax = esimd::max<float, 128>(smax, S_all.template select<128, 1>(kg * 128));
        }
        esimd::simd<float, 64> s8 = esimd::max<float, 64>(smax.select<64, 2>(0), smax.select<64, 2>(1));
        esimd::simd<float, 32> s4 = esimd::max<float, 32>(s8.select<32, 2>(0), s8.select<32, 2>(1));
        esimd::simd<float, 16> s2 = esimd::max<float, 16>(s4.select<16, 2>(0), s4.select<16, 2>(1));
        esimd::simd<float, 8> rmax8 = esimd::max<float, 8>(s2.select<8, 2>(0), s2.select<8, 2>(1));
        m_new = esimd::max<float, 8>(m_old, rmax8);
    }

    {
        esimd::simd<float, 8> alpha = esimd::exp2<float, 8>(m_old - m_new);
        l_old *= alpha;
        m_old = m_new;
        esimd::simd<float, 128> alpha128 = alpha.template replicate_vs_w_hs<8, 1, 16, 0>(0);
#pragma unroll
        for (int b2 = 0; b2 < NB2_ACC; ++b2) {
            O_reg[b2] *= alpha128;
        }
    }

    {
        esimd::simd<float, 128> mnew128 = m_new.template replicate_vs_w_hs<8, 1, 16, 0>(0);
        esimd::simd<float, 128> psum(0.0f);
        auto P_all = sp_buf.template bit_cast_view<sycl::half>();
#pragma unroll
        for (int kg = 0; kg < KG; ++kg) {
            esimd::simd<float, 128> pf = esimd::exp2<float, 128>(S_all.template select<128, 1>(kg * 128) - mnew128);
            psum += pf;
            esimd::simd<sycl::half, 128> pk = pf;
            P_all.template select<128, 1>(kg * 128) = pk;
        }
        esimd::simd<float, 64> p8 = psum.select<64, 2>(0) + psum.select<64, 2>(1);
        esimd::simd<float, 32> p4 = p8.select<32, 2>(0) + p8.select<32, 2>(1);
        esimd::simd<float, 16> p2 = p4.select<16, 2>(0) + p4.select<16, 2>(1);
        l_old += p2.select<8, 2>(0) + p2.select<8, 2>(1);
    }
}

// D = 256, MR = 8 (dpas.hf.hf.8.8), Q and O held in GRFs.
template <int D, int BK, int NSG, bool WRITE_F16, uint32_t SK_BLK_BYTES = ((BK < 64) ? 520u : 512u)>
struct EsimdFaD256Kernel {
    static_assert(D == 256, "EsimdFaD256Kernel specializes D=256");
    static_assert(BK == 32 || BK == 48 || BK == 64, "BK must be 32, 48, or 64");
    static constexpr int MR   = 8;
    static constexpr int RMAX = NSG * MR;
    static constexpr int NB2  = D / 16;
    static constexpr int KG   = BK / 16;
    static constexpr uint32_t SV_BLK_BYTES = 512u;
    static constexpr uint32_t SK_BYTES     = (uint32_t) (KG * NB2) * SK_BLK_BYTES;
    static constexpr uint32_t SV_BYTES     = (uint32_t) (KG * NB2) * SV_BLK_BYTES;
    static constexpr uint32_t SLM_BYTES    = SK_BYTES + SV_BYTES;

    prefill_fa_params p;

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<SLM_BYTES>();

        const int tid = (int) it.get_local_id(2);
        const int kvh = (int) it.get_group(0);
        const int qc  = (int) it.get_group(1);
        const int c0  = qc * p.bq;
        if (c0 >= p.ne01) {
            return;
        }

        const int G = p.G;
        // Cap R at p.bq * G so non-divisor G values never overlap the next query chunk.
        const int nq_left = p.ne01 - c0;
        const int R       = ((p.bq < nq_left) ? p.bq : nq_left) * G;
        const int r_base  = tid * MR;

        constexpr float LOG2E    = 1.4426950408889634f;
        constexpr float MINF_VAL = -1.0e30f;
        constexpr float NEG_INF  = -std::numeric_limits<float>::infinity();
        const float q_mult       = p.scale * LOG2E;

        constexpr uint32_t SK_BASE = 0u;
        constexpr uint32_t SV_BASE = SK_BYTES;

        const int c_hi  = ((p.ne01 - 1) < (c0 + p.bq - 1)) ? (p.ne01 - 1) : (c0 + p.bq - 1);
        const int k_lo  = (p.causal && p.swa_window > 0) ? ((0 > (p.shift + c0 - (p.swa_window - 1))) ? 0 : (p.shift + c0 - (p.swa_window - 1))) : 0;
        const int k_end = p.causal ? ((p.n_active < (p.shift + c_hi + 1)) ? p.n_active : (p.shift + c_hi + 1)) : p.n_active;

        esimd::simd<sycl::half, 128> Q_reg[NB2];
        int  row_c[MR];
        bool row_valid[MR];
        int  pos_min = 0x7fffffff;
        int  pos_max = -0x7fffffff;
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            const int r = r_base + m;
            const int c = c0 + r / G;
            row_c[m]     = c;
            row_valid[m] = (r < R && c < p.ne01);
            if (row_valid[m]) {
                const int pq = p.shift + c;
                if (pq < pos_min) {
                    pos_min = pq;
                }
                if (pq > pos_max) {
                    pos_max = pq;
                }
                const float * qr = (const float *) (p.Q + (int64_t) c * p.nb01 + (int64_t) (kvh * G + (r % G)) * p.nb02);
#pragma unroll
                for (int qchunk = 0; qchunk < 4; ++qchunk) {
                    auto qf = esimd::block_load<float, 64>(qr + qchunk * 64, esimd::overaligned_tag<16>{}) * q_mult;
                    esimd::simd<sycl::half, 64> qh = qf;
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        Q_reg[qchunk * 4 + s].template select<16, 1>(m * 16) = qh.select<16, 1>(s * 16);
                    }
                }
            } else {
                esimd::simd<sycl::half, 16> z16(0);
#pragma unroll
                for (int b2 = 0; b2 < NB2; ++b2) {
                    Q_reg[b2].template select<16, 1>(m * 16) = z16;
                }
            }
        }

        esimd::simd<float, 128> O_reg[NB2];
#pragma unroll
        for (int b2 = 0; b2 < NB2; ++b2) {
            O_reg[b2] = 0.0f;
        }
        esimd::simd<float, MR> m_old(MINF_VAL);
        esimd::simd<float, MR> l_old(0.0f);

        const char * Kh = p.K + (int64_t) kvh * p.nb12;
        const char * Vh = p.V + (int64_t) kvh * p.nb22;
        constexpr uint32_t K_ALIGN = (SK_BLK_BYTES % 16 == 0) ? 16u : 8u;

        for (int t0 = k_lo; t0 < k_end; t0 += BK) {
            esimd_stage_k_whole<D, BK, NSG, SK_BLK_BYTES>(SK_BASE, Kh, p.nb11, t0, k_end, p.ring_head, p.ne11, tid);
            esimd_stage_v_whole<D, BK, NSG, SV_BLK_BYTES>(SV_BASE, Vh, p.nb21, t0, k_end, p.ring_head, p.ne11, tid);
            esimd::barrier();

            {
                esimd::simd<uint32_t, KG * 128> sp_buf;
                auto S_all = sp_buf.template bit_cast_view<float>();
                for (int kg = 0; kg < KG; ++kg) {
                    esimd::simd<float, 128> s_acc(0.0f);
                    for (int b2 = 0; b2 < NB2; ++b2) {
                        const uint32_t off = SK_BASE + (uint32_t) (kg * NB2 + b2) * SK_BLK_BYTES;
                        esimd::simd<sycl::half, 256> bk = esimd::slm_block_load<sycl::half, 256>(off, esimd::overaligned_tag<K_ALIGN>{});
                        s_acc = esimd::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, bk, Q_reg[b2]);
                    }
                    S_all.template select<128, 1>(kg * 128) = s_acc;
                }

                const bool all_valid = (pos_min <= pos_max) &&
                                       (t0 + BK <= k_end) &&
                                       (!p.causal || ((t0 + BK - 1 <= pos_min) &&
                                                      (p.swa_window == 0 || t0 >= pos_max - (p.swa_window - 1))));
                if (!all_valid) {
                    for (int m = 0; m < MR; ++m) {
                        if (row_valid[m]) {
                            const int pos_q = p.shift + row_c[m];
                            const int j_lo  = (p.causal && p.swa_window > 0) ? (pos_q - (p.swa_window - 1)) : 0;
                            const int j_hi  = p.causal ? ((pos_q < (k_end - 1)) ? pos_q : (k_end - 1)) : (k_end - 1);
                            for (int kg = 0; kg < KG; ++kg) {
                                const int j0 = t0 + kg * 16;
                                if (j0 > j_hi || j0 + 15 < j_lo) {
                                    S_all.template select<16, 1>(kg * 128 + m * 16) = esimd::simd<float, 16>(NEG_INF);
                                } else if (j0 < j_lo || j0 + 15 > j_hi) {
                                    esimd::simd<int, 16> jv(j0, 1);
                                    esimd::simd_mask<16> bad = (jv < j_lo) | (jv > j_hi);
                                    esimd::simd<float, 16> rs = S_all.template select<16, 1>(kg * 128 + m * 16);
                                    rs.merge(NEG_INF, bad);
                                    S_all.template select<16, 1>(kg * 128 + m * 16) = rs;
                                }
                            }
                        } else {
                            esimd::simd<float, 16> infv(NEG_INF);
                            for (int kg = 0; kg < KG; ++kg) {
                                S_all.template select<16, 1>(kg * 128 + m * 16) = infv;
                            }
                        }
                    }
                }

                esimd_softmax_rescale_pack_p<MR, KG, NB2>(sp_buf, O_reg, m_old, l_old);

                auto P_all = sp_buf.template bit_cast_view<sycl::half>();
                for (int kg = 0; kg < KG; ++kg) {
                    esimd::simd<sycl::half, 128> pa = P_all.template select<128, 1>(kg * 128);
                    for (int b2 = 0; b2 < NB2; ++b2) {
                        const uint32_t off = SV_BASE + (uint32_t) (kg * NB2 + b2) * SV_BLK_BYTES;
                        esimd::simd<sycl::half, 256> bv = esimd::slm_block_load<sycl::half, 256>(off, esimd::overaligned_tag<16>{});
                        O_reg[b2] = esimd::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(O_reg[b2], bv, pa);
                    }
                }
            }
            esimd::barrier();
        }

        if (r_base < R) {
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (row_valid[m]) {
                    const int     r     = r_base + m;
                    const int     c     = row_c[m];
                    const int     head  = kvh * G + (r % G);
                    const float   lv    = (float) l_old[m];
                    const float   inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;

                    float * dst_ptr = (float *) ((char *) p.dst + (int64_t) c * p.dst_nb2 + (int64_t) head * p.dst_nb1);
                    sycl::half * dst16_ptr = nullptr;
                    if constexpr (WRITE_F16) {
                        const int64_t jdu = (int64_t) c * p.ne02 + head;
                        dst16_ptr = p.dst_f16 ? (p.dst_f16 + jdu * D) : nullptr;
                    }
#pragma unroll
                    for (int qchunk = 0; qchunk < 4; ++qchunk) {
                        esimd::simd<float, 64> out_f;
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            out_f.select<16, 1>(s * 16) = O_reg[qchunk * 4 + s].template select<16, 1>(m * 16) * inv_l;
                        }
                        esimd::block_store<float, 64>(dst_ptr + qchunk * 64, out_f, esimd::overaligned_tag<16>{});
                        if constexpr (WRITE_F16) {
                            if (dst16_ptr) {
                                esimd::simd<sycl::half, 64> out_h = out_f;
                                esimd::block_store<sycl::half, 64>(dst16_ptr + qchunk * 64, out_h, esimd::overaligned_tag<16>{});
                            }
                        }
                    }
                }
            }
        }
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{ sycl::ext::intel::experimental::grf_size<256> };
    }
};

// D = 512 split across dh=0,1 halves (256 dims each), MR = 8 (dpas.hf.hf.8.8).
template <int D, int BK, int NSG, bool WRITE_F16>
struct EsimdFaD512SplitRc8Kernel {
    static_assert(D == 512, "EsimdFaD512SplitRc8Kernel specializes D=512");
    static_assert(BK == 32 || BK == 48 || BK == 64, "BK must be 32, 48, or 64");
    static_assert(NSG % 2 == 0, "NSG must be even");
    static constexpr int  MR           = 8;
    static constexpr int  NR_GROUPS    = NSG / 2;
    static constexpr int  RMAX         = NR_GROUPS * MR;
    static constexpr int  NB2_ALL      = D / 16;
    static constexpr int  NB2_HALF     = 16;
    static constexpr int  KG           = BK / 16;
    static constexpr bool SHARE_KV     = (BK == 64);
    static constexpr bool ONE_S_BUF    = (BK >= 48);
    static constexpr uint32_t SK_BLK_BYTES = 520u;
    static constexpr uint32_t SV_BLK_BYTES = 512u;
    static constexpr uint32_t SK_BYTES     = (uint32_t) (KG * NB2_ALL) * SK_BLK_BYTES;
    static constexpr uint32_t SV_BYTES     = (uint32_t) (KG * NB2_ALL) * SV_BLK_BYTES;
    static constexpr uint32_t S_BYTES      = (uint32_t) (RMAX * BK * 4);
    static constexpr uint32_t SK_BASE      = 0u;
    static constexpr uint32_t SV_BASE      = SHARE_KV ? 0u : SK_BYTES;
    static constexpr uint32_t SS0_BASE     = SHARE_KV ? SK_BYTES : (SK_BYTES + SV_BYTES);
    static constexpr uint32_t SS1_BASE     = ONE_S_BUF ? SS0_BASE : (SK_BYTES + SV_BYTES + S_BYTES);
    static constexpr uint32_t SLM_BYTES    = SHARE_KV ? (SK_BYTES + S_BYTES) : (SK_BYTES + SV_BYTES + (ONE_S_BUF ? S_BYTES : 2u * S_BYTES));
    static_assert(SLM_BYTES <= 131072u, "SLM exceeds 128 KiB");

    prefill_fa_params p;

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<SLM_BYTES>();

        const int tid = (int) it.get_local_id(2);
        const int rm  = tid >> 1;
        const int dh  = tid & 1;
        const int kvh = (int) it.get_group(0);
        const int qc  = (int) it.get_group(1);
        const int c0  = qc * p.bq;
        if (c0 >= p.ne01) {
            return;
        }

        const int G       = p.G;
        const int nq_left = p.ne01 - c0;
        const int R       = ((p.bq < nq_left) ? p.bq : nq_left) * G;
        const int r_base  = rm * MR;
        const int pos_min = p.shift + c0 + r_base / G;
        const int r_last  = (r_base + MR - 1 < R) ? (r_base + MR - 1) : (R - 1);
        const int pos_max = (r_last >= r_base) ? (p.shift + c0 + r_last / G) : pos_min;

        constexpr float LOG2E    = 1.4426950408889634f;
        constexpr float MINF_VAL = -1.0e30f;
        constexpr float NEG_INF  = -std::numeric_limits<float>::infinity();
        const float q_mult       = p.scale * LOG2E;

        esimd::simd<sycl::half, 128> Q_reg[NB2_HALF];
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            const int r = r_base + m;
            const int c = c0 + r / G;
            if (r < R && c < p.ne01) {
                const float * qr = (const float *) (p.Q + (int64_t) c * p.nb01 + (int64_t) (kvh * G + (r % G)) * p.nb02) + dh * 256;
#pragma unroll
                for (int qchunk = 0; qchunk < 4; ++qchunk) {
                    auto qf = esimd::block_load<float, 64>(qr + qchunk * 64, esimd::overaligned_tag<16>{}) * q_mult;
                    esimd::simd<sycl::half, 64> qh = qf;
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        Q_reg[qchunk * 4 + s].template select<16, 1>(m * 16) = qh.select<16, 1>(s * 16);
                    }
                }
            } else {
                esimd::simd<sycl::half, 16> z16(0);
#pragma unroll
                for (int b2 = 0; b2 < NB2_HALF; ++b2) {
                    Q_reg[b2].template select<16, 1>(m * 16) = z16;
                }
            }
        }

        esimd::simd<float, 128> O_reg[NB2_HALF];
#pragma unroll
        for (int b2 = 0; b2 < NB2_HALF; ++b2) {
            O_reg[b2] = 0.0f;
        }
        esimd::simd<float, MR> m_old(MINF_VAL);
        esimd::simd<float, MR> l_old(0.0f);

        const int c_hi  = ((p.ne01 - 1) < (c0 + p.bq - 1)) ? (p.ne01 - 1) : (c0 + p.bq - 1);
        const int k_lo  = (p.causal && p.swa_window > 0) ? ((0 > (p.shift + c0 - (p.swa_window - 1))) ? 0 : (p.shift + c0 - (p.swa_window - 1))) : 0;
        const int k_end = p.causal ? ((p.n_active < (p.shift + c_hi + 1)) ? p.n_active : (p.shift + c_hi + 1)) : p.n_active;

        const char * Kh = p.K + (int64_t) kvh * p.nb12;
        const char * Vh = p.V + (int64_t) kvh * p.nb22;

        const uint32_t rm_s0_off = SS0_BASE + (uint32_t) (rm * KG * 512);
        const uint32_t rm_s1_off = SS1_BASE + (uint32_t) (rm * KG * 512);
        constexpr uint32_t K_ALIGN = (SK_BLK_BYTES % 16 == 0) ? 16u : 8u;

        for (int t0 = k_lo; t0 < k_end; t0 += BK) {
            esimd_stage_k_whole<D, BK, NSG, SK_BLK_BYTES>(SK_BASE, Kh, p.nb11, t0, k_end, p.ring_head, p.ne11, tid);
            if constexpr (!SHARE_KV) {
                esimd_stage_v_whole<D, BK, NSG, SV_BLK_BYTES>(SV_BASE, Vh, p.nb21, t0, k_end, p.ring_head, p.ne11, tid);
            }
            esimd::barrier();

            {
                esimd::simd<uint32_t, KG * 128> sp_buf;
                auto S_all = sp_buf.template bit_cast_view<float>();
                for (int kg = 0; kg < KG; ++kg) {
                    esimd::simd<float, 128> s_acc(0.0f);
                    for (int b2_loc = 0; b2_loc < NB2_HALF; ++b2_loc) {
                        const int b2 = dh * NB2_HALF + b2_loc;
                        const uint32_t off = SK_BASE + (uint32_t) (kg * NB2_ALL + b2) * SK_BLK_BYTES;
                        esimd::simd<sycl::half, 256> bk = esimd::slm_block_load<sycl::half, 256>(off, esimd::overaligned_tag<K_ALIGN>{});
                        s_acc = esimd::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, bk, Q_reg[b2_loc]);
                    }
                    S_all.template select<128, 1>(kg * 128) = s_acc;
                    if constexpr (ONE_S_BUF) {
                        if (dh == 0) {
                            esimd::slm_block_store<float, 128>(rm_s0_off + (uint32_t) (kg * 512), s_acc, esimd::overaligned_tag<16>{});
                        }
                    } else {
                        const uint32_t dst_off = (dh == 0) ? (rm_s0_off + (uint32_t) (kg * 512)) : (rm_s1_off + (uint32_t) (kg * 512));
                        esimd::slm_block_store<float, 128>(dst_off, s_acc, esimd::overaligned_tag<16>{});
                    }
                }
                esimd::barrier();

                if constexpr (ONE_S_BUF) {
                    if (dh == 1) {
                        for (int kg = 0; kg < KG; ++kg) {
                            auto s0 = esimd::slm_block_load<float, 128>(rm_s0_off + (uint32_t) (kg * 512), esimd::overaligned_tag<16>{});
                            esimd::simd<float, 128> s_sum = s0 + S_all.template select<128, 1>(kg * 128);
                            esimd::slm_block_store<float, 128>(rm_s0_off + (uint32_t) (kg * 512), s_sum, esimd::overaligned_tag<16>{});
                        }
                    }
                    esimd::barrier();
                    if constexpr (SHARE_KV) {
                        esimd_stage_v_whole<D, BK, NSG, SV_BLK_BYTES>(SV_BASE, Vh, p.nb21, t0, k_end, p.ring_head, p.ne11, tid);
                        esimd::barrier();
                    }
                    for (int kg = 0; kg < KG; ++kg) {
                        S_all.template select<128, 1>(kg * 128) = esimd::slm_block_load<float, 128>(rm_s0_off + (uint32_t) (kg * 512), esimd::overaligned_tag<16>{});
                    }
                } else {
                    for (int kg = 0; kg < KG; ++kg) {
                        const uint32_t other_off = (dh == 0) ? (rm_s1_off + (uint32_t) (kg * 512)) : (rm_s0_off + (uint32_t) (kg * 512));
                        S_all.template select<128, 1>(kg * 128) += esimd::slm_block_load<float, 128>(other_off, esimd::overaligned_tag<16>{});
                    }
                }

                const bool all_valid = (t0 + BK <= k_end) &&
                                       (!p.causal || ((t0 + BK - 1 <= pos_min) &&
                                                      (p.swa_window == 0 || t0 >= pos_max - (p.swa_window - 1))));
                if (!all_valid) {
                    for (int m = 0; m < MR; ++m) {
                        const int r = r_base + m;
                        const int c = c0 + r / G;
                        if (r < R && c < p.ne01) {
                            const int pos_q = p.shift + c;
                            const int j_lo  = (p.causal && p.swa_window > 0) ? (pos_q - (p.swa_window - 1)) : 0;
                            const int j_hi  = p.causal ? ((pos_q < (k_end - 1)) ? pos_q : (k_end - 1)) : (k_end - 1);
                            for (int kg = 0; kg < KG; ++kg) {
                                const int j0 = t0 + kg * 16;
                                if (j0 > j_hi || j0 + 15 < j_lo) {
                                    S_all.template select<16, 1>(kg * 128 + m * 16) = esimd::simd<float, 16>(NEG_INF);
                                } else if (j0 < j_lo || j0 + 15 > j_hi) {
                                    esimd::simd<int, 16> jv(j0, 1);
                                    esimd::simd<float, 16> rs = S_all.template select<16, 1>(kg * 128 + m * 16);
                                    rs.merge(NEG_INF, (jv < j_lo) | (jv > j_hi));
                                    S_all.template select<16, 1>(kg * 128 + m * 16) = rs;
                                }
                            }
                        } else {
                            esimd::simd<float, 16> infv(NEG_INF);
                            for (int kg = 0; kg < KG; ++kg) {
                                S_all.template select<16, 1>(kg * 128 + m * 16) = infv;
                            }
                        }
                    }
                }

                esimd_softmax_rescale_pack_p<MR, KG, NB2_HALF>(sp_buf, O_reg, m_old, l_old);

                auto P_all = sp_buf.template bit_cast_view<sycl::half>();
                for (int kg = 0; kg < KG; ++kg) {
                    esimd::simd<sycl::half, 128> pa = P_all.template select<128, 1>(kg * 128);
                    for (int b2_loc = 0; b2_loc < NB2_HALF; ++b2_loc) {
                        const int b2 = dh * NB2_HALF + b2_loc;
                        const uint32_t off = SV_BASE + (uint32_t) (kg * NB2_ALL + b2) * SV_BLK_BYTES;
                        esimd::simd<sycl::half, 256> bv = esimd::slm_block_load<sycl::half, 256>(off, esimd::overaligned_tag<16>{});
                        O_reg[b2_loc] = esimd::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(O_reg[b2_loc], bv, pa);
                    }
                }
            }
            esimd::barrier();
        }

        if (r_base < R) {
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const int r = r_base + m;
                const int c = c0 + r / G;
                if (r < R && c < p.ne01) {
                    const int   head  = kvh * G + (r % G);
                    const float lv    = (float) l_old[m];
                    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;

                    float * dst_ptr = (float *) ((char *) p.dst + (int64_t) c * p.dst_nb2 + (int64_t) head * p.dst_nb1) + dh * 256;
                    sycl::half * dst16_ptr = nullptr;
                    if constexpr (WRITE_F16) {
                        const int64_t jdu = (int64_t) c * p.ne02 + head;
                        dst16_ptr = p.dst_f16 ? (p.dst_f16 + jdu * D + dh * 256) : nullptr;
                    }
#pragma unroll
                    for (int qchunk = 0; qchunk < 4; ++qchunk) {
                        esimd::simd<float, 64> out_f;
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            out_f.select<16, 1>(s * 16) = O_reg[qchunk * 4 + s].template select<16, 1>(m * 16) * inv_l;
                        }
                        esimd::block_store<float, 64>(dst_ptr + qchunk * 64, out_f, esimd::overaligned_tag<16>{});
                        if constexpr (WRITE_F16) {
                            if (dst16_ptr) {
                                esimd::simd<sycl::half, 64> out_h = out_f;
                                esimd::block_store<sycl::half, 64>(dst16_ptr + qchunk * 64, out_h, esimd::overaligned_tag<16>{});
                            }
                        }
                    }
                }
            }
        }
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{ sycl::ext::intel::experimental::grf_size<256> };
    }
};

template <int D, int BK, int NSG, int ARCH, bool WRITE_F16>
static void launch_esimd_fa(const prefill_fa_params & p, int nkvh, sycl::queue * stream) {
    const sycl::nd_range<3> ndr(
        sycl::range<3>((size_t) nkvh, (size_t) p.nqc, (size_t) NSG),
        sycl::range<3>(1, 1, (size_t) NSG));
    stream->submit([&](sycl::handler & cgh) {
        if constexpr (ARCH == 0) {
            cgh.parallel_for(ndr, EsimdFaD256Kernel<D, BK, NSG, WRITE_F16>{ p });
        } else {
            cgh.parallel_for(ndr, EsimdFaD512SplitRc8Kernel<D, BK, NSG, WRITE_F16>{ p });
        }
    });
}

} // namespace ggml_sycl_fa_dpas_prefill

#endif // GGML_SYCL_FA_DPAS_PREFILL_BUILD

bool ggml_sycl_flash_attn_ext_dpas_prefill_supported(int device, const ggml_tensor * dst) {
#if !GGML_SYCL_FA_DPAS_PREFILL_BUILD
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#else
    if (device < 0 || device >= GGML_SYCL_MAX_DEVICES || dst == nullptr) {
        return false;
    }
    if (!ggml_sycl_fa_dpas_prefill::dpas_prefill_enabled() ||
        !ggml_sycl_fa_dpas_prefill::support_arch(ggml_sycl_info().devices[device].hw_info.arch)) {
        return false;
    }

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    if (!Q || !K || !V || sinks != nullptr || dst->src[5] != nullptr) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if ((K->ne[0] != 256 && K->ne[0] != 512) || V->ne[0] != K->ne[0] || Q->ne[0] != K->ne[0]) {
        return false;
    }
    if (Q->ne[1] < 32 || K->ne[1] < 1 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (Q->ne[1] > std::numeric_limits<int32_t>::max() || K->ne[1] > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    if (K->ne[2] < 1 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    const int64_t G = Q->ne[2] / K->ne[2];
    if (G < 1 || G > 8) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // Q/dst 64-element block_load/store and K/V 272-byte block_load require 16-byte alignment.
    if (Q->nb[0] != sizeof(float) || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 ||
        (uintptr_t) Q->data % 16 != 0 || Q->view_offs % 16 != 0) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] % 16 != 0 || dst->nb[2] % 16 != 0 ||
        (uintptr_t) dst->data % 16 != 0 || dst->view_offs % 16 != 0) {
        return false;
    }
    for (const ggml_tensor * t : { K, V }) {
        if (t->nb[0] != sizeof(block_q8_0) || t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 ||
            (uintptr_t) t->data % 16 != 0 || t->view_offs % 16 != 0) {
            return false;
        }
    }

    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            mask->ne[0] != K->ne[1] || mask->ne[1] != Q->ne[1]) {
            return false;
        }
        const bool is_causal_br = ggml_is_causal_br(mask);
        const bool is_swa_br    = ggml_is_swa_br(mask);
        if (is_causal_br == is_swa_br) {
            return false;
        }
        // uniform masks share query 0 across rows, so fall back to materialized 2D mask paths
        if ((is_causal_br && ggml_get_causal_br_uniform(mask)) ||
            (is_swa_br && ggml_get_swa_br_uniform(mask))) {
            return false;
        }
        if (is_causal_br) {
            const int64_t n_act = ggml_get_causal_br_n_kv(mask);
            if (n_act < Q->ne[1] || n_act > K->ne[1]) {
                return false;
            }
        } else {
            int64_t n_act = 0, n_swa = 0, ring_head = 0, q_shift = 0;
            ggml_get_swa_br_params(mask, &n_act, &n_swa, &ring_head, &q_shift);
            if (n_act <= 0 || n_act > K->ne[1] || n_swa <= 0 ||
                ring_head < 0 || ring_head >= K->ne[1] ||
                n_swa > std::numeric_limits<int32_t>::max() ||
                q_shift < std::numeric_limits<int32_t>::min() ||
                q_shift > std::numeric_limits<int32_t>::max()) {
                return false;
            }
        }
    }
    return true;
#endif
}

void ggml_sycl_flash_attn_ext_dpas_prefill(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
#if !GGML_SYCL_FA_DPAS_PREFILL_BUILD
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fattn-dpas-prefill: not built for this target");
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int d   = (int) K->ne[0];
    const int q   = (int) Q->ne[1];
    const int H   = (int) Q->ne[2];
    const int Hkv = (int) K->ne[2];
    const int G   = H / Hkv;
    const int bq  = 128 / G;

    int64_t n_act     = K->ne[1];
    int64_t n_swa     = 0;
    int64_t ring_head = 0;
    int64_t q_shift   = 0;
    int     causal    = 0;
    if (mask != nullptr) {
        causal = 1;
        if (ggml_is_causal_br(mask) && !ggml_get_causal_br_uniform(mask)) {
            n_act   = ggml_get_causal_br_n_kv(mask);
            q_shift = n_act - q;
        } else if (ggml_is_swa_br(mask) && !ggml_get_swa_br_uniform(mask)) {
            ggml_get_swa_br_params(mask, &n_act, &n_swa, &ring_head, &q_shift);
        } else {
            GGML_ABORT("fattn-dpas-prefill: unsupported mask");
        }
    }

    const bool dst_contig = dst->nb[0] == sizeof(float) &&
                            dst->nb[1] == (size_t) d * sizeof(float) &&
                            dst->nb[2] == (size_t) H * (size_t) d * sizeof(float);
    const size_t n_out_elems = (size_t) q * (size_t) H * (size_t) d;
    sycl::half * dst_f16 = nullptr;
    if (dst_contig) {
        dst_f16 = ctx.try_claim_pending_src1_f16(dst, n_out_elems);
        if (dst_f16 != nullptr && (reinterpret_cast<uintptr_t>(dst_f16) & 15u) != 0u) {
            dst_f16 = nullptr;
        }
    }

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    ggml_sycl_fa_dpas_prefill::prefill_fa_params p{};
    p.Q          = (const char *) Q->data;
    p.K          = (const char *) K->data;
    p.V          = (const char *) V->data;
    p.dst        = (float *) dst->data;
    p.dst_f16    = dst_f16;
    p.scale      = scale;
    p.G          = G;
    p.bq         = bq;
    p.nqc        = (q + bq - 1) / bq;
    p.ne01       = q;
    p.ne02       = H;
    p.ne11       = (int) K->ne[1];
    p.n_active   = (int) n_act;
    p.shift      = (int) q_shift;
    p.swa_window = (int) n_swa;
    p.ring_head  = (int) ring_head;
    p.causal     = causal;
    p.nb01       = (int64_t) Q->nb[1];
    p.nb02       = (int64_t) Q->nb[2];
    p.nb11       = (int64_t) K->nb[1];
    p.nb12       = (int64_t) K->nb[2];
    p.nb21       = (int64_t) V->nb[1];
    p.nb22       = (int64_t) V->nb[2];
    p.dst_nb1    = (int64_t) dst->nb[1];
    p.dst_nb2    = (int64_t) dst->nb[2];

    dpct::queue_ptr stream = ctx.stream();
    const bool write_f16 = (dst_f16 != nullptr);
    if (d == 256) {
        if (write_f16) {
            ggml_sycl_fa_dpas_prefill::launch_esimd_fa<256, 64, 16, 0, true>(p, Hkv, stream);
        } else {
            ggml_sycl_fa_dpas_prefill::launch_esimd_fa<256, 64, 16, 0, false>(p, Hkv, stream);
        }
    } else if (d == 512) {
        if (write_f16) {
            ggml_sycl_fa_dpas_prefill::launch_esimd_fa<512, 48, 32, 1, true>(p, Hkv, stream);
        } else {
            ggml_sycl_fa_dpas_prefill::launch_esimd_fa<512, 48, 32, 1, false>(p, Hkv, stream);
        }
    } else {
        GGML_ABORT("fattn-dpas-prefill: unsupported head size %d", d);
    }

    if (write_f16) {
        ctx.mark_pending_src1_f16_populated(dst, n_out_elems);
    }
#endif
}
