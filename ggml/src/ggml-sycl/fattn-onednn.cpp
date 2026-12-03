#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <optional>
#include <unordered_map>
#include <vector>

#include "fattn-onednn.hpp"
#include "fattn-tile.hpp"
#include "convert.hpp"

// set minimum query length to treat as prefill (32)
#define GGML_SYCL_FA_ONEDNN_MIN_Q 32

bool ggml_sycl_fattn_onednn_binds_kv(const ggml_tensor * K, const ggml_tensor * V) {
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    auto bindable = [](const ggml_tensor * t) {
        return t->nb[0] == sizeof(sycl::half) && t->nb[1] % sizeof(sycl::half) == 0 &&
               t->nb[2] % sizeof(sycl::half) == 0 && t->nb[3] % sizeof(sycl::half) == 0;
    };
    return bindable(K) && bindable(V);
}

struct unmaterialized_mask_entry {
    const void * data;
    size_t       nbytes;
    int64_t      ne0;
    int64_t      ne1;
    int64_t      n_kv_used;
    int64_t      n_swa;
    int64_t      ring_head;
    int64_t      q_shift;
    bool         is_causal_br;
    bool         is_swa_br;
    bool         uniform      = false;
    bool         is_tree      = false;
    int32_t      n_tree       = 0;
    uint16_t     anc_mask[16] = {};
    uint8_t      k_min[16]    = {};
    bool         materialized = false;
    bool         has_br_meta  = false;
};

static std::mutex g_causal_mask_mtx[GGML_SYCL_MAX_DEVICES];
static std::vector<unmaterialized_mask_entry> g_causal_masks[GGML_SYCL_MAX_DEVICES];

#if GGML_SYCL_DNNL
// per device: set once a oneDNN SDPA execute throws, so dispatch stops picking oneDNN there
static std::atomic<bool> g_ggml_sycl_fa_onednn_failed[GGML_SYCL_MAX_DEVICES] = {};

static bool ggml_sycl_fa_onednn_causal_br_enabled() {
    static const int val = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN_CAUSAL_BR", 1);
    return val != 0;
}

static bool is_registered_causal_br(int device, const ggml_tensor * mask, int64_t seq, int64_t q, int64_t & n_kv_used_out) {
    if (device < 0 || device >= GGML_SYCL_MAX_DEVICES || mask == nullptr || mask->data == nullptr ||
        !ggml_is_causal_br(mask) || ggml_is_swa_br(mask) || ggml_get_causal_br_uniform(mask) ||
        ggml_get_causal_br_tree(mask, nullptr, nullptr)) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        mask->ne[0] != seq || mask->ne[1] != q ||
        q < GGML_SYCL_FA_ONEDNN_MIN_Q || seq < q ||
        seq > std::numeric_limits<int32_t>::max() ||
        !ggml_is_contiguous(mask) || mask->nb[0] != 2) {
        return false;
    }
    const int64_t want_n_kv = ggml_get_causal_br_n_kv(mask);
    if (want_n_kv < q || want_n_kv > seq || want_n_kv > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(mask);
    std::lock_guard<std::mutex> lock(g_causal_mask_mtx[device]);
    for (const unmaterialized_mask_entry & e : g_causal_masks[device]) {
        if (e.data == mask->data && e.nbytes == nbytes && e.ne0 == seq && e.ne1 == q &&
            e.n_kv_used == want_n_kv && e.is_causal_br && !e.is_swa_br && !e.uniform && !e.is_tree &&
            !e.materialized) {
            n_kv_used_out = e.n_kv_used;
            return true;
        }
    }
    return false;
}
#endif

bool ggml_sycl_fattn_onednn_register_causal_br(int device, const ggml_tensor * tensor, dpct::queue_ptr stream) {
    if (device < 0 || device >= GGML_SYCL_MAX_DEVICES || tensor == nullptr || tensor->data == nullptr) {
        return false;
    }
    if (tensor->type != GGML_TYPE_F16 || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
        tensor->ne[1] < 1 || tensor->ne[0] < 1 ||
        tensor->ne[0] > std::numeric_limits<int32_t>::max() ||
        !ggml_is_contiguous(tensor) || tensor->nb[0] != sizeof(sycl::half)) {
        return false;
    }
    const bool is_causal_br = ggml_is_causal_br(tensor);
    const bool is_swa_br    = ggml_is_swa_br(tensor);
    if (is_causal_br == is_swa_br) {
        return false;
    }
    int32_t                  n_tree  = 0;
    std::array<uint16_t, 16> anc_mask{};
    std::array<uint8_t, 16>  k_min{};
    const bool uniform = is_causal_br ? ggml_get_causal_br_uniform(tensor) : ggml_get_swa_br_uniform(tensor);
    const bool is_tree = is_causal_br ? ggml_get_causal_br_tree(tensor, &n_tree, anc_mask.data())
                                      : ggml_get_swa_br_tree(tensor, &n_tree, anc_mask.data(), k_min.data());
    if (uniform && is_tree) {
        return false;
    }
    if (is_tree && (n_tree < 2 || n_tree > 16 || tensor->ne[1] != n_tree)) {
        return false;
    }
    int64_t n_kv_used = 0;
    int64_t n_swa     = 0;
    int64_t ring_head = 0;
    int64_t q_shift   = 0;
    if (is_causal_br) {
        if (!uniform && tensor->ne[0] < tensor->ne[1]) {
            return false;
        }
        n_kv_used = ggml_get_causal_br_n_kv(tensor);
        const int64_t min_n_kv = uniform ? 1 : tensor->ne[1];
        if (n_kv_used < min_n_kv || n_kv_used > tensor->ne[0] ||
            n_kv_used > std::numeric_limits<int32_t>::max()) {
            return false;
        }
    } else {
        ggml_get_swa_br_params(tensor, &n_kv_used, &n_swa, &ring_head, &q_shift);
        if (n_kv_used <= 0 || n_kv_used > tensor->ne[0] || n_swa <= 0 ||
            ring_head < 0 || ring_head >= tensor->ne[0] ||
            n_kv_used > std::numeric_limits<int32_t>::max() ||
            n_swa > std::numeric_limits<int32_t>::max() ||
            q_shift < 0 || q_shift > std::numeric_limits<int32_t>::max()) {
            return false;
        }
        if (is_tree) {
            if (n_kv_used < n_tree || q_shift > n_kv_used) {
                return false;
            }
            for (int32_t c = 0; c < n_tree; ++c) {
                if (k_min[(size_t) c] > 15) {
                    return false;
                }
            }
        }
    }
    const size_t nbytes = ggml_nbytes(tensor);
    ggml_sycl_fattn_onednn_invalidate_range(device, tensor->data, nbytes);

    bool wrote_br_meta = false;
    if (stream != nullptr && (reinterpret_cast<uintptr_t>(tensor->data) & 3u) == 0u) {
        bool queue_executing = true;
#ifdef GGML_SYCL_GRAPH
        queue_executing = stream->ext_oneapi_get_state() == sycl_ex::queue_state::executing;
#endif
        if (queue_executing) {
            int32_t * meta_ptr = const_cast<int32_t *>(reinterpret_cast<const int32_t *>(tensor->data));
            if (is_tree && nbytes >= 20 * sizeof(int32_t)) {
                int32_t m0 = 0;
                int32_t m1 = 0;
                int32_t m2 = 0;
                int32_t m3 = 0;
                bool meta_ok = false;
                if (is_causal_br) {
                    m0 = (int32_t) n_kv_used;
                    m3 = (int32_t) (n_kv_used - n_tree);
                    meta_ok = true;
                } else {
                    const int64_t k_lo   = std::max<int64_t>(0, q_shift - (n_swa - 1));
                    const int64_t n_hist = n_kv_used - n_tree;
                    if (n_kv_used > k_lo && n_hist >= k_lo) {
                        m0 = (int32_t) (n_kv_used - k_lo);
                        m1 = (int32_t) ((ring_head + k_lo) % tensor->ne[0]);
                        m2 = (int32_t) tensor->ne[0];
                        m3 = (int32_t) (n_hist - k_lo);
                        meta_ok = true;
                    }
                }
                if (meta_ok) {
                    std::array<uint32_t, 16> tw{};
                    for (int32_t c = 0; c < n_tree; ++c) {
                        tw[(size_t) c] = (uint32_t) anc_mask[(size_t) c] | ((uint32_t) k_min[(size_t) c] << 16);
                    }
                    stream->submit([=](sycl::handler & cgh) {
                        cgh.single_task([=]() {
                            meta_ptr[0] = m0;
                            meta_ptr[1] = m1;
                            meta_ptr[2] = m2;
                            meta_ptr[3] = m3;
                            for (int i = 0; i < 16; ++i) {
                                meta_ptr[4 + i] = static_cast<int32_t>(tw[(size_t) i]);
                            }
                        });
                    });
                    wrote_br_meta = true;
                }
            } else if (!is_tree && (tensor->ne[1] == 1 || uniform) && nbytes >= 4 * sizeof(int32_t)) {
                int32_t m0 = 0;
                int32_t m1 = 0;
                int32_t m2 = 0;
                int32_t m3 = -1;
                bool meta_ok = false;
                if (is_causal_br) {
                    m0 = (int32_t) n_kv_used;
                    meta_ok = true;
                } else {
                    const int64_t k_lo = std::max<int64_t>(0, q_shift - (n_swa - 1));
                    const int64_t k_hi = std::min<int64_t>(n_kv_used, q_shift + 1);
                    if (k_hi > k_lo) {
                        m0 = (int32_t) (k_hi - k_lo);
                        m1 = (int32_t) ((ring_head + k_lo) % tensor->ne[0]);
                        m2 = (int32_t) tensor->ne[0];
                        meta_ok = true;
                    }
                }
                if (meta_ok) {
                    stream->submit([=](sycl::handler & cgh) {
                        cgh.single_task([=]() {
                            meta_ptr[0] = m0;
                            meta_ptr[1] = m1;
                            meta_ptr[2] = m2;
                            meta_ptr[3] = m3;
                        });
                    });
                    wrote_br_meta = true;
                }
            }
        }
    }

    unmaterialized_mask_entry entry{};
    entry.data         = tensor->data;
    entry.nbytes       = nbytes;
    entry.ne0          = tensor->ne[0];
    entry.ne1          = tensor->ne[1];
    entry.n_kv_used    = n_kv_used;
    entry.n_swa        = n_swa;
    entry.ring_head    = ring_head;
    entry.q_shift      = q_shift;
    entry.is_causal_br = is_causal_br;
    entry.is_swa_br    = is_swa_br;
    entry.uniform      = uniform;
    entry.is_tree      = is_tree;
    entry.n_tree       = n_tree;
    std::copy(anc_mask.begin(), anc_mask.end(), std::begin(entry.anc_mask));
    std::copy(k_min.begin(), k_min.end(), std::begin(entry.k_min));
    entry.materialized = false;
    entry.has_br_meta  = wrote_br_meta;

    std::lock_guard<std::mutex> lock(g_causal_mask_mtx[device]);
    g_causal_masks[device].push_back(entry);
    return true;
}

bool ggml_sycl_fattn_onednn_has_br_meta(int device, const ggml_tensor * mask) {
    if (device < 0 || device >= GGML_SYCL_MAX_DEVICES || mask == nullptr || mask->data == nullptr) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(mask);
    if (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        mask->ne[1] < 1 || mask->ne[0] < 1 || !ggml_is_contiguous(mask) ||
        mask->nb[0] != sizeof(sycl::half) || nbytes < 4 * sizeof(int32_t) ||
        (reinterpret_cast<uintptr_t>(mask->data) & 3u) != 0u) {
        return false;
    }
    const bool is_causal_br = ggml_is_causal_br(mask);
    const bool is_swa_br    = ggml_is_swa_br(mask);
    if (is_causal_br == is_swa_br) {
        return false;
    }
    int32_t    n_tree  = 0;
    const bool uniform = is_causal_br ? ggml_get_causal_br_uniform(mask) : ggml_get_swa_br_uniform(mask);
    const bool is_tree = is_causal_br ? ggml_get_causal_br_tree(mask, &n_tree, nullptr)
                                      : ggml_get_swa_br_tree(mask, &n_tree, nullptr, nullptr);
    if (uniform && is_tree) {
        return false;
    }
    if (is_tree) {
        if (n_tree < 2 || n_tree > 16 || mask->ne[1] != n_tree || nbytes < 20 * sizeof(int32_t)) {
            return false;
        }
    } else if (mask->ne[1] != 1 && !uniform) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_causal_mask_mtx[device]);
    for (const unmaterialized_mask_entry & e : g_causal_masks[device]) {
        if (e.data == mask->data && e.nbytes == nbytes && e.ne0 == mask->ne[0] && e.ne1 == mask->ne[1] &&
            e.is_causal_br == is_causal_br && e.is_swa_br == is_swa_br && e.uniform == uniform &&
            e.is_tree == is_tree && (!is_tree || e.n_tree == n_tree) &&
            !e.materialized && e.has_br_meta) {
            return true;
        }
    }
    return false;
}

void ggml_sycl_fattn_onednn_ensure_mask_materialized(int device, ggml_tensor * mask, dpct::queue_ptr stream) {
    if (mask == nullptr || mask->data == nullptr) {
        return;
    }
    const bool is_causal_br = ggml_is_causal_br(mask);
    const bool is_swa_br    = ggml_is_swa_br(mask);
    if (is_causal_br == is_swa_br) {
        return;
    }
    const int64_t seq = mask->ne[0];
    const int64_t q   = mask->ne[1];
    if (stream == nullptr || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        !ggml_is_contiguous(mask) || mask->nb[0] != sizeof(sycl::half) ||
        q <= 0 || seq <= 0) {
        return;
    }
    bool                     uniform = is_causal_br ? ggml_get_causal_br_uniform(mask) : ggml_get_swa_br_uniform(mask);
    int32_t                  n_tree  = 0;
    std::array<uint16_t, 16> anc_mask{};
    std::array<uint8_t, 16>  k_min{};
    bool                     is_tree = is_causal_br
        ? ggml_get_causal_br_tree(mask, &n_tree, anc_mask.data())
        : ggml_get_swa_br_tree(mask, &n_tree, anc_mask.data(), k_min.data());
    if (uniform && is_tree) {
        return;
    }
    if (is_tree && (q != n_tree || q < 2 || q > 16)) {
        return;
    }
    if (!is_swa_br && !uniform && seq < q) {
        return;
    }

    int64_t n_act     = is_swa_br ? 0 : ggml_get_causal_br_n_kv(mask);
    int64_t n_swa     = 0;
    int64_t ring_head = 0;
    int64_t q_shift   = 0;
    if (is_swa_br) {
        ggml_get_swa_br_params(mask, &n_act, &n_swa, &ring_head, &q_shift);
    }

    if (device >= 0 && device < GGML_SYCL_MAX_DEVICES) {
        bool already_materialized = false;
        {
            std::lock_guard<std::mutex> lock(g_causal_mask_mtx[device]);
            for (unmaterialized_mask_entry & e : g_causal_masks[device]) {
                if (e.data == mask->data) {
                    if (e.materialized) {
                        already_materialized = true;
                    } else {
                        if (is_swa_br) {
                            if ((n_act <= 0 || n_swa <= 0) && e.is_swa_br) {
                                n_act     = e.n_kv_used;
                                n_swa     = e.n_swa;
                                ring_head = e.ring_head;
                                q_shift   = e.q_shift;
                                uniform   = uniform || e.uniform;
                                if (!is_tree && !uniform && e.is_tree) {
                                    is_tree = true;
                                    n_tree  = e.n_tree;
                                    std::copy(std::begin(e.anc_mask), std::end(e.anc_mask), anc_mask.begin());
                                    std::copy(std::begin(e.k_min), std::end(e.k_min), k_min.begin());
                                }
                            }
                            if (n_act <= 0 || n_act > seq || n_swa <= 0 || ring_head < 0 || ring_head >= seq || q_shift < 0) {
                                return;
                            }
                            if (is_tree && (q != n_tree || q < 2 || q > 16 || n_act < q || q_shift > n_act)) {
                                return;
                            }
                        } else {
                            if (e.is_causal_br) {
                                uniform = uniform || e.uniform;
                                if (!is_tree && !uniform && e.is_tree) {
                                    is_tree = true;
                                    n_tree  = e.n_tree;
                                    std::copy(std::begin(e.anc_mask), std::end(e.anc_mask), anc_mask.begin());
                                }
                            }
                            const int64_t min_n_kv = uniform ? 1 : q;
                            if (n_act <= 0) {
                                n_act = (e.n_kv_used >= min_n_kv && e.n_kv_used <= seq) ? e.n_kv_used : seq;
                            }
                            if (n_act < min_n_kv || n_act > seq) {
                                return;
                            }
                            if (is_tree && (q != n_tree || q < 2 || q > 16)) {
                                return;
                            }
                        }
                        if (uniform && is_tree) {
                            return;
                        }
                        e.materialized = true;
                        e.has_br_meta  = false;
                    }
                    break;
                }
            }
        }
        if (already_materialized) {
            if (is_swa_br) {
                ggml_set_swa_br(mask, false);
            }
            if (is_causal_br) {
                ggml_set_causal_br(mask, false);
            }
            return;
        }
    }

    if (is_swa_br) {
        if (n_act <= 0 || n_act > seq || n_swa <= 0 || ring_head < 0 || ring_head >= seq || q_shift < 0) {
            return;
        }
        if (is_tree && (q != n_tree || q < 2 || q > 16 || n_act < q || q_shift > n_act)) {
            return;
        }
    } else {
        if (n_act <= 0) {
            n_act = seq;
        }
        const int64_t min_n_kv = uniform ? 1 : q;
        if (n_act < min_n_kv || n_act > seq) {
            return;
        }
        if (is_tree && (q != n_tree || q < 2 || q > 16)) {
            return;
        }
        q_shift = uniform ? (n_act - 1) : (n_act - q);
    }

    const int64_t k_lo   = is_swa_br ? std::max<int64_t>(0, q_shift - (n_swa - 1)) : 0;
    const int64_t n_hist = n_act - q;

    sycl::half * dst  = static_cast<sycl::half *>(mask->data);
    const size_t wg_c = (seq >= 128) ? 128 : 32;
    const size_t g_c  = ceil_div((size_t) seq, wg_c) * wg_c;
    const sycl::nd_range<2> range(
        sycl::range<2>((size_t) q, g_c),
        sycl::range<2>(1, wg_c));
    const sycl::half zero = (sycl::half) 0.0f;
    const sycl::half ninf = (sycl::half) (-std::numeric_limits<float>::infinity());
    stream->parallel_for(range, [=](sycl::nd_item<2> item) {
        const int64_t r = (int64_t) item.get_global_id(0);
        const int64_t c = (int64_t) item.get_global_id(1);
        if (r >= q || c >= seq) {
            return;
        }
        bool keep = false;
        if (is_tree) {
            if (is_swa_br) {
                int64_t k_log = c - ring_head;
                if (k_log < 0) {
                    k_log += seq;
                }
                const int64_t t_min = k_lo + (int64_t) k_min[(size_t) r];
                if (k_log < n_act && k_log >= t_min) {
                    keep = (k_log < n_hist) || (((anc_mask[(size_t) r] >> (int) (k_log - n_hist)) & 1u) != 0u);
                }
            } else {
                keep = (c < n_hist) || (c < n_act && (((anc_mask[(size_t) r] >> (int) (c - n_hist)) & 1u) != 0u));
            }
        } else {
            const int64_t pos_q = uniform ? q_shift : (q_shift + r);
            if (is_swa_br) {
                int64_t k_log = c - ring_head;
                if (k_log < 0) {
                    k_log += seq;
                }
                keep = (k_log < n_act) && (k_log <= pos_q) && (k_log >= pos_q - (n_swa - 1));
            } else {
                // pos_q < n_act, so cols [n_act..seq-1] also get -inf
                keep = (c <= pos_q);
            }
        }
        dst[(size_t) r * (size_t) seq + (size_t) c] = keep ? zero : ninf;
    });
    if (is_swa_br) {
        ggml_set_swa_br(mask, false);
    }
    if (is_causal_br) {
        ggml_set_causal_br(mask, false);
    }
}

void ggml_sycl_fattn_onednn_invalidate_range(int device, const void * ptr, size_t nbytes) {
    if (device < 0 || device >= GGML_SYCL_MAX_DEVICES || ptr == nullptr || nbytes == 0) {
        return;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t hi = (nbytes > std::numeric_limits<uintptr_t>::max() - lo)
                       ? std::numeric_limits<uintptr_t>::max()
                       : lo + nbytes;
    std::lock_guard<std::mutex> lock(g_causal_mask_mtx[device]);
    auto & vec = g_causal_masks[device];
    vec.erase(
        std::remove_if(vec.begin(), vec.end(), [&](const unmaterialized_mask_entry & e) {
            const uintptr_t e_lo = reinterpret_cast<uintptr_t>(e.data);
            const uintptr_t e_hi = (e.nbytes > std::numeric_limits<uintptr_t>::max() - e_lo)
                                 ? std::numeric_limits<uintptr_t>::max()
                                 : e_lo + e.nbytes;
            return lo < e_hi && e_lo < hi;
        }),
        vec.end());
}

void ggml_sycl_fattn_onednn_clear_masks(int device) {
    if (device < 0 || device >= GGML_SYCL_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_causal_mask_mtx[device]);
    g_causal_masks[device].clear();
}

void ggml_sycl_fattn_onednn_on_set_tensor(int device, const ggml_tensor * tensor, const void * host_data, size_t offset, size_t size) {
    GGML_UNUSED(host_data);
    if (device < 0 || device >= GGML_SYCL_MAX_DEVICES || tensor == nullptr || tensor->data == nullptr) {
        return;
    }
    if (ggml_is_causal_br(tensor)) {
        ggml_set_causal_br(const_cast<ggml_tensor *>(tensor), false);
    }
    if (ggml_is_swa_br(tensor)) {
        ggml_set_swa_br(const_cast<ggml_tensor *>(tensor), false);
    }
    ggml_sycl_fattn_onednn_invalidate_range(device, static_cast<const char *>(tensor->data) + offset, size);
}

bool ggml_sycl_flash_attn_ext_onednn_failed(int device) {
#if GGML_SYCL_DNNL
    return g_ggml_sycl_fa_onednn_failed[device].load(std::memory_order_relaxed);
#else
    GGML_UNUSED(device);
    return false;
#endif
}

bool ggml_sycl_flash_attn_ext_onednn_supported(const ggml_tensor * dst, bool use_shape_limit) {
#if !GGML_SYCL_DNNL
    GGML_UNUSED(dst);
    GGML_UNUSED(use_shape_limit);
    return false;
#else
    if (!g_ggml_sycl_fa_onednn) {
        return false;
    }
    // without a fused SDPA kernel oneDNN falls back to the same matmul, so reuse the check
    if (!ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    // F16 KV: native SDPA at any KV length.
    // Non-F16: dequant to F16 then SDPA at prefill lengths. Only the
    // standard quantized KV cache types (Q4_0-Q8_0) and F32 are accepted
    // because their to_fp16_sycl conversion is verified. BF16 and IQ*
    // are excluded: BF16 needs a strided conversion kernel that does not
    // exist yet; IQ types are model-weight-only quants with no dequant
    // registration and are never used as KV caches.
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        auto kt = K->type, vt = V->type;
        bool k_ok = kt == GGML_TYPE_F32 || kt == GGML_TYPE_Q4_0 || kt == GGML_TYPE_Q4_1 ||
                    kt == GGML_TYPE_Q5_0 || kt == GGML_TYPE_Q5_1 || kt == GGML_TYPE_Q8_0;
        bool v_ok = vt == GGML_TYPE_F32 || vt == GGML_TYPE_Q4_0 || vt == GGML_TYPE_Q4_1 ||
                    vt == GGML_TYPE_Q5_0 || vt == GGML_TYPE_Q5_1 || vt == GGML_TYPE_Q8_0;
        if (!k_ok || !v_ok) {
            return false;
        }
        if (use_shape_limit && (Q->ne[1] < 32 || K->ne[1] < 1024)) {
            return false;
        }
        for (const ggml_tensor * t : {K, V}) {
            if (t->type == GGML_TYPE_F16 && t->nb[1] % (t->ne[0] * 2) != 0) {
                return false;
            }
        }
    }
    // Optional KV-length ceiling (GGML_SYCL_FA_ONEDNN_MAX_KV, 0 = unlimited). Escape hatch:
    // very long sequences make the fused SDPA slow enough to risk the xe driver watchdog on
    // some stacks; past the cap we fall back to the native FA kernel instead.
    if (g_ggml_sycl_fa_onednn_max_kv > 0 && K->ne[1] > g_ggml_sycl_fa_onednn_max_kv) {
        return false;
    }
    // gate for the following cases
    // 1. the mask is optional: without one the SDPA graph has no Add node (e.g. vision encoders)
    // 2. types other than f16 need different logical_tensor declaration
    // 3. the mask must be shape [1, 1, q, seq]
    // 4. sinks: excludes attention sink (Xiao et al., 2024) that can't be modeled by oneDNN graph
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) {
        return false;
    }
    if (sinks) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // K and V must share head_dim: the SDPA graph uses a single `d` for both.
    const int64_t d = K->ne[0];
    if (V->ne[0] != d || Q->ne[3] != 1) {
        return false;
    }
    // GQA must divide evenly.
    if (K->ne[2] == 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // Prefill only.
    if (use_shape_limit && Q->ne[1] < GGML_SYCL_FA_ONEDNN_MIN_Q) {
        return false;
    }
    return true;
#endif
}

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include "oneapi/dnnl/dnnl_graph.hpp"   // graph API lives only under oneapi/dnnl/, not at the include root

using namespace dnnl;
using namespace dnnl::graph;

// strided src (f16 or f32) -> contiguous f16 [ne0,ne1,ne2,ne3] (ne0 innermost). nb* are BYTE strides.
template <typename src_t, int V>
static void cont_to_f16_sycl_nd(const char * src, sycl::half * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3, size_t wg_x, dpct::queue_ptr stream) {
    const int64_t n_vec = ne0 / V;
    const size_t g2 = ceil_div((size_t) n_vec, wg_x) * wg_x;
    const sycl::nd_range<3> range(
        sycl::range<3>((size_t) (ne2 * ne3), (size_t) ne1, g2),
        sycl::range<3>(1, 1, wg_x));
    const bool single_mb = (ne3 == 1);
    const sycl::uint3 ne2_fd = single_mb ? sycl::uint3(0, 0, 0) : init_fastdiv_values((uint64_t) ne2);

    stream->parallel_for(range, [=](sycl::nd_item<3> item) {
        const size_t g0 = item.get_group(0);
        const size_t i1 = item.get_group(1);
        const int64_t i0_vec = (int64_t) item.get_global_id(2);
        if (i0_vec >= n_vec) {
            return;
        }
        size_t i2;
        size_t i3;
        if (single_mb) {
            i2 = g0;
            i3 = 0;
        } else {
            const sycl::uint2 qr = fast_div_modulo((uint32_t) g0, ne2_fd);
            i3 = qr.x();
            i2 = qr.y();
        }
        const char * src_row = src + i1 * nb1 + i2 * nb2 + i3 * nb3;
        sycl::half * dst_row = dst + (g0 * (size_t) ne1 + i1) * (size_t) ne0;
        if constexpr (V == 1) {
            dst_row[i0_vec] = (sycl::half) (reinterpret_cast<const src_t *>(src_row)[i0_vec]);
        } else {
            const sycl::vec<src_t, V> sv = reinterpret_cast<const sycl::vec<src_t, V> *>(src_row)[i0_vec];
            if constexpr (std::is_same_v<src_t, sycl::half>) {
                reinterpret_cast<sycl::vec<sycl::half, V> *>(dst_row)[i0_vec] = sv;
            } else {
                reinterpret_cast<sycl::vec<sycl::half, V> *>(dst_row)[i0_vec] =
                    sv.template convert<sycl::half, sycl::rounding_mode::rte>();
            }
        }
    });
}

template <typename src_t>
static void cont_to_f16_sycl(const char * src, sycl::half * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3, dpct::queue_ptr stream) {
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0) {
        return;
    }
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
    const size_t src_align4_mask = sizeof(src_t) * 4 - 1;
    // V=4 matches or beats V=8 across d=256/512 on BMG G31
    if (ne0 >= 4 && (ne0 % 4 == 0) &&
        (src_addr & src_align4_mask) == 0 && (nb1 & src_align4_mask) == 0 &&
        (nb2 & src_align4_mask) == 0 && (nb3 & src_align4_mask) == 0 &&
        (dst_addr & 7) == 0) {
        cont_to_f16_sycl_nd<src_t, 4>(src, dst, ne0, ne1, ne2, ne3, nb1, nb2, nb3, 32, stream);
    } else {
        const size_t wg_x = (ne0 >= 256) ? 256 : (ne0 >= 64 ? 64 : 32);
        cont_to_f16_sycl_nd<src_t, 1>(src, dst, ne0, ne1, ne2, ne3, nb1, nb2, nb3, wg_x, stream);
    }
}

// oneDNN SDPA out (f16 contiguous [mb,H,q,d]) -> ggml dst (f32 [head_dim,H,n_tok,mb], contiguous),
// optionally also writing f16 into dst_f16 for downstream src1_f16_cache consumers.
template <int V, bool DUAL>
static void permute_sdpa_out_sycl_nd(const sycl::half * out, float * dst, sycl::half * dst_f16,
        int64_t mb, int64_t H, int64_t q, int64_t d, size_t wg_x, dpct::queue_ptr stream) {
    const int64_t n_vec = d / V;
    const size_t g2 = ceil_div((size_t) n_vec, wg_x) * wg_x;
    const sycl::nd_range<3> range(
        sycl::range<3>((size_t) (H * mb), (size_t) q, g2),
        sycl::range<3>(1, 1, wg_x));
    const bool single_mb = (mb == 1);
    const sycl::uint3 H_fd = single_mb ? sycl::uint3(0, 0, 1) : init_fastdiv_values((uint64_t) H);

    stream->parallel_for(range, [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
        const size_t g0 = item.get_group(0);
        const size_t t  = item.get_group(1);
        const int64_t e_vec = (int64_t) item.get_global_id(2);
        if (e_vec >= n_vec) {
            return;
        }
        size_t h;
        size_t b;
        if (single_mb) {
            h = g0;
            b = 0;
        } else {
            const sycl::uint2 qr = fast_div_modulo((uint32_t) g0, H_fd);
            b = qr.x();
            h = qr.y();
        }
        const size_t out_off = (g0 * (size_t) q + t) * (size_t) d;
        const size_t dst_off = ((b * (size_t) q + t) * (size_t) H + h) * (size_t) d;
        if constexpr (V == 1) {
            const sycl::half v = out[out_off + e_vec];
            dst[dst_off + e_vec] = (float) v;
            if constexpr (DUAL) {
                dst_f16[dst_off + e_vec] = v;
            }
        } else {
            const sycl::vec<sycl::half, V> ov = reinterpret_cast<const sycl::vec<sycl::half, V> *>(out + out_off)[e_vec];
            reinterpret_cast<sycl::vec<float, V> *>(dst + dst_off)[e_vec] =
                ov.template convert<float, sycl::rounding_mode::automatic>();
            if constexpr (DUAL) {
                reinterpret_cast<sycl::vec<sycl::half, V> *>(dst_f16 + dst_off)[e_vec] = ov;
            }
        }
    });
}

static void permute_sdpa_out_sycl(const sycl::half * out, float * dst, sycl::half * dst_f16,
        int64_t mb, int64_t H, int64_t q, int64_t d, dpct::queue_ptr stream) {
    if (mb <= 0 || H <= 0 || q <= 0 || d <= 0) {
        return;
    }
    const uintptr_t out_addr   = reinterpret_cast<uintptr_t>(out);
    const uintptr_t dst_addr   = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t dst16_addr = reinterpret_cast<uintptr_t>(dst_f16);
    const bool dual = dst_f16 != nullptr;
    // V=4 avoids the 32B/lane store penalty of V=8 on BMG G31 (~515 vs ~313 GB/s)
    if (d >= 4 && (d % 4 == 0) && (out_addr & 7) == 0 && (dst_addr & 15) == 0 &&
        (!dual || (dst16_addr & 7) == 0)) {
        if (dual) {
            permute_sdpa_out_sycl_nd<4, true>(out, dst, dst_f16, mb, H, q, d, 128, stream);
        } else {
            permute_sdpa_out_sycl_nd<4, false>(out, dst, nullptr, mb, H, q, d, 128, stream);
        }
    } else {
        const size_t wg_x = (d >= 256) ? 256 : (d >= 64 ? 64 : 32);
        if (dual) {
            permute_sdpa_out_sycl_nd<1, true>(out, dst, dst_f16, mb, H, q, d, wg_x, stream);
        } else {
            permute_sdpa_out_sycl_nd<1, false>(out, dst, nullptr, mb, H, q, d, wg_x, stream);
        }
    }
}

// Build + compile the contiguous-input GQA SDPA graph (MatMul->Scale->[Mask]->SoftMax->MatMul), f16 out.
// When is_causal_br is true, use implicit bottom-right causal masking with host_scalar f32 Multiply.
// Otherwise keep Divide by device f16 (1/kq_scale) for oneDNN v3.9 runtime compatibility.
static sdpa_partition build_sdpa(const engine & eng, int H, int Hkv, int q, int seq, int d,
                                 bool has_mask, bool is_causal_br,
                                 const std::array<int64_t, 5> & k_str, const std::array<int64_t, 5> & v_str) try {
    using ltype = logical_tensor::layout_type;
    using dt    = logical_tensor::data_type;
    using ptype = logical_tensor::property_type;
    using ldims = logical_tensor::dims;
    const dt    fi = dt::f32, t = dt::f16;
    const int   rep = H / Hkv;
    const ldims q_sz = {1, Hkv, rep, q, d}, kv_sz = {1, Hkv, 1, seq, d}, s_sz = {1, Hkv, rep, q, seq},
                sc = {1, 1, 1, 1, 1}, msk = {1, 1, 1, q, seq}, o_sz = {1, Hkv, rep, q, d};
    const ldims k_st(k_str.begin(), k_str.end()), v_st(v_str.begin(), v_str.end());
    int64_t        id = 0;
    sdpa_partition E;

    auto query  = logical_tensor(id++, t,  q_sz, ltype::strided);
    auto key    = logical_tensor(id++, t,  kv_sz, k_st);
    auto score  = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto bmm1   = op(id++, op::kind::MatMul, "bmm1");
    bmm1.set_attr<bool>(op::attr::transpose_b, true);          // key is [.., seq, d]
    bmm1.add_inputs({query, key}); bmm1.add_outputs({score});

    dnnl::graph::graph g(eng.get_kind());
    g.add_op(bmm1);

    logical_tensor scale;
    logical_tensor mask;
    logical_tensor skv;
    logical_tensor sq;
    logical_tensor ninf;
    logical_tensor smax_in;

    if (is_causal_br) {
        scale = logical_tensor(id++, fi, 0, ltype::strided, ptype::host_scalar);
        auto scaled = logical_tensor(id++, fi, s_sz, ltype::strided);
        auto smul   = op(id++, op::kind::Multiply, "scale_mul");
        smul.add_inputs({score, scale}); smul.add_outputs({scaled});

        auto ir = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        auto gr = op(id++, op::kind::GenIndex, "gen_index_row");
        gr.set_attr<int64_t>(op::attr::axis, -2);
        gr.add_inputs({scaled}); gr.add_outputs({ir});

        skv = logical_tensor(id++, dt::s32, 0, ltype::strided, ptype::host_scalar);
        auto iadd = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        auto madd = op(id++, op::kind::Add, "mask_add");
        madd.add_inputs({ir, skv}); madd.add_outputs({iadd});

        sq = logical_tensor(id++, dt::s32, 0, ltype::strided, ptype::host_scalar);
        auto isub = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        auto msub = op(id++, op::kind::Subtract, "mask_sub");
        msub.add_inputs({iadd, sq}); msub.add_outputs({isub});

        auto ic = logical_tensor(id++, dt::s32, s_sz, ltype::strided);
        auto gc = op(id++, op::kind::GenIndex, "gen_index_col");
        gc.set_attr<int64_t>(op::attr::axis, -1);
        gc.add_inputs({scaled}); gc.add_outputs({ic});

        auto ge  = logical_tensor(id++, dt::boolean, s_sz, ltype::strided);
        auto mge = op(id++, op::kind::GreaterEqual, "mask_ge");
        mge.add_inputs({isub, ic}); mge.add_outputs({ge});

        ninf    = logical_tensor(id++, fi, 0, ltype::strided, ptype::host_scalar);
        smax_in = logical_tensor(id++, fi, s_sz, ltype::strided);
        auto msel = op(id++, op::kind::Select, "mask_select");
        msel.add_inputs({ge, scaled, ninf}); msel.add_outputs({smax_in});

        g.add_op(smul); g.add_op(gr); g.add_op(madd); g.add_op(msub);
        g.add_op(gc);   g.add_op(mge); g.add_op(msel);
    } else {
        scale = logical_tensor(id++, t, sc, ltype::strided);
        auto scaled = logical_tensor(id++, fi, s_sz, ltype::strided);
        auto sdiv   = op(id++, op::kind::Divide, "scale_div"); // score / (1/kq_scale) == score * kq_scale
        sdiv.add_inputs({score, scale}); sdiv.add_outputs({scaled});
        g.add_op(sdiv);

        // without a mask the scaled scores feed the softmax directly
        smax_in = scaled;
        if (has_mask) {
            mask    = logical_tensor(id++, t,  msk,  ltype::strided);
            smax_in = logical_tensor(id++, fi, s_sz, ltype::strided);
            auto madd = op(id++, op::kind::Add, "mask_add");
            madd.add_inputs({scaled, mask}); madd.add_outputs({smax_in});
            g.add_op(madd);
        }
    }

    auto probs  = logical_tensor(id++, t,  s_sz, ltype::strided);
    auto smax   = op(id++, op::kind::SoftMax, "softmax");
    smax.set_attr<int64_t>(op::attr::axis, -1);
    smax.set_attr<std::string>(op::attr::mode, "inf_as_zero");
    smax.add_inputs({smax_in}); smax.add_outputs({probs});

    auto value  = logical_tensor(id++, t,  kv_sz, v_st);
    // f16 output is REQUIRED to hit sdp_primitive_kernel_t (the systolic micro-kernel); an f32 output
    // falls to larger_partition_kernel_t which materializes N^2 (confirmed: scratch/onednn_sdpa_kernel_probe.cpp).
    // converted to the f32 ggml dst in the permute below.
    auto output = logical_tensor(id++, t,  o_sz, ltype::strided);   // f16 contiguous [mb,Hkv,rep,q,d]
    auto bmm2   = op(id++, op::kind::MatMul, "bmm2");
    bmm2.add_inputs({probs, value}); bmm2.add_outputs({output});

    g.add_op(smax); g.add_op(bmm2);
    g.finalize();

    auto parts = g.get_partitions();
    if (parts.size() != 1 || !parts[0].is_supported()) {
        GGML_LOG_WARN("%s: oneDNN did not fuse the SDPA graph (causal_br=%d); falling back\n", __func__, (int) is_causal_br);
        return E;   // ok stays false -> caller falls back
    }
    E.ins      = parts[0].get_input_ports();
    E.out      = parts[0].get_output_ports()[0];
    E.cp       = parts[0].compile(E.ins, {E.out}, eng);
    E.out      = E.cp.query_logical_tensor(E.out.get_id());
    E.id_q     = query.get_id(); E.id_k = key.get_id(); E.id_v = value.get_id();
    E.id_scale = scale.get_id();
    E.id_mask  = (!is_causal_br && has_mask) ? mask.get_id() : 0;
    E.id_kv_len      = is_causal_br ? skv.get_id() : 0;
    E.id_q_len       = is_causal_br ? sq.get_id() : 0;
    E.id_ninf        = is_causal_br ? ninf.get_id() : 0;
    E.has_mask       = has_mask;
    E.is_causal_br   = is_causal_br;
    E.use_host_scale = is_causal_br;
    E.ok             = true;
    return E;
}
catch (const std::exception & e) {
    // compile() can reject a stride set or host_scalar on older runtimes; memoise the failure so the
    // fallback costs one build rather than one per call.
    GGML_LOG_WARN("%s: oneDNN SDPA partition build failed (causal_br=%d, %s); falling back\n",
                  __func__, (int) is_causal_br, e.what());
    return {};
}

void ggml_sycl_flash_attn_ext_onednn(ggml_backend_sycl_context & ctx, ggml_tensor * dst) try {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t d   = K->ne[0];   // head_dim
    const int64_t seq = K->ne[1];   // n_kv
    const int64_t Hkv = K->ne[2];   // n_head_kv
    const int64_t H   = Q->ne[2];   // n_head
    const int64_t q   = Q->ne[1];   // n_tok
    const int64_t mb  = Q->ne[3];   // batch (== 1, gated)

    float kq_scale = 1.0f;
    memcpy(&kq_scale, (const float *) dst->op_params + 0, sizeof(float));

    dpct::queue_ptr stream = ctx.stream();
    dnnl::engine    eng    = ctx.engine_dnnl(stream);
    dnnl::stream    strm   = ctx.stream_dnnl(stream);

    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst);

    const bool binds_kv = ggml_sycl_fattn_onednn_binds_kv(K, V);
    auto elem_strides = [](const ggml_tensor * t) {
        const int64_t s1 = (int64_t) (t->nb[1] / t->nb[0]);
        const int64_t s2 = (int64_t) (t->nb[2] / t->nb[0]);
        const int64_t s3 = (int64_t) (t->nb[3] / t->nb[0]);
        // dims are {mb=1, Hkv, rep=1, seq, d}; the size-1 dims at 0 and 2 never advance an address.
        return std::array<int64_t, 5>{ s3, s2, s2, s1, 1 };
    };
    auto make_kv_str = [&](int64_t s, const ggml_tensor * t) {
        if (binds_kv) {
            return elem_strides(t);
        }
        return std::array<int64_t, 5>{ Hkv * s * d, s * d, s * d, d, 1 };
    };

    // compile once per (shape, mask presence, causal_br, KV strides) in this device's context, reuse across layers/calls.
    // Stride 2 always repeats stride 1 and stride 4 is always 1, so the key covers every entry that can differ.
    const bool has_mask = mask != nullptr;
    int64_t seq_eff = seq;
    bool use_causal_br = has_mask && ggml_sycl_fa_onednn_causal_br_enabled() &&
                         is_registered_causal_br(ctx.device, mask, seq, q, seq_eff);
    if (!use_causal_br && has_mask && (ggml_is_causal_br(mask) || ggml_is_swa_br(mask))) {
        ggml_sycl_fattn_onednn_ensure_mask_materialized(ctx.device, const_cast<ggml_tensor *>(mask), stream);
        seq_eff = seq;
    }
    auto get_or_build = [&](bool causal_br, int64_t s) -> sdpa_partition & {
        const std::array<int64_t, 5> ks = make_kv_str(s, K);
        const std::array<int64_t, 5> vs = make_kv_str(s, V);
        char keyb[256];
        snprintf(keyb, sizeof(keyb), "%lld:%lld:%lld:%lld:%lld:%d:%d:%lld:%lld:%lld:%lld:%lld:%lld",
                 (long long) H, (long long) Hkv, (long long) q, (long long) s, (long long) d,
                 (int) has_mask, (int) causal_br,
                 (long long) ks[0], (long long) ks[1], (long long) ks[3],
                 (long long) vs[0], (long long) vs[1], (long long) vs[3]);
        auto it = ctx.sdpa_partitions.find(keyb);
        if (it == ctx.sdpa_partitions.end()) {
            // drain async work before evicting cached partitions to bound server memory
            if (ctx.sdpa_partitions.size() >= 512) {
                stream->wait_and_throw();
                ctx.sdpa_partitions.clear();
            }
            it = ctx.sdpa_partitions.emplace(
                keyb, build_sdpa(eng, (int) H, (int) Hkv, (int) q, (int) s, (int) d,
                                 has_mask, causal_br, ks, vs)).first;
        }
        return it->second;
    };
    sdpa_partition * E_ptr = &get_or_build(use_causal_br, seq_eff);
    if (use_causal_br && !E_ptr->ok) {
        // host_scalar or implicit BR unsupported on this runtime/shape -> fall back to explicit 2D mask before TILE.
        use_causal_br = false;
        seq_eff = seq;
        ggml_sycl_fattn_onednn_ensure_mask_materialized(ctx.device, const_cast<ggml_tensor *>(mask), stream);
        E_ptr = &get_or_build(false, seq);
    }
    sdpa_partition & E = *E_ptr;
    if (!E.ok) {
        // oneDNN can decline a shape or a stride set that _supported() never sees; build_sdpa warns per key.
        if (mask != nullptr) {
            ggml_sycl_fattn_onednn_ensure_mask_materialized(ctx.device, const_cast<ggml_tensor *>(mask), stream);
        }
        ggml_sycl_flash_attn_ext_tile(ctx, dst);
        return;
    }

    // Q: always f32 -- copy to dense f16.
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Qf_pool;
    sycl::half * Qf_ptr = (sycl::half *) extra.Q_buffer_ptr;
    if (!Qf_ptr) {
        Qf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        Qf_ptr = Qf_pool->get();
    }
    cont_to_f16_sycl<float>((const char *) Q->data, Qf_ptr, d, q, H, mb, Q->nb[1], Q->nb[2], Q->nb[3], stream);

    // K/V: bind the f16 cache in place. llama.cpp permutes it to [token][head][dim], so its head
    // plane is strided rather than dense, which is what an explicit stride vector expresses.
    // Quantized and f32 KV still stage a dense copy of the first seq_eff rows.
    sycl::half * K_ptr = nullptr;
    sycl::half * V_ptr = nullptr;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Kf_pool;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Vf_pool;
    // Helper: hand out reserved space, or fall back to the pool.
    auto stage_k = [&](size_t n) { if (extra.K_buffer_ptr) { return (sycl::half *) extra.K_buffer_ptr; }
                                  Kf_pool.emplace(ctx.pool(), n); return Kf_pool->get(); };
    auto stage_v = [&](size_t n) { if (extra.V_buffer_ptr) { return (sycl::half *) extra.V_buffer_ptr; }
                                  Vf_pool.emplace(ctx.pool(), n); return Vf_pool->get(); };

    if (binds_kv) {
        K_ptr = (sycl::half *) K->data;
        V_ptr = (sycl::half *) V->data;
    } else if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
        K_ptr = stage_k((size_t) Hkv * seq_eff * d);
        V_ptr = stage_v((size_t) Hkv * seq_eff * d);
        cont_to_f16_sycl<sycl::half>((const char *) K->data, K_ptr, d, seq_eff, Hkv, mb, K->nb[1], K->nb[2], K->nb[3], stream);
        cont_to_f16_sycl<sycl::half>((const char *) V->data, V_ptr, d, seq_eff, Hkv, mb, V->nb[1], V->nb[2], V->nb[3], stream);
    } else if (ggml_is_quantized(K->type)) {
        // Quantized K/V: dequant to dense F16 using pool, same lifetime as F16 path.
        const size_t k_elems = (size_t) K->ne[0] * (size_t) seq_eff * (size_t) K->ne[2] * (size_t) K->ne[3];
        K_ptr = stage_k(k_elems);
        {
            const char * K_data = (const char *) K->data;
            const bool k_non_dense = (((int64_t) seq_eff * (int64_t) K->nb[1] != (int64_t) K->nb[2]) && K->ne[2] > 1) ||
                                     (seq_eff != seq && K->ne[3] > 1);
            if (ggml_is_contiguously_allocated(K) && !k_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(K->type, dst);
                to_fp16(K_data, K_ptr, k_elems, stream);
            } else {
                const size_t ts = ggml_type_size(K->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(K->type);
                to_fp16(K_data, K_ptr,
                        K->ne[0], seq_eff, K->ne[2], K->ne[3],
                        (int64_t) K->nb[1] / ts, (int64_t) K->nb[2] / ts, (int64_t) K->nb[3] / ts, stream);
            }
        }
        // Quantized V: always dequant separately. Even when K and V share
        // the same underlying allocation (V is a view of K with the same
        // data pointer), their logical values differ because the quantized
        // elements at different positions/offsets represent different K/V
        // data. Master's F16 path also never aliases K and V.
        const size_t v_elems = (size_t) V->ne[0] * (size_t) seq_eff * (size_t) V->ne[2] * (size_t) V->ne[3];
        V_ptr = stage_v(v_elems);
        {
            const char * V_data = (const char *) V->data;
            const bool v_non_dense = (((int64_t) seq_eff * (int64_t) V->nb[1] != (int64_t) V->nb[2]) && V->ne[2] > 1) ||
                                     (seq_eff != seq && V->ne[3] > 1);
            if (ggml_is_contiguously_allocated(V) && !v_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(V->type, dst);
                to_fp16(V_data, V_ptr, v_elems, stream);
            } else {
                const size_t ts = ggml_type_size(V->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(V->type);
                to_fp16(V_data, V_ptr,
                        V->ne[0], seq_eff, V->ne[2], V->ne[3],
                        (int64_t) V->nb[1] / ts, (int64_t) V->nb[2] / ts, (int64_t) V->nb[3] / ts, stream);
            }
        }
    } else {
        // F32: strided copy to dense F16 via cont_to_f16_sycl<float>.
        const size_t k_elems = (size_t) K->ne[0] * (size_t) seq_eff * (size_t) K->ne[2] * (size_t) K->ne[3];
        K_ptr = stage_k(k_elems);
        cont_to_f16_sycl<float>((const char *) K->data, K_ptr, K->ne[0], seq_eff, K->ne[2], K->ne[3],
                                K->nb[1], K->nb[2], K->nb[3], stream);
        const size_t v_elems = (size_t) V->ne[0] * (size_t) seq_eff * (size_t) V->ne[2] * (size_t) V->ne[3];
        V_ptr = stage_v(v_elems);
        cont_to_f16_sycl<float>((const char *) V->data, V_ptr, V->ne[0], seq_eff, V->ne[2], V->ne[3],
                                V->nb[1], V->nb[2], V->nb[3], stream);
    }

    // f16 contiguous SDPA out [mb,H,q,d]
    std::optional<ggml_sycl_pool_alloc<sycl::half>> outf_pool;
    sycl::half * outf_ptr = (sycl::half *) extra.out_buffer_ptr;
    if (!outf_ptr) {
        outf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        outf_ptr = outf_pool->get();
    }

    // Divide-by-(1/scale) on explicit-mask/no-mask paths reproduces ggml's score *= kq_scale on v3.9+ runtimes.
    // The scale must not be uploaded with an async memcpy from a stack local: write from single_task instead.
    std::optional<ggml_sycl_pool_alloc<sycl::half>> scbuf;
    sycl::half * scale_dev = nullptr;
    if (!E.use_host_scale) {
        const sycl::half scale_h = (sycl::half) (1.0f / kq_scale);
        scale_dev = (sycl::half *) extra.scale_buffer_ptr;
        if (!scale_dev) {
            scbuf.emplace(ctx.pool(), 1);
            scale_dev = scbuf->get();
        }
        stream->single_task([=]() { *scale_dev = scale_h; });
    }

    // Keep host scalar values alive on the stack through cp.execute() command encoding.
    float host_scale = kq_scale;
    int32_t host_kv_len = (int32_t) seq_eff;
    int32_t host_q_len = (int32_t) q;
    float host_ninf = -std::numeric_limits<float>::infinity();

    std::vector<tensor> ti;
    ti.reserve(E.ins.size());
    for (auto & lt : E.ins) {
        const size_t r = lt.get_id();
        if (r == E.id_q) {
            ti.emplace_back(lt, eng, Qf_ptr);
        } else if (r == E.id_k) {
            ti.emplace_back(lt, eng, K_ptr);
        } else if (r == E.id_v) {
            ti.emplace_back(lt, eng, V_ptr);
        } else if (r == E.id_scale) {
            if (E.use_host_scale) {
                ti.emplace_back(tensor::make_scalar_tensor(lt, &host_scale));
            } else {
                ti.emplace_back(lt, eng, scale_dev);
            }
        } else if (E.is_causal_br) {
            if (r == E.id_kv_len) {
                ti.emplace_back(tensor::make_scalar_tensor(lt, &host_kv_len));
            } else if (r == E.id_q_len) {
                ti.emplace_back(tensor::make_scalar_tensor(lt, &host_q_len));
            } else if (r == E.id_ninf) {
                ti.emplace_back(tensor::make_scalar_tensor(lt, &host_ninf));
            } else {
                ti.emplace_back(lt, eng, nullptr);
            }
        } else if (E.has_mask && r == E.id_mask) {
            ti.emplace_back(lt, eng, mask->data);
        } else {
            ti.emplace_back(lt, eng, nullptr);
        }
    }
    tensor to(E.out, eng, outf_ptr);
#if (DNNL_VERSION_MAJOR > 3) || (DNNL_VERSION_MAJOR == 3 && DNNL_VERSION_MINOR >= 14)
    const logical_tensor sc_lt = E.cp.get_scratchpad_logical_tensor();
    const size_t sc_bytes = sc_lt.get_mem_size();
    if (sc_bytes > 0) {
        ggml_sycl_pool_alloc<uint8_t> sc_pool(ctx.pool(), sc_bytes);
        tensor sc_t(sc_lt, eng, sc_pool.get());
        E.cp.execute(strm, ti, {to}, sc_t);
    } else {
        E.cp.execute(strm, ti, {to});
    }
#else
    E.cp.execute(strm, ti, {to});
#endif

    const size_t n_out_elems = (size_t) q * (size_t) H * (size_t) d;
    sycl::half * dst_f16 = nullptr;
    if (mb == 1 && ggml_is_contiguous(dst)) {
        dst_f16 = ctx.try_claim_pending_src1_f16(dst, n_out_elems);
    }
    permute_sdpa_out_sycl(outf_ptr, (float *) dst->data, dst_f16, mb, H, q, d, stream);
    if (dst_f16 != nullptr) {
        ctx.mark_pending_src1_f16_populated(dst, n_out_elems);
    }
    // Single device needs no sync: the dnnl stream wraps this same in-order queue, so the SDPA
    // serializes with the staging kernels before it and the permute/pool reuse after it. The
    // garbage output formerly blamed on the missing sync here was the scale use-after-return
    // fixed above. Keep the conservative wait for multi-GPU, where other devices' streams can
    // race the pool:
    if (ggml_sycl_info().device_count > 1) {
        stream->wait_and_throw();
    }
}
catch (const std::exception & e) {
    // any oneDNN/SYCL failure is non-fatal: warn once, stop picking oneDNN on this device, run TILE instead
    if (!g_ggml_sycl_fa_onednn_failed[ctx.device].exchange(true)) {
        GGML_LOG_WARN("%s: oneDNN SDPA failed (%s); falling back to TILE kernel\n", __func__, e.what());
    }
    if (dst->src[3] != nullptr) {
        ggml_sycl_fattn_onednn_ensure_mask_materialized(ctx.device, dst->src[3], ctx.stream());
    }
    ggml_sycl_flash_attn_ext_tile(ctx, dst);
}

#endif // GGML_SYCL_DNNL
