#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

static constexpr int32_t SPEC_MTP_DFT_TOP_K = 64;

// Rebuild seq_id's draft sampler at the target's temperature and aligned top-k/p/min-p filters.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed,
        int32_t max_top_k = 10,
        int32_t req_top_k = 0,
        float top_p = 1.0f,
        float min_p = 0.0f) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    const int32_t eff_top_k = (req_top_k > 0) ? std::min(max_top_k, req_top_k) : max_top_k;
    const float   eff_top_p = (std::isfinite(top_p) && top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    const float   eff_min_p = (std::isfinite(min_p) && min_p > 0.0f && min_p < 1.0f) ? min_p : 0.0f;

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed &&
            cur.top_k == eff_top_k && cur.top_p == eff_top_p && cur.min_p == eff_min_p) {
        return;
    }

    cur.temp  = temp;
    cur.seed  = seed;
    cur.top_k = eff_top_k;
    cur.top_p = eff_top_p;
    cur.min_p = eff_min_p;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = eff_top_k;
    sparams.top_p    = eff_top_p;
    sparams.min_p    = eff_min_p;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
    if (eff_top_p < 1.0f) {
        sparams.samplers.push_back(COMMON_SAMPLER_TYPE_TOP_P);
    }
    if (eff_min_p > 0.0f) {
        sparams.samplers.push_back(COMMON_SAMPLER_TYPE_MIN_P);
    }
    sparams.samplers.push_back(COMMON_SAMPLER_TYPE_TEMPERATURE);

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

static bool tree_t22c_enabled() {
    const char * env = std::getenv("LLAMA_TREE_T22C");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    if (std::strcmp(env, "0") == 0) {
        return false;
    }
    std::string v(env);
    for (char & c : v) {
        if (c >= 'A' && c <= 'Z') {
            c += 'a' - 'A';
        }
    }
    return v != "false" && v != "off";
}

// piecewise-linear interpolation across B70 context knots {4k, 48k, 64k, 128k}
static float b70_interp(float ctx, const float (&vals)[4]) {
    static constexpr float knots[4] = { 4096.0f, 49152.0f, 65536.0f, 131072.0f };
    if (ctx <= knots[0]) {
        return vals[0];
    }
    if (ctx >= knots[3]) {
        return vals[3];
    }
    for (int i = 0; i < 3; ++i) {
        if (ctx <= knots[i + 1]) {
            const float t = (ctx - knots[i]) / (knots[i + 1] - knots[i]);
            return vals[i] + t * (vals[i + 1] - vals[i]);
        }
    }
    return vals[3];
}

static float b70_t_dft(int32_t w, float ctx) {
    static constexpr float row1[4] = { 1.482f, 1.849f, 1.986f, 2.524f };
    static constexpr float row2[4] = { 1.537f, 1.933f, 2.081f, 2.661f };
    static constexpr float row3[4] = { 1.568f, 2.024f, 2.195f, 2.863f };
    static constexpr float row4[4] = { 1.610f, 2.100f, 2.280f, 2.980f };
    if (w <= 1) {
        return b70_interp(ctx, row1);
    }
    if (w == 2) {
        return b70_interp(ctx, row2);
    }
    if (w == 3) {
        return b70_interp(ctx, row3);
    }
    return b70_interp(ctx, row4);
}

static float b70_slope_1_6(float ctx) {
    static constexpr float vals[4] = { 0.72f, 1.28f, 1.44f, 2.00f };
    return b70_interp(ctx, vals);
}

static float b70_t_tgt_n(int32_t n, float ctx) {
    static constexpr float n1_vals[4]     = { 40.90f, 45.60f, 47.00f, 53.00f };
    static constexpr float cliff_vals[4]  = { 0.15f,  3.10f,  3.90f,  6.70f  };
    static constexpr float step78_vals[4] = { 0.00f,  0.40f,  0.55f,  0.85f  };
    static constexpr float step89_vals[4] = { 2.70f,  4.30f,  5.50f,  8.50f  };
    static constexpr float slope9_vals[4] = { 0.48f,  0.65f,  0.75f,  1.05f  };
    const float n1 = b70_interp(ctx, n1_vals);
    const float s  = b70_slope_1_6(ctx);
    if (n <= 6) {
        return n1 + (float) (std::max<int32_t>(1, n) - 1) * s;
    }
    const float n6    = n1 + 5.0f * s;
    const float cliff = b70_interp(ctx, cliff_vals);
    if (n == 7) {
        return n6 + cliff + 0.15f;
    }
    const float t8 = n6 + cliff + b70_interp(ctx, step78_vals);
    if (n <= 8) {
        return t8;
    }
    const float step_8_9 = b70_interp(ctx, step89_vals);
    const float slope_9  = b70_interp(ctx, slope9_vals);
    return t8 + step_8_9 + (float) (n - 9) * slope_9;
}

static float b70_tps_est(float ctx, bool is_greedy) {
    static constexpr float greedy_vals[4] = { 0.095f, 0.092f, 0.084f, 0.070f };
    static constexpr float samp_vals[4]   = { 0.070f, 0.054f, 0.048f, 0.042f };
    return b70_interp(ctx, is_greedy ? greedy_vals : samp_vals);
}

static float b70_depth_discount(int32_t d_1idx, bool is_greedy) {
    static constexpr float greedy_tbl[7] = { 1.00f, 1.00f, 1.00f, 1.00f, 0.98f, 0.96f, 0.95f };
    static constexpr float samp_tbl[7]   = { 0.94f, 0.87f, 0.77f, 0.66f, 0.57f, 0.48f, 0.40f };
    const int32_t idx = std::max<int32_t>(0, std::min<int32_t>(6, d_1idx - 1));
    const float base = is_greedy ? greedy_tbl[idx] : samp_tbl[idx];
    if (d_1idx <= 7) {
        return base;
    }
    const float decay = is_greedy ? 0.96f : 0.88f;
    const float floor = is_greedy ? 0.70f : 0.18f;
    return std::max(floor, base * std::pow(decay, (float) std::min<int32_t>(d_1idx - 7, 10)));
}

static float b70_v_dt_cont(int32_t drafted, float exp_nodes_cont, float ctx) {
    if (drafted < 6) {
        return b70_slope_1_6(ctx) * exp_nodes_cont;
    }
    const int32_t cur_v     = 1 + drafted;
    const float   end_v_f   = std::min<float>(16.0f, (float) cur_v + exp_nodes_cont);
    const int32_t end_v_lo  = (int32_t) std::floor(end_v_f);
    const float   end_v_rem = end_v_f - (float) end_v_lo;
    float t_end = b70_t_tgt_n(end_v_lo, ctx);
    if (end_v_rem > 0.0f && end_v_lo < 16) {
        t_end += end_v_rem * (b70_t_tgt_n(end_v_lo + 1, ctx) - b70_t_tgt_n(end_v_lo, ctx));
    }
    return std::max(0.0f, t_end - b70_t_tgt_n(cur_v, ctx));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    virtual void accept_tree(llama_seq_id /*seq_id*/, int32_t /*win_verify_row*/) {}
    virtual void set_tree_enabled(bool /*enabled*/) {}
    virtual bool is_tree_enabled() const { return false; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    mutable std::vector<std::vector<float>> pending_h;       // [n_seq][n_embd]
    mutable std::vector<bool>               pending_h_valid; // [n_seq]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): process()/accept() track pending_dev_row
    // and draft() reads/writes ctx_tgt's h_nextn_dev using scratch row n_batch_tgt + seq_id when dev_draft_rows is set
    bool     dev_rows       = false;
    bool     dev_draft_rows = false;
    int32_t  n_batch_tgt    = 0;
    std::vector<int32_t>  verify_row0;     // [n_seq] device row of the first verify row, see verify_h_rows
    std::vector<int32_t>  pending_dev_row; // [n_seq] device row of pending_h, -1 if unset or restored
    std::vector<uint64_t> pending_dev_gen; // [n_seq] h_nextn_dev_gen when pending_dev_row was recorded

    enum common_speculative_tree_strategy tree_strategy = COMMON_SPECULATIVE_TREE_NONE;
    int32_t tree_max_branches    = 1;
    int32_t tree_verify_max      = 8;
    float   tree_p_min           = 0.12f;
    float   tree_fork_p0_max     = 0.75f;
    float   tree_fork_p1_min     = 0.12f;
    float   tree_branch_p_min    = 0.30f;
    float   tree_linear_p_min    = 0.35f;
    bool    draft_n_max_explicit = false;
    int32_t linear_n_max         = 0;
    int32_t tree_n_max           = 0;
    bool    tree_enabled         = false;

    std::vector<std::mt19937> tree_rngs;
    std::vector<uint32_t>     tree_rng_seeds;
    std::vector<bool>         tree_rng_seeded;

    int32_t effective_branches() const {
        if (tree_strategy == COMMON_SPECULATIVE_TREE_ADAPT_ROOT ||
            tree_strategy == COMMON_SPECULATIVE_TREE_ADAPT_ANY) {
            return std::min(tree_max_branches, 2);
        }
        if (tree_strategy == COMMON_SPECULATIVE_TREE_BEST_FIRST) {
            return std::min(tree_max_branches, 6);
        }
        return 1;
    }

    bool is_tree_eligible() const {
        const int32_t eff_branches = effective_branches();
        return tree_enabled &&
               tree_strategy != COMMON_SPECULATIVE_TREE_NONE &&
               tree_max_branches >= 2 &&
               eff_branches >= 2 &&
               eff_branches <= 6 &&
               tree_verify_max >= 2 &&
               tree_verify_max <= 16 &&
               n_seq == 1 &&
               is_mem_shared &&
               dev_rows &&
               dev_draft_rows &&
               !chain_heads &&
               n_batch_tgt >= tree_verify_max &&
               params.ctx_tgt != nullptr &&
               llama_n_ubatch(params.ctx_tgt) >= (uint32_t) tree_verify_max &&
               llama_n_seq_max(params.ctx_tgt) >= 1;
    }

    void update_n_max() {
        this->n_max = is_tree_eligible() ? tree_n_max : linear_n_max;
    }

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
        , tree_strategy(params.tree_strategy)
        , tree_max_branches(params.tree_max_branches)
        , tree_verify_max(params.tree_verify_max)
        , tree_p_min(params.tree_p_min)
        , tree_fork_p0_max(params.tree_fork_p0_max)
        , tree_fork_p1_min(params.tree_fork_p1_min)
        , tree_branch_p_min(params.tree_branch_p_min)
        , tree_linear_p_min(params.tree_linear_p_min)
        , draft_n_max_explicit(params.draft_n_max_explicit)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = SPEC_MTP_DFT_TOP_K;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(SPEC_MTP_DFT_TOP_K));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        linear_n_max = std::max(0, this->params.n_max);
        const int32_t tree_limit = std::max(0, tree_verify_max - 1);
        tree_n_max = draft_n_max_explicit ? std::min(linear_n_max, tree_limit) : tree_limit;
        tree_enabled = (tree_strategy != COMMON_SPECULATIVE_TREE_NONE && tree_max_branches >= 2);
        this->n_max = linear_n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));
        pending_h_valid.assign(n_seq, true);

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);
        pending_dev_row.assign(n_seq, -1);
        pending_dev_gen.assign(n_seq, 0);

        tree_rngs.resize(n_seq);
        tree_rng_seeds.assign(n_seq, LLAMA_DEFAULT_SEED);
        tree_rng_seeded.assign(n_seq, false);

        if (!chain_heads && (uint32_t) n_seq <= llama_n_seq_max(ctx_tgt)) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            } else {
                n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
                dev_draft_rows = llama_set_ctx_state_dst(ctx_dft, ctx_tgt);
                if (!dev_draft_rows) {
                    llama_set_ctx_state_dst(ctx_dft, nullptr);
                }
            }
        }
        update_n_max();
        SPC_TRC("- target h rows on the device: %s (draft self-feed: %s, tree_ok: %s)\n",
                dev_rows ? "yes" : "no", dev_draft_rows ? "yes" : "no",
                is_tree_eligible() ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_draft_rows) {
            llama_set_ctx_state_dst(ctx_dft, nullptr);
        }
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        if (seq_id >= 0 && seq_id < (llama_seq_id) tree_rng_seeded.size()) {
            tree_rng_seeded[seq_id] = false;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                const uint32_t n_seq_max_tgt = llama_n_seq_max(ctx_tgt);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < n_seq_max_tgt);
                        GGML_ASSERT(pending_h_valid[seq_id]);
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        const bool defer_pending_h = is_mem_shared && dev_draft_rows && n_seq == 1;
        const uint64_t dev_gen     = dev_rows ? llama_get_h_nextn_dev_gen(ctx_tgt) : 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                verify_row0[seq_id] = h_offset;
                pending_dev_row[seq_id] = h_offset + h_rows - 1;
                pending_dev_gen[seq_id] = dev_gen;
                if (defer_pending_h) {
                    // skip D2H here; get_state() or fallback fetches lazily if needed
                    pending_h_valid[seq_id] = false;
                } else {
                    llama_get_embeddings_nextn_rows(ctx_tgt, pending_dev_row[seq_id], 1, pending_h[seq_id].data());
                    pending_h_valid[seq_id] = true;
                }
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
            pending_h_valid[seq_id] = true;
            pending_dev_row[seq_id] = -1;
        }

        return true;
    }

    static std::vector<common_speculative_tree_cand> extract_dft_top_probs(llama_context * ctx_dft, int32_t row_idx, int32_t kmax, float temp_eff = 1.0f) {
        std::vector<common_speculative_tree_cand> out;
        if (kmax <= 0) {
            return out;
        }

        const float *       sampled_logits = llama_get_sampled_logits_ith(ctx_dft, row_idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx_dft, row_idx);
        const uint32_t      sampled_cnt    = llama_get_sampled_logits_count_ith(ctx_dft, row_idx);

        const double inv_t = (std::isfinite(temp_eff) && temp_eff > 0.0f) ? (1.0 / (double) temp_eff) : 1.0;

        if (sampled_logits != nullptr && sampled_ids != nullptr && sampled_cnt > 0) {
            float max_l = sampled_logits[0];
            for (uint32_t i = 1; i < sampled_cnt; ++i) {
                if (sampled_logits[i] > max_l) {
                    max_l = sampled_logits[i];
                }
            }
            if (!std::isfinite(max_l)) {
                return out;
            }

            std::vector<std::pair<float, llama_token>> tmp;
            tmp.reserve(sampled_cnt);
            double sum = 0.0;
            for (uint32_t i = 0; i < sampled_cnt; ++i) {
                tmp.emplace_back(sampled_logits[i], sampled_ids[i]);
                sum += std::exp(((double) sampled_logits[i] - (double) max_l) * inv_t);
            }

            const size_t n_keep = std::min<size_t>((size_t) kmax, tmp.size());
            std::partial_sort(tmp.begin(), tmp.begin() + n_keep, tmp.end(), [](const auto & a, const auto & b) {
                if (a.first != b.first) {
                    return a.first > b.first;
                }
                return a.second < b.second;
            });

            const double inv = (sum > 0.0) ? (1.0 / sum) : 1.0;
            out.reserve(n_keep);
            for (size_t i = 0; i < n_keep; ++i) {
                out.push_back({ tmp[i].second, (float) (std::exp(((double) tmp[i].first - (double) max_l) * inv_t) * inv) });
            }
            return out;
        }

        // fallback when backend sampling is not attached to ctx_dft
        const float * logits = llama_get_logits_ith(ctx_dft, row_idx);
        if (logits == nullptr) {
            return out;
        }

        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
        if (n_vocab <= 0) {
            return out;
        }

        float max_l = logits[0];
        for (int32_t i = 1; i < n_vocab; ++i) {
            if (logits[i] > max_l) {
                max_l = logits[i];
            }
        }
        if (!std::isfinite(max_l)) {
            return out;
        }

        double sum = 0.0;
        const int32_t n_keep = std::min(kmax, n_vocab);
        std::vector<std::pair<float, llama_token>> top(n_keep, { -INFINITY, LLAMA_TOKEN_NULL });
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float l = logits[i];
            sum += std::exp(((double) l - (double) max_l) * inv_t);
            if (l > top.back().first || (l == top.back().first && i < top.back().second)) {
                top.back() = { l, (llama_token) i };
                for (int32_t p = n_keep - 1; p > 0; --p) {
                    if (top[p].first > top[p - 1].first ||
                            (top[p].first == top[p - 1].first && top[p].second < top[p - 1].second)) {
                        std::swap(top[p], top[p - 1]);
                    } else {
                        break;
                    }
                }
            }
        }

        const double inv = (sum > 0.0) ? (1.0 / sum) : 1.0;
        out.reserve(n_keep);
        for (int32_t i = 0; i < n_keep; ++i) {
            if (top[i].second == LLAMA_TOKEN_NULL) {
                continue;
            }
            const float p = (float) (std::exp(((double) top[i].first - (double) max_l) * inv_t) * inv);
            out.push_back({ top[i].second, p });
        }
        return out;
    }

    static std::vector<llama_token_data> extract_dft_aligned_dist(
            llama_context * ctx_dft,
            int32_t row_idx,
            int32_t req_top_k,
            float top_p,
            float min_p,
            float temp) {
        std::vector<llama_token_data> out;
        const int32_t eff_top_k = (req_top_k > 0) ? std::min(SPEC_MTP_DFT_TOP_K, req_top_k) : SPEC_MTP_DFT_TOP_K;
        if (eff_top_k <= 0) {
            return out;
        }

        auto cmp_cand = [](const std::pair<float, llama_token> & a, const std::pair<float, llama_token> & b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        };

        std::vector<std::pair<float, llama_token>> top;
        const float *       sampled_logits = llama_get_sampled_logits_ith(ctx_dft, row_idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx_dft, row_idx);
        const uint32_t      sampled_cnt    = llama_get_sampled_logits_count_ith(ctx_dft, row_idx);

        if (sampled_logits != nullptr && sampled_ids != nullptr && sampled_cnt > 0) {
            top.reserve(sampled_cnt);
            for (uint32_t i = 0; i < sampled_cnt; ++i) {
                if (!std::isnan(sampled_logits[i])) {
                    top.emplace_back(sampled_logits[i], sampled_ids[i]);
                }
            }
            if (top.empty()) {
                return out;
            }
            const size_t n_keep = std::min<size_t>((size_t) eff_top_k, top.size());
            std::partial_sort(top.begin(), top.begin() + n_keep, top.end(), cmp_cand);
            top.resize(n_keep);
        } else {
            const float * logits = llama_get_logits_ith(ctx_dft, row_idx);
            if (logits == nullptr) {
                return out;
            }
            const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
            if (n_vocab <= 0) {
                return out;
            }
            const int32_t n_keep = std::min(eff_top_k, n_vocab);
            top.assign(n_keep, { -INFINITY, LLAMA_TOKEN_NULL });
            for (int32_t i = 0; i < n_vocab; ++i) {
                const float l = logits[i];
                if (std::isnan(l)) {
                    continue;
                }
                if (l > top.back().first || (l == top.back().first && i < top.back().second)) {
                    top.back() = { l, (llama_token) i };
                    for (int32_t p = n_keep - 1; p > 0; --p) {
                        if (cmp_cand(top[p], top[p - 1])) {
                            std::swap(top[p], top[p - 1]);
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        out.reserve(top.size());
        for (const auto & c : top) {
            if (c.second != LLAMA_TOKEN_NULL) {
                out.push_back({ c.second, c.first, 0.0f });
            }
        }
        if (out.empty() || !std::isfinite(out[0].logit)) {
            out.clear();
            return out;
        }

        // match spec_retune filter order: top_k -> top_p -> min_p -> temp
        const bool do_top_p = std::isfinite(top_p) && top_p > 0.0f && top_p < 1.0f;
        const bool do_min_p = std::isfinite(min_p) && min_p > 0.0f && min_p < 1.0f;
        if (do_top_p || do_min_p) {
            const double max_l = (double) out[0].logit;
            double sum1 = 0.0;
            for (const auto & td : out) {
                sum1 += std::exp((double) td.logit - max_l);
            }
            const double inv1 = (sum1 > 0.0) ? (1.0 / sum1) : 1.0;
            for (auto & td : out) {
                td.p = (float) (std::exp((double) td.logit - max_l) * inv1);
            }
            if (do_top_p && out.size() > 1) {
                double cum_p = 0.0;
                size_t keep = out.size();
                for (size_t i = 0; i < out.size(); ++i) {
                    cum_p += (double) out[i].p;
                    if (cum_p >= (double) top_p) {
                        keep = i + 1;
                        break;
                    }
                }
                out.resize(std::max<size_t>(1, keep));
            }
            if (do_min_p && out.size() > 1) {
                const float thresh = min_p * out[0].p;
                size_t keep = 1;
                while (keep < out.size() && out[keep].p >= thresh) {
                    ++keep;
                }
                out.resize(keep);
            }
        }

        if (std::isfinite(temp) && temp <= 0.0f) {
            out.resize(1);
            out[0].p = 1.0f;
            return out;
        }
        const double inv_t = (std::isfinite(temp) && temp > 0.0f) ? (1.0 / (double) temp) : 1.0;
        const double max_l = (double) out[0].logit;
        double sum = 0.0;
        std::vector<double> weights(out.size());
        for (size_t i = 0; i < out.size(); ++i) {
            weights[i] = std::exp(((double) out[i].logit - max_l) * inv_t);
            sum += weights[i];
        }
        const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
        for (size_t i = 0; i < out.size(); ++i) {
            out[i].p = (float) (weights[i] * inv_sum);
        }
        return out;
    }

    void build_draft_tree(common_speculative_draft_params & dp) {
        auto * ctx_tgt = params.ctx_tgt;
        auto * ctx_dft = params.ctx_dft;

        const bool want_rej = dp.result_q != nullptr;
        if (dp.result) {
            dp.result->clear();
        }
        dp.result_q = nullptr;

        auto * tree = dp.result_tree;
        tree->nodes.clear();
        tree->node_q.clear();
        tree->max_branches  = 1;
        tree->n_dft_steps   = 0;
        tree->probabilistic = false;

        const bool is_greedy_dp = std::isfinite(dp.temp) && dp.temp <= 0.0f;
        int32_t max_draft = tree_n_max;
        if (!is_greedy_dp && tree_verify_max > 8) {
            int32_t eff_verify_max = tree_verify_max;
            if (dp.pos0 >= 49152) {
                eff_verify_max = 8;
            } else if (dp.pos0 > 16384) {
                eff_verify_max = std::max<int32_t>(8, (int32_t) std::lround(
                        (double) tree_verify_max -
                        ((double) (tree_verify_max - 8) * (double) (dp.pos0 - 16384)) /
                        (double) (49152 - 16384)));
            }
            max_draft = std::min(max_draft, std::max(0, eff_verify_max - 1));
        }
        if (dp.n_max > 0) {
            max_draft = std::min(max_draft, dp.n_max);
        }
        if (max_draft <= 0 || dp.n_max == 0) {
            return;
        }

        const int32_t eff_branches = effective_branches();
        if (eff_branches < 2) {
            return;
        }

        // banks sit above target verify rows [0..n_batch_tgt-1] and below sink row
        std::vector<int32_t> scratch_rows((size_t) 2 * (size_t) eff_branches);
        for (int32_t k = 0; k < 2 * eff_branches; ++k) {
            scratch_rows[(size_t) k] = n_batch_tgt + k;
        }

        const uint64_t dev_gen = llama_get_h_nextn_dev_gen(ctx_tgt);
        int32_t root_h_row = -1;
        if (pending_dev_row[0] >= 0 && pending_dev_gen[0] == dev_gen) {
            root_h_row = pending_dev_row[0];
        } else {
            if (!pending_h_valid[0]) {
                if (pending_dev_row[0] < 0 ||
                        !llama_get_embeddings_nextn_rows(ctx_tgt, pending_dev_row[0], 1, pending_h[0].data())) {
                    return;
                }
                pending_h_valid[0] = true;
            }
            // bank[1][0] avoids aliasing step 0 output bank[0][0]
            if (!llama_set_embeddings_nextn_rows(ctx_tgt, scratch_rows[eff_branches], 1, pending_h[0].data())) {
                return;
            }
            root_h_row = scratch_rows[eff_branches];
        }

        const float req_temp = (std::isfinite(dp.temp) && dp.temp >= 0.0f) ? dp.temp : 1.0f;
        const common_speculative_tree_ev_params ev_params = {
            /* .enabled  = */ tree_t22c_enabled(),
            /* .ctx_pos  = */ dp.pos0,
            /* .req_temp = */ req_temp,
        };
        std::vector<int32_t> in_h_rows;

        auto run_dft_frontier = [&](const std::vector<int32_t> & frontier, int32_t step) -> bool {
            batch.clear();
            for (size_t j = 0; j < frontier.size(); ++j) {
                const int32_t u = frontier[j];
                // shared-KV MTP evaluates all draft steps at pos0 (target verify uses pos0 + depth)
                const int32_t idx = batch.add(tree->nodes[u].tok, dp.pos0, 0, true);
                batch.set_embd_state_row(idx, in_h_rows[u]);
                batch.set_embd_state_out_row(idx, scratch_rows[(size_t) (step & 1) * (size_t) eff_branches + j]);
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) tree step=%d failed rc=%d\n", step, rc);
                return false;
            }
            return true;
        };

        const bool use_prob_tree = params.probabilistic && want_rej && std::isfinite(dp.temp) && dp.temp > 0.0f;
        if (use_prob_tree) {
            if (tree_rngs.size() < n_seq) {
                tree_rngs.resize(n_seq);
                tree_rng_seeds.resize(n_seq, LLAMA_DEFAULT_SEED);
                tree_rng_seeded.resize(n_seq, false);
            }
            if (!tree_rng_seeded[0] || tree_rng_seeds[0] != dp.seed) {
                tree_rng_seeds[0]  = dp.seed;
                tree_rng_seeded[0] = true;
                tree_rngs[0].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : (dp.seed ^ 0x85ebca6bu));
            }
            common_speculative_tree_q_eval_fn eval_q_fn = [&](
                    const std::vector<int32_t> & frontier,
                    int32_t step,
                    std::vector<std::vector<llama_token_data>> & out_q) -> bool {
                if (!run_dft_frontier(frontier, step)) {
                    return false;
                }
                out_q.resize(frontier.size());
                for (size_t j = 0; j < frontier.size(); ++j) {
                    out_q[j] = extract_dft_aligned_dist(ctx_dft, (int32_t) j, dp.top_k, dp.top_p, dp.min_p, dp.temp);
                }
                return true;
            };
            common_speculative_build_tree_probabilistic(
                    dp.id_last, max_draft, params.n_min, eff_branches,
                    eval_q_fn, tree_rngs[0], *tree, &in_h_rows, root_h_row,
                    scratch_rows.data(), eff_branches, &ev_params);
            return;
        }

        const int32_t kmax = (tree_strategy == COMMON_SPECULATIVE_TREE_BEST_FIRST) ? eff_branches : 2;
        constexpr float T_floor = 0.45f;
        const float temp_eff = std::max(T_floor, req_temp);
        common_speculative_tree_eval_fn eval_fn = [&](
                const std::vector<int32_t> & frontier,
                int32_t step,
                std::vector<std::vector<common_speculative_tree_cand>> & out_top) -> bool {
            if (!run_dft_frontier(frontier, step)) {
                return false;
            }
            out_top.resize(frontier.size());
            for (size_t j = 0; j < frontier.size(); ++j) {
                out_top[j] = extract_dft_top_probs(ctx_dft, (int32_t) j, kmax, temp_eff);
            }
            return true;
        };

        common_speculative_build_tree(
                tree_strategy, dp.id_last, max_draft, params.n_min, eff_branches,
                tree_p_min, tree_fork_p0_max, tree_fork_p1_min, tree_branch_p_min, tree_linear_p_min,
                eval_fn, *tree, &in_h_rows, root_h_row, scratch_rows.data(), eff_branches, &ev_params);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_tgt = params.ctx_tgt;
        auto * ctx_dft = params.ctx_dft;

        if (n_seq == 1 && dparams[0].drafting && dparams[0].result_tree != nullptr &&
                is_tree_eligible()) {
            build_draft_tree(dparams[0]);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (dparams[seq_id].result_tree != nullptr) {
                dparams[seq_id].result_tree->nodes.clear();
                dparams[seq_id].result_tree->node_q.clear();
                dparams[seq_id].result_tree->max_branches  = 1;
                dparams[seq_id].result_tree->n_dft_steps   = 0;
                dparams[seq_id].result_tree->probabilistic = false;
            }
        }

        const uint32_t n_seq_max_tgt = (dev_rows || dev_draft_rows) ? llama_n_seq_max(ctx_tgt) : 0;
        const uint64_t dev_gen       = dev_rows ? llama_get_h_nextn_dev_gen(ctx_tgt) : 0;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting || params.n_max <= 0 || dp.n_max == 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id,
                        dp.temp, dp.seed, SPEC_MTP_DFT_TOP_K, dp.top_k, dp.top_p, dp.min_p);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                if ((size_t) seq_id < smpls_cfg.size() && std::isfinite(smpls_cfg[seq_id].temp)) {
                    common_params_sampling sparams;
                    sparams.no_perf  = false;
                    sparams.top_k    = SPEC_MTP_DFT_TOP_K;
                    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
                    smpls[seq_id].reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
                    smpls_cfg[seq_id].temp = NAN;
                }
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            if (dev_draft_rows) {
                GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < n_seq_max_tgt);
                const int32_t scratch_row = n_batch_tgt + seq_id;
                if (pending_dev_row[seq_id] >= 0 && pending_dev_gen[seq_id] == dev_gen) {
                    batch.set_embd_state_row(idx, pending_dev_row[seq_id]);
                } else {
                    if (!pending_h_valid[seq_id]) {
                        GGML_ASSERT(pending_dev_row[seq_id] >= 0);
                        llama_get_embeddings_nextn_rows(ctx_tgt, pending_dev_row[seq_id], 1, pending_h[seq_id].data());
                        pending_h_valid[seq_id] = true;
                    }
                    llama_set_embeddings_nextn_rows(ctx_tgt, scratch_row, 1, pending_h[seq_id].data());
                    batch.set_embd_state_row(idx, scratch_row);
                }
                batch.set_embd_state_out_row(idx, scratch_row);
            } else {
                if (!pending_h_valid[seq_id]) {
                    GGML_ASSERT(pending_dev_row[seq_id] >= 0);
                    llama_get_embeddings_nextn_rows(ctx_tgt, pending_dev_row[seq_id], 1, pending_h[seq_id].data());
                    pending_h_valid[seq_id] = true;
                }
                batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });
            }

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = dev_draft_rows ? nullptr : llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const llama_pos next_pos = is_mem_shared ? dp.pos0 : dp.pos0 + i + 1;
                    const int32_t idx = batch.add(id, next_pos, seq_id, true);
                    if (dev_draft_rows) {
                        GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < n_seq_max_tgt);
                        const int32_t scratch_row = n_batch_tgt + seq_id;
                        batch.set_embd_state_row(idx, scratch_row);
                        batch.set_embd_state_out_row(idx, scratch_row);
                    } else {
                        batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    }
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows) {
            const int32_t row = verify_row0[seq_id] + i_h;
            pending_dev_row[seq_id] = row;
            pending_dev_gen[seq_id] = llama_get_h_nextn_dev_gen(params.ctx_tgt);
            if (is_mem_shared && dev_draft_rows && n_seq == 1) {
                pending_h_valid[seq_id] = false;
            } else if (i_h != n_rows - 1 || !pending_h_valid[seq_id]) {
                // process() already fetched row n_rows - 1 when D2H was eager
                llama_get_embeddings_nextn_rows(params.ctx_tgt, row, 1, pending_h[seq_id].data());
                pending_h_valid[seq_id] = true;
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
        pending_h_valid[seq_id] = true;
        pending_dev_row[seq_id] = -1;
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        if (dev_rows && !pending_h_valid[seq_id]) {
            if (pending_dev_row[seq_id] < 0 || pending_dev_gen[seq_id] != llama_get_h_nextn_dev_gen(params.ctx_tgt)) {
                return false;
            }
            if (!llama_get_embeddings_nextn_rows(params.ctx_tgt, pending_dev_row[seq_id], 1, pending_h[seq_id].data())) {
                return false;
            }
            pending_h_valid[seq_id] = true;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
        pending_h_valid[seq_id] = true;
        pending_dev_row[seq_id] = -1;
    }

    void accept_tree(llama_seq_id seq_id, int32_t win_verify_row) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (!dev_rows || win_verify_row < 0 || win_verify_row >= n_batch_tgt) {
            SPC_ERR("invalid win_verify_row=%d (n_batch_tgt=%d, dev_rows=%d)\n",
                    win_verify_row, n_batch_tgt, (int) dev_rows);
            return;
        }
        pending_dev_row[seq_id] = win_verify_row;
        pending_dev_gen[seq_id] = llama_get_h_nextn_dev_gen(params.ctx_tgt);
        pending_h_valid[seq_id] = false;
    }

    void set_tree_enabled(bool enabled) override {
        tree_enabled = enabled && (tree_strategy != COMMON_SPECULATIVE_TREE_NONE) && (tree_max_branches >= 2);
        update_n_max();
    }

    bool is_tree_enabled() const override {
        return is_tree_eligible();
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                int32_t mtp_n_max = std::max(0, spec->draft.n_max);
                if (spec->tree_strategy != COMMON_SPECULATIVE_TREE_NONE &&
                        spec->tree_max_branches > 1 && spec->tree_verify_max >= 2) {
                    const int32_t tree_limit = std::max(0, spec->tree_verify_max - 1);
                    const int32_t tree_n_max = spec->draft_n_max_explicit
                        ? std::min(mtp_n_max, tree_limit)
                        : tree_limit;
                    mtp_n_max = tree_n_max;
                }
                n_max = std::max(n_max, mtp_n_max);
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    const bool has_tree_mtp =
        params.n_parallel == 1 &&
        params.speculative.tree_strategy != COMMON_SPECULATIVE_TREE_NONE &&
        params.speculative.tree_max_branches >= 2 &&
        std::find(params.speculative.types.begin(), params.speculative.types.end(),
                  COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    if (has_tree_mtp) {
        const int32_t max_frontier =
            (params.speculative.tree_strategy == COMMON_SPECULATIVE_TREE_ADAPT_ROOT ||
             params.speculative.tree_strategy == COMMON_SPECULATIVE_TREE_ADAPT_ANY)
            ? std::min(params.speculative.tree_max_branches, 2)
            : std::min(params.speculative.tree_max_branches, 6);
        result.n_outputs_max         = std::max(result.n_outputs_max, max_frontier);
        result.n_outputs_max_per_seq = std::max(result.n_outputs_max_per_seq, max_frontier);
    }

    // ctx_dft does not need target's multi-seq tree override or recursive tree drafting
    result.n_seq_max_override        = 0;
    result.speculative.tree_strategy = COMMON_SPECULATIVE_TREE_NONE;

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    const bool tree_mtp_active = n_seq == 1 &&
            params.tree_strategy != COMMON_SPECULATIVE_TREE_NONE &&
            params.tree_max_branches >= 2;

    // the n-gram drafters ignore p_min, DSpark uses it as the cutoff of its confidence head, and tree MTP ignores it
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [tree_mtp_active](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
                return !tree_mtp_active;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

bool common_speculative_needs_prompt(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

    for (const auto & impl : spec->impls) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return true;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return false;
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || ((!dp.result || dp.result->empty()) && (!dp.result_tree || dp.result_tree->nodes.empty())));

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            const bool has_tree = dp.result_tree != nullptr && dp.result_tree->nodes.size() > 1;
            const bool has_lin  = dp.result != nullptr && !dp.result->empty();

            // a new draft has been sampled
            if (dp.drafting && (has_lin || has_tree)) {
                dp.drafting = false;

                if (!has_tree && dp.n_max > 0) {
                    auto & result = *dp.result;
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                const size_t n_gen = has_tree ? (dp.result_tree->nodes.size() - 1) : dp.result->size();
                if (n_gen > 0) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt ? dp.prompt->size() : 0,
                            impl.get()->n_call_draft, n_gen);

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += n_gen;
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

static void tree_clear(common_speculative_tree & out_tree, std::vector<int32_t> & node_in_h_row) {
    out_tree.nodes.clear();
    out_tree.node_q.clear();
    node_in_h_row.clear();
    out_tree.max_branches  = 1;
    out_tree.n_dft_steps   = 0;
    out_tree.probabilistic = false;
}

static int32_t tree_push_node(
        common_speculative_tree & out_tree,
        std::vector<int32_t> & node_in_h_row,
        llama_token tok,
        int32_t parent,
        int32_t depth,
        float step_p,
        float cum_p,
        int32_t seq_id,
        int32_t in_h_row) {
    const int32_t idx = (int32_t) out_tree.nodes.size();
    common_speculative_tree_node n;
    n.tok         = tok;
    n.parent      = parent;
    n.depth       = depth;
    n.step_p      = step_p;
    n.cum_p       = cum_p;
    n.seq_mask    = 1u << seq_id;
    n.primary_seq = seq_id;
    out_tree.nodes.push_back(n);
    node_in_h_row.push_back(in_h_row);
    out_tree.node_q.emplace_back();
    return idx;
}

static void tree_add_seq_to_ancestors(std::vector<common_speculative_tree_node> & nodes, int32_t u, int32_t seq_id) {
    const uint32_t bit = 1u << seq_id;
    while (u >= 0) {
        nodes[u].seq_mask |= bit;
        if (seq_id < nodes[u].primary_seq) {
            nodes[u].primary_seq = seq_id;
        }
        u = nodes[u].parent;
    }
}

static int32_t tree_finalize_branches(std::vector<common_speculative_tree_node> & nodes, int32_t eff_branches) {
    // tighten root seq_mask to active branches so unbranched linear trees stay single-seq on target verify
    uint32_t used_mask = 1u;
    for (size_t u = 1; u < nodes.size(); ++u) {
        used_mask |= nodes[u].seq_mask;
    }
    int32_t active_branches = 1;
    for (int32_t s = 1; s < eff_branches; ++s) {
        if (used_mask & (1u << s)) {
            active_branches = s + 1;
        }
    }
    nodes[0].seq_mask    = (1u << active_branches) - 1u;
    nodes[0].primary_seq = 0;
    return active_branches;
}

struct tree_wor_draw {
    llama_token tok    = LLAMA_TOKEN_NULL;
    float       orig_p = 0.0f;
    float       cond_p = 0.0f;
};

static std::vector<tree_wor_draw> tree_sample_wor(
        const std::vector<llama_token_data> & q,
        int32_t k_want,
        std::mt19937 & rng) {
    std::vector<tree_wor_draw> drawn;
    if (k_want <= 0 || q.empty()) {
        return drawn;
    }

    struct rem_item {
        llama_token tok;
        double      p;
    };
    std::vector<rem_item> rem;
    rem.reserve(q.size());
    double rem_mass = 0.0;
    for (const auto & td : q) {
        if (std::isfinite(td.p) && td.p > 0.0f) {
            rem.push_back({ td.id, (double) td.p });
            rem_mass += (double) td.p;
        }
    }

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    drawn.reserve((size_t) k_want);
    for (int32_t k = 0; k < k_want && !rem.empty() && rem_mass > 1e-12; ++k) {
        const double u = uni(rng) * rem_mass;
        double c = 0.0;
        size_t pick_i = rem.size() - 1;
        for (size_t i = 0; i < rem.size(); ++i) {
            c += rem[i].p;
            if (u <= c) {
                pick_i = i;
                break;
            }
        }
        const rem_item picked = rem[pick_i];
        rem.erase(rem.begin() + (ptrdiff_t) pick_i);
        drawn.push_back({ picked.tok, (float) picked.p, (float) (picked.p / rem_mass) });
        rem_mass -= picked.p;
    }
    return drawn;
}

static int32_t tree_bank_row(
        const int32_t * scratch_rows,
        int32_t scratch_stride,
        int32_t eff_branches,
        int32_t step,
        size_t slot) {
    if (scratch_rows != nullptr && scratch_stride >= eff_branches) {
        return scratch_rows[(size_t) (step & 1) * (size_t) scratch_stride + slot];
    }
    return (step & 1) * eff_branches + (int32_t) slot;
}

bool common_speculative_build_tree(
        enum common_speculative_tree_strategy strategy,
        llama_token root_tok,
        int32_t max_draft,
        int32_t n_min,
        int32_t eff_branches,
        float tree_p_min,
        float tree_fork_p0_max,
        float tree_fork_p1_min,
        float tree_branch_p_min,
        float tree_linear_p_min,
        const common_speculative_tree_eval_fn & eval_fn,
        common_speculative_tree & out_tree,
        std::vector<int32_t> * out_in_h_rows,
        int32_t root_h_row,
        const int32_t * scratch_rows,
        int32_t scratch_stride,
        const common_speculative_tree_ev_params * ev_params) {
    auto bank_row = [&](int32_t step, size_t slot) -> int32_t {
        return tree_bank_row(scratch_rows, scratch_stride, eff_branches, step, slot);
    };

    std::vector<int32_t> local_in_h_rows;
    std::vector<int32_t> & node_in_h_row = out_in_h_rows != nullptr ? *out_in_h_rows : local_in_h_rows;

    auto & nodes = out_tree.nodes;
    auto clear_tree = [&]() {
        tree_clear(out_tree, node_in_h_row);
    };

    clear_tree();

    if (strategy == COMMON_SPECULATIVE_TREE_NONE || eff_branches < 2 || max_draft <= 0 || !eval_fn) {
        return false;
    }

    nodes.reserve((size_t) max_draft + 1);
    out_tree.node_q.reserve((size_t) max_draft + 1);
    node_in_h_row.reserve((size_t) max_draft + 1);
    std::vector<std::vector<common_speculative_tree_cand>> node_top;
    node_top.reserve((size_t) max_draft + 1);

    auto add_node = [&](llama_token tok, int32_t parent, int32_t depth, float step_p, float cum_p,
            int32_t seq_id, int32_t in_h_row) -> int32_t {
        const int32_t idx = tree_push_node(out_tree, node_in_h_row, tok, parent, depth, step_p, cum_p, seq_id, in_h_row);
        node_top.emplace_back();
        return idx;
    };

    auto eval_frontier = [&](const std::vector<int32_t> & frontier, int32_t step) -> bool {
        std::vector<std::vector<common_speculative_tree_cand>> step_top;
        if (!eval_fn(frontier, step, step_top) || step_top.size() < frontier.size()) {
            return false;
        }
        out_tree.n_dft_steps++;
        for (size_t j = 0; j < frontier.size(); ++j) {
            node_top[frontier[j]] = std::move(step_top[j]);
        }
        return true;
    };

    add_node(root_tok, -1, 0, 1.0f, 1.0f, 0, root_h_row);

    if (strategy == COMMON_SPECULATIVE_TREE_ADAPT_ROOT) {
        if (!eval_frontier({ 0 }, 0)) {
            clear_tree();
            return false;
        }
        const auto & t0 = node_top[0];
        if (t0.empty()) {
            clear_tree();
            return false;
        }
        const bool do_fork = (max_draft >= 2 && t0.size() >= 2 &&
                t0[0].p < tree_fork_p0_max && t0[1].p >= tree_fork_p1_min);
        std::vector<int32_t> frontier;
        if (do_fork) {
            const int32_t c0 = add_node(t0[0].tok, 0, 1, t0[0].p, t0[0].p, 0, bank_row(0, 0));
            const int32_t c1 = add_node(t0[1].tok, 0, 1, t0[1].p, t0[1].p, 1, bank_row(0, 0));
            tree_add_seq_to_ancestors(nodes, 0, 1);
            frontier = { c0, c1 };
        } else {
            if (t0[0].p < tree_linear_p_min) {
                clear_tree();
                return false;
            }
            const int32_t c0 = add_node(t0[0].tok, 0, 1, t0[0].p, t0[0].p, 0, bank_row(0, 0));
            frontier = { c0 };
        }
        for (int32_t step = 1; (int32_t) nodes.size() - 1 < max_draft && !frontier.empty(); ++step) {
            if (!eval_frontier(frontier, step)) {
                clear_tree();
                return false;
            }
            std::vector<int32_t> next_frontier;
            const float p_min_b = do_fork ? tree_branch_p_min : tree_linear_p_min;
            for (size_t j = 0; j < frontier.size(); ++j) {
                if ((int32_t) nodes.size() - 1 >= max_draft) {
                    break;
                }
                const int32_t u = frontier[j];
                const auto & tj = node_top[u];
                if (!tj.empty() && tj[0].p >= p_min_b) {
                    const int32_t seq = nodes[u].primary_seq;
                    const int32_t c = add_node(tj[0].tok, u, nodes[u].depth + 1,
                            tj[0].p, nodes[u].cum_p * tj[0].p, seq, bank_row(step, j));
                    next_frontier.push_back(c);
                }
            }
            frontier = std::move(next_frontier);
        }
    } else if (strategy == COMMON_SPECULATIVE_TREE_ADAPT_ANY) {
        bool forked = false;
        std::vector<int32_t> frontier = { 0 };
        for (int32_t step = 0; (int32_t) nodes.size() - 1 < max_draft && !frontier.empty(); ++step) {
            if (!eval_frontier(frontier, step)) {
                clear_tree();
                return false;
            }
            std::vector<int32_t> next_frontier;
            const int32_t drafted = (int32_t) nodes.size() - 1;
            if (!forked && frontier.size() == 1) {
                const int32_t u = frontier[0];
                const auto & tu = node_top[u];
                const int32_t rem = max_draft - drafted;
                if (tu.size() >= 2 && rem >= 2 && tu[0].p < tree_fork_p0_max && tu[1].p >= tree_fork_p1_min) {
                    forked = true;
                    const int32_t c0 = add_node(tu[0].tok, u, nodes[u].depth + 1,
                            tu[0].p, nodes[u].cum_p * tu[0].p, 0, bank_row(step, 0));
                    const int32_t c1 = add_node(tu[1].tok, u, nodes[u].depth + 1,
                            tu[1].p, nodes[u].cum_p * tu[1].p, 1, bank_row(step, 0));
                    tree_add_seq_to_ancestors(nodes, u, 1);
                    next_frontier = { c0, c1 };
                } else if (!tu.empty() && rem >= 1 && tu[0].p >= tree_linear_p_min) {
                    const int32_t c0 = add_node(tu[0].tok, u, nodes[u].depth + 1,
                            tu[0].p, nodes[u].cum_p * tu[0].p, 0, bank_row(step, 0));
                    next_frontier = { c0 };
                }
            } else {
                for (size_t j = 0; j < frontier.size(); ++j) {
                    if ((int32_t) nodes.size() - 1 >= max_draft) {
                        break;
                    }
                    const int32_t u = frontier[j];
                    const auto & tu = node_top[u];
                    if (!tu.empty() && tu[0].p >= tree_branch_p_min) {
                        const int32_t seq = nodes[u].primary_seq;
                        const int32_t c = add_node(tu[0].tok, u, nodes[u].depth + 1,
                                tu[0].p, nodes[u].cum_p * tu[0].p, seq, bank_row(step, j));
                        next_frontier.push_back(c);
                    }
                }
            }
            frontier = std::move(next_frontier);
        }
    } else {
        struct cand_add {
            int32_t     parent_idx;
            int32_t     out_h_row;
            llama_token tok;
            float       step_p;
            float       cum_p;
            int32_t     rank_in_parent;
        };
        const bool t22c_active  = (ev_params != nullptr && ev_params->enabled && ev_params->ctx_pos >= 4096);
        const bool sub_c2       = (ev_params != nullptr && ev_params->enabled && ev_params->ctx_pos >= 0 && max_draft > 7);
        const bool is_greedy_ev = (ev_params != nullptr && ev_params->req_temp <= 0.0f);
        const bool is_greedy    = t22c_active && is_greedy_ev;
        const bool sub_c        = t22c_active && (max_draft > 5);
        const bool sub_b        = t22c_active && !is_greedy;
        const float ctx         = t22c_active ? (float) ev_params->ctx_pos : 0.0f;
        const float tps         = t22c_active ? b70_tps_est(ctx, is_greedy) : 0.0f;
        const float ctx_c2      = sub_c2 ? std::max(4096.0f, (float) ev_params->ctx_pos) : 0.0f;
        const float tps_c2      = sub_c2 ? b70_tps_est(ctx_c2, is_greedy_ev) : 0.0f;

        auto node_cal_p = [&](int32_t u) -> float {
            return nodes[u].cum_p * b70_depth_discount(nodes[u].depth + 1, is_greedy_ev);
        };

        int32_t n_leaves = 1;
        std::vector<int32_t> frontier = { 0 };
        for (int32_t step = 0; (int32_t) nodes.size() - 1 < max_draft && !frontier.empty(); ++step) {
            const int32_t drafted   = (int32_t) nodes.size() - 1;
            const int32_t rem_slots = max_draft - drafted;

            if ((sub_b && drafted >= 1) || (sub_c && drafted == 5) || (sub_c2 && drafted == 7)) {
                std::vector<int32_t> ranked_f = frontier;
                std::stable_sort(ranked_f.begin(), ranked_f.end(), [&](int32_t a, int32_t b) {
                    return node_cal_p(a) > node_cal_p(b);
                });
                const size_t n_sel      = std::min<size_t>(ranked_f.size(), (size_t) rem_slots);
                const float  r_step_est = is_greedy_ev ? 0.90f : 0.72f;
                const float  r_cont     = is_greedy_ev ? 0.88f : 0.68f;
                float ev_step_1 = 0.0f;
                for (size_t k = 0; k < n_sel; ++k) {
                    ev_step_1 += node_cal_p(ranked_f[k]) * r_step_est;
                }
                const float step_dft_cost = t22c_active ? b70_t_dft((int32_t) frontier.size(), ctx) : 0.0f;

                if (sub_c && drafted == 5) {
                    const float ev_tail_2 = ev_step_1 + (n_sel == 1 && rem_slots >= 2
                            ? node_cal_p(ranked_f[0]) * r_step_est * r_cont : 0.0f);
                    const int32_t target_v_pre = (n_sel == 1) ? 8 : std::max<int32_t>(8, 6 + (int32_t) n_sel);
                    const float cliff_dt = b70_t_tgt_n(target_v_pre, ctx) - b70_t_tgt_n(6, ctx);
                    if (ev_tail_2 < tps * (step_dft_cost + cliff_dt)) {
                        break;
                    }
                }

                if (sub_c2 && drafted == 7) {
                    bool any_c2 = false;
                    for (size_t j = 0; j < n_sel; ++j) {
                        if (nodes[ranked_f[j]].cum_p >= 0.50f) {
                            any_c2 = true;
                            break;
                        }
                    }
                    if (!any_c2) {
                        break;
                    }
                    const int32_t max_steps = std::min<int32_t>(rem_slots, 4);
                    float ev_tail_c2 = 0.0f;
                    int32_t rem_k = rem_slots;
                    int32_t est_dft_steps = 0;
                    const float streak_base = 0.85f;
                    const float r_c2        = 0.72f;
                    float step_scale = streak_base;
                    for (int32_t k = 0; k < max_steps && rem_k > 0; ++k) {
                        const int32_t take = std::min<int32_t>((int32_t) n_sel, rem_k);
                        for (int32_t j = 0; j < take; ++j) {
                            ev_tail_c2 += nodes[ranked_f[j]].cum_p * step_scale;
                        }
                        rem_k -= take;
                        est_dft_steps++;
                        step_scale *= r_c2;
                    }
                    const int32_t target_v_c2 = 8 + (rem_slots - rem_k);
                    const float   hurdle_c2   = tps_c2 * ((float) est_dft_steps * b70_t_dft((int32_t) n_sel, ctx_c2)
                        + (b70_t_tgt_n(target_v_c2, ctx_c2) - b70_t_tgt_n(8, ctx_c2)));
                    if (ev_tail_c2 < hurdle_c2) {
                        break;
                    }
                }

                if (sub_b) {
                    const int32_t n_est_1 = (int32_t) n_sel;
                    const int32_t h_rem   = std::max<int32_t>(1, std::min<int32_t>(3, (rem_slots + n_est_1 - 1) / n_est_1));
                    float cont_mult = 0.0f;
                    float r_pow     = 1.0f;
                    for (int32_t k = 0; k < h_rem; ++k) {
                        cont_mult += r_pow;
                        r_pow *= r_cont;
                    }
                    const float ev_cont        = ev_step_1 * cont_mult;
                    const float exp_nodes_cont = (float) n_est_1 * cont_mult;
                    const float est_steps_cont = 1.0f + (h_rem >= 2 ? 0.65f : 0.0f);
                    const float dt_cost        = step_dft_cost * est_steps_cont + b70_v_dt_cont(drafted, exp_nodes_cont, ctx);
                    if (ev_cont < tps * dt_cost * 0.85f) {
                        break;
                    }
                }
            }

            if (!eval_frontier(frontier, step)) {
                clear_tree();
                return false;
            }

            std::vector<cand_add> cands;
            for (size_t j = 0; j < frontier.size(); ++j) {
                const int32_t u = frontier[j];
                const int32_t out_row = bank_row(step, j);
                const auto & tu = node_top[u];
                const int32_t kmax_u = (!tu.empty() && tu[0].p < tree_fork_p0_max)
                    ? std::min<int32_t>(eff_branches, (int32_t) tu.size())
                    : std::min<int32_t>(1, (int32_t) tu.size());
                for (int32_t k = 0; k < kmax_u; ++k) {
                    const float cp = nodes[u].cum_p * tu[k].p;
                    if (cp >= tree_p_min) {
                        cands.push_back({ u, out_row, tu[k].tok, tu[k].p, cp, k });
                    }
                }
            }
            if (cands.empty()) {
                break;
            }
            std::sort(cands.begin(), cands.end(), [](const cand_add & a, const cand_add & b) {
                if (a.cum_p != b.cum_p) {
                    return a.cum_p > b.cum_p;
                }
                if (a.rank_in_parent != b.rank_in_parent) {
                    return a.rank_in_parent < b.rank_in_parent;
                }
                return a.parent_idx < b.parent_idx;
            });

            std::vector<bool> sim_used_primary(nodes.size(), false);
            int32_t sim_leaves = n_leaves;
            std::vector<cand_add> feasible;
            feasible.reserve((size_t) rem_slots);
            for (const auto & c : cands) {
                if ((int32_t) feasible.size() >= rem_slots) {
                    break;
                }
                if (!sim_used_primary[c.parent_idx]) {
                    sim_used_primary[c.parent_idx] = true;
                } else {
                    if (sim_leaves >= eff_branches) {
                        continue;
                    }
                    sim_leaves++;
                }
                feasible.push_back(c);
            }
            if (feasible.empty()) {
                break;
            }

            bool cliff_post_capped = false;
            if (sub_c && drafted <= 5 && drafted + (int32_t) feasible.size() >= 6) {
                const int32_t pre_cliff_cnt = 5 - drafted;
                float ev_post = 0.0f;
                for (size_t i = (size_t) pre_cliff_cnt; i < feasible.size(); ++i) {
                    const int32_t u = feasible[i].parent_idx;
                    ev_post += feasible[i].cum_p * b70_depth_discount(nodes[u].depth + 1, is_greedy);
                }
                const int32_t target_v_n      = 1 + drafted + (int32_t) feasible.size();
                const float   actual_cliff_dt = b70_t_tgt_n(target_v_n, ctx) - b70_t_tgt_n(6, ctx);
                if (ev_post < tps * actual_cliff_dt) {
                    feasible.resize((size_t) pre_cliff_cnt);
                    cliff_post_capped = true;
                    if (feasible.empty()) {
                        break;
                    }
                }
            }
            if (!cliff_post_capped && sub_c2 && drafted < 7 && drafted + (int32_t) feasible.size() >= 8) {
                const int32_t pre_cliff_cnt_c2 = 7 - drafted;
                float ev_post_c2 = 0.0f;
                for (size_t i = (size_t) pre_cliff_cnt_c2; i < feasible.size(); ++i) {
                    const int32_t u = feasible[i].parent_idx;
                    ev_post_c2 += feasible[i].cum_p * b70_depth_discount(nodes[u].depth + 1, is_greedy_ev);
                }
                const int32_t target_v_c2        = 1 + drafted + (int32_t) feasible.size();
                const float   actual_cliff_dt_c2 = b70_t_tgt_n(target_v_c2, ctx_c2) - b70_t_tgt_n(8, ctx_c2);
                if (ev_post_c2 < tps_c2 * actual_cliff_dt_c2) {
                    feasible.resize((size_t) pre_cliff_cnt_c2);
                    cliff_post_capped = true;
                    if (feasible.empty()) {
                        break;
                    }
                }
            }

            if (sub_b && !cliff_post_capped) {
                const float smooth_dt = b70_slope_1_6(ctx);
                std::vector<cand_add> kept;
                kept.reserve(feasible.size());
                for (const auto & c : feasible) {
                    const float p_cal = c.cum_p * b70_depth_discount(nodes[c.parent_idx].depth + 1, is_greedy);
                    const int32_t n_cur_v = 1 + drafted + (int32_t) kept.size();
                    // keep post-cliff block when Sub-C or Sub-C2 already approved crossing the cliff
                    if ((sub_c && drafted <= 5 && n_cur_v >= 6) ||
                        (sub_c2 && drafted <= 7 && n_cur_v >= 8)) {
                        kept.push_back(c);
                        continue;
                    }
                    const float marg_v_dt = (n_cur_v >= 7)
                        ? ((n_cur_v <= 8)
                            ? (b70_t_tgt_n(8, ctx) - b70_t_tgt_n(7, ctx))
                            : (b70_t_tgt_n(n_cur_v, ctx) - b70_t_tgt_n(n_cur_v - 1, ctx)))
                        : smooth_dt;
                    if (p_cal >= tps * marg_v_dt * 0.90f) {
                        kept.push_back(c);
                    }
                }
                feasible = std::move(kept);
                if (feasible.empty()) {
                    break;
                }
            }

            std::vector<bool> parent_used_primary(nodes.size(), false);
            std::vector<int32_t> next_frontier;
            for (const auto & c : feasible) {
                if ((int32_t) nodes.size() - 1 >= max_draft) {
                    break;
                }
                int32_t child_seq = -1;
                if (!parent_used_primary[c.parent_idx]) {
                    child_seq = nodes[c.parent_idx].primary_seq;
                    parent_used_primary[c.parent_idx] = true;
                } else {
                    if (n_leaves >= eff_branches) {
                        continue;
                    }
                    child_seq = n_leaves++;
                    tree_add_seq_to_ancestors(nodes, c.parent_idx, child_seq);
                }
                const int32_t child_idx = add_node(
                        c.tok, c.parent_idx, nodes[c.parent_idx].depth + 1,
                        c.step_p, c.cum_p, child_seq, c.out_h_row);
                if ((int32_t) next_frontier.size() < eff_branches) {
                    next_frontier.push_back(child_idx);
                }
            }
            frontier = std::move(next_frontier);

            if (cliff_post_capped) {
                break;
            }
        }
    }

    if (nodes.size() <= 1 || (int32_t) nodes.size() - 1 < n_min) {
        clear_tree();
        return false;
    }

    out_tree.max_branches = tree_finalize_branches(nodes, eff_branches);
    return true;
}

bool common_speculative_build_tree_probabilistic(
        llama_token root_tok,
        int32_t max_draft,
        int32_t n_min,
        int32_t eff_branches,
        const common_speculative_tree_q_eval_fn & eval_q_fn,
        std::mt19937 & rng,
        common_speculative_tree & out_tree,
        std::vector<int32_t> * out_in_h_rows,
        int32_t root_h_row,
        const int32_t * scratch_rows,
        int32_t scratch_stride,
        const common_speculative_tree_ev_params * ev_params) {
    auto bank_row = [&](int32_t step, size_t slot) -> int32_t {
        return tree_bank_row(scratch_rows, scratch_stride, eff_branches, step, slot);
    };

    std::vector<int32_t> local_in_h_rows;
    std::vector<int32_t> & node_in_h_row = out_in_h_rows != nullptr ? *out_in_h_rows : local_in_h_rows;

    auto & nodes = out_tree.nodes;
    auto clear_tree = [&]() {
        tree_clear(out_tree, node_in_h_row);
    };

    clear_tree();

    if (eff_branches < 1 || max_draft <= 0 || !eval_q_fn) {
        return false;
    }

    out_tree.probabilistic = true;
    nodes.reserve((size_t) max_draft + 1);
    out_tree.node_q.reserve((size_t) max_draft + 1);
    node_in_h_row.reserve((size_t) max_draft + 1);

    tree_push_node(out_tree, node_in_h_row, root_tok, -1, 0, 1.0f, 1.0f, 0, root_h_row);

    const bool t22c_active = (ev_params != nullptr && ev_params->enabled && ev_params->ctx_pos >= 4096);
    const bool sub_c       = t22c_active && (max_draft > 5);
    const bool sub_b       = t22c_active;
    const bool sub_c2      = (ev_params != nullptr && ev_params->enabled && ev_params->ctx_pos >= 0 && max_draft > 7);
    const float ctx        = t22c_active ? (float) ev_params->ctx_pos : 0.0f;
    const float tps        = t22c_active ? b70_tps_est(ctx, false) : 0.0f;
    const float ctx_c2     = sub_c2 ? std::max(4096.0f, (float) ev_params->ctx_pos) : 0.0f;
    const float tps_c2     = sub_c2 ? b70_tps_est(ctx_c2, false) : 0.0f;

    std::vector<float> reach_p = { 1.0f };
    reach_p.reserve((size_t) max_draft + 1);

    auto base_a1 = [](float q_max) -> float {
        return std::clamp(0.60f + 0.35f * q_max, 0.55f, 0.96f);
    };
    auto drift_wor = [](int32_t d) -> float {
        return std::max(0.58f, 1.0f - 0.045f * (float) std::max<int32_t>(0, d - 1));
    };
    auto marg_v_for_cur = [&](int32_t n_cur_v) -> float {
        if (n_cur_v <= 6) {
            return b70_slope_1_6(ctx);
        }
        if (n_cur_v == 7) {
            return b70_t_tgt_n(8, ctx) - b70_t_tgt_n(7, ctx);
        }
        return b70_t_tgt_n(n_cur_v + 1, ctx) - b70_t_tgt_n(n_cur_v, ctx);
    };
    auto orig_p_of = [](const std::vector<llama_token_data> & q, llama_token tok) -> float {
        for (const auto & td : q) {
            if (td.id == tok && std::isfinite(td.p) && td.p > 0.0f) {
                return td.p;
            }
        }
        return 0.0f;
    };

    int32_t n_leaves = 1;
    std::vector<int32_t> frontier = { 0 };
    for (int32_t step = 0; (int32_t) nodes.size() - 1 < max_draft && !frontier.empty(); ++step) {
        const int32_t drafted   = (int32_t) nodes.size() - 1;
        const int32_t rem_slots = max_draft - drafted;

        std::vector<int32_t> eval_nodes = frontier;
        std::stable_sort(eval_nodes.begin(), eval_nodes.end(), [&](int32_t a, int32_t b) {
            return reach_p[a] > reach_p[b];
        });

        if (step >= 1 && t22c_active) {
            std::vector<int32_t> kept_nodes;
            kept_nodes.reserve(eval_nodes.size());
            const float slope9_v = b70_t_tgt_n(10, ctx) - b70_t_tgt_n(9, ctx);
            for (const int32_t u : eval_nodes) {
                const int32_t n_cur_v    = 1 + drafted + (int32_t) kept_nodes.size();
                // defer the 8->9 cliff decision at drafted == 7 to Sub-C2 multi-step pre-eval
                const float   marg_v     = (sub_c2 && drafted == 7) ? slope9_v : marg_v_for_cur(n_cur_v);
                const float   est_tok_ev = reach_p[u] * 0.85f * drift_wor(nodes[u].depth + 1);
                if (est_tok_ev >= tps * marg_v * 0.85f) {
                    kept_nodes.push_back(u);
                }
            }
            eval_nodes = std::move(kept_nodes);
            if (eval_nodes.empty()) {
                break;
            }
        }

        if ((int32_t) eval_nodes.size() > rem_slots) {
            eval_nodes.resize((size_t) rem_slots);
        }

        if (step >= 1 && (t22c_active || (sub_c2 && drafted == 7))) {
            const size_t n_sel = eval_nodes.size();
            float ev_step_1 = 0.0f;
            for (size_t k = 0; k < n_sel; ++k) {
                const int32_t u = eval_nodes[k];
                ev_step_1 += reach_p[u] * 0.85f * drift_wor(nodes[u].depth + 1);
            }
            const float dft_step_cost = t22c_active ? b70_t_dft((int32_t) n_sel, ctx) : 0.0f;

            if (sub_c && drafted == 5) {
                // Sub-C2 handles n>=9 at drafted=7; keep Sub-C scoped to crossing v=8
                const int32_t h_tail = (n_sel == 1) ? std::min<int32_t>(rem_slots, 2) : 1;
                float ev_tail = ev_step_1;
                if (n_sel == 1 && h_tail > 1) {
                    const int32_t u0 = eval_nodes[0];
                    const int32_t d0 = nodes[u0].depth + 1;
                    float r_acc = reach_p[u0] * 0.85f * 0.72f;
                    for (int32_t k = 1; k < h_tail; ++k) {
                        ev_tail += r_acc * drift_wor(d0 + k);
                        r_acc *= 0.72f;
                    }
                }
                const int32_t target_v      = (n_sel == 1) ? (6 + h_tail) : (6 + (int32_t) n_sel);
                const int32_t est_dft_steps = (n_sel == 1) ? std::min<int32_t>(rem_slots, 2) : 1;
                const float   cliff_dt      = b70_t_tgt_n(target_v, ctx) - b70_t_tgt_n(6, ctx);
                if (ev_tail < tps * ((float) est_dft_steps * dft_step_cost + cliff_dt)) {
                    break;
                }
            }

            if (sub_c2 && drafted == 7) {
                bool any_c2 = false;
                for (size_t j = 0; j < n_sel; ++j) {
                    if (nodes[eval_nodes[j]].cum_p >= 0.45f) {
                        any_c2 = true;
                        break;
                    }
                }
                if (!any_c2) {
                    break;
                }
                const int32_t max_steps = std::min<int32_t>(rem_slots, 4);
                float ev_tail_c2 = 0.0f;
                int32_t rem_k = rem_slots;
                int32_t est_dft_steps = 0;
                const float streak_base = 0.88f;
                const float r_c2        = 0.80f;
                float step_scale = streak_base;
                for (int32_t k = 0; k < max_steps && rem_k > 0; ++k) {
                    const int32_t take = std::min<int32_t>((int32_t) n_sel, rem_k);
                    for (int32_t j = 0; j < take; ++j) {
                        ev_tail_c2 += nodes[eval_nodes[j]].cum_p * step_scale;
                    }
                    rem_k -= take;
                    est_dft_steps++;
                    step_scale *= r_c2;
                }
                const int32_t target_v_c2 = 8 + (rem_slots - rem_k);
                const float   hurdle_c2   = tps_c2 * ((float) est_dft_steps * b70_t_dft((int32_t) n_sel, ctx_c2)
                    + (b70_t_tgt_n(target_v_c2, ctx_c2) - b70_t_tgt_n(8, ctx_c2)));
                if (ev_tail_c2 < hurdle_c2) {
                    break;
                }
            }

            if (sub_b) {
                const int32_t n_est_1 = (int32_t) n_sel;
                const int32_t h_rem   = std::max<int32_t>(1, std::min<int32_t>(3, (rem_slots + n_est_1 - 1) / n_est_1));
                float cont_mult = 0.0f;
                float r_pow     = 1.0f;
                for (int32_t k = 0; k < h_rem; ++k) {
                    cont_mult += r_pow;
                    r_pow *= 0.68f;
                }
                const float ev_cont        = ev_step_1 * cont_mult;
                const float exp_nodes_cont = (float) n_est_1 * cont_mult;
                const float est_steps_cont = 1.0f + (h_rem >= 2 ? 0.65f : 0.0f);
                const float dt_cost        = dft_step_cost * est_steps_cont + b70_v_dt_cont(drafted, exp_nodes_cont, ctx);
                if (ev_cont < tps * dt_cost * 0.85f) {
                    break;
                }
            }
        }

        std::vector<std::vector<llama_token_data>> step_q;
        if (!eval_q_fn(eval_nodes, step, step_q) || step_q.size() < eval_nodes.size()) {
            clear_tree();
            return false;
        }
        out_tree.n_dft_steps++;

        struct node_plan {
            int32_t u       = -1;
            size_t  j       = 0;
            float   q_max   = 0.0f;
            float   ev_prim = 0.0f;
        };
        std::vector<node_plan> plans;
        plans.reserve(eval_nodes.size());
        for (size_t j = 0; j < eval_nodes.size(); ++j) {
            if (step_q[j].empty()) {
                continue;
            }
            float q_max = 0.0f;
            for (const auto & td : step_q[j]) {
                if (std::isfinite(td.p) && td.p > q_max) {
                    q_max = td.p;
                }
            }
            if (q_max <= 0.0f) {
                continue;
            }
            const int32_t u = eval_nodes[j];
            const float ev_prim = reach_p[u] * base_a1(q_max) * drift_wor(nodes[u].depth + 1);
            plans.push_back({ u, j, q_max, ev_prim });
        }
        if (plans.empty()) {
            break;
        }
        std::stable_sort(plans.begin(), plans.end(), [](const node_plan & a, const node_plan & b) {
            return a.ev_prim > b.ev_prim;
        });

        // all binary acceptance gates G_j run strictly before tree_sample_wor to preserve WoR invariance
        if (step >= 1 && sub_b) {
            std::vector<node_plan> kept_plans;
            kept_plans.reserve(plans.size());
            for (const auto & pl : plans) {
                const int32_t n_cur_v = 1 + drafted + (int32_t) kept_plans.size();
                if ((sub_c && drafted <= 5 && n_cur_v >= 6) ||
                    (sub_c2 && drafted <= 7 && n_cur_v >= 8)) {
                    kept_plans.push_back(pl);
                    continue;
                }
                const float marg_v = marg_v_for_cur(n_cur_v);
                if (pl.ev_prim >= tps * marg_v * 0.90f) {
                    kept_plans.push_back(pl);
                }
            }
            plans = std::move(kept_plans);
            if (plans.empty()) {
                break;
            }
        }

        if ((int32_t) plans.size() > rem_slots) {
            plans.resize((size_t) rem_slots);
        }

        bool cliff_post_capped = false;
        if (sub_c && drafted <= 5 && drafted + (int32_t) plans.size() >= 6) {
            const int32_t pre_cliff_cnt = 5 - drafted;
            float ev_post = 0.0f;
            for (size_t i = (size_t) pre_cliff_cnt; i < plans.size(); ++i) {
                ev_post += plans[i].ev_prim;
            }
            const int32_t target_v        = 1 + drafted + (int32_t) plans.size();
            const float   actual_cliff_dt = b70_t_tgt_n(target_v, ctx) - b70_t_tgt_n(6, ctx);
            if (ev_post < tps * actual_cliff_dt) {
                plans.resize((size_t) pre_cliff_cnt);
                cliff_post_capped = true;
                if (plans.empty()) {
                    break;
                }
            }
        }
        if (!cliff_post_capped && sub_c2 && drafted < 7 && drafted + (int32_t) plans.size() >= 8) {
            const int32_t pre_cliff_cnt_c2 = 7 - drafted;
            float ev_post_c2 = 0.0f;
            for (size_t i = (size_t) pre_cliff_cnt_c2; i < plans.size(); ++i) {
                ev_post_c2 += plans[i].ev_prim;
            }
            const int32_t target_v_c2        = 1 + drafted + (int32_t) plans.size();
            const float   actual_cliff_dt_c2 = b70_t_tgt_n(target_v_c2, ctx_c2) - b70_t_tgt_n(8, ctx_c2);
            if (ev_post_c2 < tps_c2 * actual_cliff_dt_c2) {
                plans.resize((size_t) pre_cliff_cnt_c2);
                cliff_post_capped = true;
                if (plans.empty()) {
                    break;
                }
            }
        }

        struct primary_rec {
            int32_t u       = -1;
            int32_t c0      = -1;
            int32_t out_row = -1;
            float   q_max   = 0.0f;
        };
        std::vector<primary_rec> prim_recs;
        prim_recs.reserve(plans.size());
        std::vector<int32_t> next_frontier;
        next_frontier.reserve(plans.size() + (size_t) eff_branches);

        for (const auto & pl : plans) {
            if ((int32_t) nodes.size() - 1 >= max_draft) {
                break;
            }
            auto & q_u = step_q[pl.j];
            const auto d0 = tree_sample_wor(q_u, 1, rng);
            if (d0.empty()) {
                continue;
            }
            const int32_t u       = pl.u;
            const int32_t out_row = bank_row(step, pl.j);
            const int32_t c0      = tree_push_node(
                    out_tree, node_in_h_row,
                    d0[0].tok, u, nodes[u].depth + 1,
                    d0[0].cond_p, nodes[u].cum_p * d0[0].cond_p,
                    nodes[u].primary_seq, out_row);
            reach_p.push_back(pl.ev_prim);
            out_tree.node_q[u] = std::move(q_u);
            next_frontier.push_back(c0);
            prim_recs.push_back({ u, c0, out_row, pl.q_max });
        }

        if (!cliff_post_capped && step == 0) {
            for (const auto & rec : prim_recs) {
                if (n_leaves >= eff_branches || (int32_t) nodes.size() - 1 >= max_draft) {
                    break;
                }
                const int32_t u       = rec.u;
                const auto &  q_u     = out_tree.node_q[u];
                const int32_t child_d = nodes[u].depth + 1;
                const float   a1_u    = base_a1(rec.q_max) * drift_wor(child_d);

                std::vector<llama_token> drawn_toks = { nodes[rec.c0].tok };
                float m_rem = std::max(0.0f, 1.0f - orig_p_of(q_u, nodes[rec.c0].tok));

                for (int32_t j_sib = 1;
                        n_leaves < eff_branches && (int32_t) nodes.size() - 1 < max_draft && m_rem > 1e-4f;
                        ++j_sib) {
                    const float rem_gate = (j_sib <= 2) ? 0.45f : 0.35f;
                    if (m_rem <= rem_gate) {
                        break;
                    }

                    const float ev_sib = reach_p[u] * (1.0f - a1_u)
                        * std::clamp(0.25f + 0.55f * m_rem, 0.15f, 0.72f)
                        * drift_wor(child_d);

                    if (t22c_active || sub_c2) {
                        const int32_t drafted_now = (int32_t) nodes.size() - 1;
                        const int32_t next_v      = 1 + drafted_now + 1;
                        if (sub_c && next_v == 7) {
                            const float cliff_dt = b70_t_tgt_n(7, ctx) - b70_t_tgt_n(6, ctx);
                            if (ev_sib < tps * cliff_dt) {
                                break;
                            }
                        }
                        if (sub_c2 && next_v >= 9) {
                            const float sib_dt_c2 = b70_t_tgt_n(next_v, ctx_c2) - b70_t_tgt_n(next_v - 1, ctx_c2);
                            const float mult_c2   = (next_v == 9) ? 1.0f : 1.15f;
                            if (ev_sib < tps_c2 * sib_dt_c2 * mult_c2) {
                                break;
                            }
                        }
                        if (sub_b) {
                            const float sib_marg_dt = (next_v >= 8)
                                ? (b70_t_tgt_n(next_v, ctx) - b70_t_tgt_n(next_v - 1, ctx))
                                : b70_slope_1_6(ctx);
                            if (ev_sib < tps * sib_marg_dt * 1.15f) {
                                break;
                            }
                        }
                    }

                    std::vector<llama_token_data> q_cond;
                    q_cond.reserve(q_u.size());
                    for (const auto & td : q_u) {
                        const bool already = std::find(drawn_toks.begin(), drawn_toks.end(), td.id) != drawn_toks.end();
                        if (!already && std::isfinite(td.p) && td.p > 0.0f) {
                            q_cond.push_back(td);
                        }
                    }
                    if (q_cond.empty()) {
                        break;
                    }

                    const auto ds = tree_sample_wor(q_cond, 1, rng);
                    if (ds.empty()) {
                        break;
                    }

                    const int32_t seq_id = n_leaves++;
                    const int32_t cs = tree_push_node(
                            out_tree, node_in_h_row,
                            ds[0].tok, u, child_d,
                            ds[0].cond_p, nodes[u].cum_p * ds[0].cond_p,
                            seq_id, rec.out_row);
                    tree_add_seq_to_ancestors(nodes, u, seq_id);
                    reach_p.push_back(ev_sib);
                    next_frontier.push_back(cs);

                    drawn_toks.push_back(ds[0].tok);
                    m_rem = std::max(0.0f, m_rem - orig_p_of(q_u, ds[0].tok));
                }
            }
        }

        if ((int32_t) next_frontier.size() > eff_branches) {
            std::stable_sort(next_frontier.begin(), next_frontier.end(), [&](int32_t a, int32_t b) {
                return reach_p[a] > reach_p[b];
            });
            next_frontier.resize((size_t) eff_branches);
        }
        frontier = std::move(next_frontier);

        if (cliff_post_capped) {
            break;
        }
    }

    if (nodes.size() <= 1 || (int32_t) nodes.size() - 1 < n_min) {
        clear_tree();
        return false;
    }

    out_tree.max_branches = tree_finalize_branches(nodes, eff_branches);
    return true;
}

void common_speculative_accept_tree(struct common_speculative * spec, llama_seq_id seq_id, int32_t win_verify_row) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->accept_tree(seq_id, win_verify_row);
    }
}

void common_speculative_set_tree_enabled(struct common_speculative * spec, bool enabled) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_tree_enabled(enabled);
    }
}

bool common_speculative_is_tree_enabled(const struct common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (const auto & impl : spec->impls) {
        if (impl->is_tree_enabled()) {
            return true;
        }
    }

    return false;
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
