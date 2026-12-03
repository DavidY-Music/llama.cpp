#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-graph.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-cpp.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <set>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

struct kv_test_bytes_writer : public llama_io_write_i {
    std::vector<uint8_t> buf;

    void write(const void * src, size_t size) override {
        const uint8_t * p = static_cast<const uint8_t *>(src);
        buf.insert(buf.end(), p, p + size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t cur = buf.size();
        buf.resize(cur + size);
        ggml_backend_tensor_get(tensor, buf.data() + cur, offset, size);
    }

    size_t n_bytes() override {
        return buf.size();
    }
};

static std::vector<uint8_t> serialize_kv_seq(const llama_kv_cache & kv, llama_seq_id seq_id) {
    kv_test_bytes_writer writer;
    kv.state_write(writer, seq_id);
    return writer.buf;
}

static void stamp_kv_cells(llama_kv_cache & kv, const std::vector<uint32_t> & cells_to_stamp, uint32_t seed, uint32_t n_layer = 2) {
    ggml_context_ptr ctx_tmp(ggml_init({ 4 * (size_t) n_layer * ggml_tensor_overhead(), nullptr, true }));
    llama_kv_cache::slot_info sinfo = {};
    sinfo.s0 = 0;
    sinfo.s1 = 0;
    std::vector<ggml_tensor *> tensors;
    for (uint32_t il = 0; il < n_layer; ++il) {
        ggml_tensor * kv_k = kv.get_k(ctx_tmp.get(), (int32_t) il, kv.get_size(), sinfo);
        ggml_tensor * kv_v = kv.get_v(ctx_tmp.get(), (int32_t) il, kv.get_size(), sinfo);
        if (kv_k && kv_k->view_src) {
            tensors.push_back(kv_k->view_src);
        }
        if (kv_v && kv_v->view_src) {
            tensors.push_back(kv_v->view_src);
        }
    }
    GGML_ASSERT(!tensors.empty());
    for (size_t t_idx = 0; t_idx < tensors.size(); ++t_idx) {
        ggml_tensor * t = tensors[t_idx];
        GGML_ASSERT(t != nullptr && t->buffer != nullptr);
        GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
        const size_t row_bytes = (size_t) t->nb[1];
        std::vector<uint8_t> row(row_bytes);
        for (uint32_t cell : cells_to_stamp) {
            for (size_t b = 0; b < row_bytes; ++b) {
                row[b] = (uint8_t) (((seed + 17u) * 31u + (uint32_t) t_idx * 13u + cell * 7u + (uint32_t) b * 5u) & 0xffu);
            }
            ggml_backend_tensor_set(t, row.data(), (size_t) cell * row_bytes, row_bytes);
        }
    }
}

static llama_ubatch make_test_ubatch(
        const std::vector<std::vector<llama_seq_id>> & token_seqs,
        const std::vector<llama_pos> & positions,
        const std::vector<int8_t> & outputs = {}) {
    GGML_ASSERT(token_seqs.size() == positions.size());
    GGML_ASSERT(outputs.empty() || outputs.size() == token_seqs.size());

    auto data = std::make_shared<llama_ubatch::data_t>();
    const uint32_t n_tokens = (uint32_t) token_seqs.size();
    data->token.assign(n_tokens, 1);
    data->pos = positions;
    data->output = outputs.empty() ? std::vector<int8_t>(n_tokens, 1) : outputs;
    data->n_seq_id.resize(n_tokens);
    data->batch_idxs.resize(n_tokens);
    std::iota(data->batch_idxs.begin(), data->batch_idxs.end(), 0);

    size_t total_seq_ids = 0;
    for (const auto & seqs : token_seqs) {
        total_seq_ids += seqs.size();
    }
    data->seq_id_data.reserve(total_seq_ids);
    data->seq_id.resize(n_tokens);

    std::vector<llama_seq_id> uniq;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        data->n_seq_id[i] = (int32_t) token_seqs[i].size();
        const size_t offset = data->seq_id_data.size();
        for (llama_seq_id s : token_seqs[i]) {
            data->seq_id_data.push_back(s);
            if (std::find(uniq.begin(), uniq.end(), s) == uniq.end()) {
                uniq.push_back(s);
            }
        }
        data->seq_id[i] = data->seq_id_data.data() + offset;
    }
    std::sort(uniq.begin(), uniq.end());
    data->seq_id_unq = uniq;

    llama_ubatch ubatch = {};
    ubatch.b_equal_seqs = 0;
    ubatch.n_tokens     = n_tokens;
    ubatch.n_seq_tokens = n_tokens;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = (uint32_t) data->seq_id_unq.size();
    ubatch.n_pos        = 1;
    ubatch.token        = data->token.data();
    ubatch.pos          = data->pos.data();
    ubatch.n_seq_id     = data->n_seq_id.data();
    ubatch.seq_id       = data->seq_id.data();
    ubatch.seq_id_unq   = data->seq_id_unq.data();
    ubatch.output       = data->output.data();
    ubatch.data         = data;
    return ubatch;
}

static uint32_t insert_kv_tokens(llama_kv_cache & kv, llama_seq_id seq_id, llama_pos p0, uint32_t n) {
    std::vector<std::vector<llama_seq_id>> seqs(n, { seq_id });
    std::vector<llama_pos> pos(n);
    std::iota(pos.begin(), pos.end(), p0);
    const llama_ubatch ubatch = make_test_ubatch(seqs, pos);
    const auto sinfo = kv.find_slot(ubatch, false);
    GGML_ASSERT(!sinfo.empty());
    kv.apply_ubatch(sinfo, ubatch);
    return sinfo.head();
}

static llama_model * create_tiny_cpu_llama_model(uint32_t n_vocab, uint32_t n_ctx_train) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", n_vocab);
    gguf_set_val_u32(meta.get(), "llama.context_length", n_ctx_train);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 4);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 8);
    gguf_set_val_u32(meta.get(), "llama.block_count", 1);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count", 1);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", 1);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");

    auto set_weights = [](ggml_tensor * tensor, void *) {
        const size_t n = (size_t) ggml_nelements(tensor);
        std::vector<float> vals(n);
        const bool is_norm = std::string(tensor->name).find("norm") != std::string::npos;
        size_t seed = 0;
        for (const char * c = tensor->name; *c; ++c) {
            seed = seed * 131u + (unsigned char) *c;
        }
        for (size_t i = 0; i < n; ++i) {
            vals[i] = is_norm ? 1.0f : 0.25f * std::sin((float) (seed % 97u + i + 1u) * 0.37f);
        }
        ggml_backend_tensor_set(tensor, vals.data(), 0, ggml_nbytes(tensor));
    };

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };
    mparams.devices = cpu_dev ? devs : devs + 1;
    return llama_model_init_from_user(meta.get(), set_weights, nullptr, mparams);
}

static bool decode_seq_tokens(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos pos0,
        const std::vector<llama_token> & tokens,
        bool output_last) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), seq_id, tokens[i]);
        if (idx < 0) {
            return false;
        }
        const llama_pos p = pos0 + (llama_pos) i;
        if (!llama_batch_ext_set_pos(batch.get(), idx, &p)) {
            return false;
        }
        if (output_last && i + 1 == tokens.size()) {
            if (!llama_batch_ext_set_output_logits(batch.get(), idx, true)) {
                return false;
            }
        }
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

static void test_br_uniform_flags() {
    // null and default tensor safety
    GGML_ASSERT(!ggml_get_causal_br_uniform(nullptr));
    GGML_ASSERT(!ggml_get_swa_br_uniform(nullptr));
    ggml_set_causal_br_n_kv_uniform(nullptr, 4);
    ggml_set_swa_br_params_uniform(nullptr, 4, 2, 0, 1);

    // causal_br uniform flags, clearing, switching, and materialization for ne[1] = 1, 2, 3
    {
        constexpr int64_t n_kv = 6;
        for (int64_t q : { int64_t{1}, int64_t{2}, int64_t{3} }) {
            ggml_context_ptr ctx(ggml_init({ 1024 + (size_t) (n_kv * q * sizeof(uint16_t) * 2), nullptr, false }));
            ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_kv, q);

            GGML_ASSERT(!ggml_is_causal_br(t));
            GGML_ASSERT(!ggml_get_causal_br_uniform(t));

            const int64_t n_used = 1; // covers n_kv_used = 1 < ne[1] = 3
            ggml_set_causal_br_n_kv_uniform(t, n_used);
            GGML_ASSERT(ggml_is_causal_br(t));
            GGML_ASSERT(ggml_get_causal_br_uniform(t));
            GGML_ASSERT(ggml_get_causal_br_n_kv(t) == n_used);

            // n_kv_used <= 0 clears causal_br and uniform flag
            ggml_set_causal_br_n_kv_uniform(t, 0);
            GGML_ASSERT(!ggml_is_causal_br(t));
            GGML_ASSERT(!ggml_get_causal_br_uniform(t));

            // non-uniform setter clears uniform flag
            ggml_set_causal_br_n_kv_uniform(t, 3);
            GGML_ASSERT(ggml_get_causal_br_uniform(t));
            ggml_set_causal_br_n_kv(t, 4);
            GGML_ASSERT(ggml_is_causal_br(t));
            GGML_ASSERT(!ggml_get_causal_br_uniform(t));
            GGML_ASSERT(ggml_get_causal_br_n_kv(t) == 4);

            // materializing uniform causal_br fills every row identically even when n_used < q
            std::memset(t->data, 0x55, ggml_nbytes(t));
            ggml_set_causal_br_n_kv_uniform(t, n_used);
            ggml_materialize_causal_br_f16_host(t);
            GGML_ASSERT(!ggml_is_causal_br(t));
            GGML_ASSERT(!ggml_get_causal_br_uniform(t));
            const uint16_t * data = static_cast<const uint16_t *>(t->data);
            for (int64_t r = 0; r < q; ++r) {
                for (int64_t c = 0; c < n_kv; ++c) {
                    const uint16_t expected = (c < n_used) ? 0x0000 : 0xFC00;
                    GGML_ASSERT(data[r * n_kv + c] == expected);
                }
            }

            // clearing via ggml_set_causal_br(t, false)
            ggml_set_causal_br_n_kv_uniform(t, 2);
            ggml_set_causal_br(t, false);
            GGML_ASSERT(!ggml_is_causal_br(t));
            GGML_ASSERT(!ggml_get_causal_br_uniform(t));
        }
    }

    // swa_br uniform flags, clearing, switching, and materialization with ring wrap
    {
        constexpr int64_t n_kv = 8;
        constexpr int64_t n_kv_act = 5;
        constexpr int64_t n_swa = 3;
        constexpr int64_t ring_head = 6; // wraps across index 7 -> 0, 1, 2
        constexpr int64_t q_shift = 4;

        for (int64_t q : { int64_t{1}, int64_t{2}, int64_t{3} }) {
            ggml_context_ptr ctx(ggml_init({ 1024 + (size_t) (n_kv * q * sizeof(uint16_t) * 2), nullptr, false }));
            ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_kv, q);

            ggml_set_swa_br_params_uniform(t, n_kv_act, n_swa, ring_head, q_shift);
            GGML_ASSERT(ggml_is_swa_br(t));
            GGML_ASSERT(ggml_get_swa_br_uniform(t));

            int64_t got_act = 0, got_swa = 0, got_head = -1, got_q = -1;
            ggml_get_swa_br_params(t, &got_act, &got_swa, &got_head, &got_q);
            GGML_ASSERT(got_act == n_kv_act && got_swa == n_swa && got_head == ring_head && got_q == q_shift);

            // n_kv_act <= 0 clears swa_br and uniform flag
            ggml_set_swa_br_params_uniform(t, 0, n_swa, ring_head, q_shift);
            GGML_ASSERT(!ggml_is_swa_br(t));
            GGML_ASSERT(!ggml_get_swa_br_uniform(t));

            // non-uniform setter clears uniform flag
            ggml_set_swa_br_params_uniform(t, n_kv_act, n_swa, ring_head, q_shift);
            GGML_ASSERT(ggml_get_swa_br_uniform(t));
            ggml_set_swa_br_params(t, n_kv_act, n_swa, ring_head, q_shift);
            GGML_ASSERT(ggml_is_swa_br(t));
            GGML_ASSERT(!ggml_get_swa_br_uniform(t));

            // cross-flag overwrite clears swa_br when causal_br uniform is set and vice versa
            ggml_set_causal_br_n_kv_uniform(t, 2);
            GGML_ASSERT(!ggml_is_swa_br(t));
            GGML_ASSERT(!ggml_get_swa_br_uniform(t));
            GGML_ASSERT(ggml_get_causal_br_uniform(t));

            ggml_set_swa_br_params_uniform(t, n_kv_act, n_swa, ring_head, q_shift);
            GGML_ASSERT(!ggml_is_causal_br(t));
            GGML_ASSERT(!ggml_get_causal_br_uniform(t));
            GGML_ASSERT(ggml_get_swa_br_uniform(t));

            ggml_materialize_swa_br_f16_host(t);
            GGML_ASSERT(!ggml_is_swa_br(t));
            GGML_ASSERT(!ggml_get_swa_br_uniform(t));

            // q_pos = 4, n_swa = 3 -> window t in [2, 4] -> cells (6 + 2)%8=0, (6 + 3)%8=1, (6 + 4)%8=2 unmasked
            const uint16_t * data = static_cast<const uint16_t *>(t->data);
            for (int64_t r = 0; r < q; ++r) {
                for (int64_t c = 0; c < n_kv; ++c) {
                    const uint16_t expected = (c >= 0 && c <= 2) ? 0x0000 : 0xFC00;
                    GGML_ASSERT(data[r * n_kv + c] == expected);
                }
            }
        }
    }

    // llama_kv_cache::set_input_attn_mask with shared cache (other != nullptr) sets uniform flags
    {
        const char * env_causal = std::getenv("LLAMA_CAUSAL_BR_SKIP_MASK");
        const char * env_swa    = std::getenv("LLAMA_SWA_BR_SKIP_MASK");
        const bool causal_skip_enabled = !env_causal || std::atoi(env_causal) != 0;
        const bool swa_skip_enabled    = !env_swa    || std::atoi(env_swa)    != 0;

        auto make_host_mask = [](int64_t n_kv, int64_t n_tps, ggml_context_ptr & out_ctx, ggml_backend_buffer_ptr & out_buf) {
            out_ctx.reset(ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true }));
            ggml_tensor * t = ggml_new_tensor_2d(out_ctx.get(), GGML_TYPE_F16, n_kv, n_tps);
            out_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(out_ctx.get(), ggml_backend_cpu_buffer_type()));
            llm_attn_mask mask = {};
            mask.raw = t;
            mask.n_kv = (uint32_t) n_kv;
            return mask;
        };

        // shared dense cache -> uniform causal_br on shared queries, cleared on mixed positions
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 2);
        init_model(*assistant, 1);

        llama_kv_cache src_dense(*target, false, target->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        llama_kv_cache shr_dense(*assistant, false, assistant->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 3, 0, LLAMA_SWA_TYPE_NONE, &src_dense, nullptr, nullptr, nullptr);

        GGML_ASSERT(insert_kv_tokens(src_dense, 0, 0, 1) == 0);
        src_dense.seq_cp(0, 1, -1, -1);
        src_dense.seq_cp(0, 2, -1, -1);

        const llama_ubatch ub_unif = make_test_ubatch({ {0}, {1}, {2} }, { 2, 2, 2 });
        ggml_context_ptr mask_ctx;
        ggml_backend_buffer_ptr mask_buf;
        llm_attn_mask mask = make_host_mask(8, 3, mask_ctx, mask_buf);
        shr_dense.set_input_attn_mask(mask, &ub_unif, true);
        if (causal_skip_enabled) {
            GGML_ASSERT(ggml_is_causal_br(mask.raw));
            GGML_ASSERT(ggml_get_causal_br_uniform(mask.raw));
            GGML_ASSERT(ggml_get_causal_br_n_kv(mask.raw) == 1);
        }
        ggml_materialize_causal_br_f16_host(mask.raw);
        const uint16_t * mdata = static_cast<const uint16_t *>(mask.raw->data);
        for (int r = 0; r < 3; ++r) {
            GGML_ASSERT(mdata[r * 8 + 0] == 0x0000);
            for (int c = 1; c < 8; ++c) {
                GGML_ASSERT(mdata[r * 8 + c] == 0xFC00);
            }
        }

        const llama_ubatch ub_mixed = make_test_ubatch({ {0}, {1}, {2} }, { 1, 2, 3 });
        shr_dense.set_input_attn_mask(mask, &ub_mixed, true);
        GGML_ASSERT(!ggml_is_causal_br(mask.raw));
        GGML_ASSERT(!ggml_get_causal_br_uniform(mask.raw));

        // shared SWA cache with wrapped ring -> uniform swa_br on shared frontier
        llama_kv_cache src_swa(*target, false, target->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 2, 8, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        llama_kv_cache shr_swa(*assistant, false, assistant->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 2, 8, LLAMA_SWA_TYPE_STANDARD, &src_swa, nullptr, nullptr, nullptr);

        GGML_ASSERT(insert_kv_tokens(src_swa, 0, 0, 16) == 0);
        GGML_ASSERT(src_swa.seq_rm(0, -1, 14));
        GGML_ASSERT(insert_kv_tokens(src_swa, 0, 16, 4) == 0);
        src_swa.seq_cp(0, 1, -1, -1);

        const llama_ubatch ub_swa_unif = make_test_ubatch({ {0}, {1}, {0, 1} }, { 20, 20, 20 });
        llm_attn_mask swa_mask = make_host_mask(16, 3, mask_ctx, mask_buf);
        shr_swa.set_input_attn_mask(swa_mask, &ub_swa_unif, true);
        if (swa_skip_enabled) {
            GGML_ASSERT(ggml_is_swa_br(swa_mask.raw));
            GGML_ASSERT(ggml_get_swa_br_uniform(swa_mask.raw));
            int64_t a = 0, swa = 0, hd = -1, qs = -1;
            ggml_get_swa_br_params(swa_mask.raw, &a, &swa, &hd, &qs);
            GGML_ASSERT(a == 6 && swa == 8 && hd == 14 && qs == 6);
        }
        ggml_materialize_swa_br_f16_host(swa_mask.raw);
        const uint16_t * swa_data = static_cast<const uint16_t *>(swa_mask.raw->data);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 16; ++c) {
                const bool kept = (c == 14 || c == 15 || (c >= 0 && c <= 3));
                GGML_ASSERT(swa_data[r * 16 + c] == (kept ? 0x0000 : 0xFC00));
            }
        }
    }
}

static void test_seq_cp_ranges() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 1);

    llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, true, 32, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

    GGML_ASSERT(insert_kv_tokens(kv, 0, 0, 8) == 0);
    const auto & cells = kv.get_cells(0);

    // empty / inverted ranges copy nothing
    kv.seq_cp(0, 1, 4, 4);
    kv.seq_cp(0, 1, 6, 2);
    GGML_ASSERT(kv.seq_pos_min(1) == -1 && kv.seq_pos_max(1) == -1);
    for (uint32_t i = 0; i < 8; ++i) {
        GGML_ASSERT(!cells.seq_has(i, 1));
    }

    // sub-range [2, 5)
    kv.seq_cp(0, 1, 2, 5);
    GGML_ASSERT(kv.seq_pos_min(1) == 2 && kv.seq_pos_max(1) == 4);
    for (uint32_t i = 0; i < 8; ++i) {
        const bool expected = (i >= 2 && i < 5);
        GGML_ASSERT(cells.seq_has(i, 1) == expected);
        GGML_ASSERT(cells.pos_get(i) == (llama_pos) i);
        GGML_ASSERT(cells.seq_count(i) == (expected ? 2u : 1u));
    }

    // open lower bound p0 < 0 -> [0, p1)
    kv.seq_cp(0, 2, -1, 3);
    GGML_ASSERT(kv.seq_pos_min(2) == 0 && kv.seq_pos_max(2) == 2);
    for (uint32_t i = 0; i < 8; ++i) {
        GGML_ASSERT(cells.seq_has(i, 2) == (i < 3));
    }

    // open upper bound p1 < 0 -> [p0, inf)
    kv.seq_cp(0, 3, 5, -1);
    GGML_ASSERT(kv.seq_pos_min(3) == 5 && kv.seq_pos_max(3) == 7);
    for (uint32_t i = 0; i < 8; ++i) {
        GGML_ASSERT(cells.seq_has(i, 3) == (i >= 5));
    }

    // C API llama_memory_seq_cp on CPU context
    {
        std::unique_ptr<llama_model> lm(create_tiny_cpu_llama_model(32, 64));
        GGML_ASSERT(lm != nullptr);
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx     = 64;
        cparams.n_batch   = 16;
        cparams.n_ubatch  = 16;
        cparams.n_seq_max = 3;
        cparams.kv_unified = true;
        llama_context_ptr ctx(llama_init_from_model(lm.get(), cparams));
        GGML_ASSERT(ctx != nullptr);
        llama_memory_t mem = llama_get_memory(ctx.get());
        GGML_ASSERT(decode_seq_tokens(ctx.get(), 0, 0, { 1, 2, 3, 4, 5, 6 }, false));
        llama_memory_seq_cp(mem, 0, 1, 2, 5);
        llama_memory_seq_cp(mem, 0, 2, -1, 2);
        GGML_ASSERT(llama_memory_seq_pos_min(mem, 1) == 2 && llama_memory_seq_pos_max(mem, 1) == 4);
        GGML_ASSERT(llama_memory_seq_pos_min(mem, 2) == 0 && llama_memory_seq_pos_max(mem, 2) == 1);
    }
}

static void test_seq_compact_range() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 2);

    // 1. Primary-branch hole + bit-for-bit K/V preservation
    {
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        GGML_ASSERT(insert_kv_tokens(kv, 0, 0, 4) == 0); // shared prefix cells 0..3
        kv.seq_cp(0, 1, -1, -1);
        GGML_ASSERT(insert_kv_tokens(kv, 1, 4, 3) == 4); // losing branch in cells 4..6
        GGML_ASSERT(insert_kv_tokens(kv, 0, 4, 3) == 7); // winning primary branch in cells 7..9

        stamp_kv_cells(kv, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, 11u);
        const std::vector<uint8_t> seq0_before = serialize_kv_seq(kv, 0);

        GGML_ASSERT(kv.seq_rm(1, 4, -1));
        GGML_ASSERT(kv.seq_compact_range(0, 4, -1));

        const std::vector<uint8_t> seq0_after = serialize_kv_seq(kv, 0);
        GGML_ASSERT(seq0_before == seq0_after);

        const auto & cells = kv.get_cells(0);
        for (uint32_t i = 0; i < 4; ++i) {
            GGML_ASSERT(cells.seq_has(i, 0) && cells.seq_has(i, 1) && cells.seq_count(i) == 2);
            GGML_ASSERT(cells.pos_get(i) == (llama_pos) i);
        }
        for (uint32_t i = 4; i < 7; ++i) {
            GGML_ASSERT(!cells.is_empty(i) && cells.seq_count(i) == 1 && cells.seq_has(i, 0));
            GGML_ASSERT(cells.pos_get(i) == (llama_pos) i);
        }
        for (uint32_t i = 7; i < 10; ++i) {
            GGML_ASSERT(cells.is_empty(i));
        }

        // next insertion reuses compacted free cell 7 instead of old gap
        GGML_ASSERT(insert_kv_tokens(kv, 0, 7, 1) == 7);
    }

    // 2. Non-primary branch win + mirror to other branches
    {
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        GGML_ASSERT(insert_kv_tokens(kv, 0, 0, 4) == 0); // shared root prefix cells 0..3
        kv.seq_cp(0, 1, -1, -1);
        kv.seq_cp(0, 2, -1, -1);

        GGML_ASSERT(insert_kv_tokens(kv, 0, 4, 2) == 4); // losing branch 0: cells 4..5
        GGML_ASSERT(insert_kv_tokens(kv, 2, 4, 2) == 6); // losing branch 2: cells 6..7
        GGML_ASSERT(insert_kv_tokens(kv, 1, 4, 3) == 8); // winning non-primary branch 1: cells 8..10

        stamp_kv_cells(kv, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, 29u);
        const std::vector<uint8_t> win_before = serialize_kv_seq(kv, 1);

        GGML_ASSERT(kv.seq_rm(0, 4, -1));
        GGML_ASSERT(kv.seq_rm(2, 4, -1));
        GGML_ASSERT(kv.seq_compact_range(1, 4, -1));

        GGML_ASSERT(serialize_kv_seq(kv, 1) == win_before);
        const auto & cells = kv.get_cells(1);
        for (uint32_t i = 4; i < 7; ++i) {
            GGML_ASSERT(!cells.is_empty(i) && cells.seq_count(i) == 1 && cells.seq_has(i, 1));
            GGML_ASSERT(cells.pos_get(i) == (llama_pos) i);
        }
        for (uint32_t i = 7; i < 11; ++i) {
            GGML_ASSERT(cells.is_empty(i));
        }

        // mirror compacted winning range back to seq 0 and seq 2
        kv.seq_cp(1, 0, 4, 7);
        kv.seq_cp(1, 2, 4, 7);
        for (uint32_t i = 4; i < 7; ++i) {
            GGML_ASSERT(cells.seq_has(i, 0) && cells.seq_has(i, 1) && cells.seq_has(i, 2));
        }
    }

    // 3. SWA ring-wrap compaction restores swa_br eligibility on follow-up decode
    {
        const char * env_swa = std::getenv("LLAMA_SWA_BR_SKIP_MASK");
        const bool swa_skip_enabled = !env_swa || std::atoi(env_swa) != 0;

        llama_kv_cache kv_swa(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 2, 8, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);

        GGML_ASSERT(insert_kv_tokens(kv_swa, 0, 0, 16) == 0);
        GGML_ASSERT(kv_swa.seq_rm(0, -1, 14));           // cells 0..13 freed; cells 14..15 hold pos 14..15
        GGML_ASSERT(insert_kv_tokens(kv_swa, 0, 16, 2) == 0); // wrapped prefix at 14, 15, 0, 1 (pos 14..17)
        kv_swa.seq_cp(0, 1, -1, -1);

        GGML_ASSERT(insert_kv_tokens(kv_swa, 0, 18, 2) == 2); // losing branch at cells 2..3
        GGML_ASSERT(insert_kv_tokens(kv_swa, 1, 18, 2) == 4); // winning branch at cells 4..5
        stamp_kv_cells(kv_swa, { 0, 1, 2, 3, 4, 5, 14, 15 }, 47u);
        const std::vector<uint8_t> win_before = serialize_kv_seq(kv_swa, 1);

        GGML_ASSERT(kv_swa.seq_rm(0, 18, -1));
        GGML_ASSERT(kv_swa.seq_compact_range(1, 18, -1));
        GGML_ASSERT(serialize_kv_seq(kv_swa, 1) == win_before);

        const auto & cells = kv_swa.get_cells(1);
        for (uint32_t c : { 14u, 15u, 0u, 1u }) {
            GGML_ASSERT(!cells.is_empty(c) && cells.seq_count(c) == 2);
        }
        GGML_ASSERT(cells.seq_count(2) == 1 && cells.seq_has(2, 1) && cells.pos_get(2) == 18);
        GGML_ASSERT(cells.seq_count(3) == 1 && cells.seq_has(3, 1) && cells.pos_get(3) == 19);
        GGML_ASSERT(cells.is_empty(4) && cells.is_empty(5));

        // merge to seq 1 and verify follow-up decode hits contiguous wrapped ring and swa_br
        kv_swa.seq_keep(1);
        GGML_ASSERT(insert_kv_tokens(kv_swa, 1, 20, 1) == 4);

        const llama_ubatch ub_next = make_test_ubatch({ {1} }, { 20 });
        ggml_context_ptr mask_ctx(ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true }));
        ggml_tensor * raw = ggml_new_tensor_2d(mask_ctx.get(), GGML_TYPE_F16, 16, 1);
        ggml_backend_buffer_ptr mask_buf(ggml_backend_alloc_ctx_tensors_from_buft(mask_ctx.get(), ggml_backend_cpu_buffer_type()));
        llm_attn_mask mask = {};
        mask.raw  = raw;
        mask.n_kv = 16;
        kv_swa.set_input_attn_mask(mask, &ub_next, true);
        if (swa_skip_enabled) {
            GGML_ASSERT(ggml_is_swa_br(mask.raw));
            GGML_ASSERT(!ggml_get_swa_br_uniform(mask.raw));
            int64_t a = 0, swa = 0, hd = -1, qs = -1;
            ggml_get_swa_br_params(mask.raw, &a, &swa, &hd, &qs);
            GGML_ASSERT(a == 7 && swa == 8 && hd == 14 && qs == 6);
        }
        ggml_materialize_swa_br_f16_host(mask.raw);
        const uint16_t * swa_row = static_cast<const uint16_t *>(mask.raw->data);
        for (int c = 0; c < 16; ++c) {
            const bool active = (c == 14 || c == 15 || (c >= 0 && c <= 4));
            GGML_ASSERT(swa_row[c] == (active ? 0x0000 : 0xFC00));
        }
    }

    // 4. Safety bail-outs: blocked lower cells, shared cells, v_trans, no_alloc, non-unified, invalid args, null mem
    {
        GGML_ASSERT(!llama_memory_seq_compact_range(nullptr, 0, 0, 1));

        // v_trans = true -> unsupported, returns false and preserves state
        llama_kv_cache kv_vtrans(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                true, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(insert_kv_tokens(kv_vtrans, 0, 0, 2) == 0);
        GGML_ASSERT(insert_kv_tokens(kv_vtrans, 1, 0, 2) == 2);
        GGML_ASSERT(insert_kv_tokens(kv_vtrans, 0, 2, 2) == 4);
        GGML_ASSERT(kv_vtrans.seq_rm(1, -1, -1));
        const std::vector<uint8_t> vt_before = serialize_kv_seq(kv_vtrans, 0);
        GGML_ASSERT(!kv_vtrans.seq_compact_range(0, 2, -1));
        GGML_ASSERT(serialize_kv_seq(kv_vtrans, 0) == vt_before);

        // no_alloc = true -> returns false cleanly
        llama_kv_cache kv_noalloc(*model, true, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(!kv_noalloc.seq_compact_range(0, 0, 2));

        // non-unified (n_stream > 1) -> returns false cleanly
        llama_kv_cache kv_split(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, false, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(!kv_split.seq_compact_range(0, 0, 2));

        // shared view (other != nullptr) -> no-op true without touching cells
        std::unique_ptr<llama_model> asst(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*asst, 1);
        llama_kv_cache kv_src(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        llama_kv_cache kv_shr(*asst, false, asst->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, &kv_src, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv_shr.seq_compact_range(0, 0, 2));

        // invalid seq_id and empty positional range
        GGML_ASSERT(!kv_src.seq_compact_range(-1, 0, 2));
        GGML_ASSERT(!kv_src.seq_compact_range(LLAMA_MAX_SEQ, 0, 2));
        GGML_ASSERT(kv_src.seq_compact_range(0, 3, 3));

        // occupied lower cells (seq 1 blocks cells 2..4) and shared cell skip
        GGML_ASSERT(insert_kv_tokens(kv_src, 0, 0, 2) == 0); // shared prefix cells 0..1
        GGML_ASSERT(insert_kv_tokens(kv_src, 1, 0, 3) == 2); // seq 1 blocks cells 2..4
        GGML_ASSERT(insert_kv_tokens(kv_src, 0, 2, 2) == 5); // seq 0 cells 5..6
        stamp_kv_cells(kv_src, { 0, 1, 2, 3, 4, 5, 6 }, 73u);
        const std::vector<uint8_t> s0_blocked = serialize_kv_seq(kv_src, 0);
        const std::vector<uint8_t> s1_blocked = serialize_kv_seq(kv_src, 1);

        // no free lower cells exist: leaves seq 0 at 5..6 and seq 1 untouched at 2..4
        GGML_ASSERT(kv_src.seq_compact_range(0, 2, -1));
        GGML_ASSERT(serialize_kv_seq(kv_src, 0) == s0_blocked);
        GGML_ASSERT(serialize_kv_seq(kv_src, 1) == s1_blocked);

        // free cell 3..4 partially: seq 1 remains intact at cell 2, seq 0 moves 5..6 -> 3..4
        GGML_ASSERT(kv_src.seq_rm(1, 1, -1));
        kv_src.seq_cp(0, 1, 2, 3); // share pos 2 (cell 5) so only pos 3 (cell 6) is exclusive to seq 0
        GGML_ASSERT(kv_src.seq_compact_range(0, 2, -1));
        const auto & csrc = kv_src.get_cells(0);
        GGML_ASSERT(csrc.seq_has(2, 1) && !csrc.seq_has(2, 0));
        GGML_ASSERT(!csrc.is_empty(3) && csrc.seq_count(3) == 1 && csrc.seq_has(3, 0) && csrc.pos_get(3) == 3);
        GGML_ASSERT(!csrc.is_empty(5) && csrc.seq_count(5) == 2 && csrc.pos_get(5) == 2); // shared cell kept in place
        GGML_ASSERT(csrc.is_empty(6));
    }

    // 5. End-to-end CPU llama_process logits parity via llama_memory_seq_compact_range
    {
        std::unique_ptr<llama_model> lm(create_tiny_cpu_llama_model(32, 64));
        GGML_ASSERT(lm != nullptr);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx      = 64;
        cparams.n_batch    = 16;
        cparams.n_ubatch   = 16;
        cparams.n_seq_max  = 3;
        cparams.kv_unified = true;
        cparams.n_threads       = 1;
        cparams.n_threads_batch = 1;

        llama_context_ptr ctx_ref(llama_init_from_model(lm.get(), cparams));
        llama_context_ptr ctx_cmp(llama_init_from_model(lm.get(), cparams));
        GGML_ASSERT(ctx_ref != nullptr && ctx_cmp != nullptr);

        // reference: clean winning branch seq 1
        GGML_ASSERT(decode_seq_tokens(ctx_ref.get(), 0, 0, { 1, 2, 3 }, false));
        llama_memory_seq_cp(llama_get_memory(ctx_ref.get()), 0, 1, -1, -1);
        GGML_ASSERT(decode_seq_tokens(ctx_ref.get(), 1, 3, { 4, 5 }, false));
        llama_memory_seq_cp(llama_get_memory(ctx_ref.get()), 1, 0, 3, 5);
        GGML_ASSERT(decode_seq_tokens(ctx_ref.get(), 1, 5, { 6 }, true));

        // compacted context: losing branch seq 0 creates hole below non-primary winning branch seq 1
        llama_memory_t mem_cmp = llama_get_memory(ctx_cmp.get());
        GGML_ASSERT(decode_seq_tokens(ctx_cmp.get(), 0, 0, { 1, 2, 3 }, false));
        llama_memory_seq_cp(mem_cmp, 0, 1, -1, -1);
        GGML_ASSERT(decode_seq_tokens(ctx_cmp.get(), 0, 3, { 7, 8, 9 }, false));
        GGML_ASSERT(decode_seq_tokens(ctx_cmp.get(), 1, 3, { 4, 5 }, false));
        GGML_ASSERT(llama_memory_seq_rm(mem_cmp, 0, 3, -1));
        GGML_ASSERT(llama_memory_seq_compact_range(mem_cmp, 1, 3, 5));
        llama_memory_seq_cp(mem_cmp, 1, 0, 3, 5);
        GGML_ASSERT(decode_seq_tokens(ctx_cmp.get(), 1, 5, { 6 }, true));

        const float * logits_ref = llama_get_logits_ith(ctx_ref.get(), 0);
        const float * logits_cmp = llama_get_logits_ith(ctx_cmp.get(), 0);
        GGML_ASSERT(logits_ref != nullptr && logits_cmp != nullptr);
        for (int32_t v = 0; v < 32; ++v) {
            GGML_ASSERT(!std::isnan(logits_cmp[v]));
            GGML_ASSERT(std::memcmp(&logits_ref[v], &logits_cmp[v], sizeof(float)) == 0);
        }
    }
}

static void test_br_tree_flags_and_commit() {
    auto insert_tree_tokens = [](
            llama_kv_cache & kv,
            llama_seq_id seq_id,
            const std::vector<llama_pos> & pos,
            const std::vector<uint16_t> & anc_mask) -> std::vector<uint32_t> {
        GGML_ASSERT(pos.size() == anc_mask.size());
        std::vector<std::vector<llama_seq_id>> seqs(pos.size(), { seq_id });
        llama_ubatch ub = make_test_ubatch(seqs, pos);
        auto * data = const_cast<llama_ubatch::data_t *>(ub.data.get());
        data->tree_anc_mask = anc_mask;
        const auto sinfo = kv.find_slot(ub, false);
        GGML_ASSERT(!sinfo.empty() && sinfo.idxs.size() == 1);
        kv.apply_ubatch(sinfo, ub);
        return sinfo.idxs[0];
    };

    auto make_mask = [](ggml_type type, int64_t n_kv, int64_t n_q, ggml_context_ptr & ctx, ggml_backend_buffer_ptr & buf) {
        ctx.reset(ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true }));
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), type, n_kv, n_q);
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        llm_attn_mask m = {};
        m.raw  = t;
        m.n_kv = (uint32_t) n_kv;
        return m;
    };

    // 1. causal_br tree flag round-trip and host materialization (8-node and 12-node trees)
    {
        for (int32_t n_tree : { 8, 12 }) {
            const int64_t n_kv   = 24;
            const int64_t n_hist = n_tree == 8 ? 4 : 5;
            const int64_t n_used = n_hist + n_tree;

            std::vector<uint16_t> anc(n_tree);
            const std::vector<int32_t> parents8  = { -1, 0, 0, 0, 1, 2, 4, 5 };
            const std::vector<int32_t> parents12 = { -1, 0, 0, 0, 0, 1, 2, 3, 5, 6, 8, 9 };
            const auto & parents = n_tree == 8 ? parents8 : parents12;
            for (int32_t u = 0; u < n_tree; ++u) {
                anc[u] = (uint16_t) (1u << u);
                if (parents[u] >= 0) {
                    anc[u] |= anc[parents[u]];
                }
            }

            ggml_context_ptr ctx(ggml_init({ 1024 + (size_t) (n_kv * n_tree * sizeof(uint16_t) * 2), nullptr, false }));
            ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_kv, n_tree);

            ggml_set_causal_br_tree(t, n_used, n_tree, anc.data());
            GGML_ASSERT(ggml_is_causal_br(t));
            GGML_ASSERT(!ggml_get_causal_br_uniform(t));
            GGML_ASSERT(ggml_get_causal_br_n_kv(t) == n_used);

            int32_t got_n = 0;
            uint16_t got_anc[16] = {};
            GGML_ASSERT(ggml_get_causal_br_tree(t, &got_n, got_anc));
            GGML_ASSERT(got_n == n_tree);
            for (int32_t u = 0; u < n_tree; ++u) {
                GGML_ASSERT(got_anc[u] == anc[u]);
            }

            ggml_materialize_causal_br_f16_host(t);
            GGML_ASSERT(!ggml_is_causal_br(t));
            GGML_ASSERT(!ggml_get_causal_br_tree(t, nullptr, nullptr));

            const uint16_t * data = static_cast<const uint16_t *>(t->data);
            for (int64_t r = 0; r < n_tree; ++r) {
                for (int64_t c = 0; c < n_kv; ++c) {
                    const bool keep = (c < n_hist) || (c < n_used && (((anc[r] >> (c - n_hist)) & 1u) != 0u));
                    GGML_ASSERT(data[r * n_kv + c] == (keep ? 0x0000 : 0xFC00));
                }
            }

            ggml_set_causal_br_tree(t, n_used, n_tree, anc.data());
            ggml_set_causal_br(t, false);
            GGML_ASSERT(!ggml_is_causal_br(t));
            GGML_ASSERT(!ggml_get_causal_br_tree(t, nullptr, nullptr));
        }
    }

    // 2. swa_br tree flag round-trip and wrapped-ring materialization with non-zero k_min
    {
        constexpr int64_t n_kv      = 16;
        constexpr int64_t n_act     = 14;
        constexpr int64_t n_swa     = 8;
        constexpr int64_t ring_head = 11;
        constexpr int64_t q_shift_0 = 9;
        constexpr int32_t n_tree    = 8;
        constexpr int64_t n_hist    = n_act - n_tree;
        constexpr int64_t k_lo      = q_shift_0 - (n_swa - 1); // 2

        const int32_t  depths[n_tree]  = { 0, 1, 1, 1, 2, 2, 3, 3 };
        const int32_t  parents[n_tree] = { -1, 0, 0, 0, 1, 2, 4, 5 };
        uint16_t anc[n_tree] = {};
        uint8_t  k_min[n_tree] = {};
        for (int32_t u = 0; u < n_tree; ++u) {
            anc[u] = (uint16_t) (1u << u);
            if (parents[u] >= 0) {
                anc[u] |= anc[parents[u]];
            }
            const int64_t raw = (q_shift_0 + depths[u] - (n_swa - 1)) - k_lo;
            k_min[u] = (uint8_t) std::clamp<int64_t>(raw, 0, 15);
        }

        ggml_context_ptr ctx(ggml_init({ 1024 + (size_t) (n_kv * n_tree * sizeof(uint16_t) * 2), nullptr, false }));
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_kv, n_tree);

        ggml_set_swa_br_tree(t, n_act, n_swa, ring_head, q_shift_0, n_tree, anc, k_min);
        GGML_ASSERT(ggml_is_swa_br(t));
        GGML_ASSERT(!ggml_get_swa_br_uniform(t));

        int64_t got_act = 0, got_swa = 0, got_hd = -1, got_qs = -1;
        ggml_get_swa_br_params(t, &got_act, &got_swa, &got_hd, &got_qs);
        GGML_ASSERT(got_act == n_act && got_swa == n_swa && got_hd == ring_head && got_qs == q_shift_0);

        int32_t  got_n = 0;
        uint16_t got_anc[16] = {};
        uint8_t  got_km[16]  = {};
        GGML_ASSERT(ggml_get_swa_br_tree(t, &got_n, got_anc, got_km));
        GGML_ASSERT(got_n == n_tree);
        for (int32_t u = 0; u < n_tree; ++u) {
            GGML_ASSERT(got_anc[u] == anc[u] && got_km[u] == k_min[u]);
        }

        ggml_materialize_swa_br_f16_host(t);
        GGML_ASSERT(!ggml_is_swa_br(t));
        GGML_ASSERT(!ggml_get_swa_br_tree(t, nullptr, nullptr, nullptr));

        const uint16_t * data = static_cast<const uint16_t *>(t->data);
        for (int64_t r = 0; r < n_tree; ++r) {
            for (int64_t c = 0; c < n_kv; ++c) {
                const int64_t k_log = (c - ring_head + n_kv) % n_kv;
                const bool keep = k_log < n_act &&
                                  k_log >= k_lo + (int64_t) k_min[r] &&
                                  (k_log < n_hist || (((anc[r] >> (k_log - n_hist)) & 1u) != 0u));
                GGML_ASSERT(data[r * n_kv + c] == (keep ? 0x0000 : 0xFC00));
            }
        }
    }

    const char * env_causal = std::getenv("LLAMA_CAUSAL_BR_SKIP_MASK");
    const char * env_swa    = std::getenv("LLAMA_SWA_BR_SKIP_MASK");
    const bool causal_skip_enabled = !env_causal || std::atoi(env_causal) != 0;
    const bool swa_skip_enabled    = !env_swa    || std::atoi(env_swa)    != 0;

    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 2);

    // 3. seq_commit_tree + set_input_attn_mask parity: global cache (primary win and root-only win)
    {
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        GGML_ASSERT(insert_kv_tokens(kv, 0, 0, 4) == 0);
        const std::vector<llama_pos> pos_t1 = { 4, 5, 5, 6, 6 };
        const std::vector<uint16_t>  anc_t1 = { 0x01, 0x03, 0x05, 0x0B, 0x15 };
        const auto tree_cells = insert_tree_tokens(kv, 0, pos_t1, anc_t1);
        GGML_ASSERT(tree_cells == std::vector<uint32_t>({ 4, 5, 6, 7, 8 }));

        // Verify set_input_attn_mask fast path matches CPU fallback bit-for-bit
        {
            const std::vector<std::vector<llama_seq_id>> seqs(5, { 0 });
            llama_ubatch ub_t1 = make_test_ubatch(seqs, pos_t1);
            const_cast<llama_ubatch::data_t *>(ub_t1.data.get())->tree_anc_mask = anc_t1;

            ggml_context_ptr c_f16, c_f32;
            ggml_backend_buffer_ptr b_f16, b_f32;
            llm_attn_mask m_f16 = make_mask(GGML_TYPE_F16, 16, 5, c_f16, b_f16);
            llm_attn_mask m_f32 = make_mask(GGML_TYPE_F32, 16, 5, c_f32, b_f32);
            kv.set_input_attn_mask(m_f16, &ub_t1, true);
            kv.set_input_attn_mask(m_f32, &ub_t1, true);
            if (causal_skip_enabled) {
                GGML_ASSERT(ggml_is_causal_br(m_f16.raw));
                GGML_ASSERT(ggml_get_causal_br_tree(m_f16.raw, nullptr, nullptr));
            }
            ggml_materialize_causal_br_f16_host(m_f16.raw);
            const uint16_t * p16 = static_cast<const uint16_t *>(m_f16.raw->data);
            const float    * p32 = static_cast<const float *>(m_f32.raw->data);
            for (int64_t i = 0; i < 5 * 16; ++i) {
                const uint16_t exp16 = std::isinf(p32[i]) ? 0xFC00 : 0x0000;
                GGML_ASSERT(p16[i] == exp16);
            }
        }

        stamp_kv_cells(kv, { 0, 1, 2, 3, 4, 5, 6, 7, 8 }, 91u);

        llama_kv_cache kv_expected(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(insert_kv_tokens(kv_expected, 0, 0, 7) == 0);
        // Expected physical data matches winning cells {0,1,2,3, 4,5,7} stamped with seed 91u at those cell indices:
        ggml_context_ptr ctx_tmp(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
        llama_kv_cache::slot_info si_full = {};
        const uint32_t src_win[7] = { 0, 1, 2, 3, 4, 5, 7 };
        std::vector<uint8_t> exp_k_bytes[2], exp_v_bytes[2];
        for (int il = 0; il < 2; ++il) {
            ggml_tensor * kv_k = kv.get_k(ctx_tmp.get(), il, kv.get_size(), si_full)->view_src;
            ggml_tensor * kv_v = kv.get_v(ctx_tmp.get(), il, kv.get_size(), si_full)->view_src;
            const size_t rk = (size_t) kv_k->nb[1];
            const size_t rv = (size_t) kv_v->nb[1];
            exp_k_bytes[il].resize(7 * rk);
            exp_v_bytes[il].resize(7 * rv);
            for (int c = 0; c < 7; ++c) {
                ggml_backend_tensor_get(kv_k, exp_k_bytes[il].data() + (size_t) c * rk, (size_t) src_win[c] * rk, rk);
                ggml_backend_tensor_get(kv_v, exp_v_bytes[il].data() + (size_t) c * rv, (size_t) src_win[c] * rv, rv);
            }
        }

        const int32_t win_1[3] = { 0, 1, 3 };
        GGML_ASSERT(kv.seq_commit_tree(0, 4, 5, win_1, 3));
        const auto & cells = kv.get_cells(0);
        for (uint32_t c = 0; c < 7; ++c) {
            GGML_ASSERT(!cells.is_empty(c) && cells.seq_count(c) == 1 && cells.seq_has(c, 0));
            GGML_ASSERT(cells.pos_get(c) == (llama_pos) c);
        }
        GGML_ASSERT(cells.is_empty(7) && cells.is_empty(8));
        GGML_ASSERT(kv.get_cells(0).get_used() == 7);
        for (int il = 0; il < 2; ++il) {
            ggml_tensor * kv_k = kv.get_k(ctx_tmp.get(), il, kv.get_size(), si_full)->view_src;
            ggml_tensor * kv_v = kv.get_v(ctx_tmp.get(), il, kv.get_size(), si_full)->view_src;
            const size_t rk = (size_t) kv_k->nb[1];
            const size_t rv = (size_t) kv_v->nb[1];
            std::vector<uint8_t> got_k(7 * rk), got_v(7 * rv);
            ggml_backend_tensor_get(kv_k, got_k.data(), 0, 7 * rk);
            ggml_backend_tensor_get(kv_v, got_v.data(), 0, 7 * rv);
            GGML_ASSERT(got_k == exp_k_bytes[il]);
            GGML_ASSERT(got_v == exp_v_bytes[il]);
        }

        // Next allocation reuses freed cell 7 (root-only win [0] keeps root and frees rest)
        const std::vector<llama_pos> pos_t2 = { 7, 8, 8, 9 };
        const std::vector<uint16_t>  anc_t2 = { 0x01, 0x03, 0x05, 0x0B };
        GGML_ASSERT(insert_tree_tokens(kv, 0, pos_t2, anc_t2) == std::vector<uint32_t>({ 7, 8, 9, 10 }));
        const int32_t win_root[1] = { 0 };
        GGML_ASSERT(kv.seq_commit_tree(0, 7, 4, win_root, 1));
        GGML_ASSERT(!cells.is_empty(7) && cells.pos_get(7) == 7);
        GGML_ASSERT(cells.is_empty(8) && cells.is_empty(9) && cells.is_empty(10));
        GGML_ASSERT(insert_kv_tokens(kv, 0, 8, 1) == 8);
    }

    // 4. Wrapped SWA ring non-primary win [0, 2, 4] + cross-wrap move + follow-up SWA tree fast path
    {
        llama_kv_cache kv_swa(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 1, 8, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);

        GGML_ASSERT(insert_kv_tokens(kv_swa, 0, 0, 16) == 0);
        GGML_ASSERT(insert_kv_tokens(kv_swa, 0, 16, 6) == 0);
        GGML_ASSERT(insert_kv_tokens(kv_swa, 0, 22, 8) == 6); // head = 14, cells [14,15,0..13] hold pos 14..29

        const std::vector<llama_pos> pos_t1 = { 30, 31, 31, 32, 32 };
        const std::vector<uint16_t>  anc_t1 = { 0x01, 0x03, 0x05, 0x0B, 0x15 };
        // Evicts SWA-expired pos 14..18 -> inserts at cells {14, 15, 0, 1, 2} wrapping around cell 15 -> 0
        const auto c_t1 = insert_tree_tokens(kv_swa, 0, pos_t1, anc_t1);
        GGML_ASSERT(c_t1 == std::vector<uint32_t>({ 14, 15, 0, 1, 2 }));

        {
            const std::vector<std::vector<llama_seq_id>> seqs(5, { 0 });
            llama_ubatch ub_t1 = make_test_ubatch(seqs, pos_t1);
            const_cast<llama_ubatch::data_t *>(ub_t1.data.get())->tree_anc_mask = anc_t1;
            ggml_context_ptr c_f16, c_f32;
            ggml_backend_buffer_ptr b_f16, b_f32;
            llm_attn_mask m_f16 = make_mask(GGML_TYPE_F16, 16, 5, c_f16, b_f16);
            llm_attn_mask m_f32 = make_mask(GGML_TYPE_F32, 16, 5, c_f32, b_f32);
            kv_swa.set_input_attn_mask(m_f16, &ub_t1, true);
            kv_swa.set_input_attn_mask(m_f32, &ub_t1, true);
            if (swa_skip_enabled) {
                GGML_ASSERT(ggml_is_swa_br(m_f16.raw));
                GGML_ASSERT(ggml_get_swa_br_tree(m_f16.raw, nullptr, nullptr, nullptr));
            }
            ggml_materialize_swa_br_f16_host(m_f16.raw);
            const uint16_t * p16 = static_cast<const uint16_t *>(m_f16.raw->data);
            const float    * p32 = static_cast<const float *>(m_f32.raw->data);
            for (int64_t i = 0; i < 5 * 16; ++i) {
                const uint16_t exp16 = std::isinf(p32[i]) ? 0xFC00 : 0x0000;
                GGML_ASSERT(p16[i] == exp16);
            }
        }

        stamp_kv_cells(kv_swa, { 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2 }, 137u);
        ggml_context_ptr ctx_tmp(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
        llama_kv_cache::slot_info si_full = {};
        const uint32_t win_src_cells[3] = { 14, 0, 2 };
        const uint32_t win_dst_cells[3] = { 14, 15, 0 };
        std::vector<uint8_t> exp_k[2], exp_v[2];
        for (int il = 0; il < 2; ++il) {
            ggml_tensor * kv_k = kv_swa.get_k(ctx_tmp.get(), il, kv_swa.get_size(), si_full)->view_src;
            ggml_tensor * kv_v = kv_swa.get_v(ctx_tmp.get(), il, kv_swa.get_size(), si_full)->view_src;
            const size_t rk = (size_t) kv_k->nb[1];
            const size_t rv = (size_t) kv_v->nb[1];
            exp_k[il].resize(3 * rk);
            exp_v[il].resize(3 * rv);
            for (int c = 0; c < 3; ++c) {
                ggml_backend_tensor_get(kv_k, exp_k[il].data() + (size_t) c * rk, (size_t) win_src_cells[c] * rk, rk);
                ggml_backend_tensor_get(kv_v, exp_v[il].data() + (size_t) c * rv, (size_t) win_src_cells[c] * rv, rv);
            }
        }

        const int32_t win_2[3] = { 0, 2, 4 };
        GGML_ASSERT(kv_swa.seq_commit_tree(0, 30, 5, win_2, 3));
        const auto & swa_cells = kv_swa.get_cells(0);
        for (int k = 0; k < 3; ++k) {
            const uint32_t c = win_dst_cells[k];
            GGML_ASSERT(!swa_cells.is_empty(c) && swa_cells.seq_count(c) == 1 && swa_cells.seq_has(c, 0));
            GGML_ASSERT(swa_cells.pos_get(c) == 30 + k);
        }
        GGML_ASSERT(swa_cells.is_empty(1) && swa_cells.is_empty(2));
        for (int il = 0; il < 2; ++il) {
            ggml_tensor * kv_k = kv_swa.get_k(ctx_tmp.get(), il, kv_swa.get_size(), si_full)->view_src;
            ggml_tensor * kv_v = kv_swa.get_v(ctx_tmp.get(), il, kv_swa.get_size(), si_full)->view_src;
            const size_t rk = (size_t) kv_k->nb[1];
            const size_t rv = (size_t) kv_v->nb[1];
            for (int c = 0; c < 3; ++c) {
                std::vector<uint8_t> gk(rk), gv(rv);
                ggml_backend_tensor_get(kv_k, gk.data(), (size_t) win_dst_cells[c] * rk, rk);
                ggml_backend_tensor_get(kv_v, gv.data(), (size_t) win_dst_cells[c] * rv, rv);
                GGML_ASSERT(std::memcmp(gk.data(), exp_k[il].data() + (size_t) c * rk, rk) == 0);
                GGML_ASSERT(std::memcmp(gv.data(), exp_v[il].data() + (size_t) c * rv, rv) == 0);
            }
        }

        // Follow-up tree decode hits wrapped SWA tree fast path with k_min > 0
        const std::vector<llama_pos> pos_t2 = { 33, 34, 34 };
        const std::vector<uint16_t>  anc_t2 = { 0x01, 0x03, 0x05 };
        GGML_ASSERT(insert_tree_tokens(kv_swa, 0, pos_t2, anc_t2) == std::vector<uint32_t>({ 1, 2, 3 }));
        const std::vector<std::vector<llama_seq_id>> seqs2(3, { 0 });
        llama_ubatch ub_t2 = make_test_ubatch(seqs2, pos_t2);
        const_cast<llama_ubatch::data_t *>(ub_t2.data.get())->tree_anc_mask = anc_t2;
        ggml_context_ptr c_f16, c_f32;
        ggml_backend_buffer_ptr b_f16, b_f32;
        llm_attn_mask m_f16 = make_mask(GGML_TYPE_F16, 16, 3, c_f16, b_f16);
        llm_attn_mask m_f32 = make_mask(GGML_TYPE_F32, 16, 3, c_f32, b_f32);
        kv_swa.set_input_attn_mask(m_f16, &ub_t2, true);
        kv_swa.set_input_attn_mask(m_f32, &ub_t2, true);
        if (swa_skip_enabled) {
            GGML_ASSERT(ggml_is_swa_br(m_f16.raw));
            uint8_t km[16] = {};
            GGML_ASSERT(ggml_get_swa_br_tree(m_f16.raw, nullptr, nullptr, km));
            GGML_ASSERT(km[0] == 0 && km[1] == 1 && km[2] == 1);
        }
        ggml_materialize_swa_br_f16_host(m_f16.raw);
        const uint16_t * p16 = static_cast<const uint16_t *>(m_f16.raw->data);
        const float    * p32 = static_cast<const float *>(m_f32.raw->data);
        for (int64_t i = 0; i < 3 * 16; ++i) {
            const uint16_t exp16 = std::isinf(p32[i]) ? 0xFC00 : 0x0000;
            GGML_ASSERT(p16[i] == exp16);
        }
    }

    // 5. Invalid arg and unsupported-config rejection for seq_commit_tree
    {
        const int32_t win0[2] = { 0, 1 };
        GGML_ASSERT(!llama_memory_seq_commit_tree(nullptr, 0, 0, 2, win0, 2));

        llama_kv_cache kv_vtrans(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                true, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(!kv_vtrans.seq_commit_tree(0, 0, 2, win0, 2));

        llama_kv_cache kv_noalloc(*model, true, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(!kv_noalloc.seq_commit_tree(0, 0, 2, win0, 2));

        llama_kv_cache kv_split(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, false, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(!kv_split.seq_commit_tree(0, 0, 2, win0, 2));

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 16, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        insert_tree_tokens(kv, 0, { 0, 1, 1, 2 }, { 0x1, 0x3, 0x5, 0xB });
        const int32_t bad_root[2] = { 1, 3 };
        const int32_t bad_ord[2]  = { 0, 0 };
        GGML_ASSERT(!kv.seq_commit_tree(0, 0, 1, win0, 1));
        GGML_ASSERT(!kv.seq_commit_tree(0, 0, 17, win0, 2));
        GGML_ASSERT(!kv.seq_commit_tree(0, 0, 4, bad_root, 2));
        GGML_ASSERT(!kv.seq_commit_tree(0, 0, 4, bad_ord, 2));
        GGML_ASSERT(!kv.seq_commit_tree(1, 0, 4, win0, 2));
        GGML_ASSERT(!kv.seq_commit_tree(0, 1, 4, win0, 2));
    }

    // 6. End-to-end CPU llama_process single-seq tree decode + commit parity vs clean linear runs
    {
        std::unique_ptr<llama_model> lm(create_tiny_cpu_llama_model(32, 64));
        GGML_ASSERT(lm != nullptr);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 64;
        cparams.n_batch         = 16;
        cparams.n_ubatch        = 16;
        cparams.n_seq_max       = 1;
        cparams.kv_unified      = true;
        cparams.n_threads       = 1;
        cparams.n_threads_batch = 1;

        llama_context_ptr ctx_ref(llama_init_from_model(lm.get(), cparams));
        llama_context_ptr ctx_cmp(llama_init_from_model(lm.get(), cparams));
        GGML_ASSERT(ctx_ref != nullptr && ctx_cmp != nullptr);

        // Prefix: tokens {1, 2, 3} at pos 0..2
        GGML_ASSERT(decode_seq_tokens(ctx_ref.get(), 0, 0, { 1, 2, 3 }, false));
        GGML_ASSERT(decode_seq_tokens(ctx_cmp.get(), 0, 0, { 1, 2, 3 }, false));

        // Linear reference evaluates winning path {4 (pos 3), 6 (pos 4), 8 (pos 5)}
        GGML_ASSERT(decode_seq_tokens(ctx_ref.get(), 0, 3, { 4, 6, 8 }, true));

        // Single-seq tree verify evaluates 5 nodes: {4@3, 5@4, 6@4, 7@5, 8@5}, winning {0, 2, 4} -> {4, 6, 8}
        {
            const llama_token toks[5] = { 4, 5, 6, 7, 8 };
            const llama_pos   poss[5] = { 3, 4, 4, 5, 5 };
            const uint16_t    ancs[5] = { 0x01, 0x03, 0x05, 0x0B, 0x15 };
            llama_batch_ext_ptr batch(llama_batch_ext_init(ctx_cmp.get()));
            for (int i = 0; i < 5; ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, toks[i]);
                GGML_ASSERT(idx >= 0);
                GGML_ASSERT(llama_batch_ext_set_pos(batch.get(), idx, &poss[i]));
                GGML_ASSERT(llama_batch_ext_set_tree_anc_mask(batch.get(), idx, ancs[i]));
                GGML_ASSERT(llama_batch_ext_set_output_logits(batch.get(), idx, true));
            }
            GGML_ASSERT(llama_process(ctx_cmp.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

            const float * l_ref = llama_get_logits_ith(ctx_ref.get(), 2);
            const float * l_cmp = llama_get_logits_ith(ctx_cmp.get(), 4);
            GGML_ASSERT(l_ref != nullptr && l_cmp != nullptr);
            for (int32_t v = 0; v < 32; ++v) {
                GGML_ASSERT(!std::isnan(l_cmp[v]) && std::fabs(l_ref[v] - l_cmp[v]) <= 1e-5f);
            }

            const int32_t win[3] = { 0, 2, 4 };
            GGML_ASSERT(llama_memory_seq_commit_tree(llama_get_memory(ctx_cmp.get()), 0, 3, 5, win, 3));
        }

        // Follow-up token at pos 6 verifies committed KV cells preserve exact linear logits
        GGML_ASSERT(decode_seq_tokens(ctx_ref.get(), 0, 6, { 9 }, true));
        GGML_ASSERT(decode_seq_tokens(ctx_cmp.get(), 0, 6, { 9 }, true));
        {
            const float * l_ref = llama_get_logits_ith(ctx_ref.get(), 0);
            const float * l_cmp = llama_get_logits_ith(ctx_cmp.get(), 0);
            GGML_ASSERT(l_ref != nullptr && l_cmp != nullptr);
            for (int32_t v = 0; v < 32; ++v) {
                GGML_ASSERT(!std::isnan(l_cmp[v]) && std::fabs(l_ref[v] - l_cmp[v]) <= 1e-5f);
            }
        }
    }
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // D4 multi-seq build_sampling(), allow_reuse(), and llm_graph_input_sampling::can_reuse()
    {
        auto make_ubatch = [](const std::vector<std::vector<llama_seq_id>> & token_seqs,
                              const std::vector<int8_t> & outputs,
                              const std::vector<int32_t> & state_out_rows = {}) {
            GGML_ASSERT(token_seqs.size() == outputs.size());

            auto data = std::make_shared<llama_ubatch::data_t>();
            const uint32_t n_tokens = (uint32_t) token_seqs.size();
            data->token.assign(n_tokens, 1);
            data->pos.assign(n_tokens, 0);
            data->output = outputs;
            data->n_seq_id.resize(n_tokens);
            data->batch_idxs.resize(n_tokens);
            std::iota(data->batch_idxs.begin(), data->batch_idxs.end(), 0);
            data->embd_state_out_row = state_out_rows;

            size_t total_seq_ids = 0;
            for (const auto & seqs : token_seqs) {
                total_seq_ids += seqs.size();
            }
            data->seq_id_data.reserve(total_seq_ids);
            data->seq_id.resize(n_tokens);

            std::vector<llama_seq_id> uniq;
            for (uint32_t i = 0; i < n_tokens; ++i) {
                data->n_seq_id[i] = (int32_t) token_seqs[i].size();
                const size_t offset = data->seq_id_data.size();
                for (llama_seq_id s : token_seqs[i]) {
                    data->seq_id_data.push_back(s);
                    if (std::find(uniq.begin(), uniq.end(), s) == uniq.end()) {
                        uniq.push_back(s);
                    }
                }
                data->seq_id[i] = data->seq_id_data.data() + offset;
            }
            std::sort(uniq.begin(), uniq.end());
            data->seq_id_unq = uniq;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 0;
            ubatch.n_tokens     = n_tokens;
            ubatch.n_seq_tokens = n_tokens;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = (uint32_t) data->seq_id_unq.size();
            ubatch.n_pos        = 1;
            ubatch.token        = data->token.data();
            ubatch.pos          = data->pos.data();
            ubatch.n_seq_id     = data->n_seq_id.data();
            ubatch.seq_id       = data->seq_id.data();
            ubatch.seq_id_unq   = data->seq_id_unq.data();
            ubatch.output       = data->output.data();
            ubatch.data         = data;
            return ubatch;
        };

        auto count_outputs = [](const llama_ubatch & ubatch) -> uint32_t {
            uint32_t n = 0;
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.output[i]) {
                    ++n;
                }
            }
            return n;
        };

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.n_embd = 8;
        model->hparams.n_embd_out_impl = 8;
        model->hparams.n_layer_nextn = 0;

        llama_cparams cparams = {};
        cparams.n_ctx                 = 32;
        cparams.n_ctx_seq             = 32;
        cparams.n_batch               = 8;
        cparams.n_ubatch              = 8;
        cparams.n_seq_max             = 3;
        cparams.n_outputs_max         = 8;
        cparams.n_outputs_max_per_seq = 8;
        cparams.causal_attn           = true;

        auto make_params = [&](const llama_ubatch & ubatch,
                               const std::map<llama_seq_id, llama_sampler *> & samplers,
                               llm_graph_result * res,
                               ggml_tensor * h_nextn_dev = nullptr,
                               ggml_tensor * h_nextn_dst = nullptr) {
            llm_graph_params params = {};
            params.model             = model.get();
            params.cparams           = cparams;
            params.ubatch            = ubatch;
            params.gtype             = LLM_GRAPH_TYPE_DECODER;
            params.samplers          = samplers;
            params.n_outputs         = count_outputs(ubatch);
            params.h_nextn_dev       = h_nextn_dev;
            params.h_nextn_dst       = h_nextn_dst;
            params.has_state_out_row = ubatch.data && !ubatch.data->embd_state_out_row.empty();
            params.res               = res;
            return params;
        };

        llama_sampler * s0 = llama_sampler_init_top_k(8);
        llama_sampler * s1 = llama_sampler_init_top_k(8);
        llama_sampler * s2 = llama_sampler_init_top_k(8);
        llama_sampler * s_diff = llama_sampler_init_top_k(4);

        const std::map<llama_seq_id, llama_sampler *> samplers_all = {
            {0, s0},
            {1, s1},
            {2, s2},
        };

        // allow_reuse permits tree shape changes under matching D4 batched top-k, and rejects mismatches on fallback paths
        {
            const llama_ubatch ub_base      = make_ubatch({{0, 1, 2}, {0}}, {1, 0});
            const llama_ubatch ub_same      = make_ubatch({{0, 1, 2}, {0}}, {1, 0});
            const llama_ubatch ub_out_diff  = make_ubatch({{0, 1, 2}, {0}}, {0, 1});
            const llama_ubatch ub_nseq_diff = make_ubatch({{0, 1}, {0, 2}}, {1, 0});
            const llama_ubatch ub_seq_order = make_ubatch({{0, 2, 1}, {0}}, {1, 0});
            const llama_ubatch ub_missing   = make_ubatch({{0, 1, 3}, {0}}, {1, 0});

            llm_graph_result res(256);

            // batched top-k active on both: seq mask and output position changes still reuse
            const auto p_base       = make_params(ub_base, samplers_all, &res);
            const auto p_same       = make_params(ub_same, samplers_all, &res);
            const auto p_out_diff   = make_params(ub_out_diff, samplers_all, &res);
            const auto p_nseq_diff  = make_params(ub_nseq_diff, samplers_all, &res);
            const auto p_seq_order  = make_params(ub_seq_order, samplers_all, &res);
            const auto p_missing    = make_params(ub_missing, samplers_all, &res);

            GGML_ASSERT( p_base.allow_reuse(p_same));
            GGML_ASSERT( p_base.allow_reuse(p_nseq_diff));
            GGML_ASSERT( p_base.allow_reuse(p_seq_order));
            GGML_ASSERT( p_base.allow_reuse(p_out_diff));
            GGML_ASSERT(!p_base.allow_reuse(p_missing));

            // non-batch-topk samplers (mismatched top_k) reject mismatched output[i], n_seq_id[i], or seq_id[i][j]
            const std::map<llama_seq_id, llama_sampler *> samplers_per_seq = {
                {0, s0},
                {1, s_diff},
                {2, s2},
            };
            const auto pf_base      = make_params(ub_base, samplers_per_seq, &res);
            const auto pf_same      = make_params(ub_same, samplers_per_seq, &res);
            const auto pf_out_diff  = make_params(ub_out_diff, samplers_per_seq, &res);
            const auto pf_nseq_diff = make_params(ub_nseq_diff, samplers_per_seq, &res);
            const auto pf_seq_order = make_params(ub_seq_order, samplers_per_seq, &res);

            GGML_ASSERT( pf_base.allow_reuse(pf_same));
            GGML_ASSERT(!pf_base.allow_reuse(pf_out_diff));
            GGML_ASSERT(!pf_base.allow_reuse(pf_nseq_diff));
            GGML_ASSERT(!pf_base.allow_reuse(pf_seq_order));

            // when samplers is empty, output/seq mask differences do not block reuse
            const auto p_empty_base = make_params(ub_base, {}, &res);
            const auto p_empty_diff = make_params(ub_seq_order, {}, &res);
            GGML_ASSERT(p_empty_base.allow_reuse(p_empty_diff));
        }

        // build_sampling() enables D4 batched top-k for multi-seq root token when all seqs have matching top_k samplers
        {
            const llama_ubatch ub_tree = make_ubatch({{0, 1, 2}, {0}, {1}, {2}}, {1, 1, 1, 1});
            llm_graph_result res(1024);
            res.t_logits = ggml_new_tensor_2d(res.get_ctx(), GGML_TYPE_F32, 32, 4);

            const auto p_tree = make_params(ub_tree, samplers_all, &res);
            llm_graph_context gctx(p_tree);
            gctx.build_sampling();

            GGML_ASSERT(res.t_candidates_batch != nullptr);
            GGML_ASSERT(res.t_sampled_logits_batch != nullptr);
            GGML_ASSERT(res.t_candidates_batch->ne[0] == 8);
            GGML_ASSERT(res.t_candidates_batch->ne[1] == 4);
            GGML_ASSERT(res.inputs.size() == 1);
            GGML_ASSERT(res.inputs[0]->can_reuse(p_tree));
            GGML_ASSERT(res.can_reuse(p_tree));

            // missing sampler on a seq in a multi-seq root token disables batch top-k and rejects reuse
            const llama_ubatch ub_missing_seq = make_ubatch({{0, 1, 3}, {0}, {1}, {2}}, {1, 1, 1, 1});
            const auto p_missing_seq = make_params(ub_missing_seq, samplers_all, &res);
            GGML_ASSERT(!res.inputs[0]->can_reuse(p_missing_seq));
            GGML_ASSERT(!res.can_reuse(p_missing_seq));
        }

        // llm_graph_input_sampling::can_reuse rejects when (use_batch_topk, batch_topk) changes
        {
            const std::map<llama_seq_id, llama_sampler *> samplers_two = {
                {0, s0},
                {1, s1},
            };

            // first graph: single-seq token on seq 0 -> use_batch_topk == true, batch_topk == 8
            const llama_ubatch ub_single = make_ubatch({{0}}, {1});
            llm_graph_result res(1024);
            res.t_logits = ggml_new_tensor_2d(res.get_ctx(), GGML_TYPE_F32, 32, 1);

            const auto p_single = make_params(ub_single, samplers_two, &res);
            llm_graph_context gctx(p_single);
            gctx.build_sampling();
            GGML_ASSERT(res.t_candidates_batch != nullptr);

            // next batch has multi-seq root {0, 1, 2} where seq 2 has no sampler -> use_batch_topk becomes false
            const llama_ubatch ub_root_missing = make_ubatch({{0, 1, 2}}, {1});
            const auto p_root_missing = make_params(ub_root_missing, samplers_two, &res);
            GGML_ASSERT(!res.inputs[0]->can_reuse(p_root_missing));
            GGML_ASSERT(!res.can_reuse(p_root_missing));

            // building with missing seq 2 falls back to per-seq sampling (t_candidates_batch == nullptr)
            llm_graph_result res_fallback(1024);
            res_fallback.t_logits = ggml_new_tensor_2d(res_fallback.get_ctx(), GGML_TYPE_F32, 32, 1);
            const auto p_fallback = make_params(ub_root_missing, samplers_two, &res_fallback);
            llm_graph_context gctx_fallback(p_fallback);
            gctx_fallback.build_sampling();
            GGML_ASSERT(res_fallback.t_candidates_batch == nullptr);
            GGML_ASSERT(res_fallback.t_sampled_logits_batch == nullptr);

            // mismatched top_k values across seqs also fall back cleanly
            const std::map<llama_seq_id, llama_sampler *> samplers_mismatch = {
                {0, s0},
                {1, s_diff},
            };
            llm_graph_result res_mismatch(1024);
            res_mismatch.t_logits = ggml_new_tensor_2d(res_mismatch.get_ctx(), GGML_TYPE_F32, 32, 1);
            const auto p_mismatch = make_params(ub_single, samplers_mismatch, &res_mismatch);
            llm_graph_context gctx_mismatch(p_mismatch);
            gctx_mismatch.build_sampling();
            GGML_ASSERT(res_mismatch.t_candidates_batch == nullptr);
            GGML_ASSERT(res_mismatch.t_sampled_logits_batch == nullptr);
        }

        // build_h_nextn_dev supports n_batch + max(n_seq_max, 6) + 1 rows even when nextn_predict_layers == 0
        {
            cparams.embeddings_nextn        = true;
            cparams.embeddings_nextn_dev    = true;
            cparams.embeddings_nextn_masked = true;

            const int64_t n_scratch_rows = std::max<uint32_t>(cparams.n_seq_max, 6);
            const int64_t total_rows     = (int64_t) cparams.n_batch + n_scratch_rows + 1;
            GGML_ASSERT(total_rows == 15);

            ggml_context_ptr buf_ctx(ggml_init({ 4096, nullptr, false }));
            ggml_tensor * h_nextn_dev = ggml_new_tensor_2d(buf_ctx.get(), GGML_TYPE_F32, model->hparams.n_embd_out(), total_rows);

            // verify batch writes into [0..7]
            {
                const llama_ubatch ub_verify = make_ubatch(
                    {{0, 1, 2}, {0}, {1}, {2}, {0}, {1}, {2}, {0}},
                    {1, 1, 1, 1, 1, 1, 1, 1});
                llm_graph_result res(1024);
                res.t_h_nextn = ggml_new_tensor_2d(res.get_ctx(), GGML_TYPE_F32, 8, 8);
                const auto p = make_params(ub_verify, {}, &res, h_nextn_dev, nullptr);
                llm_graph_context gctx(p);
                gctx.build_h_nextn_dev();
                GGML_ASSERT(res.t_h_nextn_dev != nullptr);
                GGML_ASSERT(res.inputs.size() == 1);
                const auto * inp = dynamic_cast<const llm_graph_input_state_out_idxs *>(res.inputs[0].get());
                GGML_ASSERT(inp != nullptr);
                GGML_ASSERT(inp->n_dst_rows == total_rows);
                GGML_ASSERT(!inp->sink_only);
                GGML_ASSERT(!inp->use_state_out_row);
            }

            // draft frontier writes into scratch rows [n_batch .. n_batch + 5] below sink row
            {
                const llama_ubatch ub_draft = make_ubatch(
                    {{0}, {0}, {0}},
                    {1, 1, 1},
                    {8, 9, 10});
                llm_graph_result res(1024);
                res.t_h_nextn = ggml_new_tensor_2d(res.get_ctx(), GGML_TYPE_F32, 8, 3);
                const auto p = make_params(ub_draft, {}, &res, nullptr, h_nextn_dev);
                llm_graph_context gctx(p);
                gctx.build_h_nextn_dev();
                GGML_ASSERT(res.t_h_nextn_dev != nullptr);
                GGML_ASSERT(res.inputs.size() == 1);
                const auto * inp = dynamic_cast<const llm_graph_input_state_out_idxs *>(res.inputs[0].get());
                GGML_ASSERT(inp != nullptr);
                GGML_ASSERT(inp->n_dst_rows == total_rows);
                GGML_ASSERT(!inp->sink_only);
                GGML_ASSERT(inp->use_state_out_row);
            }

            // sink_only targets the sink row (total_rows - 1) without requiring t_h_nextn
            {
                const llama_ubatch ub_sink = make_ubatch({{0}}, {1});
                llm_graph_result res(1024);
                const auto p = make_params(ub_sink, {}, &res, nullptr, h_nextn_dev);
                llm_graph_context gctx(p);
                gctx.build_h_nextn_dev();
                GGML_ASSERT(res.t_h_nextn_dev == nullptr);
                GGML_ASSERT(res.inputs.size() == 1);
                const auto * inp = dynamic_cast<const llm_graph_input_state_out_idxs *>(res.inputs[0].get());
                GGML_ASSERT(inp != nullptr);
                GGML_ASSERT(inp->n_dst_rows == total_rows);
                GGML_ASSERT(inp->sink_only);
            }
        }

        llama_sampler_free(s0);
        llama_sampler_free(s1);
        llama_sampler_free(s2);
        llama_sampler_free(s_diff);
    }

    test_br_uniform_flags();
    test_seq_cp_ranges();
    test_seq_compact_range();
    test_br_tree_flags_and_commit();

    llama_backend_free();
    return 0;
}
