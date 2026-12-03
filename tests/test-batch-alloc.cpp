#include "testing.h"

#include "llama.h"
#include "llama-cpp.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include "../src/llama-batch.h"
#include "../src/llama-arch.h"
#include "../src/llama-hparams.h"
#include "../src/llama-memory.h"
#include "../src/llama-vocab.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

// mock memory that only provides per-sequence position ranges
struct mock_memory : public llama_memory_i {
    std::map<llama_seq_id, std::pair<llama_pos, llama_pos>> ranges; // seq_id -> [pos_min, pos_max]

    llama_memory_context_ptr init_batch(llama_batch_allocr &, uint32_t, bool) override {  GGML_ASSERT(false && "not implemented"); }
    llama_memory_context_ptr init_full() override {  GGML_ASSERT(false && "not implemented"); }
    llama_memory_context_ptr init_update(llama_context *, bool) override { GGML_ASSERT(false && "not implemented"); }

    bool get_can_shift() const override { GGML_ASSERT(false && "not implemented"); }

    void clear(bool) override { GGML_ASSERT(false && "not implemented"); }

    bool seq_rm  (llama_seq_id, llama_pos, llama_pos) override { GGML_ASSERT(false && "not implemented"); }
    void seq_cp  (llama_seq_id, llama_seq_id, llama_pos, llama_pos) override { GGML_ASSERT(false && "not implemented"); }
    void seq_keep(llama_seq_id) override { GGML_ASSERT(false && "not implemented"); }
    void seq_add (llama_seq_id, llama_pos, llama_pos, llama_pos) override { GGML_ASSERT(false && "not implemented"); }
    void seq_div (llama_seq_id, llama_pos, llama_pos, int) override { GGML_ASSERT(false && "not implemented");  }

    llama_pos seq_pos_min(llama_seq_id seq_id) const override {
        auto it = ranges.find(seq_id);
        return it == ranges.end() ? -1 : it->second.first;
    }

    llama_pos seq_pos_max(llama_seq_id seq_id) const override {
        auto it = ranges.find(seq_id);
        return it == ranges.end() ? -1 : it->second.second;
    }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override { return {}; }

    void state_write(llama_io_write_i &, llama_seq_id, llama_state_seq_flags) const override { GGML_ASSERT(false && "not implemented"); }
    void state_read (llama_io_read_i &,  llama_seq_id, llama_state_seq_flags) override { GGML_ASSERT(false && "not implemented"); }
};

// builds a llama_batch_ext without a llama_context
// n_vocab = 0 by default, so every token id is invalid and the tests use embeddings unless stated otherwise
struct batch_builder {
    const uint32_t n_embd;

    llama_batch_ext b;

    batch_builder(
            uint32_t n_embd = 2,
            llama_memory_i * mem = nullptr,
            llama_seq_id n_seq_max = 4,
            uint32_t n_pos_per_embd = 1,
            llama_token n_vocab = 0,
            uint32_t n_embd_inp_enc = 0)
        : n_embd(n_embd),
          b(/*n_tokens_max*/ 64, n_embd, n_embd_inp_enc > 0 ? n_embd_inp_enc : n_embd, n_seq_max, mem, n_vocab, n_pos_per_embd) {}

    // one embedding row for batch index i, values 100*i + k so ubatch contents can be traced back
    std::vector<float> row(int32_t i, uint32_t width) const {
        std::vector<float> r(width);
        for (uint32_t k = 0; k < width; ++k) {
            r[k] = 100.0f*i + k;
        }
        return r;
    }

    // embedding entry with full M-RoPE positions
    int32_t add_embd(const llama_pos * pos, std::initializer_list<llama_seq_id> seq_ids, bool output, uint32_t width = 0) {
        width = width > 0 ? width : n_embd;

        auto it = seq_ids.begin();
        const int32_t idx = b.add_token(*it);
        GGML_ASSERT(idx >= 0);
        for (++it; it != seq_ids.end(); ++it) {
            GGML_ASSERT(b.add_seq(idx, *it));
        }

        const auto r = row(idx, width);
        GGML_ASSERT(b.set_token_embd(idx, { r.data(), 1, width }));
        GGML_ASSERT(b.set_token_pos(idx, pos));
        GGML_ASSERT(b.set_output(idx, output));

        return idx;
    }

    // embedding entry with a single sequential position
    int32_t add(llama_pos p, std::initializer_list<llama_seq_id> seq_ids, bool output) {
        const llama_pos pos[GGML_MROPE_SECTIONS] = { p, 0, 0, 0 };
        return add_embd(pos, seq_ids, output);
    }

    int32_t add_tok(llama_token id, llama_pos p, llama_seq_id seq_id, bool output) {
        const int32_t idx = b.add_token(seq_id);
        GGML_ASSERT(idx >= 0);
        GGML_ASSERT(b.set_token_id(idx, id));
        GGML_ASSERT(b.set_token_pos(idx, &p));
        GGML_ASSERT(b.set_output(idx, output));
        return idx;
    }
};

static void test_init(testing & t) {
    llama_vocab vocab;

    t.test("rejects_n_seq_max_too_large", [&](testing & t) {
        batch_builder bb(2, nullptr, LLAMA_MAX_SEQ + 1);
        bb.add(0, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_invalid_token", [&](testing & t) {
        // n_vocab = 0 -> every token id is out of range
        // set_token_id() refuses such ids, so the token is poked directly to reach the init() check
        batch_builder bb;
        const int32_t idx = bb.b.add_token(0);
        const llama_pos pos = 0;
        bb.b.set_token_pos(idx, &pos);
        bb.b.set_output(idx, true);

        llama_batch_allocr ba(1);

        t.assert_true("set_token_id refuses out of range id", !bb.b.set_token_id(idx, 0));

        bb.b.tokens[idx].id = 0;
        t.assert_true("token id >= n_vocab", !ba.init(bb.b, vocab, false));

        bb.b.tokens[idx].id = -1;
        t.assert_true("negative token id", !ba.init(bb.b, vocab, false));
    });

    t.test("rejects_invalid_seq_id", [&](testing & t) {
        llama_batch_allocr ba(1);

        {
            batch_builder bb;
            t.assert_true("add_token refuses seq_id >= n_seq_max", bb.b.add_token(4) == -3);
            t.assert_true("add_token refuses negative seq_id",   bb.b.add_token(-1) == -3);
        }
        {
            // poke the seq_ids directly to reach the init() check
            batch_builder bb;
            const int32_t idx = bb.add(0, {0}, true);
            bb.b.tokens[idx].seq_ids = { 4 };
            t.assert_true("seq_id >= n_seq_max", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb;
            const int32_t idx = bb.add(0, {0}, true);
            bb.b.tokens[idx].seq_ids = { -1 };
            t.assert_true("negative seq_id", !ba.init(bb.b, vocab, false));
        }
    });

    t.test("copies_pos_seq_output", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, i == 3);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        const llama_batch & batch = ba.get_batch();

        t.assert_equal(4u, ba.get_n_tokens());
        t.assert_true("embedding batch", batch.embd  != nullptr);
        t.assert_true("no token ids",    batch.token == nullptr);

        for (int i = 0; i < 4; ++i) {
            t.assert_equal(i, batch.pos[i]);
            t.assert_equal(1, batch.n_seq_id[i]);
            t.assert_equal(0, batch.seq_id[i][0]);
            t.assert_equal(100.0f*i, batch.embd[i*bb.n_embd]);
        }

        t.assert_equal("only the last token is an output", 1u, ba.get_n_outputs());
        t.assert_equal(0, (int) batch.logits[0]);
        t.assert_equal(1, (int) batch.logits[3]);

        t.assert_equal(0, ba.seq_pos_min(0));
        t.assert_equal(3, ba.seq_pos_max(0));
        t.assert_equal(-1, ba.seq_pos_min(1));
    });

    t.test("output_all", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, false);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, true));
        t.assert_equal(4u, ba.get_n_outputs());
    });

    t.test("explicit_logits", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0}, true);
        bb.add(1, {0}, false);
        bb.add(2, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        t.assert_equal(2u, ba.get_n_outputs());

        llama_ubatch ub = ba.split_simple(10);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1, (int) ub.output[0]);
        t.assert_equal(0, (int) ub.output[1]);
        t.assert_equal(1, (int) ub.output[2]);

        const auto & out_ids = ba.get_out_ids();
        t.assert_equal((size_t) 2, out_ids.size());
        t.assert_equal(0, out_ids[0]);
        t.assert_equal(2, out_ids[1]);
    });

    t.test("pos_after_memory", [&](testing & t) {
        mock_memory mem;
        mem.ranges[0] = {0, 9};

        batch_builder bb(2, &mem);
        for (int i = 0; i < 3; ++i) {
            bb.add(10 + i, {0}, false);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        t.assert_equal("pos continues after memory", 10, ba.seq_pos_min(0));
        t.assert_equal(12, ba.seq_pos_max(0));
    });

    t.test("pos_continuity_with_memory", [&](testing & t) {
        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_batch_allocr ba(1);

        {
            batch_builder bb(2, &mem);
            bb.add(10, {0}, false);
            bb.add(11, {0}, true);
            t.assert_true("pos_max + 1 is accepted", ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, &mem);
            bb.add(11, {0}, false);
            bb.add(12, {0}, true);
            t.assert_true("gap after memory is rejected", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, &mem);
            bb.add(9, {0}, false);
            bb.add(10, {0}, true);
            t.assert_true("overlap with memory is rejected", !ba.init(bb.b, vocab, false));
        }
    });

    t.test("rejects_non_continuous_positions", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0}, false);
        bb.add(1, {0}, false);
        bb.add(3, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_decreasing_positions", [&](testing & t) {
        batch_builder bb;
        const llama_pos    pos[7] = {4, 5, 0, 1, 6, 2, 3};
        const llama_seq_id seq[7] = {0, 0, 1, 1, 0, 1, 0};
        for (int i = 0; i < 7; ++i) {
            bb.add(pos[i], {seq[i]}, false);
        }
        // seq 0 sees positions 4,5,6,3 in batch order -> the trailing 3 decreases

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("allows_equal_positions_in_seq", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0}, false);
        bb.add(0, {0}, false);
        bb.add(1, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
    });

    t.test("rejects_coupled_diverged_seqs", [&](testing & t) {
        llama_batch_allocr ba(1);

        mock_memory mem;
        mem.ranges[0] = {0, 5};
        mem.ranges[1] = {2, 5}; // same pos_max, different pos_min -> diverged
        {
            batch_builder bb(2, &mem);
            bb.add(6, {0, 1}, true);
            t.assert_true(!ba.init(bb.b, vocab, false));
        }

        mem.ranges[1] = {0, 5};
        {
            batch_builder bb(2, &mem);
            bb.add(6, {0, 1}, true);
            t.assert_true(ba.init(bb.b, vocab, false));
        }
    });
}

static void test_content_types(testing & t) {
    llama_vocab vocab;

    t.test("token_and_embd_together", [&](testing & t) {
        // e.g. MTP hook batches: a token id and its embedding on the same entry
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);

        const int32_t idx = bb.b.add_token(0);
        t.assert_true(bb.b.set_token_id(idx, 3));
        const auto r = bb.row(idx, bb.n_embd);
        t.assert_true(bb.b.set_token_embd(idx, { r.data(), 1, bb.n_embd }));
        const llama_pos pos = 0;
        bb.b.set_token_pos(idx, &pos);
        bb.b.set_output(idx, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        const llama_batch & batch = ba.get_batch();
        t.assert_true("token ids are kept",   batch.token != nullptr);
        t.assert_true("embeddings are kept",  batch.embd  != nullptr);
        t.assert_equal(3, batch.token[0]);
        t.assert_equal(0.0f, batch.embd[0]);
        t.assert_equal(1.0f, batch.embd[1]);

        llama_ubatch ub = ba.split_simple(1);
        t.assert_true(ub.token != nullptr && ub.embd != nullptr);
        t.assert_equal(3, ub.token[0]);
    });

    t.test("rejects_mixed_content_types", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);

        // entry 0: token only, entry 1: token + embd
        const llama_pos p0 = 0;
        const llama_pos p1 = 1;

        int32_t i0 = bb.b.add_token(0);
        bb.b.set_token_id(i0, 1);
        bb.b.set_token_pos(i0, &p0);

        int32_t i1 = bb.b.add_token(0);
        bb.b.set_token_id(i1, 2);
        const auto r = bb.row(i1, bb.n_embd);
        bb.b.set_token_embd(i1, { r.data(), 1, bb.n_embd });
        bb.b.set_token_pos(i1, &p1);
        bb.b.set_output(i1, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_neither_token_nor_embd", [&](testing & t) {
        batch_builder bb;
        const int32_t idx = bb.b.add_token(0);
        const llama_pos pos = 0;
        bb.b.set_token_pos(idx, &pos);
        bb.b.set_output(idx, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_embd_size_mismatch", [&](testing & t) {
        batch_builder bb; // n_embd = 2, n_embd_inp_enc = 2
        const int32_t idx = bb.b.add_token(0);
        const auto r = bb.row(idx, 8);

        t.assert_true("too small", !bb.b.set_token_embd(idx, { r.data(), 1, 1 }));
        t.assert_true("too large", !bb.b.set_token_embd(idx, { r.data(), 1, 3 }));
        t.assert_true("zero rows", !bb.b.set_token_embd(idx, { r.data(), 0, 2 }));
        t.assert_true("null data", !bb.b.set_token_embd(idx, { nullptr,  1, 2 }));
        t.assert_true("same total via a different split is accepted", bb.b.set_token_embd(idx, { r.data(), 2, 1 }));
    });

    t.test("rejects_double_embd", [&](testing & t) {
        batch_builder bb;
        const int32_t idx = bb.add(0, {0}, true);
        const auto r = bb.row(idx, bb.n_embd);
        t.assert_true(!bb.b.set_token_embd(idx, { r.data(), 1, bb.n_embd }));
    });

    t.test("encoder_width", [&](testing & t) {
        // e.g. eagle3/dflash: extracted features are wider than the decoder input
        const uint32_t n_embd_enc = 6;
        batch_builder bb(2, nullptr, 4, 1, 0, n_embd_enc);

        const llama_pos p0 = 0;
        const llama_pos p1 = 1;
        bb.add_embd(&p0, {0}, false, n_embd_enc);
        bb.add_embd(&p1, {0}, true,  n_embd_enc);

        t.assert_equal("batch width follows the first embedding", (size_t) n_embd_enc, bb.b.n_embd);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // the ubatch uses the encoder stride: token 1 starts at offset n_embd_enc
        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(100.0f, ub.embd[n_embd_enc]);
        t.assert_equal(105.0f, ub.embd[n_embd_enc + 5]);
    });

    t.test("rejects_mixing_widths", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, 0, /*n_embd_inp_enc*/ 6);

        const llama_pos p0 = 0;
        bb.add_embd(&p0, {0}, false, 2); // first entry fixes the batch width to 2

        const int32_t idx = bb.b.add_token(0);
        const auto r = bb.row(idx, 6);
        t.assert_true(!bb.b.set_token_embd(idx, { r.data(), 1, 6 }));
    });
}

static void test_mixed(testing & t) {
    llama_vocab vocab;

    t.test("rejected_unless_allowed", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);
        bb.add_tok(3, 0, 0, false);
        bb.add(1, {0}, true);

        llama_batch_allocr ba_default(1);
        t.assert_true("rejected by default", !ba_default.init(bb.b, vocab, false));

        llama_batch_allocr ba_mixed(1, true);
        t.assert_true("accepted when allowed", ba_mixed.init(bb.b, vocab, false));
    });

    t.test("layout_and_split", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);
        bb.add_tok(3, 0, 0, false);
        bb.add(1, {0}, false);
        bb.add(2, {0}, false);
        bb.add_tok(5, 3, 0, true);

        llama_batch_allocr ba(1, true);
        t.assert_true(ba.init(bb.b, vocab, false));

        const llama_batch & batch = ba.get_batch();
        t.assert_true(batch.token != nullptr && batch.embd != nullptr);

        const llama_token exp_tok[4]  = { 3, 0, 0, 5 };
        const float       exp_embd[8] = { 0, 0, 100, 101, 200, 201, 0, 0 };
        for (int i = 0; i < 4; ++i) {
            t.assert_equal(exp_tok[i], batch.token[i]);
        }
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(exp_embd[i], batch.embd[i]);
        }

        llama_ubatch ub0 = ba.split_simple(3);
        t.assert_equal(3u, ub0.n_tokens);
        t.assert_true(ub0.is_mixed());
        const int8_t exp_is_embd[3] = { 0, 1, 1 };
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(exp_is_embd[i], ub0.type[i]);
            t.assert_equal((llama_pos) i, ub0.pos[i]);
        }
        t.assert_equal(3, ub0.token[0]);
        t.assert_equal(0.0f, ub0.embd[0]);
        t.assert_equal(100.0f, ub0.embd[2]);

        // token rows only: a plain token ubatch
        llama_ubatch ub1 = ba.split_simple(3);
        t.assert_equal(1u, ub1.n_tokens);
        t.assert_true(!ub1.is_mixed());
        t.assert_true(ub1.embd == nullptr);
        t.assert_equal(5, ub1.token[0]);
        t.assert_equal((llama_pos) 3, ub1.pos[0]);

        t.assert_equal(0u, ba.split_simple(3).n_tokens);
    });

    t.test("rejects_entry_with_both", [&](testing & t) {
        // token + embd on one entry is the MTP layout
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);
        bb.add_tok(3, 0, 0, false);
        bb.add(1, {0}, false);
        const int32_t idx = bb.add_tok(4, 2, 0, true);
        const auto r = bb.row(idx, bb.n_embd);
        t.assert_true(bb.b.set_token_embd(idx, { r.data(), 1, bb.n_embd }));

        llama_batch_allocr ba(1, true);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("mrope_pos_expanded", [&](testing & t) {
        const uint32_t n_pos = 4;
        batch_builder bb(2, nullptr, 4, n_pos, /*n_vocab*/ 10);

        bb.add_tok(3, 10, 0, false);
        const llama_pos pos1[n_pos] = { 11, 5, 7, 0 };
        bb.add_embd(pos1, {0}, true);

        llama_batch_allocr ba(n_pos, true);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_simple(2);
        const llama_pos expected[8] = { 10, 11, 10, 5, 10, 7, 0, 0 };
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(expected[i], ub.pos[i]);
        }
    });

    t.test("mrope_rule_follows_first_entry", [&](testing & t) {
        const uint32_t n_pos = 4;

        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_batch_allocr ba(n_pos, true);

        // token first: must start after the memory
        {
            batch_builder bb(2, &mem, 4, n_pos, /*n_vocab*/ 10);
            bb.add_tok(3, 9, 0, false);
            const llama_pos pos[n_pos] = { 10, 1, 1, 0 };
            bb.add_embd(pos, {0}, true);
            t.assert_true("token overlapping the memory is rejected", !ba.init(bb.b, vocab, false));
        }

        // embd first: can overlap the memory
        {
            batch_builder bb(2, &mem, 4, n_pos, /*n_vocab*/ 10);
            const llama_pos pos[n_pos] = { 9, 1, 1, 0 };
            bb.add_embd(pos, {0}, false);
            bb.add_tok(3, 10, 0, true);
            t.assert_true("embd overlapping the memory is allowed", ba.init(bb.b, vocab, false));
        }
    });
}

static void test_split(testing & t) {
    llama_vocab vocab;

    t.test("split_simple_chunks", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 5; ++i) {
            bb.add(i, {0}, i == 4);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_true(!ub.equal_seqs());
        t.assert_equal(1u, ub.n_seqs_unq);
        t.assert_equal(0, ub.seq_id_unq[0]);
        t.assert_equal(0, ub.seq_idx[0]);
        for (int i = 0; i < 2; ++i) {
            t.assert_equal(i, ub.pos[i]);
            t.assert_equal(1, ub.n_seq_id[i]);
            t.assert_equal(0, ub.seq_id[i][0]);
            t.assert_equal(100.0f*i, ub.embd[i*bb.n_embd]);
            t.assert_equal(100.0f*i + 1, ub.embd[i*bb.n_embd + 1]);
        }

        ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(2, ub.pos[0]);
        t.assert_equal(3, ub.pos[1]);

        ub = ba.split_simple(2);
        t.assert_equal(1u, ub.n_tokens);
        t.assert_equal(4, ub.pos[0]);
        t.assert_equal(1, (int) ub.output[0]);

        t.assert_equal(5u, ba.get_n_used());

        ub = ba.split_simple(2);
        t.assert_equal("batch is consumed", 0u, ub.n_tokens);

        const auto & out_ids = ba.get_out_ids();
        t.assert_equal((size_t) 1, out_ids.size());
        t.assert_equal(4, out_ids[0]);
    });

    t.test("split_reset_allows_resplit", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 3; ++i) {
            bb.add(i, {0}, i == 2);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        while (ba.split_simple(1).n_tokens > 0) {
        }
        t.assert_equal(3u, ba.get_n_used());

        ba.split_reset();
        t.assert_equal(0u, ba.get_n_used());

        llama_ubatch ub = ba.split_simple(10);
        t.assert_equal(3u, ub.n_tokens);
    });

    t.test("split_equal_unequal_lengths", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, i == 3);
        }
        for (int i = 0; i < 2; ++i) {
            bb.add(i, {1}, i == 1);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(8, false, 0);
        t.assert_true(ub.equal_seqs());
        t.assert_equal("both seqs advance by the shorter length", 4u, ub.n_tokens);
        t.assert_equal(2u, ub.n_seq_tokens);
        t.assert_equal(2u, ub.n_seqs);
        t.assert_equal(2u, ub.n_seqs_unq);
        // tokens are grouped per sequence set: [s0 s0 s1 s1]
        t.assert_equal(0, ub.seq_id[0][0]);
        t.assert_equal(0, ub.seq_id[1][0]);
        t.assert_equal(1, ub.seq_id[2][0]);
        t.assert_equal(1, ub.seq_id[3][0]);
        t.assert_equal(0, ub.pos[0]);
        t.assert_equal(1, ub.pos[1]);
        t.assert_equal(0, ub.pos[2]);
        t.assert_equal(1, ub.pos[3]);

        ub = ba.split_equal(8, false, 0);
        t.assert_equal("only seq 0 remains", 2u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(2, ub.pos[0]);
        t.assert_equal(3, ub.pos[1]);

        ub = ba.split_equal(8, false, 0);
        t.assert_equal(0u, ub.n_tokens);

        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("split_equal_coupled", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0, 1}, false);
        bb.add(1, {0, 1}, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(4, true, 0);
        t.assert_equal("sequential split rejects coupled seqs", 0u, ub.n_tokens);

        ub = ba.split_equal(4, false, 0);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal("one sequence set", 1u, ub.n_seqs);
        t.assert_equal("two unique seq ids", 2u, ub.n_seqs_unq);
        t.assert_equal(2, ub.n_seq_id[0]);
        t.assert_equal(0, ub.seq_idx[0]);
        t.assert_equal(1, ub.seq_idx[1]);
    });

    t.test("split_seq_per_sequence", [&](testing & t) {
        batch_builder bb;
        for (llama_seq_id s = 0; s < 3; ++s) {
            bb.add(0, {s}, false);
            bb.add(1, {s}, true);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        for (llama_seq_id s = 0; s < 3; ++s) {
            llama_ubatch ub = ba.split_seq(8);
            t.assert_equal(2u, ub.n_tokens);
            t.assert_equal(1u, ub.n_seqs);
            t.assert_equal(s, ub.seq_id[0][0]);
            t.assert_equal(s, ub.seq_id_unq[0]);
        }

        t.assert_equal(0u, ba.split_seq(8).n_tokens);
        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("ubatch_reserve", [&](testing & t) {
        llama_batch_allocr ba(1);

        llama_ubatch ub = ba.ubatch_reserve(3, 2);
        t.assert_equal(6u, ub.n_tokens);
        t.assert_equal(3u, ub.n_seq_tokens);
        t.assert_equal(2u, ub.n_seqs);
        t.assert_equal(2u, ub.n_seqs_unq);
        t.assert_true(ub.equal_seqs());
        t.assert_equal(0, ub.seq_id_unq[0]);
        t.assert_equal(1, ub.seq_id_unq[1]);
        t.assert_true(ub.token != nullptr);
        t.assert_true(ub.embd == nullptr);
    });
}

static void test_keep_tail(testing & t) {
    llama_vocab vocab;

    // batch with n_tokens[s] tokens for each seq s, output on the last token of each seq
    auto make_batch = [](batch_builder & bb, std::initializer_list<int> n_tokens) {
        llama_seq_id s = 0;
        for (int n : n_tokens) {
            for (int i = 0; i < n; ++i) {
                bb.add(i, {s}, i == n - 1);
            }
            ++s;
        }
    };

    t.test("noop_when_seqs_complete", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {2, 2});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal("both seqs fit whole", 4u, ub.n_tokens);
        t.assert_equal(2u, ub.n_seqs);
        t.assert_equal(2u, ub.n_seq_tokens);

        t.assert_equal(0u, ba.split_equal(4, false, 2).n_tokens);
    });

    t.test("defers_seq_with_short_remainder", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {2, 3});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // expansion stops at 2 tokens per seq: seq 0 completes, seq 1 would be left
        // with 1 < n_keep_tail remaining, so it is deferred entirely
        llama_ubatch ub = ba.split_equal(4, true, 2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(0, ub.seq_id[0][0]);
        t.assert_equal(2u, ba.get_n_used());

        ub = ba.split_equal(4, true, 2);
        t.assert_equal("deferred seq comes back whole", 3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(1, ub.seq_id[0][0]);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(i, ub.pos[i]);
        }

        t.assert_equal(5u, ba.get_n_used());
        t.assert_equal(0u, ba.split_equal(4, true, 2).n_tokens);
    });

    t.test("completes_first_seq_when_all_violate", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {3, 3});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // expansion stops at 2 tokens per seq, leaving both with 1 < n_keep_tail remaining;
        // seq 0 still fits in n_ubatch, so it is extended to completion and emitted alone
        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(3u, ub.n_seq_tokens);
        t.assert_equal(0, ub.seq_id[0][0]);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(i, ub.pos[i]);
        }
        t.assert_equal(3u, ba.get_n_used());

        ub = ba.split_equal(4, false, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1, ub.seq_id[0][0]);
        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("truncates_to_preserve_tail", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {5});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // 4 tokens would leave a remainder of 1, and the seq does not fit in n_ubatch,
        // so the ubatch is truncated until n_keep_tail tokens remain
        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(2, ub.pos[2]);
        t.assert_equal(3u, ba.get_n_used());

        ub = ba.split_equal(4, false, 2);
        t.assert_equal("trailing tokens stay in one ubatch", 2u, ub.n_tokens);
        t.assert_equal(3, ub.pos[0]);
        t.assert_equal(4, ub.pos[1]);
        t.assert_equal(1, (int) ub.output[1]);

        t.assert_equal(5u, ba.get_n_used());
    });

    t.test("keeps_full_ubatch_with_sufficient_remainder", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {6});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal("remainder >= n_keep_tail, no truncation", 4u, ub.n_tokens);

        ub = ba.split_equal(4, false, 2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(4, ub.pos[0]);
        t.assert_equal(5, ub.pos[1]);

        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("multi_seq_prefix_kept", [&](testing & t) {
        batch_builder bb(2, nullptr, 6);
        make_batch(bb, {3, 4});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // expansion stops at 3 tokens per seq: seq 0 completes, seq 1 has 1 < n_keep_tail
        // remaining and is deferred even though its tokens were already gathered
        llama_ubatch ub = ba.split_equal(6, true, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(0, ub.seq_id[0][0]);
        t.assert_equal(3u, ba.get_n_used());

        ub = ba.split_equal(6, true, 2);
        t.assert_equal(4u, ub.n_tokens);
        t.assert_equal(1, ub.seq_id[0][0]);
        t.assert_equal(7u, ba.get_n_used());
    });
}

static void test_mrope(testing & t) {
    llama_vocab vocab;

    t.test("pos_layout_and_split", [&](testing & t) {
        const uint32_t n_pos  = 4;
        const uint32_t n_embd = 2;

        batch_builder bb(n_embd, nullptr, 4, n_pos);

        // M-RoPE positions per embedding: [temporal, y, x, other]
        const llama_pos pos0[n_pos] = { 10, 5, 7, 0 };
        const llama_pos pos1[n_pos] = { 11, 6, 8, 0 };
        bb.add_embd(pos0, {0}, false);
        bb.add_embd(pos1, {0}, true);

        llama_batch_allocr ba(n_pos);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(n_pos, ub.n_pos);
        t.assert_true(ub.is_pos_2d());

        // the ubatch stores positions section-major: [n_pos][n_tokens]
        const llama_pos expected[8] = {10, 11, 5, 6, 7, 8, 0, 0};
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(expected[i], ub.pos[i]);
        }
    });

    t.test("pos_jump_allowed", [&](testing & t) {
        const uint32_t n_pos  = 4;
        const uint32_t n_embd = 2;

        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_batch_allocr ba(n_pos);

        auto try_pos = [&](llama_pos p0) {
            batch_builder bb(n_embd, &mem, 4, n_pos);

            const llama_pos pos[] = { p0, 1, 1, 0 };
            bb.add_embd(pos, {0}, true);

            return ba.init(bb.b, vocab, false);
        };

        t.assert_true("gap after memory is allowed",     try_pos(15));
        t.assert_true("overlap is allowed for embd",     try_pos(9));
        t.assert_true("pos behind memory is rejected",  !try_pos(8));
    });
}

// conversion from the old llama_batch API (llama_batch_compat::init)
static void test_compat(testing & t) {
    llama_vocab vocab;

    t.test("token_batch_explicit_fields", [&](testing & t) {
        llama_token  token[3]    = { 5, 6, 7 };
        llama_pos    pos[3]      = { 3, 4, 5 };
        int32_t      n_seq_id[3] = { 1, 1, 2 };
        llama_seq_id s0[1]       = { 1 };
        llama_seq_id s1[1]       = { 1 };
        llama_seq_id s2[2]       = { 1, 2 };
        llama_seq_id * seq_id[4] = { s0, s1, s2, nullptr };
        int8_t       logits[3]   = { 0, 1, 0 };

        llama_batch lb = {};
        lb.n_tokens = 3;
        lb.token    = token;
        lb.pos      = pos;
        lb.n_seq_id = n_seq_id;
        lb.seq_id   = seq_id;
        lb.logits   = logits;

        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal((size_t) 3, bb.b.tokens.size());
        t.assert_true("no embeddings", bb.b.embd.empty() && bb.b.n_embd == 0);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(token[i], bb.b.tokens[i].id);
            t.assert_equal(pos[i],   bb.b.tokens[i].pos[0]);
            t.assert_true(!bb.b.tokens[i].has_embd);
            t.assert_equal(logits[i] != 0, bb.b.tokens[i].output);
        }
        t.assert_equal((size_t) 1, bb.b.tokens[0].seq_ids.size());
        t.assert_true(bb.b.tokens[0].seq_ids.count(1) == 1);
        t.assert_equal((size_t) 2, bb.b.tokens[2].seq_ids.size());
        t.assert_true(bb.b.tokens[2].seq_ids.count(1) == 1 && bb.b.tokens[2].seq_ids.count(2) == 1);

        // round trip through the allocator
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        const llama_batch & batch = ba.get_batch();
        t.assert_true(batch.token != nullptr && batch.embd == nullptr);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(token[i], batch.token[i]);
            t.assert_equal(pos[i],   batch.pos[i]);
        }
        t.assert_equal(1u, ba.get_n_outputs());
    });

    t.test("defaults_for_null_fields", [&](testing & t) {
        // llama_batch_get_one: only token and n_tokens are set
        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_token token[3] = { 5, 6, 7 };
        llama_batch lb = {};
        lb.n_tokens = 3;
        lb.token    = token;

        batch_builder bb(2, &mem, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal((size_t) 3, bb.b.tokens.size());
        for (int i = 0; i < 3; ++i) {
            t.assert_equal("pos continues after memory",  10 + i, bb.b.tokens[i].pos[0]);
            t.assert_equal("seq_id defaults to 0",        (size_t) 1, bb.b.tokens[i].seq_ids.size());
            t.assert_true(bb.b.tokens[i].seq_ids.count(0) == 1);
        }
        t.assert_true("only the last token is an output", !bb.b.tokens[0].output && !bb.b.tokens[1].output && bb.b.tokens[2].output);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        t.assert_equal(10, ba.seq_pos_min(0));
        t.assert_equal(12, ba.seq_pos_max(0));
    });

    t.test("auto_pos_starts_at_zero_without_memory", [&](testing & t) {
        llama_token token[2] = { 5, 6 };
        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.token    = token;

        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal(0, bb.b.tokens[0].pos[0]);
        t.assert_equal(1, bb.b.tokens[1].pos[0]);
    });

    t.test("auto_pos_is_tracked_per_seq", [&](testing & t) {
        mock_memory mem;
        mem.ranges[0] = {0, 9}; // seq 1 is empty

        llama_token  token[4]    = { 5, 6, 7, 8 };
        int32_t      n_seq_id[4] = { 1, 1, 1, 1 };
        llama_seq_id s0[1] = { 0 };
        llama_seq_id s1[1] = { 1 };
        llama_seq_id * seq_id[5] = { s0, s1, s0, s1, nullptr };

        llama_batch lb = {};
        lb.n_tokens = 4;
        lb.token    = token;
        lb.n_seq_id = n_seq_id;
        lb.seq_id   = seq_id;

        batch_builder bb(2, &mem, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal("seq 0 continues after memory", 10, bb.b.tokens[0].pos[0]);
        t.assert_equal("seq 1 starts from 0",           0, bb.b.tokens[1].pos[0]);
        t.assert_equal(11, bb.b.tokens[2].pos[0]);
        t.assert_equal( 1, bb.b.tokens[3].pos[0]);
    });

    t.test("embd_batch_with_mrope_positions", [&](testing & t) {
        const uint32_t n_pos  = 4;
        const uint32_t n_embd = 2;

        float embd[2*n_embd] = { 0, 1, 100, 101 };
        // section-major layout: pos[j*n_tokens + i]
        llama_pos pos[n_pos*2] = {
            10, 11, // temporal
             5,  6, // y
             7,  8, // x
             0,  0,
        };

        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.embd     = embd;
        lb.pos      = pos;

        batch_builder bb(n_embd, nullptr, 4, n_pos);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal((size_t) 2, bb.b.tokens.size());
        t.assert_equal("batch width", (size_t) n_embd, bb.b.n_embd);
        for (int i = 0; i < 2; ++i) {
            t.assert_true(bb.b.tokens[i].has_embd);
            t.assert_equal(LLAMA_TOKEN_NULL, bb.b.tokens[i].id);
            t.assert_equal((size_t) i*n_embd, bb.b.tokens[i].embd_off);
            for (uint32_t j = 0; j < n_pos; ++j) {
                t.assert_equal(pos[j*2 + i], bb.b.tokens[i].pos[j]);
            }
        }
        t.assert_equal(100.0f, bb.b.embd[2]);
        t.assert_equal(101.0f, bb.b.embd[3]);

        llama_batch_allocr ba(n_pos);
        t.assert_true(ba.init(bb.b, vocab, false));
        llama_ubatch ub = ba.split_simple(2);
        const llama_pos expected[8] = {10, 11, 5, 6, 7, 8, 0, 0};
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(expected[i], ub.pos[i]);
        }
    });

    t.test("token_and_embd_both_set", [&](testing & t) {
        // e.g. MTP hook batches
        llama_token token[2] = { 5, 6 };
        float       embd[4]  = { 0, 1, 100, 101 };
        llama_pos   pos[2]   = { 3, 4 };

        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.token    = token;
        lb.embd     = embd;
        lb.pos      = pos;

        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        for (int i = 0; i < 2; ++i) {
            t.assert_equal(token[i], bb.b.tokens[i].id);
            t.assert_true(bb.b.tokens[i].has_embd);
            t.assert_equal("one position per token", pos[i], bb.b.tokens[i].pos[0]);
        }
        t.assert_equal(100.0f, bb.b.embd[2]);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        const llama_batch & batch = ba.get_batch();
        t.assert_true("both kept", batch.token != nullptr && batch.embd != nullptr);
    });

    t.test("embd_row_width_override", [&](testing & t) {
        // encoder input (e.g. eagle3/dflash) is wider than the decoder input
        const uint32_t n_embd_enc = 6;
        float embd[2*n_embd_enc];
        for (int i = 0; i < 2*6; ++i) {
            embd[i] = (float) i;
        }

        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.embd     = embd;

        batch_builder bb(2, nullptr, 4, 1, 0, n_embd_enc);
        llama_batch_compat::init(bb.b, lb, n_embd_enc);

        t.assert_equal((size_t) n_embd_enc, bb.b.n_embd);
        t.assert_equal((size_t) 2*n_embd_enc, bb.b.embd.size());
        t.assert_equal((size_t) n_embd_enc, bb.b.tokens[1].embd_off);
        t.assert_equal(6.0f, bb.b.embd[n_embd_enc]);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal("ubatch uses the encoder stride", 6.0f, ub.embd[n_embd_enc]);
    });
}

static void test_mtp_embd_width(testing & t) {
    t.test("mtp_keeps_n_embd_inp_and_takes_state_at_n_embd_out", [&](testing & t) {
        llama_hparams hparams = {};
        hparams.n_embd             = 64;
        hparams.n_deepstack_layers = 2;   // makes n_embd_inp() = 64 + 64*2 = 192
        hparams.n_embd_out_impl    = 96;  // makes n_embd_out() = 96

        t.assert_equal("default context uses n_embd_inp (deepstack-aware)",
                (size_t) 192, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_DEFAULT, LLM_ARCH_LLAMA, hparams));

        t.assert_equal("MTP context keeps n_embd_inp for the token embeddings",
                (size_t) 192, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_MTP, LLM_ARCH_LLAMA, hparams));

        t.assert_equal("MTP context takes the target hidden state at n_embd_out",
                (size_t) 96, llama_batch_ext_select_n_embd_state(LLAMA_CONTEXT_TYPE_MTP, hparams));

        t.assert_equal("default context takes no state",
                (size_t) 0, llama_batch_ext_select_n_embd_state(LLAMA_CONTEXT_TYPE_DEFAULT, hparams));
    });

    t.test("mtp_state_falls_back_to_n_embd_when_no_override", [&](testing & t) {
        llama_hparams hparams = {};
        hparams.n_embd = 64; // no deepstack, no n_embd_out_impl override

        t.assert_equal((size_t) 64, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_MTP, LLM_ARCH_LLAMA, hparams));
        t.assert_equal((size_t) 64, llama_batch_ext_select_n_embd_state(LLAMA_CONTEXT_TYPE_MTP, hparams));
    });

    t.test("dflash_uses_n_embd_inp_enc", [&](testing & t) {
        llama_hparams hparams = {};
        hparams.n_embd              = 64;
        hparams.n_embd_inp_enc_impl = 128; // makes n_embd_inp_enc() = 128
        hparams.n_embd_out_impl     = 96;  // makes n_embd_out() = 96

        t.assert_equal("DFlash uses the encoder input width",
                (size_t) 128, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_DEFAULT, LLM_ARCH_DFLASH, hparams));

        t.assert_equal("other archs ignore n_embd_inp_enc",
                (size_t) 64, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_DEFAULT, LLM_ARCH_LLAMA, hparams));

        t.assert_equal("MTP context does not change the DFlash input width",
                (size_t) 128, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_MTP, LLM_ARCH_DFLASH, hparams));
    });
}

static void test_state_rows(testing & t) {
    llama_vocab vocab;

    t.test("set_embd_state_row_validation", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        const int32_t idx = bb.add_tok(5, 0, 0, true);

        t.assert_true("negative idx rejected", !llama_batch_ext_set_embd_state_row(&bb.b, -1, 0));
        t.assert_true("oob idx rejected",      !llama_batch_ext_set_embd_state_row(&bb.b,  1, 0));
        t.assert_true("negative row rejected", !llama_batch_ext_set_embd_state_row(&bb.b, idx, -1));
        t.assert_true("valid row accepted",     llama_batch_ext_set_embd_state_row(&bb.b, idx, 7));
        t.assert_true("double set rejected",   !llama_batch_ext_set_embd_state_row(&bb.b, idx, 8));
        t.assert_equal(7, bb.b.tokens[idx].state_row);
    });

    t.test("set_embd_state_out_row_validation", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        const int32_t idx = bb.add_tok(5, 0, 0, true);

        t.assert_true("negative idx rejected", !llama_batch_ext_set_embd_state_out_row(&bb.b, -1, 0));
        t.assert_true("oob idx rejected",      !llama_batch_ext_set_embd_state_out_row(&bb.b,  1, 0));
        t.assert_true("negative row rejected", !llama_batch_ext_set_embd_state_out_row(&bb.b, idx, -1));
        t.assert_true("valid row accepted",     llama_batch_ext_set_embd_state_out_row(&bb.b, idx, 42));
        t.assert_true("double set rejected",   !llama_batch_ext_set_embd_state_out_row(&bb.b, idx, 43));
        t.assert_equal(42, bb.b.tokens[idx].state_out_row);

        // state_row and state_out_row can coexist on the same entry (draft self-feed)
        t.assert_true("state_row allowed alongside state_out_row", llama_batch_ext_set_embd_state_row(&bb.b, idx, 12));
        llama_batch_allocr ba(1);
        t.assert_true("init accepts both state_row and state_out_row", ba.init(bb.b, vocab, false));
    });

    t.test("rejects_mixed_presence", [&](testing & t) {
        llama_batch_allocr ba(1);

        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            const int32_t i0 = bb.add_tok(1, 0, 0, false);
            bb.add_tok(2, 1, 0, true);
            t.assert_true(llama_batch_ext_set_embd_state_out_row(&bb.b, i0, 5));
            t.assert_true("first set, second unset", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            bb.add_tok(1, 0, 0, false);
            const int32_t i1 = bb.add_tok(2, 1, 0, true);
            t.assert_true(llama_batch_ext_set_embd_state_out_row(&bb.b, i1, 5));
            t.assert_true("first unset, second set", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            const int32_t i0 = bb.add_tok(1, 0, 0, false);
            bb.add_tok(2, 1, 0, true);
            t.assert_true(llama_batch_ext_set_embd_state_row(&bb.b, i0, 3));
            t.assert_true("state_row first set, second unset", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            bb.add_tok(1, 0, 0, false);
            const int32_t i1 = bb.add_tok(2, 1, 0, true);
            t.assert_true(llama_batch_ext_set_embd_state_row(&bb.b, i1, 3));
            t.assert_true("state_row first unset, second set", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            const int32_t i0 = bb.add_tok(1, 0, 0, true);
            t.assert_true(llama_batch_ext_set_embd_state_row(&bb.b, i0, 3));
            bb.b.tokens[i0].has_state = true;
            t.assert_true("state embedding and state_row rejected", !ba.init(bb.b, vocab, false));
        }
    });

    t.test("propagates_across_split_simple", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        for (int i = 0; i < 5; ++i) {
            const int32_t idx = bb.add_tok(10 + i, i, 0, i == 1 || i == 4);
            t.assert_true(llama_batch_ext_set_embd_state_row(&bb.b, idx, 10 + i));
            t.assert_true(llama_batch_ext_set_embd_state_out_row(&bb.b, idx, 100 + i));
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        auto check_split = [&]() {
            llama_ubatch ub0 = ba.split_simple(2);
            t.assert_equal(2u, ub0.n_tokens);
            t.assert_true(ub0.data != nullptr);
            t.assert_equal((size_t) 2, ub0.data->embd_state_row.size());
            t.assert_equal((size_t) 2, ub0.data->embd_state_out_row.size());
            t.assert_equal(10,  ub0.data->embd_state_row[0]);
            t.assert_equal(11,  ub0.data->embd_state_row[1]);
            t.assert_equal(100, ub0.data->embd_state_out_row[0]);
            t.assert_equal(101, ub0.data->embd_state_out_row[1]);

            llama_ubatch ub1 = ba.split_simple(2);
            t.assert_equal(2u, ub1.n_tokens);
            t.assert_true(ub1.data != nullptr);
            t.assert_equal((size_t) 2, ub1.data->embd_state_row.size());
            t.assert_equal((size_t) 2, ub1.data->embd_state_out_row.size());
            t.assert_equal(12,  ub1.data->embd_state_row[0]);
            t.assert_equal(13,  ub1.data->embd_state_row[1]);
            t.assert_equal(102, ub1.data->embd_state_out_row[0]);
            t.assert_equal(103, ub1.data->embd_state_out_row[1]);

            llama_ubatch ub2 = ba.split_simple(2);
            t.assert_equal(1u, ub2.n_tokens);
            t.assert_true(ub2.data != nullptr);
            t.assert_equal((size_t) 1, ub2.data->embd_state_row.size());
            t.assert_equal((size_t) 1, ub2.data->embd_state_out_row.size());
            t.assert_equal(14,  ub2.data->embd_state_row[0]);
            t.assert_equal(104, ub2.data->embd_state_out_row[0]);

            t.assert_equal(0u, ba.split_simple(2).n_tokens);
        };

        check_split();
        ba.split_reset();
        check_split();
    });

    t.test("propagates_across_split_seq_and_equal", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        const llama_seq_id seqs[5] = { 0, 1, 0, 1, 0 };
        const llama_pos    poss[5] = { 0, 0, 1, 1, 2 };
        const int32_t      in_r[5] = { 10, 20, 11, 21, 12 };
        const int32_t      out_r[5] = { 200, 300, 201, 301, 202 };

        for (int i = 0; i < 5; ++i) {
            const int32_t idx = bb.add_tok(10 + i, poss[i], seqs[i], i >= 3);
            t.assert_true(llama_batch_ext_set_embd_state_row(&bb.b, idx, in_r[i]));
            t.assert_true(llama_batch_ext_set_embd_state_out_row(&bb.b, idx, out_r[i]));
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // split_seq regroups interleaved tokens by sequence
        {
            llama_ubatch u0 = ba.split_seq(8);
            t.assert_equal(3u, u0.n_tokens);
            t.assert_equal(0, u0.seq_id[0][0]);
            t.assert_equal((size_t) 3, u0.data->embd_state_row.size());
            t.assert_equal((size_t) 3, u0.data->embd_state_out_row.size());
            t.assert_equal(10,  u0.data->embd_state_row[0]);
            t.assert_equal(11,  u0.data->embd_state_row[1]);
            t.assert_equal(12,  u0.data->embd_state_row[2]);
            t.assert_equal(200, u0.data->embd_state_out_row[0]);
            t.assert_equal(201, u0.data->embd_state_out_row[1]);
            t.assert_equal(202, u0.data->embd_state_out_row[2]);

            llama_ubatch u1 = ba.split_seq(8);
            t.assert_equal(2u, u1.n_tokens);
            t.assert_equal(1, u1.seq_id[0][0]);
            t.assert_equal((size_t) 2, u1.data->embd_state_row.size());
            t.assert_equal((size_t) 2, u1.data->embd_state_out_row.size());
            t.assert_equal(20,  u1.data->embd_state_row[0]);
            t.assert_equal(21,  u1.data->embd_state_row[1]);
            t.assert_equal(300, u1.data->embd_state_out_row[0]);
            t.assert_equal(301, u1.data->embd_state_out_row[1]);

            t.assert_equal(0u, ba.split_seq(8).n_tokens);
        }

        // split_equal packs [seq 0 (2), seq 1 (2)] then [seq 0 (1)]
        ba.split_reset();
        {
            llama_ubatch u0 = ba.split_equal(8, false, 0);
            t.assert_equal(4u, u0.n_tokens);
            const int32_t exp_in0[4]  = { 10, 11, 20, 21 };
            const int32_t exp_out0[4] = { 200, 201, 300, 301 };
            for (int i = 0; i < 4; ++i) {
                t.assert_equal(exp_in0[i],  u0.data->embd_state_row[i]);
                t.assert_equal(exp_out0[i], u0.data->embd_state_out_row[i]);
            }

            llama_ubatch u1 = ba.split_equal(8, false, 0);
            t.assert_equal(1u, u1.n_tokens);
            t.assert_equal(12,  u1.data->embd_state_row[0]);
            t.assert_equal(202, u1.data->embd_state_out_row[0]);

            t.assert_equal(0u, ba.split_equal(8, false, 0).n_tokens);
        }
    });

    t.test("empty_when_unset_and_cleared_on_reuse", [&](testing & t) {
        llama_batch_allocr ba(1);

        // state_row only -> embd_state_out_row stays empty
        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            const int32_t idx = bb.add_tok(1, 0, 0, true);
            t.assert_true(llama_batch_ext_set_embd_state_row(&bb.b, idx, 9));
            t.assert_true(ba.init(bb.b, vocab, false));

            llama_ubatch ub = ba.split_simple(1);
            t.assert_equal((size_t) 1, ub.data->embd_state_row.size());
            t.assert_equal(9, ub.data->embd_state_row[0]);
            t.assert_true(ub.data->embd_state_out_row.empty());
        }

        // state_out_row only -> previous state_row_vec is cleared
        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            const int32_t idx = bb.add_tok(2, 0, 0, true);
            t.assert_true(llama_batch_ext_set_embd_state_out_row(&bb.b, idx, 15));
            t.assert_true(ba.init(bb.b, vocab, false));

            llama_ubatch ub = ba.split_simple(1);
            t.assert_true(ub.data->embd_state_row.empty());
            t.assert_equal((size_t) 1, ub.data->embd_state_out_row.size());
            t.assert_equal(15, ub.data->embd_state_out_row[0]);
        }

        // plain batch -> both vectors are empty
        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            bb.add_tok(3, 0, 0, true);
            t.assert_true(ba.init(bb.b, vocab, false));

            llama_ubatch ub = ba.split_simple(1);
            t.assert_true(ub.data->embd_state_row.empty());
            t.assert_true(ub.data->embd_state_out_row.empty());
        }
    });

    t.test("reuse_after_failed_init_and_bounds", [&](testing & t) {
        llama_batch_allocr ba(1);
        const int32_t int_min = std::numeric_limits<int32_t>::min();
        const int32_t int_max = std::numeric_limits<int32_t>::max();

        // INT32_MIN rejected, INT32_MAX accepted and propagated
        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            const int32_t idx = bb.add_tok(1, 0, 0, true);
            t.assert_true("INT32_MIN rejected", !llama_batch_ext_set_embd_state_out_row(&bb.b, idx, int_min));
            t.assert_true("INT32_MAX accepted",  llama_batch_ext_set_embd_state_out_row(&bb.b, idx, int_max));
            t.assert_true(ba.init(bb.b, vocab, false));

            llama_ubatch ub = ba.split_simple(1);
            t.assert_equal((size_t) 1, ub.data->embd_state_out_row.size());
            t.assert_equal(int_max, ub.data->embd_state_out_row[0]);
        }

        // failed init on mixed state_out_row leaves allocator reusable for plain batch
        {
            batch_builder bb_bad(2, nullptr, 4, 1, /*n_vocab*/ 100);
            const int32_t i0 = bb_bad.add_tok(2, 0, 0, false);
            bb_bad.add_tok(3, 1, 0, true);
            t.assert_true(llama_batch_ext_set_embd_state_out_row(&bb_bad.b, i0, 5));
            t.assert_true(!ba.init(bb_bad.b, vocab, false));

            batch_builder bb_ok(2, nullptr, 4, 1, /*n_vocab*/ 100);
            bb_ok.add_tok(4, 0, 0, true);
            t.assert_true(ba.init(bb_ok.b, vocab, false));

            llama_ubatch ub = ba.split_simple(1);
            t.assert_true(ub.data->embd_state_row.empty());
            t.assert_true(ub.data->embd_state_out_row.empty());
        }
    });
}

struct tmp_file_guard {
    std::string path;

    ~tmp_file_guard() {
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
};

static bool write_tiny_cpu_gguf(const std::string & path, uint32_t n_vocab, uint32_t n_ctx_train) {
    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.architecture", "llama");
    gguf_set_val_u32(gguf.get(), "general.file_type", 0u);
    gguf_set_val_u32(gguf.get(), "llama.vocab_size", n_vocab);
    gguf_set_val_u32(gguf.get(), "llama.context_length", n_ctx_train);
    gguf_set_val_u32(gguf.get(), "llama.embedding_length", 4u);
    gguf_set_val_u32(gguf.get(), "llama.feed_forward_length", 8u);
    gguf_set_val_u32(gguf.get(), "llama.block_count", 1u);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count", 1u);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count_kv", 1u);
    gguf_set_val_f32(gguf.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "none");

    // 12 F32 tensors aligned to 32 bytes plus tensor overhead
    const size_t ctx_mem = 64u * ggml_tensor_overhead() + 128u * 1024u;
    ggml_context_ptr wctx(ggml_init({ ctx_mem, nullptr, false }));
    if (!wctx) {
        return false;
    }

    auto make_w = [&](const char * name, int64_t ne0, int64_t ne1, bool is_norm) {
        ggml_tensor * w = (ne1 > 0)
                ? ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, ne0, ne1)
                : ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, ne0);
        ggml_set_name(w, name);
        float * data = ggml_get_data_f32(w);
        const int64_t n = ggml_nelements(w);
        size_t seed = 0;
        for (const char * p = name; *p; ++p) {
            seed = seed * 131u + (unsigned char) *p;
        }
        // non-harmonic frequencies prevent identical logits across vocab rows so top-k ranking is unambiguous
        for (int64_t i = 0; i < n; ++i) {
            data[i] = is_norm ? 1.0f : (0.23f * std::sin((float) (seed % 89u + (size_t) i + 1u) * 0.43f) + 0.07f * std::cos((float) (i + 3) * 0.19f));
        }
        gguf_add_tensor(gguf.get(), w);
    };

    make_w("token_embd.weight",         4, n_vocab, false);
    make_w("output_norm.weight",        4,       0, true);
    make_w("output.weight",             4, n_vocab, false);
    make_w("blk.0.attn_norm.weight",    4,       0, true);
    make_w("blk.0.attn_q.weight",       4,       4, false);
    make_w("blk.0.attn_k.weight",       4,       4, false);
    make_w("blk.0.attn_v.weight",       4,       4, false);
    make_w("blk.0.attn_output.weight",  4,       4, false);
    make_w("blk.0.ffn_norm.weight",     4,       0, true);
    make_w("blk.0.ffn_gate.weight",     4,       8, false);
    make_w("blk.0.ffn_down.weight",     8,       4, false);
    make_w("blk.0.ffn_up.weight",       4,       8, false);

    return gguf_write_to_file(gguf.get(), path.c_str(), false);
}

struct topk_case_entry {
    llama_token  tok;
    llama_pos    pos;
    llama_seq_id seq_id;
    bool         output;
};

static void verify_batch_topk_parity(
        testing & t,
        const std::string & label,
        llama_model * model,
        uint32_t n_vocab,
        uint32_t top_k,
        uint32_t n_ctx,
        uint32_t n_batch,
        uint32_t n_ubatch,
        uint32_t n_seq_max,
        bool kv_unified,
        const std::vector<topk_case_entry> & entries) {
    // Declare sampler chains before ctx_smp so chains outlive llama_context
    std::vector<llama_sampler_ptr> chains;
    std::vector<llama_sampler_seq_config> configs;
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(chain, llama_sampler_init_top_k((int32_t) top_k));
        chains.emplace_back(chain);
        configs.push_back({ (llama_seq_id) s, chain });
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = n_batch;
    cparams.n_ubatch        = n_ubatch;
    cparams.n_seq_max       = n_seq_max;
    cparams.kv_unified      = kv_unified;
    cparams.n_threads       = 1;
    cparams.n_threads_batch = 1;

    llama_context_ptr ctx_ref(llama_init_from_model(model, cparams));
    cparams.samplers   = configs.data();
    cparams.n_samplers = configs.size();
    llama_context_ptr ctx_smp(llama_init_from_model(model, cparams));
    t.assert_true(label + ": contexts created", ctx_ref != nullptr && ctx_smp != nullptr);

    auto run_entries = [&](llama_context * ctx) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
        for (const auto & e : entries) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), e.seq_id, e.tok);
            t.assert_true(label + ": add_token succeeded", idx >= 0);
            t.assert_true(label + ": set_pos succeeded", llama_batch_ext_set_pos(batch.get(), idx, &e.pos));
            t.assert_true(label + ": set_output_logits succeeded", llama_batch_ext_set_output_logits(batch.get(), idx, e.output));
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    };

    t.assert_equal(label + ": reference decode ok", 0, run_entries(ctx_ref.get()));
    t.assert_equal(label + ": sampled decode ok", 0, run_entries(ctx_smp.get()));

    for (size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].output) {
            t.assert_true(label + ": non-output sampled logits null",
                    llama_get_sampled_logits_ith(ctx_smp.get(), (int32_t) i) == nullptr);
            t.assert_equal(label + ": non-output sampled logits count", 0u,
                    llama_get_sampled_logits_count_ith(ctx_smp.get(), (int32_t) i));
            t.assert_equal(label + ": non-output sampled cands count", 0u,
                    llama_get_sampled_candidates_count_ith(ctx_smp.get(), (int32_t) i));
            continue;
        }

        const float * ref_logits = llama_get_logits_ith(ctx_ref.get(), (int32_t) i);
        t.assert_true(label + ": ref logits non-null", ref_logits != nullptr);

        std::vector<std::pair<float, llama_token>> expected;
        expected.reserve(n_vocab);
        for (uint32_t v = 0; v < n_vocab; ++v) {
            expected.emplace_back(ref_logits[v], (llama_token) v);
        }
        auto cmp_desc = [](const std::pair<float, llama_token> & a, const std::pair<float, llama_token> & b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        };
        std::sort(expected.begin(), expected.end(), cmp_desc);
        t.assert_true(label + ": strict gap at top-k boundary", expected[top_k - 1].first > expected[top_k].first + 1e-6f);
        expected.resize(top_k);

        const uint32_t got_l_cnt = llama_get_sampled_logits_count_ith(ctx_smp.get(), (int32_t) i);
        const uint32_t got_c_cnt = llama_get_sampled_candidates_count_ith(ctx_smp.get(), (int32_t) i);
        const float * got_logits = llama_get_sampled_logits_ith(ctx_smp.get(), (int32_t) i);
        const llama_token * got_cands = llama_get_sampled_candidates_ith(ctx_smp.get(), (int32_t) i);

        t.assert_equal(label + ": sampled logits count", top_k, got_l_cnt);
        t.assert_equal(label + ": sampled candidates count", top_k, got_c_cnt);
        t.assert_true(label + ": sampled pointers non-null", got_logits != nullptr && got_cands != nullptr);

        // ggml CPU top-k swaps elements [0] and [1], so sort returned top-k pairs before elementwise comparison
        std::vector<std::pair<float, llama_token>> got;
        got.reserve(got_l_cnt);
        for (uint32_t j = 0; j < got_l_cnt; ++j) {
            got.emplace_back(got_logits[j], got_cands[j]);
        }
        std::sort(got.begin(), got.end(), cmp_desc);

        for (uint32_t j = 0; j < top_k; ++j) {
            t.assert_equal(label + ": top-k candidate mismatch", expected[j].second, got[j].second);
            t.assert_true(label + ": top-k logit mismatch", std::fabs(expected[j].first - got[j].first) <= 1e-5f);
        }
    }

    t.assert_true(label + ": out-of-range sampled logits null",
            llama_get_sampled_logits_ith(ctx_smp.get(), (int32_t) entries.size()) == nullptr);
    t.assert_equal(label + ": out-of-range sampled logits count", 0u,
            llama_get_sampled_logits_count_ith(ctx_smp.get(), (int32_t) entries.size()));
    t.assert_equal(label + ": out-of-range sampled cands count", 0u,
            llama_get_sampled_candidates_count_ith(ctx_smp.get(), (int32_t) entries.size()));
}

static void test_batch_topk_dma_and_reorder(testing & t) {
    constexpr uint32_t n_vocab = 32;
    constexpr uint32_t top_k   = 8;

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    tmp_file_guard tmp{ "/tmp/test_batch_alloc_topk_" + std::to_string(stamp) + ".gguf" };
    t.assert_true("write tiny CPU gguf", write_tiny_cpu_gguf(tmp.path, n_vocab, 512));

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu_dev, nullptr };
    mparams.devices = cpu_dev ? devs : devs + 1;

    llama_model_ptr model(llama_model_load_from_file(tmp.path.c_str(), mparams));
    t.assert_true("load tiny CPU gguf", model != nullptr);

    // 1. Single-ubatch coalesced stride DMA for n_outputs = 1, 3, 8 (including non-output tokens in batch)
    verify_batch_topk_parity(t, "single_ubatch_out1", model.get(), n_vocab, top_k, 256, 16, 16, 1, true, {
        { 1, 0, 0, true },
    });
    verify_batch_topk_parity(t, "single_ubatch_out3_sparse", model.get(), n_vocab, top_k, 256, 16, 16, 1, true, {
        { 1, 0, 0, false },
        { 2, 1, 0, true },
        { 3, 2, 0, false },
        { 4, 3, 0, true },
        { 5, 4, 0, true },
    });
    verify_batch_topk_parity(t, "single_ubatch_out8", model.get(), n_vocab, top_k, 256, 16, 16, 1, true, {
        {  1, 0, 0, true }, {  2, 1, 0, true }, {  3, 2, 0, true }, {  4, 3, 0, true },
        {  5, 4, 0, true }, {  6, 5, 0, true }, {  7, 6, 0, true }, {  8, 7, 0, true },
    });

    // 2. Interleaved seq 0 / seq 1 with kv_unified=false triggers output_reorder()
    verify_batch_topk_parity(t, "interleaved_output_reorder_full", model.get(), n_vocab, top_k, 512, 16, 16, 2, false, {
        {  1, 0, 0, true }, {  2, 0, 1, true },
        {  3, 1, 0, true }, {  4, 1, 1, true },
        {  5, 2, 0, true }, {  6, 2, 1, true },
    });
    verify_batch_topk_parity(t, "interleaved_output_reorder_sparse", model.get(), n_vocab, top_k, 512, 16, 16, 2, false, {
        {  1, 0, 0, true }, {  2, 0, 1, true },
        {  3, 1, 0, false }, {  4, 1, 1, true },
        {  5, 2, 0, true }, {  6, 2, 1, false },
    });

    // 3. Multi-ubatch fallback: n_ubatch = 2 with n_outputs = 4 > n_ubatch (single-seq and interleaved)
    verify_batch_topk_parity(t, "multi_ubatch_fallback_seq0", model.get(), n_vocab, top_k, 256, 8, 2, 1, true, {
        { 10, 0, 0, true },
        { 11, 1, 0, true },
        { 12, 2, 0, true },
        { 13, 3, 0, true },
    });
    verify_batch_topk_parity(t, "multi_ubatch_fallback_interleaved", model.get(), n_vocab, top_k, 512, 8, 2, 2, false, {
        { 14, 0, 0, true }, { 15, 0, 1, true },
        { 16, 1, 0, true }, { 17, 1, 1, true },
    });
}

static void test_tree_anc_mask(testing & t) {
    llama_vocab vocab;

    t.test("validation", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        const int32_t idx = bb.add_tok(5, 0, 0, true);

        t.assert_true("negative idx rejected", !llama_batch_ext_set_tree_anc_mask(&bb.b, -1, 0x0001u));
        t.assert_true("oob idx rejected",      !llama_batch_ext_set_tree_anc_mask(&bb.b,  1, 0x0001u));
        t.assert_true("valid mask accepted",    llama_batch_ext_set_tree_anc_mask(&bb.b, idx, 0x0005u));
        t.assert_true("double set rejected",   !llama_batch_ext_set_tree_anc_mask(&bb.b, idx, 0x0007u));
        t.assert_true(bb.b.tokens[idx].has_tree_anc_mask);
        t.assert_equal((uint16_t) 0x0005u, bb.b.tokens[idx].tree_anc_mask);
    });

    t.test("rejects_mixed_presence", [&](testing & t) {
        llama_batch_allocr ba(1);

        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            const int32_t i0 = bb.add_tok(1, 0, 0, true);
            bb.add_tok(2, 1, 0, true);
            t.assert_true(llama_batch_ext_set_tree_anc_mask(&bb.b, i0, 0x0001u));
            t.assert_true("first set, second unset", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
            bb.add_tok(1, 0, 0, true);
            const int32_t i1 = bb.add_tok(2, 1, 0, true);
            t.assert_true(llama_batch_ext_set_tree_anc_mask(&bb.b, i1, 0x0003u));
            t.assert_true("first unset, second set", !ba.init(bb.b, vocab, false));
        }
    });

    t.test("propagates_across_split_simple", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        const uint16_t masks[5] = { 0x0001u, 0x0003u, 0x0005u, 0x000Bu, 0x0015u };
        const llama_pos poss[5] = { 10, 11, 11, 12, 12 };
        for (int i = 0; i < 5; ++i) {
            const int32_t idx = bb.add_tok(20 + i, poss[i], 0, true);
            t.assert_true(llama_batch_ext_set_tree_anc_mask(&bb.b, idx, masks[i]));
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        auto check_split = [&]() {
            llama_ubatch ub0 = ba.split_simple(2);
            t.assert_equal(2u, ub0.n_tokens);
            t.assert_true(ub0.data != nullptr);
            t.assert_equal((size_t) 2, ub0.data->tree_anc_mask.size());
            t.assert_equal((uint16_t) 0x0001u, ub0.data->tree_anc_mask[0]);
            t.assert_equal((uint16_t) 0x0003u, ub0.data->tree_anc_mask[1]);

            llama_ubatch ub1 = ba.split_simple(2);
            t.assert_equal(2u, ub1.n_tokens);
            t.assert_true(ub1.data != nullptr);
            t.assert_equal((size_t) 2, ub1.data->tree_anc_mask.size());
            t.assert_equal((uint16_t) 0x0005u, ub1.data->tree_anc_mask[0]);
            t.assert_equal((uint16_t) 0x000Bu, ub1.data->tree_anc_mask[1]);

            llama_ubatch ub2 = ba.split_simple(2);
            t.assert_equal(1u, ub2.n_tokens);
            t.assert_true(ub2.data != nullptr);
            t.assert_equal((size_t) 1, ub2.data->tree_anc_mask.size());
            t.assert_equal((uint16_t) 0x0015u, ub2.data->tree_anc_mask[0]);

            t.assert_equal(0u, ba.split_simple(2).n_tokens);
        };

        check_split();
        ba.split_reset();
        check_split();

        batch_builder bb_plain(2, nullptr, 4, 1, /*n_vocab*/ 100);
        bb_plain.add_tok(1, 0, 0, true);
        llama_batch_allocr ba_plain(1);
        t.assert_true(ba_plain.init(bb_plain.b, vocab, false));
        llama_ubatch ub_plain = ba_plain.split_simple(2);
        t.assert_true(ub_plain.data != nullptr && ub_plain.data->tree_anc_mask.empty());
    });
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (!t.verbose) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    llama_backend_init();

    t.test("init",           test_init);
    t.test("content_types",  test_content_types);
    t.test("mixed",          test_mixed);
    t.test("compat",         test_compat);
    t.test("split",          test_split);
    t.test("keep_tail",      test_keep_tail);
    t.test("mrope",          test_mrope);
    t.test("mtp_embd_width", test_mtp_embd_width);
    t.test("state_rows",     test_state_rows);
    t.test("tree_anc_mask",  test_tree_anc_mask);
    t.test("batch_topk_dma_and_reorder", test_batch_topk_dma_and_reorder);

    const int res = t.summary();
    llama_backend_free();
    return res;
}
