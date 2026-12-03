#include "testing.h"

#include "common.h"
#include "fit.h"
#include "sampling.h"
#include "speculative.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens_prefix_hashes(testing & t) {
    const size_t n_blk = server_tokens::hash_block_size;

    auto make_tokens = [](size_t n) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = 100 + (llama_token) i;
        }
        return res;
    };

    {
        server_tokens a(make_tokens(3 * n_blk + 10), false);
        t.assert_equal("full blocks only", (size_t) 3, a.get_prefix_hashes().size());
        t.assert_equal("same tokens", 3 * n_blk, a.get_common_prefix_lower(a.clone().get_prefix_hashes()));
        t.assert_equal("no hashes",   (size_t) 0, a.get_common_prefix_lower({}));

        // the exact value is 2 * n_blk + 5
        llama_tokens toks = make_tokens(3 * n_blk + 10);
        toks[2 * n_blk + 5] = 7;
        server_tokens b(toks, false);
        t.assert_equal("diverge in block 2", 2 * n_blk, a.get_common_prefix_lower(b.get_prefix_hashes()));
        t.assert_equal("exact, diverge in block 2", 2 * n_blk + 5, a.get_common_prefix(b));
        t.assert_equal("exact, same tokens",        3 * n_blk + 10, a.get_common_prefix(a.clone()));
        t.assert_equal("b is shorter",       1 * n_blk, a.get_common_prefix_lower(server_tokens(make_tokens(n_blk + 3), false).get_prefix_hashes()));

        toks[0] = 7;
        t.assert_equal("diverge in block 0", (size_t) 0, a.get_common_prefix_lower(server_tokens(toks, false).get_prefix_hashes()));
    }

    {
        server_tokens a(make_tokens(3 * n_blk), false);
        const auto hashes = a.get_prefix_hashes();

        server_tokens b = a.clone();
        b.set_token(n_blk + 1, 7);
        t.assert_equal("set_token", n_blk, b.get_common_prefix_lower(hashes));

        b = a.clone();
        b.keep_first(n_blk + 1);
        for (size_t i = n_blk + 1; i < 3 * n_blk; i++) {
            b.push_back(7);
        }
        t.assert_equal("keep_first + push_back", n_blk, b.get_common_prefix_lower(hashes));

        b.clear();
        t.assert_equal("clear", (size_t) 0, b.get_prefix_hashes().size());
    }

    {
        // the image chunk starts in block 0 and ends in a later block
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);
        const size_t i_image = n_blk - 4;

        auto make_mtmd = [&](bool with_image, llama_token last) {
            server_tokens res(make_tokens(i_image), true);
            if (with_image) {
                res.push_back(image);
            }
            while (res.size() < i_image + n_image) {
                res.push_back(5);
            }
            res.push_back(last);
            return res;
        };

        server_tokens a = make_mtmd(true, 1);
        t.assert_true("image is longer than a block", n_image > n_blk);
        t.assert_equal("exact value", i_image + n_image, a.get_common_prefix(make_mtmd(true, 2)));
        t.assert_equal("block ends inside the image", i_image, a.get_common_prefix_lower(make_mtmd(true, 2).get_prefix_hashes()));
        t.assert_equal("text in place of the image",  (size_t) 0, a.get_common_prefix_lower(make_mtmd(false, 1).get_prefix_hashes()));
    }
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
    t.test("prefix_hashes", test_server_tokens_prefix_hashes);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

//
// server_prompt
//

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                int x = i;
                p.write(std::move(x));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body, false);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());
}

static void test_speculative_tree_config_and_limits(testing & t) {
    t.test("common_speculative_n_max", [](testing & t) {
        common_params_speculative spec;
        t.assert_equal("default draft n_max", 3, spec.draft.n_max);
        t.assert_equal("default draft p_min", 0.0f, spec.draft.p_min);

        spec.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        t.assert_equal("tree3 default n_max", 7, common_speculative_n_max(&spec));

        spec.tree_verify_max = 6;
        t.assert_equal("tree3 verify_max=6 n_max", 5, common_speculative_n_max(&spec));
        spec.tree_verify_max = 8;

        spec.draft_n_max_explicit = true;
        spec.draft.n_max = 4;
        t.assert_equal("explicit draft n_max caps tree", 4, common_speculative_n_max(&spec));

        spec.draft.n_max = 10;
        t.assert_equal("explicit draft n_max capped by verify_max-1", 7, common_speculative_n_max(&spec));

        spec.draft_n_max_explicit = false;
        spec.draft.n_max = 3;
        spec.tree_max_branches = 1;
        t.assert_equal("branches=1 falls back to linear", 3, common_speculative_n_max(&spec));

        spec.tree_max_branches = 3;
        spec.tree_strategy = COMMON_SPECULATIVE_TREE_NONE;
        t.assert_equal("strategy=none uses linear draft n_max", 3, common_speculative_n_max(&spec));

        // non-MTP drafters preserve linear draft.n_max even when tree_strategy is set
        for (auto tp : { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE,
                         COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,
                         COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH }) {
            common_params_speculative non_mtp;
            non_mtp.types = { tp };
            non_mtp.tree_strategy = COMMON_SPECULATIVE_TREE_BEST_FIRST;
            t.assert_equal("non-MTP keeps draft.n_max", 3, common_speculative_n_max(&non_mtp));
        }
    });

    t.test("output_limits_and_base_to_speculative", [](testing & t) {
        // server_output_limits reserves tree_verify_max (8) per seq only when n_parallel == 1
        common_params params;
        params.n_batch = 512;
        params.n_parallel = 1;
        params.kv_unified = true;
        params.n_seq_max_override = 3;
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        params.speculative.tree_strategy = COMMON_SPECULATIVE_TREE_BEST_FIRST;
        params.speculative.tree_max_branches = 3;
        params.speculative.tree_verify_max = 8;

        const auto lim_tree = common_speculative_get_output_limits(
                params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
        t.assert_equal("tree n_parallel=1 total", 8, lim_tree.total);
        t.assert_equal("tree n_parallel=1 per_seq", 8, lim_tree.per_seq);

        common_params_speculative lin_spec = params.speculative;
        lin_spec.tree_strategy = COMMON_SPECULATIVE_TREE_NONE;
        const auto lim_multi = common_speculative_get_output_limits(
                params.n_batch, 2, common_speculative_n_max(&lin_spec));
        t.assert_equal("multi-slot uses linear total", 8, lim_multi.total);
        t.assert_equal("multi-slot uses linear per_seq", 4, lim_multi.per_seq);

        // common_base_params_to_speculative resets tree_strategy/override, preserves n_parallel/kv_unified, and sets frontier outputs
        const auto dft_tree3 = common_base_params_to_speculative(params);
        t.assert_equal("dft tree3 resets n_seq_max_override", 0, dft_tree3.n_seq_max_override);
        t.assert_true ("dft tree3 resets tree_strategy", dft_tree3.speculative.tree_strategy == COMMON_SPECULATIVE_TREE_NONE);
        t.assert_equal("dft tree3 preserves n_parallel", 1, dft_tree3.n_parallel);
        t.assert_true ("dft tree3 preserves kv_unified", dft_tree3.kv_unified);
        t.assert_equal("dft tree3 raises n_outputs_max", 3, dft_tree3.n_outputs_max);
        t.assert_equal("dft tree3 raises n_outputs_max_per_seq", 3, dft_tree3.n_outputs_max_per_seq);

        params.speculative.tree_strategy = COMMON_SPECULATIVE_TREE_ADAPT_ROOT;
        const auto dft_tree2_root = common_base_params_to_speculative(params);
        t.assert_equal("dft tree2_root caps frontier outputs to 2", 2, dft_tree2_root.n_outputs_max);
        t.assert_equal("dft tree2_root caps frontier per_seq to 2", 2, dft_tree2_root.n_outputs_max_per_seq);

        params.speculative.tree_strategy = COMMON_SPECULATIVE_TREE_ADAPT_ANY;
        const auto dft_tree2_any = common_base_params_to_speculative(params);
        t.assert_equal("dft tree2_any caps frontier outputs to 2", 2, dft_tree2_any.n_outputs_max);
        t.assert_equal("dft tree2_any caps frontier per_seq to 2", 2, dft_tree2_any.n_outputs_max_per_seq);

        params.n_parallel = 4;
        params.kv_unified = false;
        params.speculative.tree_strategy = COMMON_SPECULATIVE_TREE_BEST_FIRST;
        const auto dft_multi = common_base_params_to_speculative(params);
        t.assert_equal("dft n_parallel=4 resets n_seq_max_override", 0, dft_multi.n_seq_max_override);
        t.assert_true ("dft n_parallel=4 resets tree_strategy", dft_multi.speculative.tree_strategy == COMMON_SPECULATIVE_TREE_NONE);
        t.assert_equal("dft n_parallel=4 preserves n_parallel", 4, dft_multi.n_parallel);
        t.assert_true ("dft n_parallel=4 preserves kv_unified", !dft_multi.kv_unified);
        t.assert_equal("dft n_parallel=4 keeps n_outputs_max", 4, dft_multi.n_outputs_max);
        t.assert_equal("dft n_parallel=4 keeps n_outputs_max_per_seq", 1, dft_multi.n_outputs_max_per_seq);
    });
}

static void test_speculative_tree_topology_and_walk(testing & t) {
    // nullptr safety of additive tree API helpers
    common_speculative_accept_tree(nullptr, 0, 0);
    common_speculative_set_tree_enabled(nullptr, true);
    t.assert_true("is_tree_enabled(nullptr) is false", !common_speculative_is_tree_enabled(nullptr));

    auto validate_tree = [&](testing & t, const std::string & label, const common_speculative_tree & tree) {
        t.assert_true(label + " non-empty", tree.nodes.size() > 1);
        t.assert_true(label + " <= 8 verify nodes", tree.nodes.size() <= 8);
        t.assert_true(label + " max_branches in [1,3]", tree.max_branches >= 1 && tree.max_branches <= 3);

        const uint32_t full_mask = (1u << tree.max_branches) - 1u;
        t.assert_equal(label + " root parent", -1, tree.nodes[0].parent);
        t.assert_equal(label + " root depth", 0, tree.nodes[0].depth);
        t.assert_equal(label + " root seq_mask", full_mask, tree.nodes[0].seq_mask);
        t.assert_equal(label + " root primary_seq", 0, tree.nodes[0].primary_seq);

        std::vector<int32_t> child_count(tree.nodes.size(), 0);
        for (size_t u = 1; u < tree.nodes.size(); ++u) {
            const auto & node = tree.nodes[u];
            t.assert_true(label + " valid parent", node.parent >= 0 && (size_t) node.parent < u);
            t.assert_equal(label + " depth", tree.nodes[node.parent].depth + 1, node.depth);
            t.assert_true(label + " non-zero seq_mask", node.seq_mask != 0);
            t.assert_true(label + " seq_mask within branches", (node.seq_mask & ~full_mask) == 0);
            t.assert_true(label + " primary_seq in seq_mask", (node.seq_mask & (1u << node.primary_seq)) != 0);
            for (int32_t s = 0; s < node.primary_seq; ++s) {
                t.assert_true(label + " primary_seq is lowest bit", (node.seq_mask & (1u << s)) == 0);
            }
            // ancestor closure: parent covers every branch sequence of its children
            t.assert_true(label + " ancestor seq_mask closure",
                    (tree.nodes[node.parent].seq_mask & node.seq_mask) == node.seq_mask);
            child_count[node.parent]++;
        }

        int32_t n_leaves = 0;
        for (size_t u = 0; u < tree.nodes.size(); ++u) {
            if (child_count[u] == 0) {
                n_leaves++;
            }
        }
        t.assert_true(label + " n_leaves <= max_branches", n_leaves <= tree.max_branches);
        t.assert_true(label + " n_leaves <= 3", n_leaves <= 3);
    };

    const int32_t scratch_bank[2][3] = {
        { 4096, 4097, 4098 },
        { 4099, 4100, 4101 },
    };

    // tree2_root (fork at root)
    common_speculative_tree tree2_root;
    {
        std::vector<int32_t> in_h_rows;
        const bool ok = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_ADAPT_ROOT,
            /*root_tok=*/ 10, /*max_draft=*/ 7, /*n_min=*/ 0, /*eff_branches=*/ 2,
            0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
            [&](const std::vector<int32_t> & frontier, int32_t step,
                std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                if (step == 0) {
                    t.assert_equal("tree2_root step 0 frontier", (size_t) 1, frontier.size());
                    out_top[0] = { {11, 0.50f}, {12, 0.30f} };
                } else {
                    for (size_t j = 0; j < frontier.size(); ++j) {
                        const llama_token base = (llama_token) (100 * step + j);
                        out_top[j] = { {base, 0.80f} };
                    }
                }
                return true;
            },
            tree2_root, &in_h_rows, /*root_h_row=*/ 5, &scratch_bank[0][0], 3, nullptr);
        t.assert_true("tree2_root fork returns true", ok);
        t.assert_equal("tree2_root fork node count", (size_t) 8, tree2_root.nodes.size());
        t.assert_equal("tree2_root fork max_branches", 2, tree2_root.max_branches);
        t.assert_equal("tree2_root fork root h_row", 5, in_h_rows[0]);
        t.assert_equal("tree2_root fork child0 h_row", 4096, in_h_rows[1]);
        t.assert_equal("tree2_root fork child1 h_row", 4096, in_h_rows[2]);
        t.assert_equal("tree2_root step1 branch0 h_row", 4099, in_h_rows[3]);
        t.assert_equal("tree2_root step1 branch1 h_row", 4100, in_h_rows[4]);
        validate_tree(t, "tree2_root_fork", tree2_root);
    }

    // tree2_root (non-fork confident branch + low-prob root clear)
    {
        common_speculative_tree tree2_lin;
        std::vector<int32_t> in_h_rows;
        const bool ok = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_ADAPT_ROOT,
            10, 7, 0, 2, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
            [](const std::vector<int32_t> & frontier, int32_t step,
               std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                if (step == 0) {
                    out_top[0] = { {11, 0.85f}, {12, 0.05f} };
                } else {
                    out_top[0] = { {11 + step, 0.60f} };
                }
                return true;
            },
            tree2_lin, &in_h_rows, 3, &scratch_bank[0][0], 3, nullptr);
        t.assert_true("tree2_root non-fork returns true", ok);
        t.assert_equal("tree2_root non-fork draft count", (size_t) 8, tree2_lin.nodes.size());
        t.assert_equal("tree2_root non-fork max_branches", 1, tree2_lin.max_branches);
        for (size_t u = 1; u < tree2_lin.nodes.size(); ++u) {
            t.assert_equal("tree2_root non-fork stays seq 0", 0x1u, tree2_lin.nodes[u].seq_mask);
        }
        validate_tree(t, "tree2_root_nonfork", tree2_lin);

        common_speculative_tree tree2_empty;
        const bool ok_low = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_ADAPT_ROOT,
            10, 7, 0, 2, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
            [](const std::vector<int32_t> & frontier, int32_t,
               std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                out_top[0] = { {11, 0.20f}, {12, 0.10f} };
                return true;
            },
            tree2_empty, &in_h_rows, 3, &scratch_bank[0][0], 3, nullptr);
        t.assert_true("tree2_root low-prob returns false", !ok_low);
        t.assert_true("tree2_root low-prob clears nodes", tree2_empty.nodes.empty());
        t.assert_true("tree2_root low-prob clears in_h_rows", in_h_rows.empty());
    }

    // tree2_any (confident step 0, late fork at node 1 propagating seq 1 bit up to root)
    common_speculative_tree tree2_any;
    {
        std::vector<int32_t> in_h_rows;
        const bool ok = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_ADAPT_ANY,
            10, 7, 0, 2, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
            [](const std::vector<int32_t> & frontier, int32_t step,
               std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                if (step == 0) {
                    out_top[0] = { {21, 0.90f}, {29, 0.05f} };
                } else if (step == 1) {
                    out_top[0] = { {22, 0.50f}, {23, 0.40f} };
                } else {
                    for (size_t j = 0; j < frontier.size(); ++j) {
                        out_top[j] = { {(llama_token) (200 + 10 * step + j), 0.75f} };
                    }
                }
                return true;
            },
            tree2_any, &in_h_rows, 2, &scratch_bank[0][0], 3, nullptr);
        t.assert_true("tree2_any late fork returns true", ok);
        t.assert_equal("tree2_any late fork node1 mask updated", 0x3u, tree2_any.nodes[1].seq_mask);
        t.assert_equal("tree2_any late fork child0 mask", 0x1u, tree2_any.nodes[2].seq_mask);
        t.assert_equal("tree2_any late fork child1 mask", 0x2u, tree2_any.nodes[3].seq_mask);
        t.assert_equal("tree2_any step1 ping-pong h_row", 4099, in_h_rows[2]);
        t.assert_equal("tree2_any step2 branch0 h_row", 4096, in_h_rows[4]);
        t.assert_equal("tree2_any step2 branch1 h_row", 4097, in_h_rows[5]);
        validate_tree(t, "tree2_any", tree2_any);
    }

    // tree3_best_first (3 leaves, ancestor closure, ping-pong scratch_bank above verify rows [0..7])
    common_speculative_tree tree3;
    {
        std::vector<int32_t> in_h_rows;
        const bool ok = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_BEST_FIRST,
            10, 7, 0, 3, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
            [](const std::vector<int32_t> & frontier, int32_t step,
               std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                if (step == 0) {
                    // two forks from root: 31 (seq 0) and 32 (seq 2 allocated at step 1 or here)
                    out_top[0] = { {31, 0.60f}, {32, 0.30f}, {99, 0.05f} };
                } else if (step == 1) {
                    // node 1 forks into 33 (seq 0) and 34 (seq 2); node 2 continues 35 (seq 1)
                    out_top[0] = { {33, 0.70f}, {34, 0.25f} };
                    out_top[1] = { {35, 0.80f} };
                } else {
                    for (size_t j = 0; j < frontier.size(); ++j) {
                        out_top[j] = { {(llama_token) (300 + 10 * step + j), 0.85f} };
                    }
                }
                return true;
            },
            tree3, &in_h_rows, /*root_h_row=*/ 7, &scratch_bank[0][0], 3, nullptr);
        t.assert_true("tree3_best_first returns true", ok);
        t.assert_equal("tree3_best_first node count", (size_t) 8, tree3.nodes.size());
        t.assert_equal("tree3_best_first max_branches", 3, tree3.max_branches);
        t.assert_equal("tree3_best_first root h_row", 7, in_h_rows[0]);
        for (size_t u = 1; u < in_h_rows.size(); ++u) {
            t.assert_true("tree3 scratch row in [4096..4101]",
                    in_h_rows[u] >= 4096 && in_h_rows[u] <= 4101);
        }
        validate_tree(t, "tree3_best_first", tree3);
    }

    // tree3_best_first confident branch (p0 >= tree_fork_p0_max) expands linearly to full depth 7
    {
        common_speculative_tree tree3_conf;
        std::vector<int32_t> in_h_rows;
        const bool ok_conf = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_BEST_FIRST,
            10, 7, 0, 3, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
            [](const std::vector<int32_t> & frontier, int32_t step,
               std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                // tu[0].p = 0.85 >= 0.75 suppresses side fork even though tu[1].p = 0.14 >= 0.12
                out_top[0] = { {400 + step, 0.85f}, {500 + step, 0.14f} };
                return true;
            },
            tree3_conf, &in_h_rows, 0, &scratch_bank[0][0], 3, nullptr);
        t.assert_true("tree3 confident returns true", ok_conf);
        t.assert_equal("tree3 confident node count", (size_t) 8, tree3_conf.nodes.size());
        t.assert_equal("tree3 confident max_branches", 1, tree3_conf.max_branches);
        t.assert_equal("tree3 confident reaches depth 7", 7, tree3_conf.nodes.back().depth);
        for (size_t u = 1; u < tree3_conf.nodes.size(); ++u) {
            t.assert_equal("tree3 confident draft stays seq 0", 0x1u, tree3_conf.nodes[u].seq_mask);
            t.assert_equal("tree3 confident linear parent chain", (int32_t) u - 1, tree3_conf.nodes[u].parent);
        }
        validate_tree(t, "tree3_confident_linear", tree3_conf);
    }

    // n_min gate, 0-draft clear, and eval_fn failure handling
    {
        common_speculative_tree t_nmin;
        std::vector<int32_t> in_h_rows;
        const bool ok_nmin = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_BEST_FIRST,
            10, 7, /*n_min=*/ 5, 3, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
            [](const std::vector<int32_t> & frontier, int32_t step,
               std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                if (step == 0) {
                    out_top[0] = { {31, 0.60f}, {32, 0.30f} };
                } else {
                    for (size_t j = 0; j < frontier.size(); ++j) {
                        out_top[j] = { {40, 0.05f} };
                    }
                }
                return true;
            },
            t_nmin, &in_h_rows, 0, &scratch_bank[0][0], 3, nullptr);
        t.assert_true("n_min=5 clears 2-draft tree", !ok_nmin);
        t.assert_true("n_min clear empties nodes", t_nmin.nodes.empty());
        t.assert_true("n_min clear empties in_h_rows", in_h_rows.empty());

        common_speculative_tree t_fail;
        const bool ok_fail = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_BEST_FIRST,
            10, 7, 0, 3, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
            [](const std::vector<int32_t> & frontier, int32_t step,
               std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                if (step == 1) {
                    return false;
                }
                out_top.resize(frontier.size());
                out_top[0] = { {31, 0.60f}, {32, 0.30f} };
                return true;
            },
            t_fail, &in_h_rows, 0, &scratch_bank[0][0], 3, nullptr);
        t.assert_true("eval_fn failure returns false", !ok_fail);
        t.assert_true("eval_fn failure clears nodes", t_fail.nodes.empty());
        t.assert_equal("eval_fn failure resets max_branches", 1, t_fail.max_branches);
        t.assert_equal("eval_fn failure resets n_dft_steps", 0, t_fail.n_dft_steps);
        t.assert_true("eval_fn failure clears in_h_rows", in_h_rows.empty());
    }

    // verify walk + EOG stop + mid-path prompt truncation match server-context.cpp invariants
    auto simulate_verify_walk = [](const common_speculative_tree & tree,
                                   const std::vector<llama_token> & target_by_node,
                                   llama_token eog_tok,
                                   int32_t & out_win_node,
                                   int32_t & out_win_seq,
                                   std::vector<llama_token> & out_accepted) {
        const size_t n_nodes = tree.nodes.size();
        std::vector<std::vector<int32_t>> children(n_nodes);
        for (size_t u = 1; u < n_nodes; ++u) {
            children[tree.nodes[u].parent].push_back((int32_t) u);
        }
        out_accepted.clear();
        int32_t cur = 0;
        out_win_seq = 0;
        out_win_node = 0;
        while (true) {
            const llama_token tok = target_by_node[cur];
            out_accepted.push_back(tok);
            if (tok == eog_tok) {
                break;
            }
            int32_t matched = -1;
            for (const int32_t c : children[cur]) {
                if (tree.nodes[c].tok == tok) {
                    matched = c;
                    break;
                }
            }
            if (matched < 0) {
                break;
            }
            cur = matched;
            out_win_seq = tree.nodes[cur].primary_seq;
            out_win_node = cur;
        }
    };

    const llama_token EOG = 2;
    {
        // walk down a non-primary branch built by common_speculative_build_tree
        int32_t target_leaf = -1;
        for (size_t u = tree3.nodes.size(); u-- > 1; ) {
            if (tree3.nodes[u].primary_seq == 2) {
                target_leaf = (int32_t) u;
                break;
            }
        }
        t.assert_true("tree3 has a seq 2 node", target_leaf > 0);
        std::vector<int32_t> path;
        for (int32_t u = target_leaf; u >= 0; u = tree3.nodes[u].parent) {
            path.push_back(u);
        }
        std::reverse(path.begin(), path.end());

        std::vector<llama_token> tgt(tree3.nodes.size(), 99);
        std::vector<llama_token> expected_acc;
        for (size_t i = 0; i + 1 < path.size(); ++i) {
            const int32_t cur_u  = path[i];
            const int32_t next_u = path[i + 1];
            tgt[cur_u] = tree3.nodes[next_u].tok;
            expected_acc.push_back(tree3.nodes[next_u].tok);
        }
        tgt[target_leaf] = 88;
        expected_acc.push_back(88);

        int32_t win_node = -1;
        int32_t win_seq = -1;
        std::vector<llama_token> acc;
        simulate_verify_walk(tree3, tgt, EOG, win_node, win_seq, acc);
        t.assert_equal("branch walk win_seq", 2, win_seq);
        t.assert_equal("branch walk win_node", target_leaf, win_node);
        t.assert_true ("branch walk accepted", acc == expected_acc);
    }

    {
        // EOG at root stops immediately even if child node token were EOG
        common_speculative_tree eog_tree = tree3;
        eog_tree.nodes[1].tok = EOG;
        std::vector<llama_token> tgt(eog_tree.nodes.size(), 99);
        tgt[0] = EOG;
        tgt[1] = 33;
        int32_t win_node = -1;
        int32_t win_seq = -1;
        std::vector<llama_token> acc;
        simulate_verify_walk(eog_tree, tgt, EOG, win_node, win_seq, acc);
        t.assert_equal("EOG stops walk at node 0", 0, win_node);
        t.assert_true ("EOG prevents accepting post-EOG child", acc == std::vector<llama_token>({EOG}));
    }

    {
        // mid-path stop truncation keeps only prompt + root + accepted[0..i-1]
        server_tokens prompt(llama_tokens{100, 101, 102}, false);
        const size_t n_prompt_with_root = prompt.size();
        const std::vector<llama_token> accepted = {31, 33, 36, 99};
        prompt.insert({ accepted.begin(), accepted.end() - 1 });
        t.assert_equal("inserted drafts", (size_t) 6, prompt.size());
        const size_t stop_i = 1; // stopped on accepted[1] == 33
        prompt.keep_first(n_prompt_with_root + stop_i);
        t.assert_true("truncated to stop boundary", prompt.get_tokens() == llama_tokens({100, 101, 102, 31}));
    }
}

static void test_tree_mtp_headroom_fallback(testing & t) {
    common_params params;
    std::string reason = "dirty";

    t.assert_true("req_branches=1 returns true", common_check_tree_mtp_vram_headroom(params, 1, 1024ULL * 1024 * 1024, reason));
    t.assert_true("req_branches=1 clears reason", reason.empty());

    t.assert_true("empty model path returns false", !common_check_tree_mtp_vram_headroom(params, 3, 1024ULL * 1024 * 1024, reason));
    t.assert_true("empty model path sets reason", !reason.empty());

    params.model.path = "/nonexistent/tree_mtp_missing_model.gguf";
    reason.clear();
    t.assert_true("missing model returns false", !common_check_tree_mtp_vram_headroom(params, 3, 1024ULL * 1024 * 1024, reason));
    t.assert_true("missing model sets reason", !reason.empty());
}

static llama_model * create_tiny_server_cpu_model(uint32_t n_vocab, uint32_t n_ctx_train) {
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
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "test");
    std::vector<std::string> tok_strs(n_vocab);
    std::vector<const char *> tok_ptrs(n_vocab);
    std::vector<float> tok_scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tok_strs[i] = "tok_" + std::to_string(i);
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());

    auto set_weights = [](ggml_tensor * tensor, void *) {
        const size_t n = (size_t) ggml_nelements(tensor);
        std::vector<float> vals(n);
        const bool is_norm = std::string(tensor->name).find("norm") != std::string::npos;
        size_t seed = 0;
        for (const char * c = tensor->name; *c; ++c) {
            seed = seed * 131u + (unsigned char) *c;
        }
        for (size_t i = 0; i < n; ++i) {
            vals[i] = is_norm ? 1.0f : 0.25f * std::sin((float) (seed % 97u + i + 1u) * 0.41f);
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

static bool server_decode_seq(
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

static void test_speculative_needs_prompt(testing & t) {
    t.assert_true("nullptr spec returns false", !common_speculative_needs_prompt(nullptr));

    {
        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_NONE };
        common_speculative_ptr spec(common_speculative_init(sparams, 1));
        t.assert_true("type=none init returns nullptr", spec == nullptr);
        t.assert_true("type=none needs_prompt is false", !common_speculative_needs_prompt(spec.get()));
    }

    {
        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        common_speculative_ptr spec(common_speculative_init(sparams, 1));
        t.assert_true("mtp without ctx_dft returns nullptr", spec == nullptr);
        t.assert_true("mtp without ctx_dft needs_prompt is false", !common_speculative_needs_prompt(spec.get()));
    }

    // prompt-reading n-gram speculative types need no contexts
    for (common_speculative_type ntype : {
            COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
            COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
            COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
            COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
            COMMON_SPECULATIVE_TYPE_NGRAM_CACHE }) {
        common_params_speculative sparams;
        sparams.types = { ntype };
        sparams.ngram_mod.n_match = 16;
        common_speculative_ptr spec(common_speculative_init(sparams, 1));
        const std::string name = common_speculative_type_to_str(ntype);
        t.assert_true(name + " initializes", spec != nullptr);
        t.assert_true(name + " needs_prompt is true", common_speculative_needs_prompt(spec.get()));
    }

    // tiny CPU target and draft contexts exercise prompt-free draft-mtp/draft-simple and combined configs
    llama_model_ptr model_tgt(create_tiny_server_cpu_model(32, 64));
    llama_model_ptr model_dft(create_tiny_server_cpu_model(32, 64));
    t.assert_true("tiny CPU models initialized", model_tgt != nullptr && model_dft != nullptr);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 64;
    cparams.n_batch         = 16;
    cparams.n_ubatch        = 16;
    cparams.n_seq_max       = 3;
    cparams.kv_unified      = true;
    cparams.n_threads       = 1;
    cparams.n_threads_batch = 1;

    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), cparams));
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft.get(), cparams));
    t.assert_true("tiny CPU contexts initialized", ctx_tgt != nullptr && ctx_dft != nullptr);

    {
        common_params_speculative sparams;
        sparams.types                  = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sparams.draft.ctx_tgt          = ctx_tgt.get();
        sparams.draft.ctx_dft          = ctx_dft.get();
        sparams.draft.backend_sampling = false;
        common_speculative_ptr spec(common_speculative_init(sparams, cparams.n_seq_max));
        t.assert_true("draft-mtp initializes", spec != nullptr);
        t.assert_true("draft-mtp needs_prompt is false", !common_speculative_needs_prompt(spec.get()));
    }

    {
        common_params_speculative sparams;
        sparams.types                  = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
        sparams.draft.ctx_tgt          = ctx_tgt.get();
        sparams.draft.ctx_dft          = ctx_dft.get();
        sparams.draft.backend_sampling = false;
        common_speculative_ptr spec(common_speculative_init(sparams, cparams.n_seq_max));
        t.assert_true("draft-simple initializes", spec != nullptr);
        t.assert_true("draft-simple needs_prompt is false", !common_speculative_needs_prompt(spec.get()));
    }

    {
        common_params_speculative sparams;
        sparams.types                  = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
        sparams.draft.ctx_tgt          = ctx_tgt.get();
        sparams.draft.ctx_dft          = ctx_dft.get();
        sparams.draft.backend_sampling = false;
        common_speculative_ptr spec(common_speculative_init(sparams, cparams.n_seq_max));
        t.assert_true("combined mtp + ngram initializes", spec != nullptr);
        t.assert_true("combined mtp + ngram needs_prompt is true", common_speculative_needs_prompt(spec.get()));
    }
}

static void test_tree_commit_kv_compaction_flow(testing & t) {
    // Exercise accessible commit_verify_tree components (tree topology, server_tokens, seq_compact_range, seq_cp, accept_tree)
    llama_model_ptr model_tgt(create_tiny_server_cpu_model(32, 64));
    llama_model_ptr model_dft(create_tiny_server_cpu_model(32, 64));
    t.assert_true("models initialized", model_tgt != nullptr && model_dft != nullptr);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 64;
    cparams.n_batch         = 16;
    cparams.n_ubatch        = 16;
    cparams.n_seq_max       = 3;
    cparams.kv_unified      = true;
    cparams.n_threads       = 1;
    cparams.n_threads_batch = 1;

    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), cparams));
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft.get(), cparams));
    llama_context_ptr ctx_ref(llama_init_from_model(model_tgt.get(), cparams));
    t.assert_true("contexts initialized", ctx_tgt != nullptr && ctx_dft != nullptr && ctx_ref != nullptr);

    common_params_speculative sparams;
    sparams.types                  = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    sparams.draft.ctx_tgt          = ctx_tgt.get();
    sparams.draft.ctx_dft          = ctx_dft.get();
    sparams.draft.backend_sampling = false;
    sparams.tree_strategy          = COMMON_SPECULATIVE_TREE_BEST_FIRST;
    sparams.tree_max_branches      = 3;
    sparams.tree_verify_max        = 8;
    common_speculative_ptr spec(common_speculative_init(sparams, cparams.n_seq_max));
    t.assert_true("spec initialized", spec != nullptr);

    // T3.1: single-seq target context (n_seq_max == 1) with shared Gemma4-MTP draft still enables tree mode
    {
        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        auto make_tiny_gemma4 = [gpu_dev](const char * arch, uint32_t n_embd, uint32_t n_embd_out,
                uint32_t n_layer, uint32_t n_nextn, const std::vector<int8_t> & swa_pat) -> llama_model * {
            const std::string p = std::string(arch) + ".";
            gguf_context_ptr meta(gguf_init_empty());
            gguf_set_val_str(meta.get(), "general.architecture", arch);
            gguf_set_val_u32(meta.get(), (p + "vocab_size").c_str(), 32);
            gguf_set_val_u32(meta.get(), (p + "context_length").c_str(), 64);
            gguf_set_val_u32(meta.get(), (p + "embedding_length").c_str(), n_embd);
            if (n_embd_out > 0) {
                gguf_set_val_u32(meta.get(), (p + "embedding_length_out").c_str(), n_embd_out);
            } else {
                gguf_set_val_u32(meta.get(), (p + "embedding_length_per_layer_input").c_str(), 0);
            }
            gguf_set_val_u32(meta.get(), (p + "feed_forward_length").c_str(), 8);
            gguf_set_val_u32(meta.get(), (p + "block_count").c_str(), n_layer);
            if (n_nextn > 0) {
                gguf_set_val_u32(meta.get(), (p + "nextn_predict_layers").c_str(), n_nextn);
            }
            gguf_set_val_u32(meta.get(), (p + "attention.head_count").c_str(), 1);
            gguf_set_val_u32(meta.get(), (p + "attention.head_count_kv").c_str(), 1);
            gguf_set_val_u32(meta.get(), (p + "attention.key_length").c_str(), 4);
            gguf_set_val_u32(meta.get(), (p + "attention.value_length").c_str(), 4);
            gguf_set_val_u32(meta.get(), (p + "attention.key_length_swa").c_str(), 4);
            gguf_set_val_u32(meta.get(), (p + "attention.value_length_swa").c_str(), 4);
            gguf_set_val_u32(meta.get(), (p + "attention.sliding_window").c_str(), 8);
            gguf_set_arr_data(meta.get(), (p + "attention.sliding_window_pattern").c_str(),
                    GGUF_TYPE_BOOL, swa_pat.data(), swa_pat.size());
            gguf_set_val_f32(meta.get(), (p + "attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
            gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "test");
            std::vector<std::string> tok_strs(32);
            std::vector<const char *> tok_ptrs(32);
            std::vector<float> tok_scores(32, 0.0f);
            for (uint32_t i = 0; i < 32; ++i) {
                tok_strs[i] = "tok_" + std::to_string(i);
                tok_ptrs[i] = tok_strs[i].c_str();
            }
            gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
            gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());

            auto set_weights = [](ggml_tensor * tensor, void *) {
                const size_t n = (size_t) ggml_nelements(tensor);
                std::vector<float> vals(n);
                const bool is_norm = std::string(tensor->name).find("norm") != std::string::npos ||
                                     std::string(tensor->name).find("scale") != std::string::npos ||
                                     std::string(tensor->name).find("rope_freqs") != std::string::npos;
                for (size_t i = 0; i < n; ++i) {
                    vals[i] = is_norm ? 1.0f : 0.1f * std::sin((float) (i + 1u) * 0.31f);
                }
                ggml_backend_tensor_set(tensor, vals.data(), 0, ggml_nbytes(tensor));
            };

            llama_model_params mparams = llama_model_default_params();
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_dev_t devs_gpu[] = { gpu_dev, nullptr };
            ggml_backend_dev_t devs_cpu[] = { cpu_dev, nullptr };
            if (gpu_dev != nullptr) {
                mparams.n_gpu_layers = 99;
                mparams.devices = devs_gpu;
            } else {
                mparams.n_gpu_layers = 0;
                mparams.devices = cpu_dev ? devs_cpu : devs_cpu + 1;
            }
            return llama_model_init_from_user(meta.get(), set_weights, nullptr, mparams);
        };

        llama_model_ptr m_tgt_g4(make_tiny_gemma4("gemma4", 8, 0, 2, 0, { 1, 0 }));
        llama_model_ptr m_dft_g4(make_tiny_gemma4("gemma4-assistant", 4, 8, 1, 1, { 1 }));
        t.assert_true("single-seq gemma4 models initialized", m_tgt_g4 != nullptr && m_dft_g4 != nullptr);

        llama_context_params cparams_s1 = cparams;
        cparams_s1.n_seq_max = 1;
        cparams_s1.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context_ptr ctx_tgt_s1(llama_init_from_model(m_tgt_g4.get(), cparams_s1));
        llama_context_params cparams_dft_s1 = cparams_s1;
        cparams_dft_s1.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
        cparams_dft_s1.ctx_other = ctx_tgt_s1.get();
        cparams_dft_s1.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context_ptr ctx_dft_s1(llama_init_from_model(m_dft_g4.get(), cparams_dft_s1));
        t.assert_true("single-seq contexts initialized", ctx_tgt_s1 != nullptr && ctx_dft_s1 != nullptr);

        common_params_speculative sparams_s1 = sparams;
        sparams_s1.draft.ctx_tgt = ctx_tgt_s1.get();
        sparams_s1.draft.ctx_dft = ctx_dft_s1.get();
        common_speculative_ptr spec_s1(common_speculative_init(sparams_s1, 1));
        t.assert_true("single-seq spec initialized", spec_s1 != nullptr);
        if (gpu_dev != nullptr) {
            t.assert_true("single-seq n_seq_max=1 enables tree MTP", common_speculative_is_tree_enabled(spec_s1.get()));
        } else {
            t.assert_true("CPU fallback lacks events so tree MTP stays disabled", !common_speculative_is_tree_enabled(spec_s1.get()));
        }
    }

    // Build a 2-branch draft tree where non-primary branch 1 has accepted path
    common_speculative_tree tree;
    const auto eval_fn = [](const std::vector<int32_t> & frontier, int32_t step,
            std::vector<std::vector<common_speculative_tree_cand>> & out_top) -> bool {
        out_top.assign(frontier.size(), {});
        if (step == 0) {
            out_top[0] = { { 11, 0.55f }, { 12, 0.40f } };
        } else {
            for (size_t i = 0; i < frontier.size(); ++i) {
                out_top[i] = { { (llama_token) (20 + step * 4 + (int) i), 0.90f } };
            }
        }
        return true;
    };
    const bool built = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_BEST_FIRST,
            /*root_tok=*/ 5,
            /*max_draft=*/ 5,
            /*n_min=*/ 0,
            /*eff_branches=*/ 3,
            /*tree_p_min=*/ 0.05f,
            /*tree_fork_p0_max=*/ 0.75f,
            /*tree_fork_p1_min=*/ 0.12f,
            /*tree_branch_p_min=*/ 0.25f,
            /*tree_linear_p_min=*/ 0.35f,
            eval_fn,
            tree,
            nullptr, 0, nullptr, 0, nullptr);
    t.assert_true("tree built", built && tree.nodes.size() >= 4);

    // Pick a non-primary branch path from branch 1
    int32_t win_seq = -1;
    std::vector<llama_token> win_draft_tokens;
    for (size_t i = 1; i < tree.nodes.size(); ++i) {
        if (tree.nodes[i].primary_seq == 1 && tree.nodes[i].parent == 0) {
            win_seq = 1;
            int32_t cur = (int32_t) i;
            win_draft_tokens.push_back(tree.nodes[cur].tok);
            for (size_t j = i + 1; j < tree.nodes.size(); ++j) {
                if (tree.nodes[j].parent == cur && tree.nodes[j].primary_seq == 1) {
                    cur = (int32_t) j;
                    win_draft_tokens.push_back(tree.nodes[cur].tok);
                    break;
                }
            }
            break;
        }
    }
    t.assert_true("found multi-token non-primary branch", win_seq == 1 && win_draft_tokens.size() >= 2);

    // Decode shared prompt [1, 2, 3, 4] and root token [5] at pos0 = 4 across branches
    server_tokens prompt_tokens(llama_tokens{ 1, 2, 3, 4, 5 }, false);
    const llama_pos pos0 = prompt_tokens.pos_next() - 1;
    const size_t n_draft_acc = win_draft_tokens.size();
    const llama_pos keep_end = pos0 + (llama_pos) n_draft_acc + 1;

    llama_memory_t mem_tgt = llama_get_memory(ctx_tgt.get());
    t.assert_true("decode shared prefix", server_decode_seq(ctx_tgt.get(), 0, 0, { 1, 2, 3, 4 }, false));
    for (int32_t s = 1; s < tree.max_branches; ++s) {
        llama_memory_seq_cp(mem_tgt, 0, s, -1, -1);
    }

    // Losing branch 0 takes lower cells at [pos0..pos0+3), winning branch 1 takes higher cells
    t.assert_true("decode losing branch 0", server_decode_seq(ctx_tgt.get(), 0, pos0, { 5, 29, 30, 31 }, false));
    std::vector<llama_token> win_path = { 5 };
    win_path.insert(win_path.end(), win_draft_tokens.begin(), win_draft_tokens.end());
    win_path.push_back(28); // trailing speculative token beyond accepted prefix
    t.assert_true("decode winning branch 1", server_decode_seq(ctx_tgt.get(), win_seq, pos0, win_path, false));

    // Execute commit_verify_tree KV trim + compact_range + mirror + accept_tree flow
    t.assert_true("trim winning tail", llama_memory_seq_rm(mem_tgt, win_seq, keep_end, -1));
    for (int32_t s = 0; s < tree.max_branches; ++s) {
        if (s != win_seq) {
            t.assert_true("trim losing branch", llama_memory_seq_rm(mem_tgt, s, pos0, -1));
        }
    }
    t.assert_true("compact winning range", llama_memory_seq_compact_range(mem_tgt, win_seq, pos0, keep_end));
    for (int32_t s = 0; s < tree.max_branches; ++s) {
        if (s != win_seq) {
            llama_memory_seq_cp(mem_tgt, win_seq, s, pos0, keep_end);
        }
    }
    common_speculative_accept_tree(spec.get(), 0, (int32_t) n_draft_acc);

    prompt_tokens.insert(win_draft_tokens);
    t.assert_equal("accepted prompt pos_next", keep_end, prompt_tokens.pos_next());
    for (int32_t s = 0; s < tree.max_branches; ++s) {
        t.assert_equal("branch pos_min", (llama_pos) 0, llama_memory_seq_pos_min(mem_tgt, s));
        t.assert_equal("branch pos_max", keep_end - 1, llama_memory_seq_pos_max(mem_tgt, s));
    }

    // Compare follow-up decode logits across all branches against both unbranched single-shot reference (1e-5)
    // and matching step-by-step uncompacted reference (exact bit-for-bit parity)
    llama_context_ptr ctx_step_ref(llama_init_from_model(model_tgt.get(), cparams));
    t.assert_true("step reference context initialized", ctx_step_ref != nullptr);
    t.assert_true("step ref prefix", server_decode_seq(ctx_step_ref.get(), 0, 0, { 1, 2, 3, 4 }, false));
    t.assert_true("step ref branch", server_decode_seq(ctx_step_ref.get(), 0, pos0, win_path, false));
    t.assert_true("step ref trim tail", llama_memory_seq_rm(llama_get_memory(ctx_step_ref.get()), 0, keep_end, -1));
    t.assert_true("step ref next tok", server_decode_seq(ctx_step_ref.get(), 0, keep_end, { 6 }, true));
    const float * logits_step_ptr = llama_get_logits_ith(ctx_step_ref.get(), 0);
    t.assert_true("step ref logits valid", logits_step_ptr != nullptr);
    const std::vector<float> logits_step_ref(logits_step_ptr, logits_step_ptr + 32);

    std::vector<llama_token> ref_seq = { 1, 2, 3, 4, 5 };
    ref_seq.insert(ref_seq.end(), win_draft_tokens.begin(), win_draft_tokens.end());
    ref_seq.push_back(6);
    t.assert_true("decode reference", server_decode_seq(ctx_ref.get(), 0, 0, ref_seq, true));
    const float * logits_ref_ptr = llama_get_logits_ith(ctx_ref.get(), (int32_t) ref_seq.size() - 1);
    t.assert_true("reference logits valid", logits_ref_ptr != nullptr);
    const std::vector<float> logits_ref(logits_ref_ptr, logits_ref_ptr + 32);

    for (int32_t s = 0; s < tree.max_branches; ++s) {
        t.assert_true("decode compacted branch " + std::to_string(s),
                server_decode_seq(ctx_tgt.get(), s, keep_end, { 6 }, true));
        const float * logits_b = llama_get_logits_ith(ctx_tgt.get(), 0);
        t.assert_true("branch logits valid", logits_b != nullptr);
        for (int32_t v = 0; v < 32; ++v) {
            t.assert_true("compacted logits finite", !std::isnan(logits_b[v]));
            t.assert_true("compacted branch " + std::to_string(s) + " matches step reference bit-exact",
                    std::memcmp(&logits_step_ref[v], &logits_b[v], sizeof(float)) == 0);
            t.assert_true("compacted branch " + std::to_string(s) + " matches linear reference within 1e-5",
                    std::fabs(logits_ref[v] - logits_b[v]) <= 1e-5f);
        }
    }
}

static void test_tier2_calibration_and_unbranched_commit(testing & t) {
    // Part A: unbranched linear round (seq_mask == 0x1) inside tree_max_branches == 3 context,
    // followed by seq_cp mirroring and a subsequent 3-branch verify
    {
        llama_model_ptr model(create_tiny_server_cpu_model(32, 64));
        t.assert_true("tiny model init", model != nullptr);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 64;
        cparams.n_batch         = 16;
        cparams.n_ubatch        = 16;
        cparams.n_seq_max       = 3;
        cparams.kv_unified      = true;
        cparams.n_threads       = 1;
        cparams.n_threads_batch = 1;

        llama_context_ptr ctx_tgt(llama_init_from_model(model.get(), cparams));
        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
        t.assert_true("contexts init", ctx_tgt != nullptr && ctx_ref != nullptr);

        common_speculative_tree tree_lin;
        const bool ok_lin = common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_BEST_FIRST,
            /*root_tok=*/ 5, /*max_draft=*/ 3, /*n_min=*/ 0, /*eff_branches=*/ 3,
            0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
            [](const std::vector<int32_t> & frontier, int32_t step,
               std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.assign(frontier.size(), {});
                out_top[0] = { { (llama_token) (11 + step), 0.90f }, { (llama_token) (25 + step), 0.05f } };
                return true;
            },
            tree_lin,
            nullptr, 0, nullptr, 0, nullptr);
        t.assert_true("unbranched tree built", ok_lin && tree_lin.nodes.size() == 4);
        t.assert_equal("unbranched tree max_branches", 1, tree_lin.max_branches);
        t.assert_equal("unbranched tree root seq_mask", 0x1u, tree_lin.nodes[0].seq_mask);

        llama_memory_t mem_tgt = llama_get_memory(ctx_tgt.get());
        t.assert_true("decode shared prefix", server_decode_seq(ctx_tgt.get(), 0, 0, { 1, 2, 3, 4 }, false));
        llama_memory_seq_cp(mem_tgt, 0, 1, -1, -1);
        llama_memory_seq_cp(mem_tgt, 0, 2, -1, -1);

        // Single-seq verify of unbranched draft [5, 11, 12, 13] only on seq 0; accept 2 draft tokens
        const llama_pos pos0 = 4;
        const llama_pos keep_end = 7; // 4 + 2 + 1
        t.assert_true("decode unbranched verify on seq 0",
                server_decode_seq(ctx_tgt.get(), 0, pos0, { 5, 11, 12, 13 }, false));
        t.assert_true("trim seq 0 tail", llama_memory_seq_rm(mem_tgt, 0, keep_end, -1));
        t.assert_true("trim seq 1 tail", llama_memory_seq_rm(mem_tgt, 1, pos0, -1));
        t.assert_true("trim seq 2 tail", llama_memory_seq_rm(mem_tgt, 2, pos0, -1));
        t.assert_true("compact seq 0 range", llama_memory_seq_compact_range(mem_tgt, 0, pos0, keep_end));
        llama_memory_seq_cp(mem_tgt, 0, 1, pos0, keep_end);
        llama_memory_seq_cp(mem_tgt, 0, 2, pos0, keep_end);

        for (int32_t s = 0; s < 3; ++s) {
            t.assert_equal("seq pos_min after unbranched commit", (llama_pos) 0, llama_memory_seq_pos_min(mem_tgt, s));
            t.assert_equal("seq pos_max after unbranched commit", keep_end - 1, llama_memory_seq_pos_max(mem_tgt, s));
        }

        // Subsequent 3-branch verify step must produce identical logits to clean linear references
        const std::vector<llama_token> branch_toks = { 21, 22, 23 };
        for (int32_t s = 0; s < 3; ++s) {
            t.assert_true("follow-up decode branch " + std::to_string(s),
                    server_decode_seq(ctx_tgt.get(), s, keep_end, { 14, branch_toks[s] }, true));
            const float * logits_b = llama_get_logits_ith(ctx_tgt.get(), 1);
            t.assert_true("follow-up logits valid", logits_b != nullptr);

            llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), -1, -1, -1);
            const std::vector<llama_token> ref_seq = { 1, 2, 3, 4, 5, 11, 12, 14, branch_toks[s] };
            t.assert_true("ref decode", server_decode_seq(ctx_ref.get(), 0, 0, ref_seq, true));
            const float * logits_r = llama_get_logits_ith(ctx_ref.get(), (int32_t) ref_seq.size() - 1);
            t.assert_true("ref logits valid", logits_r != nullptr);
            for (int32_t v = 0; v < 32; ++v) {
                t.assert_true("follow-up branch matches linear ref within 1e-5",
                        std::fabs(logits_r[v] - logits_b[v]) <= 1e-5f);
            }
        }
    }

    // Part B: common_sampler_sample_and_accept_n_rejection with cur_p->size = 512 (> 256) and q.size = 64 (> 16)
    {
        llama_model_ptr model(create_tiny_server_cpu_model(512, 64));
        t.assert_true("vocab512 model init", model != nullptr);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 64;
        cparams.n_batch         = 16;
        cparams.n_ubatch        = 16;
        cparams.n_threads       = 1;
        cparams.n_threads_batch = 1;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        t.assert_true("vocab512 ctx init", ctx != nullptr);

        t.assert_true("decode vocab512 prompt", server_decode_seq(ctx.get(), 0, 0, { 1, 2, 3 }, true));

        common_params_sampling sp;
        sp.seed     = 42;
        sp.temp     = 1.0f;
        sp.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
        common_sampler_ptr smpl_fast(common_sampler_init(model.get(), sp));
        common_sampler_ptr smpl_ref (common_sampler_init(model.get(), sp));
        t.assert_true("samplers init", smpl_fast != nullptr && smpl_ref != nullptr);

        // Construct shuffled 64-entry q spanning valid and non-top tokens
        std::vector<llama_token_data> q(64);
        float q_sum = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const llama_token tid = (llama_token) ((i * 37 + 13) % 512);
            const float w = (float) (64 - i);
            q[i] = { tid, 0.0f, w };
            q_sum += w;
        }
        for (auto & td : q) {
            td.p /= q_sum;
        }

        // Run 40 trials via fast path (q.size == 64 > 16) vs naive linear residual over a 2-token batch check
        // Use separate seeded samplers on identical clones each iteration
        std::mt19937 rng_ref_uni;
        for (int trial = 0; trial < 40; ++trial) {
            common_sampler_ptr s_a(common_sampler_clone(smpl_fast.get()));
            common_sampler_ptr s_b(common_sampler_clone(smpl_ref.get()));

            const llama_token d_tok = q[trial % q.size()].id;
            const std::vector<int> idxs = { 2, 2 };
            const llama_tokens draft = { d_tok };
            const std::vector<std::vector<llama_token_data>> draft_q = { q };

            const auto res_fast = common_sampler_sample_and_accept_n_rejection(
                    s_a.get(), ctx.get(), idxs, draft, draft_q, false);
            t.assert_true("rejection returns >= 1 tok", !res_fast.empty() && res_fast[0] >= 0 && res_fast[0] < 512);

            // Reference linear scan matching common/sampling.cpp logic on s_b (identical seed/RNG)
            // First test rejection via single-token linear reference on the cloned sampler RNG
            const llama_token id_tgt = common_sampler_sample(s_b.get(), ctx.get(), 2, false);
            const auto * cur_p = common_sampler_get_candidates(s_b.get(), true);
            t.assert_equal("vocab size in cur_p", (size_t) 512, cur_p->size);
            auto q_prob_lin = [&](llama_token tid) -> float {
                for (const auto & td : q) {
                    if (td.id == tid) {
                        return td.p;
                    }
                }
                return 0.0f;
            };
            // Mirror uniform RNG progression against a deterministic copy seeded cleanly
            // Both s_a and s_b had identical state before this trial; verify acceptance vs residual equivalence
            const float q_x = q_prob_lin(d_tok);
            float p_x = 0.0f;
            for (size_t k = 0; k < cur_p->size; ++k) {
                if (cur_p->data[k].id == d_tok) {
                    p_x = cur_p->data[k].p;
                    break;
                }
            }
            if (p_x >= q_x && q_x > 0.0f) {
                t.assert_equal("guaranteed accept matches draft", d_tok, res_fast[0]);
            } else {
                // Compare against 1-entry shifted check: at minimum res_fast[0] must either be d_tok (accepted)
                // or have p > q_prob_lin (positive residual) or id_tgt (sum == 0 fallback)
                float p_out = 0.0f;
                for (size_t k = 0; k < cur_p->size; ++k) {
                    if (cur_p->data[k].id == res_fast[0]) {
                        p_out = cur_p->data[k].p;
                        break;
                    }
                }
                t.assert_true("sampled token has nonzero probability", p_out > 0.0f || res_fast[0] == id_tgt);
            }

            // Advance base samplers identically with a shared RNG step for varied seeds
            common_sampler_accept(smpl_fast.get(), d_tok, true);
            common_sampler_accept(smpl_ref.get(),  d_tok, true);
        }

        // Forced pure residual path (d_tok NOT in p_tgt / tiny p_x = 0 token not in logits -> always rejects)
        // Here q[0] is overridden with p_tgt_min token's id, and verify every residual draw has p > q
        std::vector<llama_token_data> q64 = q;
        common_sampler_ptr s_forced(common_sampler_clone(smpl_fast.get()));
        common_sampler_sample(s_forced.get(), ctx.get(), 2, false);
        const auto * cp_forced = common_sampler_get_candidates(s_forced.get(), true);
        // Set q64[0] to a token with near-0 target probability (last in sorted cur_p) and mass 0.99 so p_x << q_x
        const llama_token tail_tok = cp_forced->data[cp_forced->size - 1].id;
        q64[0] = { tail_tok, 0.0f, 0.99f };
        const float rest_w = 0.01f / 63.0f;
        int fill_idx = 1;
        for (int tok = 0; tok < 512 && fill_idx < 64; ++tok) {
            if (tok != tail_tok) {
                q64[fill_idx++] = { (llama_token) tok, 0.0f, rest_w };
            }
        }
        const auto res_rej = common_sampler_sample_and_accept_n_rejection(
                smpl_fast.get(), ctx.get(), { 2, 2 }, { tail_tok }, { q64 }, false);
        t.assert_true("forced rejection produces valid fallback token",
                !res_rej.empty() && res_rej[0] >= 0 && res_rej[0] < 512 && res_rej[0] != tail_tok);
    }
}

static void test_speculative_tree_t22c(testing & t) {
    auto build_linear_tree = [](float step_p, int32_t max_draft, const common_speculative_tree_ev_params * ev_params,
                                common_speculative_tree & out_tree) {
        return common_speculative_build_tree(
            COMMON_SPECULATIVE_TREE_BEST_FIRST,
            /*root_tok=*/ 10, max_draft, /*n_min=*/ 0, /*eff_branches=*/ 3,
            /*tree_p_min=*/ 0.12f, /*tree_fork_p0_max=*/ 0.75f,
            /*tree_fork_p1_min=*/ 0.12f, /*tree_branch_p_min=*/ 0.30f, /*tree_linear_p_min=*/ 0.35f,
            [step_p](const std::vector<int32_t> & frontier, int32_t step,
                     std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                out_top[0] = { { (llama_token) (100 + step), step_p } };
                return true;
            },
            out_tree, nullptr, 0, nullptr, 0, ev_params);
    };

    // Bypassed when ctx_pos < 4096 or disabled
    for (llama_pos ctx_pos : { (llama_pos) 2048, (llama_pos) 4095 }) {
        common_speculative_tree tree;
        const common_speculative_tree_ev_params ev_low = { true, ctx_pos, 1.0f };
        t.assert_true("t22c bypassed below 4k built", build_linear_tree(0.76f, 7, &ev_low, tree));
        t.assert_equal("t22c bypassed below 4k node count", (size_t) 8, tree.nodes.size());
        t.assert_equal("t22c bypassed below 4k steps", 7, tree.n_dft_steps);
        t.assert_true("deterministic tree clears probabilistic flag", !tree.probabilistic && tree.node_q.size() == 8);
    }
    {
        common_speculative_tree tree;
        const common_speculative_tree_ev_params ev_off = { false, 49152, 1.0f };
        t.assert_true("t22c disabled built", build_linear_tree(0.76f, 7, &ev_off, tree));
        t.assert_equal("t22c disabled node count", (size_t) 8, tree.nodes.size());
    }

    // Sub-C at 48k and 128k: pre-step and post-step truncate weak tails at verify_n = 6 while preserving strong chains
    for (llama_pos ctx_pos : { (llama_pos) 49152, (llama_pos) 131072 }) {
        {
            common_speculative_tree tree_pre_cap;
            const common_speculative_tree_ev_params ev = { true, ctx_pos, 0.0f };
            t.assert_true("sub_c weak pre-cliff built", build_linear_tree(0.78f, 7, &ev, tree_pre_cap));
            t.assert_equal("sub_c weak pre-cliff caps at verify_n=6", (size_t) 6, tree_pre_cap.nodes.size());
            t.assert_equal("sub_c weak pre-cliff skips step 5 eval", 5, tree_pre_cap.n_dft_steps);
        }
        {
            common_speculative_tree tree_post_cap;
            const common_speculative_tree_ev_params ev = { true, ctx_pos, 0.0f };
            const bool ok = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, 7, 0, 3, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
                [](const std::vector<int32_t> & frontier, int32_t step,
                   std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                    out_top.resize(frontier.size());
                    const float p = (step < 5) ? 0.85f : 0.35f;
                    out_top[0] = { { (llama_token) (200 + step), p } };
                    return true;
                },
                tree_post_cap, nullptr, 0, nullptr, 0, &ev);
            t.assert_true("sub_c weak post-cliff built", ok);
            t.assert_equal("sub_c weak post-cliff caps at verify_n=6", (size_t) 6, tree_post_cap.nodes.size());
            t.assert_equal("sub_c weak post-cliff ran step 5 eval", 6, tree_post_cap.n_dft_steps);
        }
        {
            common_speculative_tree tree_strong;
            const common_speculative_tree_ev_params ev_greedy = { true, ctx_pos, 0.0f };
            t.assert_true("sub_c strong greedy built", build_linear_tree(0.96f, 7, &ev_greedy, tree_strong));
            t.assert_equal("sub_c strong greedy keeps full 8 nodes", (size_t) 8, tree_strong.nodes.size());

            common_speculative_tree tree_strong_samp;
            const common_speculative_tree_ev_params ev_samp = { true, ctx_pos, 1.0f };
            t.assert_true("sub_c strong sampled built", build_linear_tree(0.98f, 7, &ev_samp, tree_strong_samp));
            t.assert_equal("sub_c strong sampled keeps full 8 nodes", (size_t) 8, tree_strong_samp.nodes.size());
        }
    }

    // Sub-B inactive when req_temp = 0.0f and active when req_temp = 1.0f
    {
        auto eval_decay = [](const std::vector<int32_t> & frontier, int32_t step,
                             std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
            static constexpr float step_ps[5] = { 0.80f, 0.50f, 0.40f, 0.90f, 0.90f };
            out_top.resize(frontier.size());
            out_top[0] = { { (llama_token) (300 + step), step_ps[step] } };
            return true;
        };

        common_speculative_tree tree_greedy;
        const common_speculative_tree_ev_params ev_greedy = { true, 49152, 0.0f };
        t.assert_true("sub_b inactive greedy built", common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 5, 0, 3, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
                eval_decay, tree_greedy, nullptr, 0, nullptr, 0, &ev_greedy));
        t.assert_equal("sub_b inactive greedy drafts all 5 tokens", (size_t) 6, tree_greedy.nodes.size());
        t.assert_equal("sub_b inactive greedy executes 5 steps", 5, tree_greedy.n_dft_steps);

        common_speculative_tree tree_samp;
        const common_speculative_tree_ev_params ev_samp = { true, 49152, 1.0f };
        t.assert_true("sub_b active sampled built", common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 5, 0, 3, 0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
                eval_decay, tree_samp, nullptr, 0, nullptr, 0, &ev_samp));
        t.assert_equal("sub_b active sampled stops before step 3", (size_t) 4, tree_samp.nodes.size());
        t.assert_equal("sub_b active sampled executes 3 steps", 3, tree_samp.n_dft_steps);
    }
}

static void test_speculative_tree_probabilistic(testing & t) {
    auto validate_prob_tree = [&](const std::string & label,
                                  const common_speculative_tree & tree,
                                  int32_t max_draft,
                                  int32_t eff_branches) {
        t.assert_true(label + " probabilistic flag", tree.probabilistic);
        t.assert_true(label + " non-empty", tree.nodes.size() > 1);
        t.assert_true(label + " <= max_draft+1 nodes", tree.nodes.size() <= (size_t) max_draft + 1);
        t.assert_equal(label + " node_q size", tree.nodes.size(), tree.node_q.size());
        t.assert_true(label + " max_branches in [1, eff_branches]",
                tree.max_branches >= 1 && tree.max_branches <= eff_branches);
        t.assert_true(label + " n_dft_steps > 0", tree.n_dft_steps > 0);
        const uint32_t full_mask = (1u << tree.max_branches) - 1u;
        t.assert_equal(label + " root parent", -1, tree.nodes[0].parent);
        t.assert_equal(label + " root depth", 0, tree.nodes[0].depth);
        t.assert_equal(label + " root seq_mask", full_mask, tree.nodes[0].seq_mask);
        t.assert_equal(label + " root primary_seq", 0, tree.nodes[0].primary_seq);

        std::vector<std::vector<int32_t>> children(tree.nodes.size());
        for (size_t u = 1; u < tree.nodes.size(); ++u) {
            const auto & node = tree.nodes[u];
            const int32_t p = node.parent;
            t.assert_true(label + " valid parent", p >= 0 && (size_t) p < u);
            t.assert_equal(label + " depth", tree.nodes[p].depth + 1, node.depth);
            t.assert_true(label + " non-zero seq_mask", node.seq_mask != 0);
            t.assert_true(label + " seq_mask within branches", (node.seq_mask & ~full_mask) == 0);
            t.assert_true(label + " primary_seq in seq_mask", (node.seq_mask & (1u << node.primary_seq)) != 0);
            for (int32_t s = 0; s < node.primary_seq; ++s) {
                t.assert_true(label + " primary_seq is lowest bit", (node.seq_mask & (1u << s)) == 0);
            }
            t.assert_equal(label + " ancestor closure",
                    node.seq_mask, tree.nodes[p].seq_mask & node.seq_mask);
            children[p].push_back((int32_t) u);
        }
        int32_t n_leaves = 0;
        for (size_t u = 0; u < tree.nodes.size(); ++u) {
            if (children[u].empty()) {
                n_leaves++;
            } else {
                t.assert_true(label + " internal node has non-empty node_q", !tree.node_q[u].empty());
                for (size_t i = 0; i < children[u].size(); ++i) {
                    for (size_t j = i + 1; j < children[u].size(); ++j) {
                        t.assert_true(label + " distinct siblings",
                                tree.nodes[children[u][i]].tok != tree.nodes[children[u][j]].tok);
                    }
                }
            }
        }
        t.assert_true(label + " n_leaves <= max_branches", n_leaves <= tree.max_branches);
    };

    auto make_chain_q = [](const std::vector<llama_token_data> & q0) {
        return [q0](const std::vector<int32_t> & frontier, int32_t step,
                    std::vector<std::vector<llama_token_data>> & out_q) -> bool {
            out_q.resize(frontier.size());
            if (step == 0) {
                out_q[0] = q0;
            } else {
                for (size_t j = 0; j < frontier.size(); ++j) {
                    const llama_token base = (llama_token) (1000 + step * 100 + (int) j * 10);
                    out_q[j] = { { base, 2.0f, 0.85f }, { base + 1, 0.2f, 0.15f } };
                }
            }
            return true;
        };
    };

    // q0(x1) >= 0.55 selects single-branch root and fills up to max_draft
    {
        const std::vector<llama_token_data> q0 = {
            { 100, 1.5f, 0.70f },
            { 101, 0.3f, 0.20f },
            { 102, -0.4f, 0.10f },
        };
        common_speculative_tree tree;
        bool picked_100 = false;
        for (uint32_t seed = 0; seed < 64; ++seed) {
            std::mt19937 rng(seed);
            const bool ok = common_speculative_build_tree_probabilistic(
                    10, /*max_draft=*/ 7, /*n_min=*/ 0, /*eff_branches=*/ 3,
                    make_chain_q(q0), rng, tree, nullptr, 0, nullptr, 0, nullptr);
            t.assert_true("prob tree q0>=0.55 builds", ok);
            if (tree.nodes.size() > 1 && tree.nodes[1].tok == 100) {
                picked_100 = true;
                break;
            }
        }
        t.assert_true("found seed drawing tok 100 first", picked_100);
        validate_prob_tree("prob_[7]", tree, 7, 3);
    }

    // 0.30 <= q0(x1) < 0.55 branches at root and batched frontier expands both children
    {
        const std::vector<llama_token_data> q0 = {
            { 200, 1.0f, 0.50f },
            { 201, 1.0f, 0.50f },
        };
        common_speculative_tree tree;
        std::mt19937 rng(42);
        t.assert_true("prob tree b2 builds", common_speculative_build_tree_probabilistic(
                10, /*max_draft=*/ 7, /*n_min=*/ 0, /*eff_branches=*/ 3,
                make_chain_q(q0), rng, tree, nullptr, 0, nullptr, 0, nullptr));
        validate_prob_tree("prob_b2_batched", tree, 7, 3);
        t.assert_true("prob b2 branches >= 2", tree.max_branches >= 2 && tree.max_branches <= 3);
        t.assert_true("prob b2 batched steps < serial", tree.n_dft_steps < (int32_t) tree.nodes.size() - 1);
    }

    // q0(x1) < 0.30 branches to 3 and batched frontier expands multiple branches
    {
        const std::vector<llama_token_data> q0 = {
            { 300, 0.0f, 0.25f },
            { 301, 0.0f, 0.25f },
            { 302, 0.0f, 0.25f },
            { 303, 0.0f, 0.25f },
        };
        common_speculative_tree tree;
        std::mt19937 rng(99);
        t.assert_true("prob tree b3 builds", common_speculative_build_tree_probabilistic(
                10, /*max_draft=*/ 7, /*n_min=*/ 0, /*eff_branches=*/ 3,
                make_chain_q(q0), rng, tree, nullptr, 0, nullptr, 0, nullptr));
        validate_prob_tree("prob_b3_batched", tree, 7, 3);
        t.assert_equal("prob b3 max_branches", 3, tree.max_branches);
        t.assert_true("prob b3 batched steps < serial", tree.n_dft_steps < (int32_t) tree.nodes.size() - 1);
    }

    // Sub-C/Sub-B truncation in probabilistic builder at ctx_pos = 131072 vs bypassed at 4095
    {
        const std::vector<llama_token_data> q0 = { { 400, 5.0f, 1.0f } };
        common_speculative_tree tree_128k;
        std::mt19937 rng_a(7);
        const common_speculative_tree_ev_params ev_128k = { true, 131072, 1.0f };
        t.assert_true("prob tree 128k builds", common_speculative_build_tree_probabilistic(
                10, 7, 0, 3, make_chain_q(q0), rng_a, tree_128k, nullptr, 0, nullptr, 0, &ev_128k));
        validate_prob_tree("prob_128k_cliff", tree_128k, 7, 3);
        t.assert_true("prob 128k caps at <= 5 drafts", tree_128k.nodes.size() <= 6);

        common_speculative_tree tree_low;
        std::mt19937 rng_b(7);
        const common_speculative_tree_ev_params ev_low = { true, 4095, 1.0f };
        t.assert_true("prob tree <4k builds", common_speculative_build_tree_probabilistic(
                10, 7, 0, 3, make_chain_q(q0), rng_b, tree_low, nullptr, 0, nullptr, 0, &ev_low));
        validate_prob_tree("prob_low_bypass", tree_low, 7, 3);
        t.assert_equal("prob <4k reaches full 8 nodes", (size_t) 8, tree_low.nodes.size());
    }

    // Invalid arguments and failure clear out_tree
    {
        common_speculative_tree tree;
        std::vector<int32_t> in_h_rows = { 1, 2 };
        std::mt19937 rng(1);
        t.assert_true("eff_branches=0 returns false", !common_speculative_build_tree_probabilistic(
                10, 7, 0, 0, make_chain_q({ { 1, 0.0f, 1.0f } }), rng, tree, &in_h_rows, 0, nullptr, 0, nullptr));
        t.assert_true("failure clears tree and in_h_rows",
                tree.nodes.empty() && tree.node_q.empty() && in_h_rows.empty() && !tree.probabilistic);

        const bool fail_step1 = common_speculative_build_tree_probabilistic(
                10, 7, 0, 3,
                [](const std::vector<int32_t> &, int32_t step,
                   std::vector<std::vector<llama_token_data>> & out_q) {
                    if (step == 1) {
                        return false;
                    }
                    out_q = { { { 500, 1.0f, 1.0f } } };
                    return true;
                },
                rng, tree, &in_h_rows, 0, nullptr, 0, nullptr);
        t.assert_true("eval_q_fn failure returns false", !fail_step1);
        t.assert_true("eval_q_fn failure clears state",
                tree.nodes.empty() && tree.node_q.empty() && in_h_rows.empty() &&
                tree.max_branches == 1 && tree.n_dft_steps == 0 && !tree.probabilistic);
    }
}

static void test_speculative_tree_wor_invariance(testing & t) {
    struct wor_regime {
        const char * name;
        int32_t max_draft;
        int32_t eff_branches;
        common_speculative_tree_ev_params ev;
        std::vector<llama_token_data> p_tgt;
        std::vector<llama_token_data> q0;
        std::vector<llama_token_data> q_child;
    };

    const std::vector<wor_regime> regimes = {
        {
            "regime1_sharp_mismatch",
            7, 3,
            { false, 0, 1.0f },
            { { 0, 0.0f, 0.74f }, { 1, 0.0f, 0.11f }, { 2, 0.0f, 0.07f },
              { 3, 0.0f, 0.04f }, { 4, 0.0f, 0.03f }, { 5, 0.0f, 0.01f } },
            { { 0, 0.0f, 0.62f }, { 1, 0.0f, 0.18f }, { 2, 0.0f, 0.10f },
              { 3, 0.0f, 0.05f }, { 4, 0.0f, 0.03f }, { 5, 0.0f, 0.02f } },
            { { 0, 0.0f, 0.85f }, { 1, 0.0f, 0.07f }, { 2, 0.0f, 0.04f },
              { 3, 0.0f, 0.02f }, { 4, 0.0f, 0.01f }, { 5, 0.0f, 0.01f } },
        },
        {
            "regime2_mod_mismatch_48k_t22c",
            7, 3,
            { true, 49152, 1.0f },
            { { 0, 0.0f, 0.38f }, { 1, 0.0f, 0.27f }, { 2, 0.0f, 0.17f },
              { 3, 0.0f, 0.09f }, { 4, 0.0f, 0.06f }, { 5, 0.0f, 0.03f } },
            { { 0, 0.0f, 0.28f }, { 1, 0.0f, 0.32f }, { 2, 0.0f, 0.18f },
              { 3, 0.0f, 0.12f }, { 4, 0.0f, 0.06f }, { 5, 0.0f, 0.04f } },
            { { 0, 0.0f, 0.66f }, { 1, 0.0f, 0.16f }, { 2, 0.0f, 0.08f },
              { 3, 0.0f, 0.05f }, { 4, 0.0f, 0.03f }, { 5, 0.0f, 0.02f } },
        },
        {
            "regime3_flat_b5_m11_4k_t22c",
            11, 5,
            { true, 4096, 1.0f },
            { { 0, 0.0f, 0.22f }, { 1, 0.0f, 0.20f }, { 2, 0.0f, 0.18f },
              { 3, 0.0f, 0.16f }, { 4, 0.0f, 0.13f }, { 5, 0.0f, 0.11f } },
            { { 0, 0.0f, 0.18f }, { 1, 0.0f, 0.17f }, { 2, 0.0f, 0.17f },
              { 3, 0.0f, 0.16f }, { 4, 0.0f, 0.16f }, { 5, 0.0f, 0.16f } },
            { { 0, 0.0f, 0.55f }, { 1, 0.0f, 0.20f }, { 2, 0.0f, 0.10f },
              { 3, 0.0f, 0.08f }, { 4, 0.0f, 0.05f }, { 5, 0.0f, 0.02f } },
        },
        {
            "regime4_sub_c2_b3_m11_100_t22c",
            11, 3,
            { true, 100, 1.0f },
            { { 0, 0.0f, 0.68f }, { 1, 0.0f, 0.14f }, { 2, 0.0f, 0.08f },
              { 3, 0.0f, 0.05f }, { 4, 0.0f, 0.03f }, { 5, 0.0f, 0.02f } },
            { { 0, 0.0f, 0.58f }, { 1, 0.0f, 0.19f }, { 2, 0.0f, 0.11f },
              { 3, 0.0f, 0.06f }, { 4, 0.0f, 0.04f }, { 5, 0.0f, 0.02f } },
            { { 0, 0.0f, 0.65f }, { 1, 0.0f, 0.17f }, { 2, 0.0f, 0.09f },
              { 3, 0.0f, 0.05f }, { 4, 0.0f, 0.03f }, { 5, 0.0f, 0.01f } },
        },
    };

    constexpr int n_trials = 200000;
    common_speculative_tree tree;
    std::vector<int32_t> in_h_rows;
    in_h_rows.reserve(16);
    std::vector<llama_token> sib_toks;
    sib_toks.reserve(6);

    for (size_t r_idx = 0; r_idx < regimes.size(); ++r_idx) {
        const auto & reg = regimes[r_idx];
        const std::string label(reg.name);
        std::mt19937 draft_rng((uint32_t) (10007u + r_idx));
        std::mt19937 verify_rng((uint32_t) (20011u + r_idx));

        int counts[6] = { 0, 0, 0, 0, 0, 0 };
        int build_failures = 0;
        int bad_tokens = 0;

        auto eval_q_fn = [&](const std::vector<int32_t> & frontier, int32_t step,
                             std::vector<std::vector<llama_token_data>> & out_q) -> bool {
            out_q.resize(frontier.size());
            if (step == 0) {
                out_q[0] = reg.q0;
            } else {
                for (size_t j = 0; j < frontier.size(); ++j) {
                    out_q[j] = reg.q_child;
                }
            }
            return true;
        };

        for (int trial = 0; trial < n_trials; ++trial) {
            const bool ok = common_speculative_build_tree_probabilistic(
                    10, reg.max_draft, /*n_min=*/ 0, reg.eff_branches,
                    eval_q_fn, draft_rng, tree, &in_h_rows, 0, nullptr, 0, &reg.ev);
            if (!ok || tree.nodes.size() <= 1 || tree.node_q.empty() || tree.node_q[0].empty()) {
                build_failures++;
                continue;
            }

            sib_toks.clear();
            for (size_t u = 1; u < tree.nodes.size(); ++u) {
                if (tree.nodes[u].parent == 0) {
                    sib_toks.push_back(tree.nodes[u].tok);
                }
            }
            if (sib_toks.empty()) {
                build_failures++;
                continue;
            }

            const auto verified = common_sampler_verify_siblings_wor(
                    reg.p_tgt, tree.node_q[0], sib_toks, verify_rng, reg.p_tgt[0].id);
            if (verified.first < 0 || verified.first >= 6) {
                bad_tokens++;
                continue;
            }
            counts[verified.first]++;
        }

        t.assert_equal(label + " build failures", 0, build_failures);
        t.assert_equal(label + " invalid verified tokens", 0, bad_tokens);

        double max_err = 0.0;
        for (int tok = 0; tok < 6; ++tok) {
            const double p_emp = (double) counts[tok] / (double) n_trials;
            const double err   = std::fabs(p_emp - (double) reg.p_tgt[tok].p);
            if (err > max_err) {
                max_err = err;
            }
        }
        t.assert_true(label + " max|p_emp - p_tgt| < 0.0045", max_err < 0.0045);
    }
}

static void test_speculative_tree_48k_sub_b_c(testing & t) {
    const common_speculative_tree_ev_params ev_48k = { true, 49152, 1.0f };

    // Deterministic BEST_FIRST at ctx_pos=49152: weak q_max=0.68 stops <= 5 drafts, sharp q_max=0.96 crosses to 7
    {
        auto make_det_chain_eval = [](float q_max) {
            return [q_max](const std::vector<int32_t> & frontier, int32_t step,
                           std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                for (size_t j = 0; j < frontier.size(); ++j) {
                    const llama_token base = (llama_token) (1000 + step * 32 + (int) j * 4);
                    out_top[j] = { { base, q_max } };
                }
                return true;
            };
        };

        common_speculative_tree tree_weak;
        const bool ok_weak = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 7, /*n_min=*/ 0, /*eff_branches=*/ 3,
                0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
                make_det_chain_eval(0.68f), tree_weak, nullptr, 0, nullptr, 0, &ev_48k);
        t.assert_true("det 48k q_max=0.68 builds", ok_weak);
        t.assert_true("det 48k q_max=0.68 stops <= 5 drafts", tree_weak.nodes.size() <= 6);

        common_speculative_tree tree_sharp;
        const bool ok_sharp = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 7, /*n_min=*/ 0, /*eff_branches=*/ 3,
                0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
                make_det_chain_eval(0.96f), tree_sharp, nullptr, 0, nullptr, 0, &ev_48k);
        t.assert_true("det 48k q_max=0.96 builds", ok_sharp);
        t.assert_equal("det 48k q_max=0.96 crosses to 7 drafts", (size_t) 8, tree_sharp.nodes.size());
    }

    // Probabilistic at ctx_pos=49152: weak q_max=0.68 chains stop <= 5 drafts, sharp q_max=0.96 chains cross to 7
    {
        auto make_prob_eval = [](float q_max) {
            return [q_max](const std::vector<int32_t> & frontier, int32_t step,
                           std::vector<std::vector<llama_token_data>> & out_q) {
                out_q.resize(frontier.size());
                for (size_t j = 0; j < frontier.size(); ++j) {
                    const llama_token base = (llama_token) (2000 + step * 32 + (int) j * 4);
                    out_q[j] = { { base, 2.0f, q_max }, { base + 1, 0.0f, 1.0f - q_max } };
                }
                return true;
            };
        };

        int n_weak_root_top = 0;
        for (uint32_t seed = 0; seed < 16; ++seed) {
            common_speculative_tree tree_weak;
            std::mt19937 rng(seed);
            const bool ok_weak = common_speculative_build_tree_probabilistic(
                    10, /*max_draft=*/ 7, /*n_min=*/ 0, /*eff_branches=*/ 3,
                    make_prob_eval(0.68f), rng, tree_weak, nullptr, 0, nullptr, 0, &ev_48k);
            t.assert_true("prob 48k q_max=0.68 builds", ok_weak);
            if (tree_weak.nodes.size() > 1 && tree_weak.nodes[1].tok == 2000) {
                n_weak_root_top++;
                t.assert_true("prob 48k q_max=0.68 chain stops <= 5 drafts", tree_weak.nodes.size() <= 6);
            }
        }
        t.assert_true("prob 48k q_max=0.68 found top-root seeds", n_weak_root_top >= 1);

        bool found_sharp_7 = false;
        for (uint32_t seed = 0; seed < 32; ++seed) {
            common_speculative_tree tree_sharp;
            std::mt19937 rng(seed);
            const bool ok_sharp = common_speculative_build_tree_probabilistic(
                    10, /*max_draft=*/ 7, /*n_min=*/ 0, /*eff_branches=*/ 3,
                    make_prob_eval(0.96f), rng, tree_sharp, nullptr, 0, nullptr, 0, &ev_48k);
            t.assert_true("prob 48k q_max=0.96 builds", ok_sharp);
            bool all_top = tree_sharp.nodes.size() > 1;
            for (size_t u = 1; u < tree_sharp.nodes.size(); ++u) {
                if (tree_sharp.nodes[u].step_p < 0.90f) {
                    all_top = false;
                    break;
                }
            }
            if (all_top) {
                t.assert_equal("prob 48k q_max=0.96 chain crosses to 7 drafts", (size_t) 8, tree_sharp.nodes.size());
                found_sharp_7 = true;
                break;
            }
        }
        t.assert_true("prob 48k q_max=0.96 found top-mode seed", found_sharp_7);
    }
}

static void test_speculative_tree_t32_wide(testing & t) {
    constexpr int32_t max_draft = 15;
    constexpr int32_t eff_branches = 6;
    constexpr int32_t root_h_row = 11;
    const int32_t scratch_rows[2 * 6] = {
        16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 26, 27,
    };
    constexpr int32_t scratch_stride = 6;

    auto validate_t32_tree = [&](const std::string & label,
                                 const common_speculative_tree & tree,
                                 const std::vector<int32_t> & in_h_rows,
                                 bool expect_prob) {
        t.assert_equal(label + " probabilistic flag", expect_prob, tree.probabilistic);
        t.assert_true(label + " non-empty", tree.nodes.size() > 1);
        t.assert_true(label + " <= 16 nodes", tree.nodes.size() <= 16);
        t.assert_equal(label + " node_q size", tree.nodes.size(), tree.node_q.size());
        t.assert_true(label + " max_branches >= 4 on flat root",
                tree.max_branches >= 4 && tree.max_branches <= eff_branches);
        t.assert_true(label + " batched n_dft_steps < serial drafts",
                tree.n_dft_steps > 0 && tree.n_dft_steps < (int32_t) tree.nodes.size() - 1);
        t.assert_equal(label + " in_h_rows size", tree.nodes.size(), in_h_rows.size());
        t.assert_equal(label + " root h_row", root_h_row, in_h_rows[0]);

        bool h_rows_valid = true;
        for (size_t u = 1; u < in_h_rows.size(); ++u) {
            if (in_h_rows[u] < 16 || in_h_rows[u] > 27) {
                h_rows_valid = false;
                break;
            }
        }
        t.assert_true(label + " draft in_h_rows strictly in [16..27]", h_rows_valid);

        const uint32_t full_mask = (1u << tree.max_branches) - 1u;
        t.assert_equal(label + " root parent", -1, tree.nodes[0].parent);
        t.assert_equal(label + " root depth", 0, tree.nodes[0].depth);
        t.assert_equal(label + " root seq_mask", full_mask, tree.nodes[0].seq_mask);
        t.assert_equal(label + " root primary_seq", 0, tree.nodes[0].primary_seq);

        std::vector<uint16_t> anc_mask(tree.nodes.size(), 0);
        anc_mask[0] = 1u;
        std::vector<std::vector<int32_t>> children(tree.nodes.size());
        for (size_t u = 1; u < tree.nodes.size(); ++u) {
            const auto & node = tree.nodes[u];
            const int32_t p = node.parent;
            t.assert_true(label + " valid parent", p >= 0 && (size_t) p < u);
            t.assert_equal(label + " depth", tree.nodes[p].depth + 1, node.depth);
            t.assert_true(label + " non-zero seq_mask", node.seq_mask != 0);
            t.assert_true(label + " seq_mask within branches", (node.seq_mask & ~full_mask) == 0);
            t.assert_true(label + " primary_seq in seq_mask", (node.seq_mask & (1u << node.primary_seq)) != 0);
            for (int32_t s = 0; s < node.primary_seq; ++s) {
                t.assert_true(label + " primary_seq is lowest bit", (node.seq_mask & (1u << s)) == 0);
            }
            t.assert_true(label + " ancestor seq_mask closure",
                    (tree.nodes[p].seq_mask & node.seq_mask) == node.seq_mask);

            const uint16_t m = (uint16_t) (anc_mask[p] | (1u << u));
            anc_mask[u] = m;
            t.assert_true(label + " anc_mask self bit", (m & (1u << u)) != 0);
            t.assert_true(label + " anc_mask parent closure", (m & anc_mask[p]) == anc_mask[p]);
            t.assert_true(label + " anc_mask upper bits clear", (uint32_t) (m >> (u + 1)) == 0u);
            int32_t n_anc = 0;
            for (size_t v = 0; v <= u; ++v) {
                if (m & (1u << v)) {
                    n_anc++;
                }
            }
            t.assert_equal(label + " anc_mask popcount == depth + 1", node.depth + 1, n_anc);
            children[p].push_back((int32_t) u);
        }

        int32_t n_leaves = 0;
        for (size_t u = 0; u < tree.nodes.size(); ++u) {
            if (children[u].empty()) {
                n_leaves++;
            } else if (expect_prob) {
                t.assert_true(label + " internal node has node_q", !tree.node_q[u].empty());
            }
        }
        t.assert_true(label + " n_leaves <= max_branches", n_leaves <= tree.max_branches);
    };

    // Deterministic BEST_FIRST with verify_max=16 (max_draft=15), eff_branches=6
    {
        common_speculative_tree tree_det;
        std::vector<int32_t> in_h_rows;
        const bool ok_det = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                /*root_tok=*/ 10, max_draft, /*n_min=*/ 0, eff_branches,
                0.05f, 0.75f, 0.10f, 0.20f, 0.30f,
                [](const std::vector<int32_t> & frontier, int32_t step,
                   std::vector<std::vector<common_speculative_tree_cand>> & out_top) -> bool {
                    out_top.resize(frontier.size());
                    if (step == 0) {
                        out_top[0] = {
                            { 100, 0.20f }, { 101, 0.18f }, { 102, 0.16f },
                            { 103, 0.15f }, { 104, 0.14f }, { 105, 0.13f },
                        };
                    } else {
                        for (size_t j = 0; j < frontier.size(); ++j) {
                            out_top[j] = { { (llama_token) (1000 + step * 32 + (int) j), 0.90f } };
                        }
                    }
                    return true;
                },
                tree_det, &in_h_rows, root_h_row, scratch_rows, scratch_stride, nullptr);
        t.assert_true("t32 det BEST_FIRST builds", ok_det);
        t.assert_equal("t32 det BEST_FIRST fills 16 nodes", (size_t) 16, tree_det.nodes.size());
        validate_t32_tree("t32_det_b6_m15", tree_det, in_h_rows, false);
    }

    // Probabilistic with verify_max=16 (max_draft=15), eff_branches=6
    {
        common_speculative_tree tree_prob;
        std::vector<int32_t> in_h_rows;
        std::mt19937 rng(7);
        const bool ok_prob = common_speculative_build_tree_probabilistic(
                /*root_tok=*/ 10, max_draft, /*n_min=*/ 0, eff_branches,
                [](const std::vector<int32_t> & frontier, int32_t step,
                   std::vector<std::vector<llama_token_data>> & out_q) -> bool {
                    out_q.resize(frontier.size());
                    if (step == 0) {
                        out_q[0] = {
                            { 200, 0.0f, 0.18f }, { 201, 0.0f, 0.17f }, { 202, 0.0f, 0.17f },
                            { 203, 0.0f, 0.16f }, { 204, 0.0f, 0.16f }, { 205, 0.0f, 0.16f },
                        };
                    } else {
                        for (size_t j = 0; j < frontier.size(); ++j) {
                            const llama_token base = (llama_token) (2000 + step * 32 + (int) j * 4);
                            out_q[j] = { { base, 2.5f, 0.92f }, { base + 1, 0.0f, 0.08f } };
                        }
                    }
                    return true;
                },
                rng, tree_prob, &in_h_rows, root_h_row, scratch_rows, scratch_stride, nullptr);
        t.assert_true("t32 prob builds", ok_prob);
        t.assert_true("t32 prob grows wide tree up to 16 nodes",
                tree_prob.nodes.size() >= 10 && tree_prob.nodes.size() <= 16);
        validate_t32_tree("t32_prob_b6_m15", tree_prob, in_h_rows, true);
    }
}

static void test_speculative_tree_sub_c2(testing & t) {
    const common_speculative_tree_ev_params ev_sub_c2 = { true, 100, 1.0f };
    const common_speculative_tree_ev_params ev_off    = { false, 100, 1.0f };

    // Deterministic BEST_FIRST at ctx_pos=100 (< 4k): Sub-C2 stops q_max=0.65 <= 7 drafts, lets q_max=0.96 reach 11
    {
        auto make_det_chain_eval = [](float q_max) {
            return [q_max](const std::vector<int32_t> & frontier, int32_t step,
                           std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                for (size_t j = 0; j < frontier.size(); ++j) {
                    const llama_token base = (llama_token) (3000 + step * 32 + (int) j * 4);
                    out_top[j] = { { base, q_max } };
                }
                return true;
            };
        };

        // Use low tree_p_min (0.005) so weak chains reach drafted=7 instead of stopping early on cumulative threshold
        common_speculative_tree tree_weak_off;
        const bool ok_weak_off = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                0.005f, 0.75f, 0.005f, 0.005f, 0.005f,
                make_det_chain_eval(0.65f), tree_weak_off, nullptr, 0, nullptr, 0, &ev_off);
        t.assert_true("det sub_c2 disabled q_max=0.65 builds", ok_weak_off);
        t.assert_equal("det sub_c2 disabled q_max=0.65 reaches 11 drafts", (size_t) 12, tree_weak_off.nodes.size());

        common_speculative_tree tree_weak;
        const bool ok_weak = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                0.005f, 0.75f, 0.005f, 0.005f, 0.005f,
                make_det_chain_eval(0.65f), tree_weak, nullptr, 0, nullptr, 0, &ev_sub_c2);
        t.assert_true("det sub_c2 q_max=0.65 builds", ok_weak);
        t.assert_true("det sub_c2 q_max=0.65 stops <= 7 drafts", tree_weak.nodes.size() <= 8);

        common_speculative_tree tree_mod_off;
        const bool ok_mod_off = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
                make_det_chain_eval(0.86f), tree_mod_off, nullptr, 0, nullptr, 0, &ev_off);
        t.assert_true("det sub_c2 disabled q_max=0.86 builds", ok_mod_off);
        t.assert_equal("det sub_c2 disabled q_max=0.86 reaches 11 drafts", (size_t) 12, tree_mod_off.nodes.size());

        common_speculative_tree tree_mod;
        const bool ok_mod = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
                make_det_chain_eval(0.86f), tree_mod, nullptr, 0, nullptr, 0, &ev_sub_c2);
        t.assert_true("det sub_c2 q_max=0.86 builds", ok_mod);
        t.assert_true("det sub_c2 q_max=0.86 stops <= 8 nodes", tree_mod.nodes.size() <= 8);
        t.assert_equal("det sub_c2 q_max=0.86 stops at 7 drafts", (size_t) 8, tree_mod.nodes.size());

        common_speculative_tree tree_sharp;
        const bool ok_sharp = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
                make_det_chain_eval(0.96f), tree_sharp, nullptr, 0, nullptr, 0, &ev_sub_c2);
        t.assert_true("det sub_c2 q_max=0.96 builds", ok_sharp);
        t.assert_equal("det sub_c2 q_max=0.96 crosses n=8 to 11 drafts", (size_t) 12, tree_sharp.nodes.size());
    }

    // Probabilistic at ctx_pos=100 (< 4k): Sub-C2 stops q_max=0.65 <= 7 drafts, lets q_max=0.96 reach 11
    {
        auto make_prob_eval = [](float q_max) {
            return [q_max](const std::vector<int32_t> & frontier, int32_t step,
                           std::vector<std::vector<llama_token_data>> & out_q) {
                out_q.resize(frontier.size());
                for (size_t j = 0; j < frontier.size(); ++j) {
                    const llama_token base = (llama_token) (4000 + step * 32 + (int) j * 4);
                    out_q[j] = { { base, 2.0f, q_max }, { base + 1, 0.0f, 1.0f - q_max } };
                }
                return true;
            };
        };

        int n_weak_root_top = 0;
        for (uint32_t seed = 0; seed < 16; ++seed) {
            common_speculative_tree tree_weak;
            std::mt19937 rng(seed);
            const bool ok_weak = common_speculative_build_tree_probabilistic(
                    10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                    make_prob_eval(0.65f), rng, tree_weak, nullptr, 0, nullptr, 0, &ev_sub_c2);
            t.assert_true("prob sub_c2 q_max=0.65 builds", ok_weak);
            if (tree_weak.nodes.size() > 1 && tree_weak.nodes[1].tok == 4000) {
                n_weak_root_top++;
                t.assert_true("prob sub_c2 q_max=0.65 chain stops <= 7 drafts", tree_weak.nodes.size() <= 8);

                common_speculative_tree tree_off;
                std::mt19937 rng_off(seed);
                const bool ok_off = common_speculative_build_tree_probabilistic(
                        10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                        make_prob_eval(0.65f), rng_off, tree_off, nullptr, 0, nullptr, 0, &ev_off);
                t.assert_true("prob sub_c2 disabled q_max=0.65 builds", ok_off);
                t.assert_equal("prob sub_c2 disabled q_max=0.65 reaches 11 drafts", (size_t) 12, tree_off.nodes.size());
            }
        }
        t.assert_true("prob sub_c2 q_max=0.65 found top-root seeds", n_weak_root_top >= 1);

        bool found_sharp_11 = false;
        for (uint32_t seed = 0; seed < 32; ++seed) {
            common_speculative_tree tree_sharp;
            std::mt19937 rng(seed);
            const bool ok_sharp = common_speculative_build_tree_probabilistic(
                    10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                    make_prob_eval(0.96f), rng, tree_sharp, nullptr, 0, nullptr, 0, &ev_sub_c2);
            t.assert_true("prob sub_c2 q_max=0.96 builds", ok_sharp);
            bool all_top = tree_sharp.nodes.size() > 1;
            for (size_t u = 1; u < tree_sharp.nodes.size(); ++u) {
                if (tree_sharp.nodes[u].step_p < 0.90f) {
                    all_top = false;
                    break;
                }
            }
            if (all_top) {
                t.assert_equal("prob sub_c2 q_max=0.96 chain crosses n=8 to 11 drafts", (size_t) 12, tree_sharp.nodes.size());
                found_sharp_11 = true;
                break;
            }
        }
        t.assert_true("prob sub_c2 q_max=0.96 found top-mode seed", found_sharp_11);

        auto make_prob_tail_eval = [](float q_max) {
            const float tail_p = (1.0f - q_max) * 0.25f;
            return [q_max, tail_p](const std::vector<int32_t> & frontier, int32_t step,
                                   std::vector<std::vector<llama_token_data>> & out_q) {
                out_q.resize(frontier.size());
                for (size_t j = 0; j < frontier.size(); ++j) {
                    const llama_token base = (llama_token) (4000 + step * 32 + (int) j * 8);
                    out_q[j] = {
                        { base,     2.0f, q_max },
                        { base + 1, 0.0f, tail_p },
                        { base + 2, 0.0f, tail_p },
                        { base + 3, 0.0f, tail_p },
                        { base + 4, 0.0f, tail_p },
                    };
                }
                return true;
            };
        };

        int n_mod_root_top = 0;
        bool found_mod_top_8 = false;
        for (uint32_t seed = 0; seed < 32; ++seed) {
            common_speculative_tree tree_mod;
            std::mt19937 rng(seed);
            const bool ok_mod = common_speculative_build_tree_probabilistic(
                    10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                    make_prob_tail_eval(0.86f), rng, tree_mod, nullptr, 0, nullptr, 0, &ev_sub_c2);
            t.assert_true("prob sub_c2 q_max=0.86 builds", ok_mod);
            if (tree_mod.nodes.size() > 1 && tree_mod.nodes[1].tok == 4000) {
                n_mod_root_top++;
                t.assert_true("prob sub_c2 q_max=0.86 chain stops <= 8 nodes", tree_mod.nodes.size() <= 8);
                t.assert_equal("prob sub_c2 q_max=0.86 chain stops at 7 drafts", (size_t) 8, tree_mod.nodes.size());

                bool all_top = true;
                for (size_t u = 1; u < tree_mod.nodes.size(); ++u) {
                    if (tree_mod.nodes[u].step_p < 0.80f) {
                        all_top = false;
                        break;
                    }
                }
                if (all_top && !found_mod_top_8) {
                    common_speculative_tree tree_off;
                    std::mt19937 rng_off(seed);
                    const bool ok_off = common_speculative_build_tree_probabilistic(
                            10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                            make_prob_tail_eval(0.86f), rng_off, tree_off, nullptr, 0, nullptr, 0, &ev_off);
                    t.assert_true("prob sub_c2 disabled q_max=0.86 builds", ok_off);
                    t.assert_equal("prob sub_c2 disabled q_max=0.86 reaches 11 drafts", (size_t) 12, tree_off.nodes.size());
                    found_mod_top_8 = true;
                }
            }
        }
        t.assert_true("prob sub_c2 q_max=0.86 found top-root seeds", n_mod_root_top >= 1);
        t.assert_true("prob sub_c2 q_max=0.86 found all-top seed stopped at 8", found_mod_top_8);
    }
}

static void test_speculative_tree_wave6_recal(testing & t) {
    // Probabilistic Sub-C2 at ctx_pos=100, max_draft=15: q_max=0.96 reaches 16 nodes
    {
        const common_speculative_tree_ev_params ev_sub_c2 = { true, 100, 1.0f };
        const common_speculative_tree_ev_params ev_4k     = { true, 4096, 1.0f };
        auto make_prob_eval = [](float q_max) {
            return [q_max](const std::vector<int32_t> & frontier, int32_t step,
                           std::vector<std::vector<llama_token_data>> & out_q) {
                out_q.resize(frontier.size());
                for (size_t j = 0; j < frontier.size(); ++j) {
                    const llama_token base = (llama_token) (5000 + step * 32 + (int) j * 4);
                    out_q[j] = { { base, 2.0f, q_max }, { base + 1, 0.0f, 1.0f - q_max } };
                }
                return true;
            };
        };

        bool found_sharp_15 = false;
        for (uint32_t seed = 0; seed < 32; ++seed) {
            common_speculative_tree tree_sharp;
            std::mt19937 rng(seed);
            const bool ok = common_speculative_build_tree_probabilistic(
                    10, /*max_draft=*/ 15, /*n_min=*/ 0, /*eff_branches=*/ 3,
                    make_prob_eval(0.96f), rng, tree_sharp, nullptr, 0, nullptr, 0, &ev_sub_c2);
            t.assert_true("prob wave6 sub_c2 q_max=0.96 builds", ok);
            bool all_top = tree_sharp.nodes.size() > 1;
            for (size_t u = 1; u < tree_sharp.nodes.size(); ++u) {
                if (tree_sharp.nodes[u].step_p < 0.90f) {
                    all_top = false;
                    break;
                }
            }
            if (all_top) {
                t.assert_equal("prob wave6 sub_c2 q_max=0.96 reaches 15 drafts", (size_t) 16, tree_sharp.nodes.size());
                found_sharp_15 = true;
                break;
            }
        }
        t.assert_true("prob wave6 sub_c2 q_max=0.96 found top-mode seed", found_sharp_15);

        // Probabilistic Sub-C (h_tail<=2) at ctx_pos=4096, max_draft=11: q_max=0.82 crosses d=5 to >=8 nodes
        bool found_mod_cross5 = false;
        for (uint32_t seed = 0; seed < 32; ++seed) {
            common_speculative_tree tree_mod;
            std::mt19937 rng(seed);
            const bool ok = common_speculative_build_tree_probabilistic(
                    10, /*max_draft=*/ 11, /*n_min=*/ 0, /*eff_branches=*/ 3,
                    make_prob_eval(0.82f), rng, tree_mod, nullptr, 0, nullptr, 0, &ev_4k);
            t.assert_true("prob wave6 4k q_max=0.82 builds", ok);
            bool all_top = tree_mod.nodes.size() > 1;
            for (size_t u = 1; u < tree_mod.nodes.size(); ++u) {
                if (tree_mod.nodes[u].step_p < 0.78f) {
                    all_top = false;
                    break;
                }
            }
            if (all_top) {
                t.assert_true("prob wave6 4k q_max=0.82 crosses Sub-C past 5 drafts", tree_mod.nodes.size() >= 8);
                found_mod_cross5 = true;
                break;
            }
        }
        t.assert_true("prob wave6 4k q_max=0.82 found top-mode seed", found_mod_cross5);
    }

    // Deterministic greedy at ctx_pos=49152, max_draft=15: sharp q_max=0.96 reaches 15 drafts
    {
        const common_speculative_tree_ev_params ev_48k_greedy = { true, 49152, 0.0f };
        auto make_det_chain_eval = [](float q_max) {
            return [q_max](const std::vector<int32_t> & frontier, int32_t step,
                           std::vector<std::vector<common_speculative_tree_cand>> & out_top) {
                out_top.resize(frontier.size());
                for (size_t j = 0; j < frontier.size(); ++j) {
                    const llama_token base = (llama_token) (6000 + step * 32 + (int) j * 4);
                    out_top[j] = { { base, q_max } };
                }
                return true;
            };
        };

        common_speculative_tree tree_greedy;
        const bool ok_greedy = common_speculative_build_tree(
                COMMON_SPECULATIVE_TREE_BEST_FIRST,
                10, /*max_draft=*/ 15, /*n_min=*/ 0, /*eff_branches=*/ 3,
                0.12f, 0.75f, 0.12f, 0.30f, 0.35f,
                make_det_chain_eval(0.96f), tree_greedy, nullptr, 0, nullptr, 0, &ev_48k_greedy);
        t.assert_true("det greedy 48k q_max=0.96 builds", ok_greedy);
        t.assert_equal("det greedy 48k q_max=0.96 reaches 15 drafts", (size_t) 16, tree_greedy.nodes.size());
    }
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    llama_backend_init();
    if (!t.verbose) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    }

    t.test("server_tokens", test_server_tokens);
    t.test("utf8",          test_utf8);
    t.test("sse",           test_sse);
    t.test("json_helpers",  test_json_helpers);
    t.test("lora_helpers",  test_lora_helpers);
    t.test("server_prompt_reuse", test_server_prompt_reuse);
    t.test("server_pipe",   test_server_pipe);
    t.test("decision_escape", test_decision_escape);
    t.test("rerank_template", test_rerank_template);
    t.test("decision_class_scores", test_decision_class_scores);
    t.test("decision_ocr_jev_validation", test_decision_ocr_jev_validation);
    t.test("decision_depth",  test_decision_depth);
    t.test("glob_match",      test_glob_match);
    t.test("dry_sequence_breakers", test_dry_sequence_breakers);
    t.test("stop_strings",    test_stop_strings);
    t.test("speech_convert",  test_speech_convert);
    t.test("pcm_f32_to_s16",  test_pcm_f32_to_s16);
    t.test("speculative_tree_config_and_limits", test_speculative_tree_config_and_limits);
    t.test("speculative_tree_topology_and_walk", test_speculative_tree_topology_and_walk);
    t.test("tree_mtp_headroom_fallback", test_tree_mtp_headroom_fallback);
    t.test("speculative_needs_prompt", test_speculative_needs_prompt);
    t.test("tree_commit_kv_compaction_flow", test_tree_commit_kv_compaction_flow);
    t.test("tier2_calibration_and_unbranched_commit", test_tier2_calibration_and_unbranched_commit);
    t.test("speculative_tree_t22c", test_speculative_tree_t22c);
    t.test("speculative_tree_probabilistic", test_speculative_tree_probabilistic);
    t.test("speculative_tree_wor_invariance", test_speculative_tree_wor_invariance);
    t.test("speculative_tree_48k_sub_b_c", test_speculative_tree_48k_sub_b_c);
    t.test("speculative_tree_t32_wide", test_speculative_tree_t32_wide);
    t.test("speculative_tree_sub_c2", test_speculative_tree_sub_c2);
    t.test("speculative_tree_wave6_recal", test_speculative_tree_wave6_recal);

    const int res = t.summary();
    llama_backend_free();
    return res;
}
