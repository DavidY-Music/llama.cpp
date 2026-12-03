#include "sampling.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <unordered_map>
#include <vector>

// Tests that common_sampler_sample_and_accept_n_rejection preserves the target
// distribution regardless of what the draft distribution Q looks like.

static int test_speculative_rejection_sampling(common_params & params, int n_trials) {
    params.sampling.backend_sampling = false;
    auto llama_init = common_init_from_params(params);

    auto * model_tgt = llama_init->model();
    auto * ctx_tgt   = llama_init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("failed to initialize target model and context\n");
        return 1;
    }

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };

    // Process the prompt with the target model to get its true distribution for
    // the position right after the prompt.
    common_batch batch = common_batch_get_one(ctx_tgt, prompt);
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;

    // Initialize the sampler for the target model.
    common_sampler_ptr smpl(common_sampler_init(model_tgt, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize target sampler\n");
        return 1;
    }

    // Sample once so the sampler chain runs and populates cur_p. We don't need
    // the returned token id itself so the return value is ignored.
    common_sampler_sample(smpl.get(), ctx_tgt, -1);

    // Get the target candidates distribution in sorted order.
    const llama_token_data_array * dist_tgt = common_sampler_get_candidates(smpl.get(), true);

    // Clone smpl before the trial loop starts. We need the dist_tgt pointer to stay valid.
    common_sampler_ptr smpl_verify(common_sampler_clone(smpl.get()));
    if (!smpl_verify) {
        LOG_ERR("failed to clone target sampler\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::mt19937 rng(18);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::unordered_map<llama_token, int> token_counts;

    std::vector<llama_token_data> q(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        q[i].id = i;
        q[i].logit = 0.0f;
    }

    for (int trial = 0; trial < n_trials; ++trial) {
        float q_sum = 0.0f;

        for (auto & td : q) {
            td.p = uni(rng);
            q_sum += td.p;
        }

        const float inv_sum = 1.0f / q_sum;
        for (auto & td : q) {
            td.p *= inv_sum;
        }

        float u = uni(rng);

        // Fallback to the last bucket to absorb residual probability from FP precision loss
        llama_token draft_tok = q.back().id;
        for (const auto & e : q) {
            u -= e.p;
            if (u <= 0.0f) {
                draft_tok = e.id;
                break;
            }
        }

        // Both indices reuse the prompt's last output logits. The second entry
        // is the bonus draw slot; it is always stale and its result is ignored.
        const llama_tokens draft = { draft_tok };
        const std::vector<std::vector<llama_token_data>> draft_q = { q };
        const std::vector<int> idxs = { -1, -1 };

        const std::vector<llama_token> result =
            common_sampler_sample_and_accept_n_rejection(smpl_verify.get(), ctx_tgt, idxs, draft, draft_q, false);

        token_counts[result[0]]++;
    }

    LOG("\n");
    LOG("Empirical vs target distribution after %d trials:\n", n_trials);

    bool   ok      = true;
    size_t covered = 0;

    auto get_count_for = [&](llama_token id) -> int {
        const auto it = token_counts.find(id);
        return it != token_counts.end() ? it->second : 0;
    };

    // Iterate over the target distribution
    for (size_t i = 0; i < dist_tgt->size; ++i) {
        const llama_token id  = dist_tgt->data[i].id;
        const float       p_t = dist_tgt->data[i].p;

        const int   count = get_count_for(id);
        const float p_e   = (float) count / n_trials;
        const float diff  = std::fabs(p_t - p_e);

        // We only deal with ids in dist_tgt, and if each trial result was one
        // of dist_tgt's candidates then covered ends up equal to the number of
        // trials. If not this inconsistency tells us how many trials produced
        // a token outside of the target's distribution.
        covered += count;

        const float standard_error = std::sqrt(p_t * (1.0f - p_t) / n_trials);
        const float tolerance      = 6.0f * standard_error;

        LOG("token %3d : target = %f, empirical = %f, diff = %f, tol = %f\n", id, p_t, p_e, diff, tolerance);

        if (diff > tolerance) {
            LOG_ERR("token %d: empirical probability %f too far from target %f (diff %f > tol %f)\n",
                    id, p_e, p_t, diff, tolerance);
            ok = false;
        }
    }

    if (covered != (size_t) n_trials) {
        LOG_ERR("%zu of %d trials produced a token outside dist_tgt's candidates\n",
                (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    if (!ok) {
        return 1;
    }

    return 0;
}

static float prob_of_vec(const std::vector<llama_token_data> & vec, llama_token id) {
    for (const auto & td : vec) {
        if (td.id == id) {
            return td.p;
        }
    }
    return 0.0f;
}

static std::vector<llama_token> sample_wor(
        std::vector<llama_token_data> q,
        size_t k,
        std::mt19937 & rng) {
    std::vector<llama_token> out;
    out.reserve(k);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (size_t step = 0; step < k && !q.empty(); ++step) {
        double qsum = 0.0;
        size_t last_pos = 0;
        bool has_pos = false;
        for (size_t i = 0; i < q.size(); ++i) {
            if (q[i].p > 0.0f) {
                qsum += (double) q[i].p;
                last_pos = i;
                has_pos = true;
            }
        }
        if (!has_pos || qsum <= 0.0) {
            break;
        }

        const double u = uni(rng) * qsum;
        double c = 0.0;
        size_t pick = last_pos;
        for (size_t i = 0; i < q.size(); ++i) {
            if (q[i].p > 0.0f) {
                c += (double) q[i].p;
                if (u < c) {
                    pick = i;
                    break;
                }
            }
        }

        const llama_token chosen = q[pick].id;
        out.push_back(chosen);
        q.erase(
            std::remove_if(q.begin(), q.end(), [chosen](const llama_token_data & td) {
                return td.id == chosen;
            }),
            q.end());
    }

    return out;
}

template <typename DraftFn>
static std::unordered_map<llama_token, int> run_wor_trials(
        const std::vector<llama_token_data> & p_tgt,
        const std::vector<llama_token_data> & q_init,
        int n_trials,
        DraftFn && draft_fn) {
    std::mt19937 draft_rng(101);
    std::mt19937 verify_rng(202);
    std::unordered_map<llama_token, int> counts;

    for (int trial = 0; trial < n_trials; ++trial) {
        const std::vector<llama_token> sibs = draft_fn(draft_rng);
        const llama_token tok = common_sampler_verify_siblings_wor(p_tgt, q_init, sibs, verify_rng, -1).first;
        counts[tok]++;
    }

    return counts;
}

template <typename DraftFn>
static int check_wor_exactness(
        const char * name,
        const std::vector<llama_token_data> & p_tgt,
        const std::vector<llama_token_data> & q_init,
        int n_trials,
        DraftFn && draft_fn,
        const std::vector<llama_token> & check_ids) {
    const auto counts = run_wor_trials(p_tgt, q_init, n_trials, std::forward<DraftFn>(draft_fn));
    const double tol = 5.0 * std::sqrt(0.25 / (double) n_trials);

    double max_abs_err = 0.0;
    size_t covered = 0;
    bool ok = true;

    for (const auto & td : p_tgt) {
        const auto it = counts.find(td.id);
        covered += it != counts.end() ? (size_t) it->second : 0;
    }
    if (covered != (size_t) n_trials) {
        LOG_ERR("%s: %zu of %d trials produced token outside p_tgt support\n",
                name, (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    for (const llama_token id : check_ids) {
        const auto it = counts.find(id);
        const int cnt = it != counts.end() ? it->second : 0;
        const double emp = (double) cnt / (double) n_trials;
        const double tgt = (double) prob_of_vec(p_tgt, id);
        const double err = std::fabs(emp - tgt);
        max_abs_err = std::max(max_abs_err, err);
        if (err >= tol) {
            LOG_ERR("%s: token %d emp=%.6f tgt=%.6f err=%.6f >= tol=%.6f\n",
                    name, id, emp, tgt, err, tol);
            ok = false;
        }
    }

    LOG("%s: trials=%d max_abs_err=%.6f tol=%.6f\n", name, n_trials, max_abs_err, tol);
    return ok ? 0 : 1;
}

static int test_verify_siblings_wor_monte_carlo() {
    constexpr int n_trials = 150000;
    int rc = 0;

    // K=3 with mismatched p and q support
    {
        const std::vector<llama_token_data> p = {
            { 0, 0.0f, 0.55f },
            { 1, 0.0f, 0.25f },
            { 2, 0.0f, 0.12f },
            { 3, 0.0f, 0.08f },
        };
        const std::vector<llama_token_data> q = {
            { 0, 0.0f, 0.35f },
            { 1, 0.0f, 0.35f },
            { 2, 0.0f, 0.20f },
            { 4, 0.0f, 0.10f },
        };
        rc |= check_wor_exactness(
            "wor_k3_mismatched_support", p, q, n_trials,
            [&](std::mt19937 & drng) { return sample_wor(q, 3, drng); },
            { 0, 1, 2, 3, 4 });
    }

    // K=2 with truncated q support
    {
        const std::vector<llama_token_data> p = {
            { 0, 0.0f, 0.45f },
            { 1, 0.0f, 0.30f },
            { 2, 0.0f, 0.15f },
            { 3, 0.0f, 0.10f },
        };
        const std::vector<llama_token_data> q = {
            { 0, 0.0f, 0.65f },
            { 1, 0.0f, 0.35f },
        };
        rc |= check_wor_exactness(
            "wor_k2_truncated_q", p, q, n_trials,
            [&](std::mt19937 & drng) { return sample_wor(q, 2, drng); },
            { 0, 1, 2, 3 });
    }

    // adaptive K conditioned on q(x_1): k=1 if q(x_1) >= 0.45 else k=3
    {
        const std::vector<llama_token_data> p = {
            { 0, 0.0f, 0.60f },
            { 1, 0.0f, 0.22f },
            { 2, 0.0f, 0.13f },
            { 3, 0.0f, 0.05f },
        };
        const std::vector<llama_token_data> q = {
            { 0, 0.0f, 0.48f },
            { 1, 0.0f, 0.32f },
            { 2, 0.0f, 0.15f },
            { 3, 0.0f, 0.05f },
        };
        rc |= check_wor_exactness(
            "wor_adaptive_k", p, q, n_trials,
            [&](std::mt19937 & drng) {
                std::vector<llama_token> sibs = sample_wor(q, 3, drng);
                if (!sibs.empty() && prob_of_vec(q, sibs[0]) >= 0.45f) {
                    sibs.resize(1);
                }
                return sibs;
            },
            { 0, 1, 2, 3 });
    }

    return rc;
}

static int test_verify_siblings_wor_large_vocab() {
    constexpr int n_vocab = 1024;
    constexpr int n_q = 64;
    constexpr int n_top = 8;
    constexpr int n_trials = 50000;

    std::vector<llama_token_data> p_tgt;
    p_tgt.reserve(n_vocab);
    const float p_top[n_top] = { 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f, 0.03f, 0.02f };
    double p_sum = 0.0;
    for (int i = 0; i < n_top; ++i) {
        p_tgt.push_back({ i, 0.0f, p_top[i] });
        p_sum += p_top[i];
    }
    const float p_tail_each = 0.40f / (float) (n_vocab - n_top);
    for (int i = n_top; i < n_vocab; ++i) {
        p_tgt.push_back({ i, 0.0f, p_tail_each });
        p_sum += p_tail_each;
    }
    for (auto & td : p_tgt) {
        td.p = (float) ((double) td.p / p_sum);
    }

    // reverse id order in q_init to exercise sorting and binary search (>256 & >16)
    std::vector<llama_token_data> q_init;
    q_init.reserve(n_q);
    const float q_top[n_top] = { 0.08f, 0.08f, 0.16f, 0.16f, 0.12f, 0.08f, 0.05f, 0.04f };
    const float q_rest_each = 0.23f / (float) (n_q - n_top);
    double q_sum = 0.0;
    for (int i = n_q - 1; i >= 0; --i) {
        const float w = i < n_top ? q_top[i] : q_rest_each;
        q_init.push_back({ i, 0.0f, w });
        q_sum += w;
    }
    for (auto & td : q_init) {
        td.p = (float) ((double) td.p / q_sum);
    }

    const auto counts = run_wor_trials(
        p_tgt, q_init, n_trials,
        [&](std::mt19937 & drng) { return sample_wor(q_init, 3, drng); });

    const double tol = 5.0 * std::sqrt(0.25 / (double) n_trials);
    bool ok = true;
    size_t covered = 0;
    double max_abs_err = 0.0;

    for (const auto & td : p_tgt) {
        const auto it = counts.find(td.id);
        covered += it != counts.end() ? (size_t) it->second : 0;
    }
    if (covered != (size_t) n_trials) {
        LOG_ERR("wor_large_vocab: %zu of %d trials produced token outside p_tgt support\n",
                (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    for (int i = 0; i < n_top; ++i) {
        const auto it = counts.find(i);
        const int cnt = it != counts.end() ? it->second : 0;
        const double emp = (double) cnt / (double) n_trials;
        const double tgt = (double) p_tgt[i].p;
        const double err = std::fabs(emp - tgt);
        max_abs_err = std::max(max_abs_err, err);
        if (err >= tol) {
            LOG_ERR("wor_large_vocab: top token %d emp=%.6f tgt=%.6f err=%.6f >= tol=%.6f\n",
                    i, emp, tgt, err, tol);
            ok = false;
        }
    }

    int tail_cnt = 0;
    double tgt_tail = 0.0;
    for (int i = n_top; i < n_vocab; ++i) {
        const auto it = counts.find(i);
        tail_cnt += it != counts.end() ? it->second : 0;
        tgt_tail += (double) p_tgt[i].p;
    }
    const double emp_tail = (double) tail_cnt / (double) n_trials;
    const double tail_err = std::fabs(emp_tail - tgt_tail);
    max_abs_err = std::max(max_abs_err, tail_err);
    if (tail_err >= tol) {
        LOG_ERR("wor_large_vocab: tail emp=%.6f tgt=%.6f err=%.6f >= tol=%.6f\n",
                emp_tail, tgt_tail, tail_err, tol);
        ok = false;
    }

    LOG("wor_large_vocab: trials=%d max_abs_err=%.6f tol=%.6f\n", n_trials, max_abs_err, tol);
    return ok ? 0 : 1;
}

static common_sampler_ptr make_tree_sampler(
        const llama_model * model,
        uint32_t seed,
        const std::vector<llama_logit_bias> & logit_bias) {
    common_params_sampling sp;
    sp.seed       = seed;
    sp.samplers   = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sp.temp       = 1.0f;
    sp.logit_bias = logit_bias;
    return common_sampler_ptr(common_sampler_init(model, sp));
}

static std::vector<llama_token_data> extract_probs_at(
        common_sampler * smpl_proto,
        llama_context * ctx,
        int batch_idx) {
    common_sampler_ptr smpl(common_sampler_clone(smpl_proto));
    if (!smpl) {
        return {};
    }
    common_sampler_sample(smpl.get(), ctx, batch_idx);
    const llama_token_data_array * arr = common_sampler_get_candidates(smpl.get(), true);
    return std::vector<llama_token_data>(arr->data, arr->data + arr->size);
}

static int test_tree_rejection_sampling(const common_params & base_params) {
    common_params params = base_params;
    params.sampling.backend_sampling = false;
    params.n_seq_max_override        = 3;
    params.kv_unified                = true;
    params.n_outputs_max             = 16;
    params.n_outputs_max_per_seq     = 16;

    auto llama_init = common_init_from_params(params);
    auto * model_tgt = llama_init->model();
    auto * ctx_tgt   = llama_init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("tree_rejection: failed to initialize target model and context\n");
        return 1;
    }

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };
    common_batch prompt_batch = common_batch_get_one(ctx_tgt, prompt);
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, prompt_batch.get()) != 0) {
        LOG_ERR("tree_rejection: failed to decode test prompt\n");
        return 1;
    }

    llama_memory_t mem = llama_get_memory(ctx_tgt);
    for (llama_seq_id s = 1; s < 3; ++s) {
        llama_memory_seq_rm(mem, s, -1, -1);
        llama_memory_seq_cp(mem, 0, s, -1, -1);
    }

    common_sampler_ptr smpl_probe = make_tree_sampler(model_tgt, 42, {});
    if (!smpl_probe) {
        LOG_ERR("tree_rejection: failed to initialize probe sampler\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const std::vector<llama_token_data> prompt_dist = extract_probs_at(smpl_probe.get(), ctx_tgt, -1);
    std::vector<llama_token> picked;
    for (const auto & td : prompt_dist) {
        if (td.p > 0.0f && !llama_vocab_is_eog(vocab, td.id)) {
            picked.push_back(td.id);
            if (picked.size() == 6) {
                break;
            }
        }
    }
    if (picked.size() < 6) {
        LOG_ERR("tree_rejection: insufficient non-EOG active tokens (%zu)\n", picked.size());
        return 1;
    }

    const llama_token tok_root    = picked[0];
    const llama_token tok_c0      = picked[1];
    const llama_token tok_c1      = picked[2];
    const llama_token tok_c2      = picked[3];
    const llama_token tok_c0_next = picked[4];
    const llama_token tok_fill    = picked[5];

    // 3-branch tree: node 0 (root) -> {node 1 (c0), node 2 (c1), node 3 (c2)}, node 1 -> node 4
    const std::vector<llama_token> node_tok    = { tok_root, tok_c0, tok_c1, tok_c2, tok_c0_next };
    const std::vector<int32_t>     node_parent = { -1, 0, 0, 0, 1 };
    const std::vector<int>         idxs        = { 0, 1, 2, 3, 4 };
    const int32_t                  n_nodes     = (int32_t) node_tok.size();

    const llama_pos pos0 = llama_memory_seq_pos_max(mem, 0) + 1;
    common_batch tree_batch(ctx_tgt);
    tree_batch.add(node_tok[0], pos0 + 0, std::vector<llama_seq_id>{ 0, 1, 2 }, true);
    tree_batch.add(node_tok[1], pos0 + 1, std::vector<llama_seq_id>{ 0 }, true);
    tree_batch.add(node_tok[2], pos0 + 1, std::vector<llama_seq_id>{ 1 }, true);
    tree_batch.add(node_tok[3], pos0 + 1, std::vector<llama_seq_id>{ 2 }, true);
    tree_batch.add(node_tok[4], pos0 + 2, std::vector<llama_seq_id>{ 0 }, true);

    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, tree_batch.get()) != 0) {
        LOG_ERR("tree_rejection: failed to decode tree batch\n");
        return 1;
    }

    const std::vector<llama_token_data> dist0 = extract_probs_at(smpl_probe.get(), ctx_tgt, 0);
    const std::vector<llama_token_data> dist1 = extract_probs_at(smpl_probe.get(), ctx_tgt, 1);
    const float p0_c0      = prob_of_vec(dist0, tok_c0);
    const float p1_c0_next = prob_of_vec(dist1, tok_c0_next);
    if (p0_c0 <= 0.0f || p1_c0_next <= 0.0f) {
        LOG_ERR("tree_rejection: expected positive target probs (p0_c0=%f p1_c0_next=%f)\n", p0_c0, p1_c0_next);
        return 1;
    }

    auto check_common = [&](const char * label, const common_sampler_tree_verify_result & res) -> bool {
        if (res.accepted.empty() || res.accepted.size() != res.accepted_batch_idx.size()) {
            LOG_ERR("tree_rejection (%s): invalid accepted sizes (%zu vs %zu)\n",
                    label, res.accepted.size(), res.accepted_batch_idx.size());
            return false;
        }
        if (res.win_verify_node < 0 || res.win_verify_node >= n_nodes) {
            LOG_ERR("tree_rejection (%s): win_verify_node %d out of range [0, %d)\n",
                    label, res.win_verify_node, n_nodes);
            return false;
        }
        size_t path_len = 0;
        int32_t walk = res.win_verify_node;
        while (walk >= 0) {
            path_len++;
            if (walk == 0) {
                break;
            }
            walk = node_parent[(size_t) walk];
        }
        if (walk != 0 || path_len != res.accepted.size()) {
            LOG_ERR("tree_rejection (%s): win path_len=%zu != accepted.size()=%zu (walk=%d)\n",
                    label, path_len, res.accepted.size(), walk);
            return false;
        }
        return true;
    };

    // 1. Branch 0 full chain acceptance (0 -> 1 -> 4 + bonus)
    {
        std::vector<std::vector<llama_token_data>> node_q(n_nodes);
        node_q[0] = { { tok_c0, 0.0f, 0.5f * p0_c0 }, { tok_fill, 0.0f, 1.0f - 0.5f * p0_c0 } };
        node_q[1] = { { tok_c0_next, 0.0f, 0.5f * p1_c0_next }, { tok_fill, 0.0f, 1.0f - 0.5f * p1_c0_next } };

        common_sampler_ptr smpl(common_sampler_clone(smpl_probe.get()));
        const auto res = common_sampler_sample_and_accept_tree_rejection(
                smpl.get(), ctx_tgt, idxs, node_tok, node_parent, node_q, false);

        if (!check_common("branch0_chain", res) ||
                res.win_verify_node != 4 ||
                res.accepted.size() != 3 ||
                res.accepted[0] != tok_c0 ||
                res.accepted[1] != tok_c0_next ||
                res.accepted_batch_idx != std::vector<int32_t>{ 0, 1, 4 } ||
                common_sampler_last(smpl.get()) != res.accepted.back()) {
            LOG_ERR("tree_rejection (branch0_chain): unexpected result (win=%d size=%zu)\n",
                    res.win_verify_node, res.accepted.size());
            return 1;
        }
    }

    auto check_fallback_branch = [&](
            const char * label,
            uint32_t seed,
            llama_token expected_tok,
            int32_t expected_node,
            const std::vector<llama_token_data> & q_root) -> bool {
        std::vector<llama_logit_bias> bias;
        bias.reserve(n_vocab);
        for (int t = 0; t < n_vocab; ++t) {
            if (t != expected_tok) {
                bias.push_back({ t, -INFINITY });
            }
        }
        common_sampler_ptr smpl = make_tree_sampler(model_tgt, seed, bias);
        if (!smpl) {
            LOG_ERR("tree_rejection (%s): failed to init sampler\n", label);
            return false;
        }

        std::vector<std::vector<llama_token_data>> node_q((size_t) n_nodes);
        node_q[0] = q_root;

        const auto res = common_sampler_sample_and_accept_tree_rejection(
                smpl.get(), ctx_tgt, idxs, node_tok, node_parent, node_q, false);

        if (!check_common(label, res) ||
                res.win_verify_node != expected_node ||
                res.accepted.size() != 2 ||
                res.accepted[0] != expected_tok ||
                res.accepted_batch_idx != std::vector<int32_t>{ 0, expected_node }) {
            LOG_ERR("tree_rejection (%s): unexpected result (win=%d size=%zu)\n",
                    label, res.win_verify_node, res.accepted.size());
            return false;
        }
        return true;
    };

    // 2. Branch 1 fallback acceptance (0 -> 2 + bonus)
    if (!check_fallback_branch("branch1_fallback", 43, tok_c1, 2,
            { { tok_c0, 0.0f, 0.6f }, { tok_c1, 0.0f, 0.4f } })) {
        return 1;
    }

    // 3. Branch 2 fallback acceptance (0 -> 3 + bonus)
    if (!check_fallback_branch("branch2_fallback", 44, tok_c2, 3,
            { { tok_c0, 0.0f, 0.5f }, { tok_c1, 0.0f, 0.3f }, { tok_c2, 0.0f, 0.2f } })) {
        return 1;
    }

    // 4. Full rejection residual draw at root (win_verify_node == 0)
    {
        const std::vector<llama_logit_bias> bias = {
            { tok_c0, -INFINITY },
            { tok_c1, -INFINITY },
            { tok_c2, -INFINITY },
        };
        common_sampler_ptr smpl = make_tree_sampler(model_tgt, 45, bias);
        if (!smpl) {
            LOG_ERR("tree_rejection (root_residual): failed to init sampler\n");
            return 1;
        }

        std::vector<std::vector<llama_token_data>> node_q(n_nodes);
        node_q[0] = { { tok_c0, 0.0f, 0.5f }, { tok_c1, 0.0f, 0.3f }, { tok_c2, 0.0f, 0.2f } };

        const auto res = common_sampler_sample_and_accept_tree_rejection(
                smpl.get(), ctx_tgt, idxs, node_tok, node_parent, node_q, false);

        if (!check_common("root_residual", res) ||
                res.win_verify_node != 0 ||
                res.accepted.size() != 1 ||
                res.accepted_batch_idx != std::vector<int32_t>{ 0 } ||
                res.accepted[0] == tok_c0 ||
                res.accepted[0] == tok_c1 ||
                res.accepted[0] == tok_c2) {
            LOG_ERR("tree_rejection (root_residual): unexpected result (win=%d size=%zu tok=%d)\n",
                    res.win_verify_node, res.accepted.size(), res.accepted.empty() ? -1 : res.accepted[0]);
            return 1;
        }
    }

    // 5. Partial chain acceptance (0 -> 1 accepted, child 4 rejected with residual at node 1)
    {
        const std::vector<llama_logit_bias> bias = {
            { tok_c0_next, -INFINITY },
        };
        common_sampler_ptr smpl = make_tree_sampler(model_tgt, 46, bias);
        if (!smpl) {
            LOG_ERR("tree_rejection (partial_chain): failed to init sampler\n");
            return 1;
        }

        const std::vector<llama_token_data> dist0_partial = extract_probs_at(smpl.get(), ctx_tgt, 0);
        const float p0_c0_partial = prob_of_vec(dist0_partial, tok_c0);
        if (p0_c0_partial <= 0.0f) {
            LOG_ERR("tree_rejection (partial_chain): p0_c0_partial <= 0\n");
            return 1;
        }

        std::vector<std::vector<llama_token_data>> node_q(n_nodes);
        node_q[0] = { { tok_c0, 0.0f, 0.5f * p0_c0_partial }, { tok_fill, 0.0f, 1.0f - 0.5f * p0_c0_partial } };
        node_q[1] = { { tok_c0_next, 0.0f, 1.0f } };

        const auto res = common_sampler_sample_and_accept_tree_rejection(
                smpl.get(), ctx_tgt, idxs, node_tok, node_parent, node_q, false);

        if (!check_common("partial_chain", res) ||
                res.win_verify_node != 1 ||
                res.accepted.size() != 2 ||
                res.accepted[0] != tok_c0 ||
                res.accepted[1] == tok_c0_next ||
                res.accepted_batch_idx != std::vector<int32_t>{ 0, 1 }) {
            LOG_ERR("tree_rejection (partial_chain): unexpected result (win=%d size=%zu)\n",
                    res.win_verify_node, res.accepted.size());
            return 1;
        }
    }

    llama_token tok_eog = LLAMA_TOKEN_NULL;
    for (int t = 0; t < n_vocab; ++t) {
        if (llama_vocab_is_eog(vocab, t)) {
            tok_eog = t;
            break;
        }
    }
    if (tok_eog == LLAMA_TOKEN_NULL) {
        LOG_ERR("tree_rejection: failed to find EOG token in vocab\n");
        return 1;
    }

    // 6. Drafted EOG child accepted at root (win_verify_node must stay at 0)
    {
        const std::vector<llama_token> node_tok_eog = { tok_root, tok_eog, tok_c1, tok_c2, tok_c0_next };
        std::vector<llama_logit_bias> bias;
        bias.reserve(n_vocab);
        for (int t = 0; t < n_vocab; ++t) {
            if (t != tok_eog) {
                bias.push_back({ t, -INFINITY });
            }
        }
        common_sampler_ptr smpl = make_tree_sampler(model_tgt, 47, bias);
        if (!smpl) {
            LOG_ERR("tree_rejection (eog_at_root): failed to init sampler\n");
            return 1;
        }

        std::vector<std::vector<llama_token_data>> node_q(n_nodes);
        node_q[0] = { { tok_eog, 0.0f, 1.0f } };

        const auto res = common_sampler_sample_and_accept_tree_rejection(
                smpl.get(), ctx_tgt, idxs, node_tok_eog, node_parent, node_q, false);

        if (!check_common("eog_at_root", res) ||
                res.win_verify_node != 0 ||
                res.accepted != std::vector<llama_token>{ tok_eog } ||
                res.accepted_batch_idx != std::vector<int32_t>{ 0 }) {
            LOG_ERR("tree_rejection (eog_at_root): unexpected result (win=%d size=%zu)\n",
                    res.win_verify_node, res.accepted.size());
            return 1;
        }
    }

    // 7. Drafted EOG child accepted at depth 1 (0 -> 1 -> EOG child 4, win_verify_node must stay at 1)
    {
        const std::vector<llama_token> node_tok_eog_d1 = { tok_root, tok_c0, tok_c1, tok_c2, tok_eog };
        std::vector<llama_logit_bias> bias;
        bias.reserve(n_vocab);
        for (int t = 0; t < n_vocab; ++t) {
            if (t != tok_c0 && t != tok_eog) {
                bias.push_back({ t, -INFINITY });
            }
        }
        common_sampler_ptr smpl = make_tree_sampler(model_tgt, 48, bias);
        if (!smpl) {
            LOG_ERR("tree_rejection (eog_at_depth1): failed to init sampler\n");
            return 1;
        }

        const std::vector<llama_token_data> dist0_eog = extract_probs_at(smpl.get(), ctx_tgt, 0);
        const std::vector<llama_token_data> dist1_eog = extract_probs_at(smpl.get(), ctx_tgt, 1);
        const float p0 = prob_of_vec(dist0_eog, tok_c0);
        const float p1 = prob_of_vec(dist1_eog, tok_eog);
        if (p0 <= 0.0f || p1 <= 0.0f) {
            LOG_ERR("tree_rejection (eog_at_depth1): non-positive probs (p0=%f p1=%f)\n", p0, p1);
            return 1;
        }

        std::vector<std::vector<llama_token_data>> node_q(n_nodes);
        node_q[0] = { { tok_c0, 0.0f, 0.5f * p0 }, { tok_fill, 0.0f, 1.0f - 0.5f * p0 } };
        node_q[1] = { { tok_eog, 0.0f, 0.5f * p1 }, { tok_fill, 0.0f, 1.0f - 0.5f * p1 } };

        const auto res = common_sampler_sample_and_accept_tree_rejection(
                smpl.get(), ctx_tgt, idxs, node_tok_eog_d1, node_parent, node_q, false);

        if (!check_common("eog_at_depth1", res) ||
                res.win_verify_node != 1 ||
                res.accepted != std::vector<llama_token>{ tok_c0, tok_eog } ||
                res.accepted_batch_idx != std::vector<int32_t>{ 0, 1 }) {
            LOG_ERR("tree_rejection (eog_at_depth1): unexpected result (win=%d size=%zu)\n",
                    res.win_verify_node, res.accepted.size());
            return 1;
        }
    }

    LOG("tree_rejection: all 7 model-backed tree verification scenarios passed\n");
    return 0;
}

struct parsed_args {
    int n_trials;
    std::vector<char *> argv;
};

static std::optional<parsed_args> parse_n_trials_arg(int argc, char ** argv, int default_n_trials) {
    parsed_args result;
    result.n_trials = default_n_trials;
    result.argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n-trials") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("%s: --n-trials requires a number argument\n", __func__);
                return std::nullopt;
            }
            int value = std::atoi(argv[i + 1]);
            if (value <= 0) {
                LOG_ERR("%s: --n-trials requires a positive number argument\n", __func__);
                return std::nullopt;
            }
            result.n_trials = value;
            i++;
        } else {
            result.argv.push_back(argv[i]);
        }
    }
    result.argv.push_back(nullptr);

    return result;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;

    common_init();

    auto parsed = parse_n_trials_arg(argc, argv, 5000);
    if (!parsed) {
        return 1;
    }
    const int fargc = (int) parsed->argv.size() - 1;

    if (!common_params_parse(fargc, parsed->argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    LOG("Using target model '%s'\n", params.model.path.c_str());

    llama_backend_init();

    int result = 0;
    result |= test_verify_siblings_wor_monte_carlo();
    result |= test_verify_siblings_wor_large_vocab();
    result |= test_speculative_rejection_sampling(params, parsed->n_trials);
    result |= test_tree_rejection_sampling(params);
    if (result == 0) {
        LOG("\nAll tests passed.\n");
    } else {
        LOG("\nSome tests failed.\n");
    }

    llama_backend_free();
    return result;
}
