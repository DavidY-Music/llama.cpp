#pragma once

#include "llama.h"
#include "common.h"

#include <functional>
#include <random>
#include <vector>

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_tree_node {
    llama_token tok         = LLAMA_TOKEN_NULL;
    int32_t     parent      = -1;      // -1 for root (node 0)
    int32_t     depth       = 0;       // 0 for root, 1..max_draft for draft nodes
    float       step_p      = 1.0f;    // conditional probability p(tok | parent) from draft logits
    float       cum_p       = 1.0f;    // cumulative path probability from root
    uint32_t    seq_mask    = 0;       // bitmask of branch seq_ids [0..max_branches-1]
    int32_t     primary_seq = 0;       // lowest set seq_id in seq_mask
};

struct common_speculative_tree {
    std::vector<common_speculative_tree_node> nodes; // node 0 = root (id_last)
    int32_t max_branches = 1;                        // 1..6 active branches in this tree
    int32_t n_dft_steps  = 0;                        // frontier steps executed
    bool    probabilistic = false;
    std::vector<std::vector<llama_token_data>> node_q;
};

struct common_speculative_tree_ev_params {
    bool      enabled  = true;
    llama_pos ctx_pos  = 0;
    float     req_temp = 1.0f;
};

struct common_speculative_tree_cand {
    llama_token tok = LLAMA_TOKEN_NULL;
    float       p   = 0.0f;
};

using common_speculative_tree_eval_fn = std::function<bool(
    const std::vector<int32_t> & frontier,
    int32_t step,
    std::vector<std::vector<common_speculative_tree_cand>> & out_top)>;

using common_speculative_tree_q_eval_fn = std::function<bool(
    const std::vector<int32_t> & frontier,
    int32_t step,
    std::vector<std::vector<llama_token_data>> & out_q)>;

// build a speculative draft tree using a caller-supplied frontier evaluator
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
    std::vector<int32_t> * out_in_h_rows = nullptr,
    int32_t root_h_row = 0,
    const int32_t * scratch_rows = nullptr,
    int32_t scratch_stride = 0,
    const common_speculative_tree_ev_params * ev_params = nullptr);

// build a probabilistic speculative draft tree using without-replacement root sampling
bool common_speculative_build_tree_probabilistic(
    llama_token root_tok,
    int32_t max_draft,
    int32_t n_min,
    int32_t eff_branches,
    const common_speculative_tree_q_eval_fn & eval_q_fn,
    std::mt19937 & rng,
    common_speculative_tree & out_tree,
    std::vector<int32_t> * out_in_h_rows = nullptr,
    int32_t root_h_row = 0,
    const int32_t * scratch_rows = nullptr,
    int32_t scratch_stride = 0,
    const common_speculative_tree_ev_params * ev_params = nullptr);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // generated draft tree when tree MTP is active; nullptr uses linear result
    struct common_speculative_tree * result_tree = nullptr;

    // target filters for probabilistic draft alignment (0/1.0/0.0 = disabled)
    int32_t top_k = 0;
    float   top_p = 1.0f;
    float   min_p = 0.0f;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// return true if any active speculative implementation reads the full prompt tokens during drafting
bool common_speculative_needs_prompt(const common_speculative * spec);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// update device state row after tree verification without trimming shared KV
void common_speculative_accept_tree(struct common_speculative * spec, llama_seq_id seq_id, int32_t win_verify_row);

void common_speculative_set_tree_enabled(struct common_speculative * spec, bool enabled);
bool common_speculative_is_tree_enabled(const struct common_speculative * spec);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
