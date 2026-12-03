#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_backend_sched_plan * ggml_backend_sched_plan_t;

// Capture a reusable execution plan for a single-split, single-copy scheduled graph.
// Returns NULL if the graph cannot be captured independently of scheduler scratch state.
GGML_API ggml_backend_sched_plan_t ggml_backend_sched_plan_capture(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
GGML_API void                      ggml_backend_sched_plan_free(ggml_backend_sched_plan_t plan);
GGML_API bool                      ggml_backend_sched_plan_is_valid(ggml_backend_sched_t sched, ggml_backend_sched_plan_t plan);
GGML_API enum ggml_status          ggml_backend_sched_plan_compute_async(ggml_backend_sched_t sched, ggml_backend_sched_plan_t plan);

#ifdef __cplusplus
}
#endif
