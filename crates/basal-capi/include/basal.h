/* basal C-ABI v1.1.2 */
#ifndef BASAL_H
#define BASAL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BasalEngine BasalEngine;

/* Opens a persistent engine at state_dir (or in-memory when state_dir is NULL/empty).
 * config_json may be NULL or empty for defaults.
 * On error returns NULL and writes a newly allocated error string into *err_out (free with basal_free_str).
 */
BasalEngine* basal_open(const char* state_dir, const char* config_json, char** err_out);

/* Flushes and closes an engine handle. Safe to pass NULL. */
void basal_close(BasalEngine* engine);

/* Evaluates a JSON decision request and returns a newly allocated JSON decision string.
 * Caller must free the returned string with basal_free_str.
 */
char* basal_decide_json(BasalEngine* engine, const char* req_json, char** err_out);

/* Records an outcome for trace_id (with error_sig = 0; backward-compatible ABI).
 * Returns 1 if applied, 0 if trace_id was unknown/expired, -1 on error (with *err_out set).
 */
int32_t basal_outcome(
    BasalEngine* engine,
    uint64_t trace_id,
    float reward,
    int32_t terminal,
    int32_t catastrophic,
    char** err_out
);

/* Records an outcome for trace_id with an explicit error_sig tag.
 * Returns 1 if applied, 0 if trace_id was unknown/expired, -1 on error (with *err_out set).
 */
int32_t basal_outcome_with_sig(
    BasalEngine* engine,
    uint64_t trace_id,
    float reward,
    int32_t terminal,
    int32_t catastrophic,
    uint32_t error_sig,
    char** err_out
);

/* Increments context_version for entity_id and rehabilitates stale vetoes.
 * Returns new context_version (>= 1) on success, or -1 on error.
 */
int32_t basal_bump_version(BasalEngine* engine, const char* entity_id, char** err_out);

/* Returns a newly allocated JSON string with the SN-Switch-DR OPE audit report.
 * Caller must free with basal_free_str.
 */
char* basal_audit_ope_json(BasalEngine* engine, char** err_out);

/* Returns a newly allocated JSON string with runtime EngineStats diagnostics.
 * Caller must free with basal_free_str.
 */
char* basal_stats_json(BasalEngine* engine, char** err_out);

/* Frees any string allocated by basal_* functions. Safe to pass NULL. */
void basal_free_str(char* ptr);

#ifdef __cplusplus
}
#endif

#endif /* BASAL_H */
