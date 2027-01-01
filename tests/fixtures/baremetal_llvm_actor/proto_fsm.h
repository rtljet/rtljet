/* Bare-metal freestanding header (zero-alloc) */
/* Target triple: x86_64-unknown-linux-gnu */
#ifndef BAREMETAL_H_proto_fsm
#define BAREMETAL_H_proto_fsm

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef BM_BARE_METAL_COMMON_MACROS
#define BM_BARE_METAL_COMMON_MACROS
#define BM_TAG_ABSENT 0u
#define BM_TAG_NULL   1u
#define BM_TAG_BOOL   2u
#define BM_TAG_NUMBER 3u
#define BM_TAG_ERROR  4u

#define BM_STATUS_OK              (0)
#define BM_STATUS_ASSEMBLY_ERR    (-1)
#define BM_STATUS_UNSUPPORTED_ERR (-2)
#endif /* BM_BARE_METAL_COMMON_MACROS */

/* Descending-alignment 16-byte stack tri-state value (0 heap allocations) */
typedef struct {
    double num;       /* offset 0..7 : IEEE-754 f64 when tag == BM_TAG_NUMBER */
    uint32_t u32;     /* offset 8..11: bool (0/1) when BOOL, or canonical err_id when ERROR */
    uint8_t tag;      /* offset 12   : BM_TAG_* */
    uint8_t _pad[3];  /* offset 13..15: explicit tail padding */
} proto_fsm_val_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(proto_fsm_val_t) == 16, "proto_fsm_val_t ABI size must be 16 bytes");
_Static_assert(offsetof(proto_fsm_val_t, num) == 0, "proto_fsm_val_t.num offset mismatch");
_Static_assert(offsetof(proto_fsm_val_t, u32) == 8, "proto_fsm_val_t.u32 offset mismatch");
_Static_assert(offsetof(proto_fsm_val_t, tag) == 12, "proto_fsm_val_t.tag offset mismatch");
#elif defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(proto_fsm_val_t) == 16, "proto_fsm_val_t ABI size must be 16 bytes");
static_assert(offsetof(proto_fsm_val_t, num) == 0, "proto_fsm_val_t.num offset mismatch");
static_assert(offsetof(proto_fsm_val_t, u32) == 8, "proto_fsm_val_t.u32 offset mismatch");
static_assert(offsetof(proto_fsm_val_t, tag) == 12, "proto_fsm_val_t.tag offset mismatch");
#endif

typedef struct {
    proto_fsm_val_t step_en; /* port key: step_en */
    proto_fsm_val_t obs_val; /* port key: obs_val */
} proto_fsm_inputs_t;

/* Pointer-only C-ABI entry (never passes/returns structs by value; never unwinds) */
int32_t proto_fsm_eval(const proto_fsm_inputs_t* in, proto_fsm_val_t* out);

/* Canonical P0 primitive-error metadata lookup (0 heap allocation) */
const char* proto_fsm_error_def_key(uint32_t err_id);
const char* proto_fsm_error_code(uint32_t err_id);

#ifdef __cplusplus
}
#endif

#endif /* BAREMETAL_H_proto_fsm */
