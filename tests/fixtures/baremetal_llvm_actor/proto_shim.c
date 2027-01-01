/*
 * Bare-metal Actor ABI shim wrapping external freestanding LLVM IR (proto_fsm.ll).
 * Zero libc / libm / malloc dependencies; compiles cleanly to both nvptx64 and host CPU.
 */
#include <stdint.h>
#include "proto_fsm.h"

typedef struct {
    uint32_t driven_val;
    uint32_t step_cnt;
    uint32_t expected_next;
    uint32_t _pad;
} ProtoActorCtx;

typedef struct {
    uint8_t d;
} ProtoIn;

typedef struct {
    uint8_t q;
} ProtoOut;

static int decode_u32_exact(const proto_fsm_val_t *v, uint32_t *out_u32) {
    if (v->tag != BM_TAG_NUMBER) {
        return 0;
    }
    double d = v->num;
    /* NaN check (d != d) + finite u32 bounds + exact integer check without libm */
    if (d != d || d < 0.0 || d > 4294967295.0) {
        return 0;
    }
    uint32_t u = (uint32_t)d;
    if ((double)u != d) {
        return 0;
    }
    *out_u32 = u;
    return 1;
}

void proto_actor_init(void *raw_ctx, uint64_t seed) {
    ProtoActorCtx *ctx = (ProtoActorCtx *)raw_ctx;
    ctx->driven_val = (uint32_t)(seed & 0x3Fu);
    ctx->step_cnt = 0u;
    ctx->expected_next = 0u;
    ctx->_pad = 0u;
}

void proto_actor_drive(void *raw_ctx, void *raw_in) {
    const ProtoActorCtx *ctx = (const ProtoActorCtx *)raw_ctx;
    ProtoIn *in = (ProtoIn *)raw_in;
    in->d = ctx->driven_val & 0xFFu;
}

int32_t proto_actor_step(void *raw_ctx, const void *raw_in, const void *raw_out) {
    ProtoActorCtx *ctx = (ProtoActorCtx *)raw_ctx;
    const ProtoIn *in = (const ProtoIn *)raw_in;
    const ProtoOut *out = (const ProtoOut *)raw_out;

    /* Evaluate external bare-metal kernel: next = (in->d + 3) */
    proto_fsm_inputs_t bm_in;
    bm_in.obs_val.num = (double)(in->d & 0xFFu);
    bm_in.obs_val.u32 = 0u;
    bm_in.obs_val.tag = BM_TAG_NUMBER;
    bm_in.obs_val._pad[0] = 0u;
    bm_in.obs_val._pad[1] = 0u;
    bm_in.obs_val._pad[2] = 0u;

    bm_in.step_en.num = 3.0;
    bm_in.step_en.u32 = 0u;
    bm_in.step_en.tag = BM_TAG_NUMBER;
    bm_in.step_en._pad[0] = 0u;
    bm_in.step_en._pad[1] = 0u;
    bm_in.step_en._pad[2] = 0u;

    proto_fsm_val_t bm_out;
    bm_out.num = 0.0;
    bm_out.u32 = 0u;
    bm_out.tag = BM_TAG_ABSENT;
    bm_out._pad[0] = 0u;
    bm_out._pad[1] = 0u;
    bm_out._pad[2] = 0u;

    int32_t st = proto_fsm_eval(&bm_in, &bm_out);
    if (st != BM_STATUS_OK) {
        return -101;
    }
    uint32_t next_v = 0u;
    if (!decode_u32_exact(&bm_out, &next_v)) {
        return -102;
    }

    /* Check 1-cycle registered DUT echo on steps >= 1 */
    if (ctx->step_cnt > 0u) {
        if ((out->q & 0xFFu) != (ctx->expected_next & 0xFFu)) {
            return -103;
        }
    }
    ctx->expected_next = in->d & 0xFFu;
    ctx->driven_val = next_v & 0xFFu;
    ctx->step_cnt += 1u;
    return 0;
}
