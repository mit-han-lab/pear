#pragma once
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "dims.cuh"

namespace q4 {

using bf16 = __nv_bfloat16;

struct HcW {
  const bf16* hc_norm;       // [8192]
  const bf16* down_inject;   // [272, 8192] (rows 0..255 down, 256..259 inject; final mixer: [256, 8192])
  const bf16* up;            // [8192, 256]
  int32_t has_inject;        // 1 for attn/mlp mixers, 0 for final mixer
  int32_t pad;
};

struct GdnW {
  const bf16* in_proj_qkvz;  // [12288, 2048]
  const bf16* in_proj_ba;    // [64, 2048] (32 b + 32 a)
  const bf16* conv1d;        // [8192, 4]
  const float* A_log;        // [32] fp32 (vLLM stores A_log as float32)
  const bf16* dt_bias;       // [32] bf16
  const bf16* norm;          // [128] bf16 (plain weight w, sigmoid gate)
  const bf16* out_proj;      // [2048, 4096]
  float* ssm_run;            // [32, 128, 128] fp32 running start-of-step state + 2 replay records
  bf16* conv_state_base;     // vLLM's paged conv_state tensor base
  float* ssm_state_base;     // vLLM's paged ssm_state tensor base
  int64_t conv_slot_stride;  // elements between state slots in conv_state_base
  int64_t ssm_slot_stride;   // floats between state slots in ssm_state_base
  int32_t conv_state_len;    // rows per slot in conv_state_base (>= 3 + 7 = 10)
  int32_t mamba_group;       // index into StepIn::mamba_slots
};

struct QsaW {
  const bf16* qkv;           // [9856, 2048]
  const bf16* q_norm;        // [256]
  const bf16* k_norm;        // [256]
  const bf16* idx_q_norm;    // [128]
  const bf16* idx_k_norm;    // [128]
  const bf16* o_proj;        // [2048, 4096]
  uint8_t* kv_base;          // vLLM's main KV cache bytes (BF16 or FP8 e4m3)
  int64_t kv_stride_blk;     // byte stride per block in kv_base
  int64_t kv_stride_tok;     // byte stride per token within block in kv_base
  int64_t kv_stride_head;    // byte stride per KV head in kv_base
  bf16* comp_base;           // vLLM's compressed_key_cache [blocks, block_size/4, 1, 128] bf16
  int64_t comp_stride_blk;   // bf16 elements per block
  int64_t comp_stride_row;   // bf16 elements per compressed group row (128)
  bf16* ring_base;           // vLLM's raw_key_cache [blocks, cap(12), 1, 140] bf16
  int64_t ring_stride_blk;   // bf16 elements per block
  int64_t ring_stride_slot;  // bf16 elements per slot (140: 128 key + 3x int64 mrope)
  int32_t block_size;        // manager block tokens (e.g. 1152 for BF16 KV, 2304 for FP8 KV)
  int32_t ring_cap;          // 12
  int32_t kv_group;          // index into StepIn::block_tables for main KV
  int32_t comp_group;        // index into StepIn::block_tables for compressed_key_cache
  int32_t ring_group;        // index into StepIn::block_tables for raw_key_cache
  int32_t pad;
};

struct MoeW {
  const bf16* router;        // [256, 2048]
  const bf16* sg;            // [2048]
  const bf16* se_gate_up;    // [1024, 2048] (gate 512 | up 512)
  const bf16* se_down;       // [2048, 512]
  // SM120/SM121 in-place vLLM weights (0 extra VRAM):
  const uint8_t* w13_weight; // [256, 1024, 1024] uint8
  const uint8_t* w13_scale;  // [256, 8, 32, 512] swizzled ue4m3
  const uint8_t* w2_weight;  // [256, 2048, 256] uint8
  const uint8_t* w2_scale;   // [256, 16, 8, 512] swizzled ue4m3
  const float* w13_scale_2;  // [256] fp32
  const float* w2_scale_2;   // [256] fp32
  const float* a13_scale;    // [256] fp32 (input_scale, shared across experts)
  const float* a2_scale;     // [256] fp32
  int32_t w13_up_first;      // 1 when w13 is [up 512, gate 512] (FLASHINFER), 0 when [gate 512, up 512]
  int32_t pad0;
  // SM103 packed experts arena:
  const uint8_t* packed_experts;  // [256, SM103_EXPERT_BYTES]
  const float* scales2_sm103;     // [256, 4] (gate, up, down, pad)
};

struct LayerTable {
  int32_t kind;  // 0: GDN, 1: QSA
  int32_t pad;
  HcW attn_hc, mlp_hc;
  GdnW gdn;
  QsaW qsa;
  MoeW moe;
};

struct GlobalW {
  const bf16* embed_tokens;       // [248320, 2048] (GPU or UVA pinned host)
  const bf16* lm_head;            // [248320, 2048] BF16 untouched target head
  HcW final_mixer;
  const bf16* rope_cos_sin;       // [max_pos, 64] bf16
  // PLE (layer 1)
  const bf16* ple_kv;             // [10240, 2048]
  const bf16* ple_norm_key;       // [8192]
  const bf16* ple_norm_query;     // [8192]
  const bf16* ple_norm_conv;      // [8192]
  const bf16* ple_conv1d;         // [8192, 4]
  bf16* ple_conv_state_base;      // vLLM's paged PLE short-conv state base
  int64_t ple_conv_slot_stride;   // bf16 elements per slot
  int32_t ple_conv_rows;          // rows per slot (16 for num_spec=7)
  int32_t ple_mamba_group;        // index into StepIn::mamba_slots
  const uint8_t* ngram_table;     // [160003584, 128] FP8 e4m3 (GPU or UVA pinned host)
  const int64_t* ngram_consts;    // [3 mult][16 vocab_sizes][16 offsets]
  float ngram_weight_scale;
  float pad_f;
};

struct Nvfp4Mat {
  const uint8_t* codes;    // [rows, K / 2] row-major e2m1x2
  const uint8_t* scales;   // [rows / 128, K / 64, 512] swizzled ue4m3
  const bf16* bf16_w;      // optional BF16 source on SM103
  float alpha;             // weight_global_scale * input_global_scale
  float inv_in_scale;      // 1.0 / input_global_scale
};

struct DraftLayerW {
  const bf16* in_norm;     // [2048]
  const bf16* post_norm;   // [2048]
  const bf16* q_norm;      // [128]
  const bf16* k_norm;      // [128]
  const bf16* base_a;      // [2, 2, 2048]
  const bf16* base_m;      // [2, 2, 2048]
  const bf16* kp_a;        // [512, 2048] BF16 (small: 2 MB, kept BF16 for exact conv kernels)
  const bf16* kp_m;        // [512, 2048] BF16
  Nvfp4Mat qkv;            // [2560, 2048]
  Nvfp4Mat o_proj;         // [2048, 2048]
  Nvfp4Mat gate_up;        // [12288, 2048]
  Nvfp4Mat down;           // [2048, 6144]
  uint8_t* cache_base;     // vLLM's paged draft KV cache bytes (BF16 or FP8 e4m3)
  int64_t cache_stride_blk;
  int64_t cache_stride_tok;
  int64_t cache_stride_head;
  int32_t cache_is_fp8;    // 1 if draft KV cache is FP8 e4m3, 0 if BF16
  int32_t pad;
};

struct DraftTable {
  DraftLayerW layers[DF_NL];
  Nvfp4Mat fc;             // [2048, 10240]
  Nvfp4Mat ctx_kv;         // [5 * 512 = 2560, 2048] fused K/V of all 5 layers
  Nvfp4Mat draft_lm_head;  // [248320, 2048] NVFP4 draft copy on SM120/121 (BF16 alias on SM103)
  const bf16* hsel_w;      // [256, 2048] BF16 (1 MB)
  const bf16* hidden_norm; // [2048]
  const bf16* final_norm;  // [2048]
  const bf16* pred_cb;     // [248320, 256]
  const bf16* succ_cb;     // [248320, 256]
  const bf16* cos_sin;     // [max_pos, 128] bf16
  int32_t block_size;      // draft KV cache block_size (kernel block tokens)
  int32_t kv_group;        // index into StepIn::block_tables for draft KV cache
};

struct Act {
  bf16* H[2];              // [8][8192]
  bf16* B_attn;            // [8][2048]
  bf16* B_moe;             // [8][2048]
  bf16* J_attn;            // [8][8]
  bf16* J_moe;             // [8][8]
  bf16* u_attn;            // [8][2048]
  bf16* u_moe;             // [8][2048]
  bf16* y;                 // [8][2048]
  bf16* logits;            // [8][248320]
  bf16* aux;               // [5][8][2048]
};

enum ScratchId { SCR_GEMV = 0, SCR_HC, SCR_GDN, SCR_MOE, SCR_QSA, SCR_HEAD, SCR_COUNT };

struct BookTable {
  int32_t* vllm_input_ids;       // input_buffers.input_ids
  int64_t* vllm_positions;       // input_buffers.positions [max_tokens]
  int32_t* vllm_seq_lens;        // input_buffers.seq_lens
  bool* vllm_is_padding;         // input_buffers.is_padding
  int64_t* last_sampled;         // req_states.last_sampled_tokens [max_reqs]
  int64_t* draft_tokens_state;   // speculator.draft_tokens [1, 7]
  int32_t* num_computed;         // req_states.num_computed_tokens.gpu [max_reqs]
  int32_t* all_token_ids;        // req_states.all_token_ids.gpu [max_reqs, all_tok_stride]
  int64_t all_tok_stride;
  int32_t* ngram_context_buf;    // model_state.ngram_context [max_reqs, 2]
  // SpecSampler ring (device + pinned host)
  int64_t* ring_sampled;         // [4][8] device
  int32_t* ring_num_sampled;     // [4] device
  int32_t* ring_num_rejected;    // [4] device
  int64_t* host_sampled;         // [4][8] pinned host UVA
  int32_t* host_num_sampled;     // [4] pinned host UVA
  int32_t* host_flags;           // [4] pinned host UVA
};

constexpr int MAX_KV_GROUPS = 8;
constexpr int MAX_MAMBA_GROUPS = 8;

struct alignas(16) StepIn {
  int32_t T;                     // tokens of this step (1..8)
  int32_t L;                     // ctx + T (updated on-device by PH_BOOK when book_on == 1)
  int32_t ctx;                   // committed tokens before step
  int32_t mamba_block_size;      // tokens of a Mamba state block (0: the states are not paged by block)
  int32_t bank;                  // 0 or 1 replay bank
  int32_t flags;                 // bit 0: first launch step of request; bit 1: run spec_sampler; bit 2: run fused_draft
  int32_t req_idx;               // vLLM request slot row
  int32_t mrope_delta;           // M-RoPE position delta of request
  int32_t ids[TMAX];             // input token ids [T]
  int64_t positions[3][TMAX];    // M-RoPE positions [3][T]
  int32_t ngram_ctx[4];          // [c_{-2}, c_{-1}, 0, 0]
  const int32_t* block_tables[MAX_KV_GROUPS];  // device int32 block-table row per KV cache group
  int32_t mamba_slots[MAX_MAMBA_GROUPS][2];    // [read_slot, write_slot] (prefix caching: the current block's slot)
  const int32_t* mamba_bt[MAX_MAMBA_GROUPS];   // device int32 block-table row per Mamba group (null: write slot only)
  // The previous step's accepted tokens (1..8), device int32, read on a request's later steps only:
  const int32_t* committed_ptr;      // vLLM's count, 1 once it moved the states to a new block (the PLE's conv rows)
  const int32_t* gdn_committed_ptr;  // the count as sampled, which the GDN layers replay their records by
  // SpecSampler & Draft per-step arguments
  float* draft_logits_req;       // [7, 248320] fp32 of request
  int64_t* cached_cand_req;      // [7, 16] int64 of request
  float* realized_scores_req;    // [7, 16] fp32
  int64_t* draft_tokens_out;     // [7] int64 output
  const int64_t* seed_ptr;       // device int64 seed of request
  float temperature;             // >= 0.0f (0.0f = greedy)
  float top_p;                   // (0, 1]
  int32_t top_k;                 // <= 0 or >= VOCAB means full vocab; e.g. 20
  int32_t use_block_verif;       // 1 = Sun et al. block verification, 0 = standard Leviathan
  int32_t ring_slot;             // 0..3
  // Bookkeeping, and the previous step's outputs for the host
  int32_t book_on;               // 1: PH_BOOK populates StepIn + vLLM input_buffers on GPU
  uint32_t prev_pack;            // bit 0: a previous step's ring slot to copy to the host; bits 1..2: the slot
  int32_t prev_seq;              // host ring sequence flag
};

struct PhaseDesc {
  uint16_t id;
  uint16_t layer;
  uint16_t flags;
  uint16_t arg;
};
constexpr uint16_t PF_NOSYNC = 1;

struct StepArgs {
  StepIn* in;                    // mutable device StepIn (updated by host copy or PH_BOOK)
  int32_t nphase;
  int32_t pad0;
  const PhaseDesc* phases;
  const LayerTable* layers;
  GlobalW g;
  DraftTable draft;
  BookTable book;
  Act act;
  void* scratch[SCR_COUNT];
};

enum PhaseId : uint16_t {
  PH_NOP = 0,
  PH_PREV = 2,
  PH_BOOK = 3,
  // Hyper-Connections & PLE (16..31)
  PH_HC_ATTN_P1 = 16,
  PH_HC_ATTN_P2 = 17,
  PH_HC_MLP_P1 = 18,
  PH_HC_MLP_P2 = 19,
  PH_HC_FINAL_P1 = 20,
  PH_HC_FINAL_P2 = 21,
  PH_PLE_KV = 22,
  PH_PLE_GATE = 23,
  PH_PLE_CONV = 24,
  // GDN (48..55)
  PH_GDN_INPROJ = 48,
  PH_GDN_CORE = 49,
  PH_GDN_OUTPROJ = 50,
  // MoE (80..85)
  PH_MOE_ROUTER = 80,
  PH_MOE_EXPERTS = 81,
  PH_MOE_ROUND = 82,
  // QSA (112..120)
  PH_QSA_QKV = 112,
  PH_QSA_SCORE = 114,
  PH_QSA_SELECT = 115,
  PH_QSA_ATTEND = 119,
  PH_QSA_O = 118,
  // LM head, SpecSampler, and DFlash2 Draft (144..175)
  PH_LM_HEAD = 144,
  PH_SS_SCAN = 145,
  PH_SS_VERIFY = 146,
  PH_DF_FC = 150,
  PH_DF_CTXN = 151,
  PH_DF_CTXKV = 152,
  PH_DF_CTXPOST = 153,
  PH_DF_ROWOP_A = 154,
  PH_DF_KP_A = 155,
  PH_DF_QKV = 156,
  PH_DF_ATTEND = 157,
  PH_DF_MERGE = 158,
  PH_DF_O = 159,
  PH_DF_ROWOP_M = 160,
  PH_DF_KP_M = 161,
  PH_DF_GATE_UP = 162,
  PH_DF_DOWN = 163,
  PH_DF_FINAL = 164,
  PH_DF_LMHEAD = 165,
  PH_DF_HSEL = 166,
  PH_DF_TOPK = 167,
  PH_DF_WALK = 168,
};

struct PhaseSmem {
  uint8_t* base;
};

// PTX & synchronization helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float u16_to_f(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  uint32_t r;
  __builtin_memcpy(&r, &v, 4);
  return r;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
#if Q4_ARCH_SM103
struct alignas(32) u64x4 {
  uint64_t a, b, c, d;
};
__device__ __forceinline__ u64x4 ldg256_ef(const void* p) {
  u64x4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d) : "l"(p));
  return r;
}
__device__ __forceinline__ u64x4 ldg256_cg(const void* p) {
  u64x4 r;
  asm volatile("ld.global.cg.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d) : "l"(p));
  return r;
}
__device__ __forceinline__ u64x4 ldg256_el(const void* p) {
  u64x4 r;
  asm volatile("ld.global.L2::evict_last.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d) : "l"(p));
  return r;
}
__device__ __forceinline__ void stg256_el(void* p, u64x4 v) {
  asm volatile("st.global.L2::evict_last.v4.u64 [%0], {%1,%2,%3,%4};"
               ::"l"(p), "l"(v.a), "l"(v.b), "l"(v.c), "l"(v.d) : "memory");
}
__device__ __forceinline__ void stg256_ef(void* p, u64x4 v) {
  asm volatile("st.global.L2::evict_first.v4.u64 [%0], {%1,%2,%3,%4};"
               ::"l"(p), "l"(v.a), "l"(v.b), "l"(v.c), "l"(v.d) : "memory");
}
#endif
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_inval(uint32_t bar) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s_pol(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void prefetch_l2_pol(const void* src, uint32_t bytes, uint64_t pol) {
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(src), "r"(bytes), "l"(pol) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t atom_add_acqrel(uint32_t* p, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#if Q4_ARCH_SM103
// Zero-shuffle 16-row x 8-token x 64-K BF16 Tensor Core dot from two 256-bit weight loads (rows g and g+8)
// and two 128-bit activation loads (token g) at column offset k_base + 16 * (lane & 3).
__device__ __forceinline__ void mma_bf16_k64(float (&c0)[4], float (&c1)[4], const u64x4& s0, const u64x4& s1,
                                             uint4 x0, uint4 x1) {
  uint32_t r0[8], r8[8];
  __builtin_memcpy(r0, &s0, 32);
  __builtin_memcpy(r8, &s1, 32);
  mma_bf16(c0, r0[0], r8[0], r0[1], r8[1], x0.x, x0.y);
  mma_bf16(c1, r0[2], r8[2], r0[3], r8[3], x0.z, x0.w);
  mma_bf16(c0, r0[4], r8[4], r0[5], r8[5], x1.x, x1.y);
  mma_bf16(c1, r0[6], r8[6], r0[7], r8[7], x1.z, x1.w);
}
#endif
__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#if Q4_ARCH_SM103
// Decode 4 packed FP8 E4M3FN bytes into two f16x2 words (byte 0,1 -> lo; byte 2,3 -> hi).
__device__ __forceinline__ void e4m3x4_to_f16x2x2(uint32_t packed, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 h0, h1;\n mov.b32 {h0, h1}, %2;\n"
      " cvt.rn.f16x2.e4m3x2 %0, h0;\n cvt.rn.f16x2.e4m3x2 %1, h1;\n}"
      : "=r"(lo), "=r"(hi) : "r"(packed));
}
// Convert two FP32 values to packed f16x2, clamping finite magnitudes to FP16 range branchlessly.
__device__ __forceinline__ uint32_t f32x2_to_f16x2_fast(float lo, float hi) {
  lo = fminf(fmaxf(lo, -65504.f), 65504.f);
  hi = fminf(fmaxf(hi, -65504.f), 65504.f);
  const __half2 h = __floats2half2_rn(lo, hi);
  uint32_t r;
  __builtin_memcpy(&r, &h, 4);
  return r;
}
__device__ __forceinline__ uint4 bf16x8_to_f16x8_fast(uint4 v) {
  return make_uint4(
      f32x2_to_f16x2_fast(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u)),
      f32x2_to_f16x2_fast(__uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u)),
      f32x2_to_f16x2_fast(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u)),
      f32x2_to_f16x2_fast(__uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u)));
}
// Zero-bank-conflict 32-byte SMEM FP8 read for quarter-warp pairs (even/odd g read opposite 16B halves first).
__device__ __forceinline__ u64x4 load_fp8_smem32_zbc(const uint8_t* ptr, int g_odd) {
  const uint4 u0 = *reinterpret_cast<const uint4*>(ptr + (g_odd ? 16 : 0));
  const uint4 u1 = *reinterpret_cast<const uint4*>(ptr + (g_odd ? 0 : 16));
  const uint4 lo = g_odd ? u1 : u0;
  const uint4 hi = g_odd ? u0 : u1;
  const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  u64x4 out;
  __builtin_memcpy(&out, words, 32);
  return out;
}
// Zero-shuffle 16-row x 8-token x 128-K FP8 (E4M3FN) x FP16 -> FP32 Tensor Core dot.
__device__ __forceinline__ void mma_fp8_k128(float (&c0)[4], float (&c1)[4], const u64x4& s0, const u64x4& s1,
                                             uint4 x0, uint4 x1, uint4 x2, uint4 x3) {
  uint32_t r0[8], r8[8];
  __builtin_memcpy(r0, &s0, 32);
  __builtin_memcpy(r8, &s1, 32);
  const uint32_t xw[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                           x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t a0, a2, a1, a3;
    e4m3x4_to_f16x2x2(r0[i], a0, a2);
    e4m3x4_to_f16x2x2(r8[i], a1, a3);
    if (i & 1) mma_f16(c1, a0, a1, a2, a3, xw[2 * i], xw[2 * i + 1]);
    else mma_f16(c0, a0, a1, a2, a3, xw[2 * i], xw[2 * i + 1]);
  }
}
#endif
#if Q4_HAS_MMA_NVF4
__device__ __forceinline__ void mma_nvf4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
}
#endif
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// The counter accumulates one release reduction per resident CTA and phase.
struct alignas(128) SyncState {
  uint32_t counter;
  uint32_t base_goal;
  uint32_t error;
};
static_assert(offsetof(SyncState, counter) == 0 && offsetof(SyncState, base_goal) == 4 &&
              offsetof(SyncState, error) == 8);
#ifndef Q4_HANDOFF_TIMEOUT_NS
#define Q4_HANDOFF_TIMEOUT_NS 30000000000ull
#endif
constexpr uint32_t HANDOFF_SLOW_POLL = 1u << 16;
constexpr uint32_t HANDOFF_ERROR_POLL_INTERVAL = 256;
constexpr uint32_t HANDOFF_BACKOFF_NS = 256;
__device__ SyncState g_q4_sync;
extern __shared__ __align__(1024) uint8_t g_q4_smem[];

__device__ __forceinline__ void q4_handoff(uint32_t& step_idx) {
  fence_proxy_async();
  __syncthreads();
  ++step_idx;
  if (threadIdx.x == 0) {
    const uint32_t ncta = gridDim.x;
    const uint32_t goal = *reinterpret_cast<uint32_t*>(g_q4_smem + OWNER_SMEM_BYTES) + step_idx * ncta;
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(&g_q4_sync.counter) : "memory");
    uint32_t spins = 0;
    while (static_cast<int32_t>(ld_acquire_u32(&g_q4_sync.counter) - goal) < 0) {
      if ((++spins % HANDOFF_ERROR_POLL_INTERVAL) == 0u && *reinterpret_cast<volatile uint32_t*>(&g_q4_sync.error) != 0u) break;
      // Keep short waits on the acquire-load path. A spin count alone can expire
      // while a slower CTA is still computing a valid phase.
      if (spins == HANDOFF_SLOW_POLL) {
        uint64_t start, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        while (static_cast<int32_t>(ld_acquire_u32(&g_q4_sync.counter) - goal) < 0) {
          if (*reinterpret_cast<volatile uint32_t*>(&g_q4_sync.error) != 0u) break;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
          if (now - start >= Q4_HANDOFF_TIMEOUT_NS) {
            atomicCAS(&g_q4_sync.error, 0u, 1u);
            break;
          }
          __nanosleep(HANDOFF_BACKOFF_NS);
        }
        break;
      }
    }
  }
  __syncthreads();
}

#if Q4_ARCH_SM103
constexpr uint32_t Q4_TMEM_COLS = 512;
constexpr size_t Q4_MOE_Y32_OFF = 16432;
constexpr size_t Q4_MOE_SH32_OFF = Q4_MOE_Y32_OFF + HID * TMAX * sizeof(float);
constexpr int Q4_HC_MIXER_WHOLE_FUSED_MOE = 3;
__device__ __forceinline__ uint32_t q4_tmem_base() {
  return *reinterpret_cast<const uint32_t*>(g_q4_smem + OWNER_SMEM_BYTES + 4);
}

// Asynchronous producer-consumer DAG counters (SM103): ONE monotonic uint32_t counter per chain
// on its own 128B cache line, wrap-safe and timeout-guarded with g_q4_sync.error.
enum DagId : uint32_t {
  DAG_U_MOE = 0,       // Chain 1: HC_MLP(WHOLE) -> MOE_ROUTER
  DAG_U_ATTN = 1,      // Chain 2: HC_ATTN(WHOLE) -> GDN_INPROJ(WHOLE) / QSA_QKV(WHOLE)
  DAG_B_ATTN = 2,      // Chain 3: GDN(WHOLE) / QSA(WHOLE) -> HC_MLP(WHOLE)
  DAG_MOE_DONE = 3,    // Chain 4: MOE_EXPERTS -> HC_ATTN/HC_FINAL(FUSED_MOE)
  DAG_DF_ROW = 4,      // Chain 5 & 8f: DF_ROWOP_A/M/CTXN/FINAL -> DF_KP_A/M/CTXKV/HSEL
  DAG_ROUTER_DONE = 5, // Chain 6: MOE_ROUTER -> MOE_EXPERTS
  DAG_INPROJ_DONE = 6, // Chain 7: GDN inproj -> core; QSA qkv -> score -> (select ->) attend
  DAG_ATTN_CORE = 7,   // Chain 7: GDN core -> outproj; QSA attend -> o_proj
  DAG_DF_GEMV = 8,     // Chain 8: DF_FC/KP_A/KP_M/O/DOWN/CTXKV -> DF_CTXN/QKV/GATE_UP/ROWOP_M/ROWOP_A/FINAL/CTXPOST
  DAG_DF_GATEUP = 9,   // Chain 8e: DF_GATE_UP -> DF_DOWN
  DAG_DF_QKV = 10,     // Chain 8g: DF_QKV -> DF_ATTEND(0); DF_ATTEND(1) -> DF_MERGE
  DAG_DF_AT0 = 11,     // Chain 8g: DF_ATTEND(0) -> DF_ATTEND(1)
  DAG_DF_MERGE = 12,   // Chain 8c: DF_MERGE -> DF_O
  DAG_COUNT = 13,
};

struct alignas(128) DagSlot {
  uint32_t counter;
  uint32_t base_goal;
};

struct alignas(128) DagState {
  DagSlot slot[DAG_COUNT];
};
__device__ DagState g_q4_dag;

constexpr uint16_t Q4_ARG_BASE_MASK = 0x00FFu;
constexpr uint16_t Q4_ARG_DAG_SIG = 0x0100u;   // producer: signal DAG counter on completion
constexpr uint16_t Q4_ARG_DAG_WAIT = 0x0200u;  // consumer: wait on DAG counter after weight preload

__device__ __forceinline__ uint32_t* q4_dag_used_smem() {
  return reinterpret_cast<uint32_t*>(g_q4_smem + OWNER_SMEM_BYTES + 12);
}

__device__ __forceinline__ uint32_t* q4_dag_goal_smem(uint32_t id) {
  return reinterpret_cast<uint32_t*>(g_q4_smem + OWNER_SMEM_BYTES + 16 + 4 * id);
}

__device__ __forceinline__ void q4_dag_signal(uint32_t id) {
  // Caller MUST have executed __syncthreads() after all global stores by CTA threads.
  if (threadIdx.x == 0) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(&g_q4_dag.slot[id].counter) : "memory");
  }
}

__device__ __forceinline__ void q4_dag_wait(uint32_t id) {
  if (threadIdx.x == 0) {
    const uint32_t goal = *q4_dag_goal_smem(id);
    const uint32_t* ctr = &g_q4_dag.slot[id].counter;
    uint32_t spins = 0;
    while (static_cast<int32_t>(ld_acquire_u32(ctr) - goal) < 0) {
      if ((++spins % HANDOFF_ERROR_POLL_INTERVAL) == 0u &&
          *reinterpret_cast<volatile uint32_t*>(&g_q4_sync.error) != 0u) break;
      if (spins == HANDOFF_SLOW_POLL) {
        uint64_t start, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        while (static_cast<int32_t>(ld_acquire_u32(ctr) - goal) < 0) {
          if (*reinterpret_cast<volatile uint32_t*>(&g_q4_sync.error) != 0u) break;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
          if (now - start >= Q4_HANDOFF_TIMEOUT_NS) {
            atomicCAS(&g_q4_sync.error, 0u, 1u);
            break;
          }
          __nanosleep(HANDOFF_BACKOFF_NS);
        }
        break;
      }
    }
  }
  __syncthreads();
}

__device__ __noinline__ void q4_dag_barrier(uint32_t id) {
  if (threadIdx.x == 0) {
    *q4_dag_goal_smem(id) += gridDim.x;
    *q4_dag_used_smem() = 1u;
  }
  fence_proxy_async();
  __syncthreads();
  q4_dag_signal(id);
  q4_dag_wait(id);
}

constexpr int Q4_MOE_H_STAGES = 4;
constexpr int Q4_MOE_GPB = 2;
constexpr uint32_t Q4_MOE_BAR_MAGIC = 0x51344D42u;
struct alignas(64) Q4MoePersistent {
  uint64_t ready[Q4_MOE_H_STAGES];
  uint64_t consumed[Q4_MOE_H_STAGES];
  uint64_t scales_ready[Q4_MOE_H_STAGES];
  uint64_t scales_loaded[Q4_MOE_H_STAGES];
  uint64_t gate_done[Q4_MOE_GPB];
  uint64_t h_ready[Q4_MOE_GPB];
  uint64_t projected;
  uint64_t epi_done;
  uint64_t route_done;
  uint64_t prep_done;
  uint32_t slot_par;
  uint32_t gate_cnt[Q4_MOE_GPB];
  uint32_t exp_cnt;
  uint32_t route_cnt;
  uint32_t prep_cnt;
  uint32_t magic;
};
constexpr size_t Q4_MOE_PERSIST_OFF = OWNER_SMEM_BYTES + 128;
constexpr size_t Q4_DF_PERSIST_OFF = OWNER_SMEM_BYTES + 512;
static_assert(OWNER_SMEM_BYTES + 16 + 4 * DAG_COUNT <= Q4_MOE_PERSIST_OFF,
              "DAG goals and persistent MoE mbarriers must not overlap");
static_assert(Q4_MOE_PERSIST_OFF + sizeof(Q4MoePersistent) <= Q4_DF_PERSIST_OFF,
              "persistent MoE and draft TMA mbarriers must not overlap");
__device__ __forceinline__ Q4MoePersistent* q4_moe_persistent() {
  return reinterpret_cast<Q4MoePersistent*>(g_q4_smem + Q4_MOE_PERSIST_OFF);
}
__device__ __forceinline__ void q4_moe_bars_init(Q4MoePersistent* p, bool set_magic) {
  for (int slot = 0; slot < Q4_MOE_H_STAGES; ++slot) {
    mbar_init(smem_u32(&p->ready[slot]), 1);
    mbar_init(smem_u32(&p->consumed[slot]), 1);
    mbar_init(smem_u32(&p->scales_ready[slot]), 1);
    mbar_init(smem_u32(&p->scales_loaded[slot]), 1);
  }
  for (int i = 0; i < Q4_MOE_GPB; ++i) {
    mbar_init(smem_u32(&p->gate_done[i]), 1);
    mbar_init(smem_u32(&p->h_ready[i]), 1);
    p->gate_cnt[i] = 0u;
  }
  mbar_init(smem_u32(&p->projected), 1);
  mbar_init(smem_u32(&p->epi_done), 1);
  mbar_init(smem_u32(&p->route_done), 1);
  mbar_init(smem_u32(&p->prep_done), 1);
  p->slot_par = 0u;
  p->exp_cnt = 0u;
  p->route_cnt = 0u;
  p->prep_cnt = 0u;
  p->magic = set_magic ? Q4_MOE_BAR_MAGIC : 0u;
  mbar_fence_init();
}
__device__ __forceinline__ void q4_moe_bars_inval(Q4MoePersistent* p) {
  for (int slot = 0; slot < Q4_MOE_H_STAGES; ++slot) {
    mbar_inval(smem_u32(&p->ready[slot]));
    mbar_inval(smem_u32(&p->consumed[slot]));
    mbar_inval(smem_u32(&p->scales_ready[slot]));
    mbar_inval(smem_u32(&p->scales_loaded[slot]));
  }
  for (int i = 0; i < Q4_MOE_GPB; ++i) {
    mbar_inval(smem_u32(&p->gate_done[i]));
    mbar_inval(smem_u32(&p->h_ready[i]));
  }
  mbar_inval(smem_u32(&p->projected));
  mbar_inval(smem_u32(&p->epi_done));
  mbar_inval(smem_u32(&p->route_done));
  mbar_inval(smem_u32(&p->prep_done));
  p->magic = 0u;
}
constexpr int Q4_DF_TMA_MAX_STAGES = 4;
constexpr uint32_t Q4_DF_BAR_MAGIC = 0x51344446u;
struct alignas(64) Q4DraftTmaPersistent {
  uint64_t bar[Q4_DF_TMA_MAX_STAGES];
  uint32_t par_mask;
  uint32_t magic;
};
static_assert(Q4_DF_PERSIST_OFF + sizeof(Q4DraftTmaPersistent) <= PHASE_BEGIN,
              "persistent draft TMA mbarriers must fit before PHASE_BEGIN");
__device__ __forceinline__ Q4DraftTmaPersistent* q4_df_persistent() {
  return reinterpret_cast<Q4DraftTmaPersistent*>(g_q4_smem + Q4_DF_PERSIST_OFF);
}
__device__ __forceinline__ void q4_df_bars_init(Q4DraftTmaPersistent* p, bool set_magic) {
  for (int s = 0; s < Q4_DF_TMA_MAX_STAGES; ++s) {
    mbar_init(smem_u32(&p->bar[s]), 1);
  }
  p->par_mask = 0u;
  p->magic = set_magic ? Q4_DF_BAR_MAGIC : 0u;
  mbar_fence_init();
}
__device__ __forceinline__ void q4_df_bars_inval(Q4DraftTmaPersistent* p) {
  for (int s = 0; s < Q4_DF_TMA_MAX_STAGES; ++s) {
    mbar_inval(smem_u32(&p->bar[s]));
  }
  p->magic = 0u;
}
#endif

template <typename Dispatch>
__global__ __launch_bounds__(NTHREADS, 1) void q4_step_kernel(const StepArgs* __restrict__ args_ptr) {
  const StepArgs& a = *args_ptr;
  if (threadIdx.x == 0) {
    *reinterpret_cast<uint32_t*>(g_q4_smem + OWNER_SMEM_BYTES) = *reinterpret_cast<const volatile uint32_t*>(&g_q4_sync.base_goal);
  }
#if Q4_ARCH_SM103
  if (threadIdx.x == 0) *q4_dag_used_smem() = 0u;
  if (threadIdx.x < DAG_COUNT) {
    *q4_dag_goal_smem(threadIdx.x) = *reinterpret_cast<const volatile uint32_t*>(&g_q4_dag.slot[threadIdx.x].base_goal);
  }
  if ((threadIdx.x >> 5) == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 ::"r"(smem_u32(g_q4_smem + OWNER_SMEM_BYTES + 4)), "n"(Q4_TMEM_COLS) : "memory");
  }
  if (threadIdx.x == 0) {
    q4_moe_bars_init(q4_moe_persistent(), true);
    q4_df_bars_init(q4_df_persistent(), true);
  }
  fence_proxy_async();
#endif
  __syncthreads();

  PhaseSmem ps{g_q4_smem + PHASE_BEGIN};
  const int nphase = a.nphase;
  const PhaseDesc* phases = a.phases;
  uint32_t step_idx = 0;
  PhaseDesc cur = nphase > 0 ? phases[0] : PhaseDesc{0, 0, 0, 0};

  for (int i = 0; i < nphase; ++i) {
    PhaseDesc nxt{0, 0, 0, 0};
    if (i + 1 < nphase) {
      uint64_t raw;
      asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(raw) : "l"(phases + i + 1));
      __builtin_memcpy(&nxt, &raw, sizeof(PhaseDesc));
    }
#if Q4_ARCH_SM103
    if (cur.id == PH_MOE_ROUND && i + 1 < nphase && (cur.flags & PF_NOSYNC) == 0 &&
        (nxt.id == PH_HC_ATTN_P1 || nxt.id == PH_HC_FINAL_P1) && nxt.arg == 2) {
      // Fallback fusion when a program starts at PH_MOE_ROUND (without preceding PH_MOE_EXPERTS).
      nxt.arg = Q4_HC_MIXER_WHOLE_FUSED_MOE;
      cur = nxt;
      continue;
    }
    if (i + 1 < nphase && (cur.flags & PF_NOSYNC) == 0) {
      uint32_t dag_id = DAG_COUNT;
      uint32_t dag_prod = 0u;
      const uint16_t cur_base = cur.arg & Q4_ARG_BASE_MASK;
      if (cur.id == PH_HC_MLP_P1 && cur_base == 2 &&
          nxt.id == PH_MOE_ROUTER && nxt.arg == 0 && nxt.layer == cur.layer) {
        // Chain 1 (40x): HC_MLP(WHOLE) -> MOE_ROUTER
        cur.arg |= Q4_ARG_DAG_SIG;
        nxt.arg |= Q4_ARG_DAG_WAIT;
        dag_id = DAG_U_MOE;
        dag_prod = gridDim.x < 128u ? gridDim.x : 128u;
      } else if (cur.id == PH_HC_ATTN_P1 && (cur_base == 2 || cur_base == Q4_HC_MIXER_WHOLE_FUSED_MOE) &&
                 (nxt.id == PH_GDN_INPROJ || nxt.id == PH_QSA_QKV) && nxt.arg == 1 && nxt.layer == cur.layer) {
        // Chain 2 (40x): HC_ATTN(WHOLE) -> GDN_INPROJ(WHOLE) / QSA_QKV(WHOLE)
        cur.arg |= Q4_ARG_DAG_SIG;
        nxt.arg |= Q4_ARG_DAG_WAIT;
        dag_id = DAG_U_ATTN;
        dag_prod = gridDim.x < 128u ? gridDim.x : 128u;
      } else if ((cur.id == PH_GDN_INPROJ || cur.id == PH_QSA_QKV) && cur_base == 1 &&
                 nxt.id == PH_HC_MLP_P1 && nxt.arg == 2 && nxt.layer == cur.layer) {
        // Chain 3 (40x): GDN/QSA(WHOLE) -> HC_MLP(WHOLE)
        cur.arg |= Q4_ARG_DAG_SIG;
        nxt.arg |= Q4_ARG_DAG_WAIT;
        dag_id = DAG_B_ATTN;
        dag_prod = gridDim.x;
      } else if (cur.id == PH_MOE_ROUTER && cur_base == 0 &&
                 nxt.id == PH_MOE_EXPERTS && nxt.arg == 0 && nxt.layer == cur.layer) {
        // Chain 6 (40x): MOE_ROUTER -> MOE_EXPERTS
        cur.arg |= Q4_ARG_DAG_SIG;
        nxt.arg |= Q4_ARG_DAG_WAIT;
        dag_id = DAG_ROUTER_DONE;
        dag_prod = gridDim.x;
      } else if (cur.id == PH_MOE_EXPERTS && cur_base == 0 && i + 2 < nphase &&
                 nxt.id == PH_MOE_ROUND && (nxt.flags & PF_NOSYNC) == 0) {
        // Chain 4 (39x): MOE_EXPERTS -> fused (PH_MOE_ROUND + HC_ATTN/HC_FINAL)
        PhaseDesc nxt2;
        uint64_t raw2;
        asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(raw2) : "l"(phases + i + 2));
        __builtin_memcpy(&nxt2, &raw2, sizeof(PhaseDesc));
        if ((nxt2.id == PH_HC_ATTN_P1 || nxt2.id == PH_HC_FINAL_P1) && nxt2.arg == 2) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt = nxt2;
          nxt.arg = Q4_HC_MIXER_WHOLE_FUSED_MOE | Q4_ARG_DAG_WAIT;
          ++i;
          dag_id = DAG_MOE_DONE;
          dag_prod = gridDim.x;
        }
      } else if (cur.id >= PH_DF_FC && (__ldcg(&a.in->flags) & 4) != 0) {
        // Chains 5 & 8 (59x in Draft): break the Draft barrier wall + park weights across layers!
        if (cur.id == PH_DF_FC && cur_base == 0 && nxt.id == PH_DF_CTXN && nxt.arg == 0) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_GEMV;
          dag_prod = gridDim.x;
        } else if (cur.id == PH_DF_CTXN && cur_base == 0 && nxt.id == PH_DF_CTXKV && nxt.arg == 0) {
          const uint32_t nrows = static_cast<uint32_t>(__ldcg(&a.in->T));
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_ROW;
          dag_prod = gridDim.x < nrows ? gridDim.x : nrows;
        } else if (cur.id == PH_DF_CTXKV && cur_base == 0 && nxt.id == PH_DF_CTXPOST && nxt.arg == 0) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_GEMV;
          dag_prod = gridDim.x;
        } else if (((cur.id == PH_DF_ROWOP_A && nxt.id == PH_DF_KP_A) ||
                    (cur.id == PH_DF_ROWOP_M && nxt.id == PH_DF_KP_M)) &&
                   cur_base == 0 && nxt.arg == 0 && nxt.layer == cur.layer) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_ROW;
          dag_prod = gridDim.x < 8u ? gridDim.x : 8u;
        } else if (((cur.id == PH_DF_KP_A && nxt.id == PH_DF_QKV) ||
                    (cur.id == PH_DF_KP_M && nxt.id == PH_DF_GATE_UP) ||
                    (cur.id == PH_DF_O && nxt.id == PH_DF_ROWOP_M)) &&
                   cur_base == 0 && nxt.arg == 0 && nxt.layer == cur.layer) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_GEMV;
          dag_prod = gridDim.x;
        } else if (cur.id == PH_DF_QKV && cur_base == 0 && nxt.id == PH_DF_ATTEND && nxt.arg == 0 &&
                   nxt.layer == cur.layer) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_QKV;
          dag_prod = gridDim.x;
        } else if (cur.id == PH_DF_ATTEND && cur_base == 0 && nxt.id == PH_DF_ATTEND && nxt.arg == 1 &&
                   nxt.layer == cur.layer) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_AT0;
          dag_prod = gridDim.x < 10u ? gridDim.x : 10u;
        } else if (cur.id == PH_DF_ATTEND && cur_base == 1 && nxt.id == PH_DF_MERGE && nxt.arg == 0 &&
                   nxt.layer == cur.layer) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_QKV;
          dag_prod = gridDim.x;
        } else if (cur.id == PH_DF_MERGE && cur_base == 0 && nxt.id == PH_DF_O && nxt.arg == 0 &&
                   nxt.layer == cur.layer) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_MERGE;
          dag_prod = gridDim.x < 128u ? gridDim.x : 128u;
        } else if (cur.id == PH_DF_GATE_UP && cur_base == 0 && nxt.id == PH_DF_DOWN && nxt.arg == 0 &&
                   nxt.layer == cur.layer) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_GATEUP;
          dag_prod = gridDim.x;
        } else if (cur.id == PH_DF_DOWN && cur_base == 0 && nxt.arg == 0 &&
                   ((nxt.id == PH_DF_ROWOP_A && nxt.layer == cur.layer + 1) ||
                    (nxt.id == PH_DF_FINAL && cur.layer == DF_NL - 1))) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_GEMV;
          dag_prod = gridDim.x;
        } else if (cur.id == PH_DF_FINAL && cur_base == 0 && nxt.id == PH_DF_HSEL && nxt.arg == 0) {
          cur.arg |= Q4_ARG_DAG_SIG;
          nxt.arg |= Q4_ARG_DAG_WAIT;
          dag_id = DAG_DF_ROW;
          dag_prod = gridDim.x < 8u ? gridDim.x : 8u;
        }
      }
      if (dag_id != DAG_COUNT) {
        // Update SMEM goal BEFORE Dispatch::run so ZERO extra registers stay live across the call!
        // Safe because no phase ever waits on and signals the same DagId slot.
        if (threadIdx.x == 0) {
          *q4_dag_goal_smem(dag_id) += dag_prod;
          *q4_dag_used_smem() = 1u;
        }
        cur.flags |= PF_NOSYNC;
      }
    }
#endif
    Dispatch::run(cur.id, a, cur.layer, cur.arg, ps);
#if Q4_ARCH_SM103
    if ((i + 1 < nphase && (cur.flags & PF_NOSYNC) == 0) ||
        (i + 1 == nphase && step_idx == 0u && *q4_dag_used_smem() != 0u)) {
      q4_handoff(step_idx);
    } else if (i + 1 < nphase) {
      fence_proxy_async();
      __syncthreads();
    }
#else
    if (i + 1 < nphase && (cur.flags & PF_NOSYNC) == 0) {
      q4_handoff(step_idx);
    }
#endif
    cur = nxt;
  }

#if Q4_ARCH_SM103
  __syncthreads();
  if (threadIdx.x == 0) {
    q4_moe_bars_inval(q4_moe_persistent());
    q4_df_bars_inval(q4_df_persistent());
  }
  if ((threadIdx.x >> 5) == 0) {
    const uint32_t tm = q4_tmem_base();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tm), "n"(Q4_TMEM_COLS) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (blockIdx.x == 0 && threadIdx.x < DAG_COUNT) {
    *reinterpret_cast<volatile uint32_t*>(&g_q4_dag.slot[threadIdx.x].base_goal) = *q4_dag_goal_smem(threadIdx.x);
  }
#endif
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *reinterpret_cast<volatile uint32_t*>(&g_q4_sync.base_goal) += step_idx * gridDim.x;
  }
}

}  // namespace q4
