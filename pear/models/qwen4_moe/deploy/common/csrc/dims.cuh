#pragma once
#include <cstddef>
#include <cstdint>

#ifndef Q4_ARCH_SM103
#define Q4_ARCH_SM103 0
#endif

#ifndef Q4_KV_FP8
#define Q4_KV_FP8 0
#endif

#if Q4_ARCH_SM103
#define Q4_HAS_MMA_NVF4 0
#else
#define Q4_HAS_MMA_NVF4 1
#endif

#define Q4_HD __host__ __device__

namespace q4 {

constexpr int NTHREADS = 512;
constexpr int NWARP = NTHREADS / 32;
constexpr int MAX_CTAS = 256;

// Qwen4-35B-A3B target model dimensions
constexpr int NLAYER = 40;
constexpr int HID = 2048;
constexpr int NHC = 4;
constexpr int HS = NHC * HID;            // 8192: [4 streams x 2048]
constexpr int HC_LOW = 256;
constexpr int HC_ROWS = HC_LOW + NHC;    // 260: down (256) + inject (4)
constexpr int VOCAB = 248320;
constexpr int TMAX = 8;                  // anchor + 7 speculative drafts

// Gated DeltaNet (30 layers: l % 4 != 3)
constexpr int GDN_QK_HEADS = 16;
constexpr int GDN_V_HEADS = 32;          // 2 value heads per QK head (hv >> 1)
constexpr int GDN_HD = 128;
constexpr int GDN_CONV = 4;
constexpr int GDN_QKV = 8192;            // q 2048 + k 2048 + v 4096
constexpr int GDN_Z = 4096;
constexpr int GDN_QKVZ = GDN_QKV + GDN_Z;  // 12288
constexpr int GDN_BA = 64;               // 32 b rows + 32 a rows
constexpr int GDN_CORE = 4096;           // 32 * 128

// Qwen Sparse Attention (10 layers: l % 4 == 3)
constexpr int QSA_QH = 16;
constexpr int QSA_KVH = 2;
constexpr int QSA_GRP = QSA_QH / QSA_KVH;  // 8 query heads per KV head
constexpr int QSA_HD = 256;
constexpr int QSA_ROT = 64;
constexpr int QSA_KCOL = 8192;           // after 16 heads * (q 256 | gate 256); + 512
constexpr int QSA_VCOL = 8704;           // + 512
constexpr int QSA_IQCOL = 9216;          // + 4 * 128 (512)
constexpr int QSA_IKCOL = 9728;          // + 1 * 128 (128)
constexpr int QSA_QKV_ROWS = 9856;
constexpr int QSA_IH = 4;
constexpr int QSA_ID = 128;
constexpr int QSA_CR = 4;
constexpr int QSA_KB = 512;              // 512 compressed blocks = 2048 token budget
constexpr int QSA_OIN = 4096;            // 16 * 256

// Mixture of Experts (40 layers)
constexpr int NEXP = 256;
constexpr int TOPK = 8;
constexpr int MOE_INTER = 512;
constexpr int MOE_CHUNK = 16;
constexpr int MOE_NCHUNK = MOE_INTER / MOE_CHUNK;  // 32 tiles per expert on SM103
constexpr uint32_t SM103_G_BYTES = 36864;          // weights 32768 + scales 4096
constexpr uint32_t SM103_D_BYTES = 18432;          // 64 groups * (256 + 32)
constexpr uint32_t SM103_TILE_BYTES = SM103_G_BYTES + SM103_D_BYTES;  // 55296
constexpr uint32_t SM103_EXPERT_BYTES = SM103_TILE_BYTES * MOE_NCHUNK;  // 1769472

// PLE / N-gram embedding (layer index 1)
constexpr int PLE_LAYER = 1;
constexpr int PLE_HEADS = 16;
constexpr int PLE_TAB_COLS = 128;        // 16 heads * 128 = 2048
constexpr int PLE_KV_ROWS = HS + HID;    // 8192 key + 2048 value = 10240
constexpr int64_t PLE_EOS = 248044;

// DFlash2 draft model (RadixArk/Qwen4-35B-A3B-Dflash2: 5 causal sliding-window GQA layers)
constexpr int DF_NL = 5;
constexpr int DF_HID = 2048;
constexpr int DF_INTER = 6144;
constexpr int DF_NQH = 16;
constexpr int DF_NKVH = 2;
constexpr int DF_GQA = DF_NQH / DF_NKVH;  // 8
constexpr int DF_HD = 128;
constexpr int DF_QDIM = DF_NQH * DF_HD;   // 2048
constexpr int DF_QKV_ROWS = DF_QDIM + 2 * DF_NKVH * DF_HD;  // 2560
constexpr int DF_KP_ROWS = 512;           // 2 sides * 2 taps * (2048 / 16 = 128 groups)
constexpr int DF_NGRP = 128;
constexpr int DF_FCK = DF_NL * DF_HID;    // 10240
constexpr int DF_RANK = 256;
constexpr int DF_TOPK = 16;
constexpr int DF_NSTEP = 7;
constexpr int DF_WIN_LEFT = 2047;         // sliding_window = 2048 -> [pos - 2047 .. pos]
constexpr int DF_MASK_TOKEN = 248077;

// DFlash2 target tap layers: u_attn (block_input) at 0-based layers 20, 24, 28, 32, 36
Q4_HD constexpr int aux_slot(int layer) {
  return (layer >= 20 && layer <= 36 && ((layer - 20) & 3) == 0) ? ((layer - 20) >> 2) : -1;
}

// Dynamic shared-memory layout (1024-byte aligned, fits <= 99 KB opt-in on SM120/SM121 and 227 KB on SM103)
#if Q4_ARCH_SM103
constexpr uint32_t OWNER_SMEM_BYTES = 1024;
constexpr uint32_t RT_SMEM_BYTES = 2048;
constexpr uint32_t SMEM_TOTAL = 224 * 1024;            // 229,376 B <= 232,448 B on SM103a
constexpr uint32_t PHASE_BEGIN = RT_SMEM_BYTES;
constexpr uint32_t PHASE_SMEM_BYTES = SMEM_TOTAL - PHASE_BEGIN;  // 222 KB
#else
constexpr uint32_t OWNER_SMEM_BYTES = 1024;
constexpr uint32_t RT_SMEM_BYTES = 2048;
constexpr uint32_t SMEM_TOTAL = 96 * 1024;             // 98,304 B <= 101,376 B opt-in on SM120a & SM121a
constexpr uint32_t PHASE_BEGIN = RT_SMEM_BYTES;
constexpr uint32_t PHASE_SMEM_BYTES = SMEM_TOTAL - PHASE_BEGIN;  // 94 KB (96,256 B)
#endif

}  // namespace q4
