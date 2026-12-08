#include <ATen/core/Tensor.h>
#include <ATen/core/stack.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda/std/array>
#include <cuda_runtime.h>

#include <optional>
#include <type_traits>
#include <utility>

#include "static_fp8.cuh"
#include "sync.cuh"

namespace {

using BFloat = __nv_bfloat16;
namespace cg = cooperative_groups;

struct Shape {
  static constexpr int cache_line_bytes = 128;  // Bytes covered by a global prefetch hint.
  static constexpr int heads = 16, value_heads = 48, width = 128;  // Unsharded key and value heads.
  static constexpr int group = value_heads / heads;  // Value heads that share each Q/K window.
  static constexpr int channels = (2 * heads + value_heads) * width;
  static constexpr int taps = 3, verify_steps = 8;  // Earlier convolution inputs and tokens per draft block.
  static constexpr int warp = 32, row_lanes = 8;  // Lanes sharing a recurrent state row.
  static constexpr int decode_head_threads = 128, decode_rows = 2, decode_residency = 2;  // Per-head decode tile.
  static constexpr int decode_tile_max_batch = 4;  // Batch limit for one decode CTA per value head.
  static constexpr int whole_head_threads = 2 * width, whole_head_residency = 2;  // Separate Q and K lane groups.
  static constexpr int recorded_threads = 4 * width;  // Separate Q, K, V and rate groups for each recorded head.
  static constexpr int recorded_residency = 2;  // Resident recorded value heads per SM.
  static constexpr int whole_head_max_batch = 6;  // Batch limit for a single register tile per value head.
  // Leading CTAs split a padded sequence into contiguous output slices.
  static constexpr int decode_padding_ctas = 2, verify_padding_ctas = value_heads / 2;
  static constexpr int register_rows = 4, verify_residency = 5;  // Register rows per lane and resident blocks per SM.
  static constexpr int replay_residency = 4;  // Resident four-row replay CTAs per SM.
  static constexpr int replay_pair_min_batch = 64;  // Batch crossover for the two-row replay tile.
  static constexpr int replay_pair_rows = 2;  // Register rows sharing a reduction in each lane group of the tiled replay.
  static constexpr int vector_width = sizeof(float4) / sizeof(float), chunks = width / (row_lanes * vector_width);
  static constexpr unsigned mask = 0xffffffffu;
  static constexpr float l2_eps = 1e-6f, softplus_threshold = 20.f;  // FLA normalization and softplus conventions.
};

struct Parameters {
  const BFloat *qkvz, *ba, *weight;
  const float* a_log;
  const void *dt_bias, *norm_weight;
  void* output;
  BFloat* conv;
  float* state;
  const int *slots, *accepted_len;
  int64_t qkvz_row, ba_row, state_slot, conv_slot, channel_stride, tap_stride, slot_stride, count_stride;
  float norm_eps;
  bool bias_is_float, norm_is_float;
  int64_t output_row;
};

struct RecordTable {
  BFloat* records;
  const int *rows, *counts, *parity;
  int64_t request_stride, copy_stride;
  int block_size;
  const float* output_scale;
};

class RecordedHead;

template <int Steps, int HeadThreads, int Rows, bool IsReplay = false>
class HeadTile : public Shape {
  friend class RecordedHead;
  static constexpr int row_groups = HeadThreads / row_lanes;
  static constexpr int head_warps = HeadThreads / warp;
  static constexpr int steps_per_warp = (Steps + head_warps - 1) / head_warps;
  static_assert(Steps == 1 || head_warps >= Steps || Steps % head_warps == 0);
  // Verification interleaves independent rows at each key chunk.
  static constexpr int parallel_rows = Steps == verify_steps ? Rows : 1;
  static constexpr int lanes_per_result = row_lanes / parallel_rows;
  // Decode broadcasts each value across its lanes and keeps its output in a separate row.
  static constexpr int output_row_offset = Steps == 1 ? 1 : 0;
  static_assert(width % (row_groups * Rows) == 0);

 public:
  struct alignas(alignof(float4)) Vectors {
    float rows[Steps][IsReplay ? width : 2 * width];  // A key alone or a query followed by its key.
  };

  struct Recurrence {
    float rows[Steps + output_row_offset][width];
    float decay[Steps], beta[Steps];
  };

  struct alignas(alignof(float4)) GatedOutput : Recurrence {
    BFloat gates[Steps][width];
    float norm_weights[width];
  };
  using Workspace = std::conditional_t<IsReplay, Recurrence, GatedOutput>;

  struct DecodeWorkspace {
    Vectors qk;
    Workspace value[group];
  };

  template <bool IsFp8>
  __device__ static void run_decode_group(const Parameters& p, DecodeWorkspace& sm, const float* output_scale) {
    static_assert(Steps == 1);
    const int seq = blockIdx.y, key_head = blockIdx.x;
    const int rank = threadIdx.x / HeadThreads, tid = threadIdx.x % HeadThreads;
    const int head = key_head * group + rank;
    pdl_wait();
    pdl_launch_next();
    const int slot = p.slots[seq * p.slot_stride];
    if (slot <= 0) {
      clear_padding<decode_padding_ctas, group * HeadThreads, IsFp8>(p, seq, key_head, threadIdx.x);
      return;
    }

    prefetch_projections(p, seq, tid, key_head, head, rank == 0);
    float* base = p.state + slot * p.state_slot + head * width * width;
    float4 state[Rows][chunks];
    load_state(base, state);
    Workspace& value = sm.value[rank];
    prepare_queries_keys(p, sm.qk, slot, key_head, seq);
    prepare_values(p, value, slot, head, seq, 1);
    stage_output(p, value, head, seq);
    __syncthreads();
    normalize_queries_keys(sm.qk);
    __syncthreads();

    constexpr int tile_rows = Rows * row_groups;
#pragma unroll 1
    for (int row = 0; row < width - tile_rows; row += tile_rows) {
      advance<true>(value, sm.qk, state, base, 1, row);
    }
    advance(value, sm.qk, state, base, 1, width - tile_rows);
    __syncthreads();
    write_output<IsFp8>(p, value, head, seq, Steps, output_scale);
  }

  template <bool IsPreview = false, bool IsFp8 = false>
  __device__ static void run_head_tile(const Parameters& p, Workspace& value, Vectors& qk,
                                       const float* output_scale = nullptr) {
    static_assert(HeadThreads == width || HeadThreads == whole_head_threads);
    static_assert(!IsPreview || Steps == verify_steps);
    constexpr int channel_count = 2 * width / HeadThreads;
    const int seq = blockIdx.y, head = blockIdx.x, key_head = head / group, token = seq * Steps;
    pdl_wait();
    pdl_launch_next();
    if constexpr (Steps == 1) prefetch_projections(p, token, threadIdx.x, key_head, head, true);
    const int slot = p.slots[seq * p.slot_stride];
    if (slot <= 0) {
      clear_padding<Steps == 1 ? value_heads : verify_padding_ctas, HeadThreads, IsFp8>(p, seq, head, threadIdx.x);
      return;
    }

    if constexpr (Steps == verify_steps) prefetch_projections(p, token, threadIdx.x, key_head, head, true);
    const int count = IsPreview ? 0 : (Steps == 1 ? 1 : p.accepted_len[seq * p.count_stride]);
    const int first_channel = (key_head + threadIdx.x / width * heads) * width + threadIdx.x % width;
    const auto windows = [&]() {
      if constexpr (channel_count == 1) {
        return cuda::std::array{ConvWindow(p, slot, first_channel)};
      } else {
        return cuda::std::array{ConvWindow(p, slot, first_channel), ConvWindow(p, slot, first_channel + heads * width)};
      }
    }();
    const auto cluster = cg::this_cluster();

    // All three value heads snapshot their old Q/K taps before the owner updates the window.
    if (count > 0) cluster.barrier_arrive();
    float* base = p.state + slot * p.state_slot + head * width * width;
    float4 state[Rows][chunks];
    stage_output(p, value, head, token);
    prepare_values(p, value, slot, head, token, count);
    if constexpr (Steps == 1) load_state(base, state);

    const BFloat* input = p.qkvz + token * p.qkvz_row + first_channel;
    Taps tails[channel_count];
#pragma unroll
    for (int part = 0; part < channel_count; ++part) {
      const int offset = part * heads * width;
      const int column = threadIdx.x + part * HeadThreads;
      tails[part] = windows[part].convolve(p, column, input + offset, qk.rows);
    }
    if (count > 0) {
      cluster.barrier_wait();
      if (cluster.block_rank() == 0) {
#pragma unroll
        for (int part = 0; part < channel_count; ++part) {
          windows[part].commit(p, input + part * heads * width, count, tails[part]);
        }
      }
    }

    // Fetch the first verify tile after the shared Q/K tap window has retired.
    if constexpr (Steps == verify_steps) load_state(base, state);

    // Normalization reads Q/K projections written by other warps in this CTA.
    __syncthreads();
    normalize_queries_keys(qk);
    __syncthreads();

    advance_tiles<IsFp8>(p, value, qk, state, base, head, token, count, output_scale);
  }

  __device__ static void run_replay(const Parameters& p, Workspace& value, Vectors& keys) {
    static_assert(IsReplay && (HeadThreads == width || HeadThreads == whole_head_threads));
    const int seq = blockIdx.y, head = blockIdx.x, key_head = head / group, token = seq * Steps;
    pdl_wait();
    pdl_launch_next();
    const int slot = p.slots[seq * p.slot_stride], count = p.accepted_len[seq * p.count_stride];
    if (slot <= 0 || count <= 0 || count > Steps) return;

    // In a whole-head CTA the upper lanes convolve keys and the lower lanes convolve values.
    const bool reads_key = HeadThreads == width || threadIdx.x >= width;
    const int column = HeadThreads == width ? threadIdx.x : threadIdx.x % width;
    const int key_channel = (heads + key_head) * width + column;
    const BFloat* key_input = p.qkvz + token * p.qkvz_row + key_channel;
    const ConvWindow key(p, slot, key_channel);
    const auto cluster = cg::this_cluster();
    cluster.barrier_arrive();
    Taps tail;
    if (reads_key) tail = key.convolve(p, column, key_input, keys.rows, count);
    prepare_values(p, value, slot, head, token, count);

    cluster.barrier_wait();
    if (reads_key && cluster.block_rank() == 0) {
      key.write(p, tail);
      const int query_channel = key_head * width + column;
      const ConvWindow query(p, slot, query_channel);
      query.write(p, query.prefix(p, p.qkvz + token * p.qkvz_row + query_channel, count));
    }

    __syncthreads();
    normalize_queries_keys(keys, count);
    __syncthreads();

    constexpr int tile_rows = Rows * row_groups;
    constexpr int line_elements = cache_line_bytes / sizeof(float);
    float* base = p.state + slot * p.state_slot + head * width * width;

#pragma unroll 1
    for (int row = 0; row < width; row += tile_rows) {
      float4 state[Rows][chunks];
      load_state(base + row * width, state);
      if (row + tile_rows < width) {
        const float* next_tile = base + (row + tile_rows) * width;

        for (int line = threadIdx.x; line < tile_rows * width / line_elements; line += HeadThreads) {
          asm volatile("prefetch.global.L2 [%0];" :: "l"(next_tile + line * line_elements));
        }
      }

      advance(value, keys, state, base, count, row);
    }
  }

 private:
  template <int Slices, int Threads, bool IsFp8>
  __device__ static void clear_padding(const Parameters& p, int seq, int tile, int tid) {
    if (Slices < value_heads && tile >= Slices) return;

    static_assert(Slices % Steps == 0);
    constexpr int slices_per_token = Slices / Steps, slice_elements = value_heads * width / slices_per_token;
    const int token = seq * Steps + tile / slices_per_token, slice_index = tile % slices_per_token;
    using Element = std::conditional_t<IsFp8, unsigned char, BFloat>;
    Element* slice = static_cast<Element*>(p.output) + token * p.output_row + slice_index * slice_elements;
    if constexpr (slice_elements == width) {
      if (tid < width) slice[tid] = {};
    } else {
      using Word = ulonglong4_32a;
      constexpr int elements_per_word = sizeof(Word) / sizeof(Element);
      constexpr int words_per_slice = slice_elements / elements_per_word;
      static_assert(value_heads % Slices == 0 && slice_elements % elements_per_word == 0);
      const int prefix = (-reinterpret_cast<uintptr_t>(slice) % alignof(Word)) / sizeof(Element);
      auto* words = reinterpret_cast<Word*>(slice + prefix);
      if (prefix == 0) {
        for (int i = tid; i < words_per_slice; i += Threads) words[i] = {};
        return;
      }

      // Interior words may cross slices within a token, while scalar stores protect its row padding.
      const bool is_last_tile = slice_index == slices_per_token - 1;
      const int word_count = words_per_slice - is_last_tile;
      for (int i = tid; i < word_count; i += Threads) words[i] = {};

      if (slice_index == 0 && tid < prefix) slice[tid] = {};
      if (is_last_tile && tid >= prefix && tid < elements_per_word) {
        slice[slice_elements - elements_per_word + tid] = {};
      }
    }
  }

  template <bool UsesL2 = false>
  __device__ static void prefetch_projections(const Parameters& p, int token, int index, int key_head, int head,
                                             bool reads_qk, int count = Steps) {
    constexpr int line_elements = cache_line_bytes / sizeof(BFloat);
    constexpr int lines = width / line_elements, parts = 4;  // Q, K, V and output gate per token.
    const int t = index / (parts * lines), part = index / lines % parts;
    if (t >= count || (part < 2 && !reads_qk)) return;

    const int column = part < 2 ? (part * heads + key_head) * width
                                : (part == 2 ? 2 * heads * width : channels) + head * width;
    const BFloat* line = p.qkvz + (token + t) * p.qkvz_row + column + index % lines * line_elements;
    if constexpr (UsesL2) asm volatile("prefetch.global.L2 [%0];" :: "l"(line));
    else asm volatile("prefetch.global.L1 [%0];" :: "l"(line));
  }

  __device__ static void prepare_queries_keys(const Parameters& p, Vectors& sm, int slot, int head, int token) {
    for (int i = threadIdx.x; i < 2 * width; i += group * HeadThreads) {
      const bool is_key = i >= width;
      const int channel = ((is_key ? heads : 0) + head) * width + i % width;
      ConvWindow(p, slot, channel).project(p, channel, token, 1, i, sm.rows);
    }
  }

  struct Taps {
    BFloat first, second, third;
  };

  __device__ static float convolve_sample(float w0, float w1, float w2, float w3, Taps history, BFloat input) {
    const float sum = fmaf(w2, __bfloat162float(history.third),
                           fmaf(w1, __bfloat162float(history.second), w0 * __bfloat162float(history.first)));
    const float conv = fmaf(w3, __bfloat162float(input), sum);
    return conv * sigmoid(conv);
  }

  class ConvWindow {
   public:
    __device__ ConvWindow(const Parameters& p, int slot, int channel)
        : window(p.conv + slot * p.conv_slot + channel * p.channel_stride),
          initial{window[0], window[p.tap_stride], window[2 * p.tap_stride]} {
      const BFloat* weights = p.weight + channel * (taps + 1);
#pragma unroll
      for (int tap = 0; tap <= taps; ++tap) filter[tap] = weights[tap];
    }

    template <int Columns>
    __device__ void project(const Parameters& p, int channel, int token, int count, int column,
                            float result[][Columns]) const {
      const BFloat* input = p.qkvz + token * p.qkvz_row + channel;
      const Taps tail = convolve(p, column, input, result, count);
      if constexpr (IsReplay) write(p, tail);
      else commit(p, input, count, tail);
    }

    template <int Columns>
    __device__ Taps convolve(const Parameters& p, int column, const BFloat* input, float result[][Columns],
                             int count = Steps) const {
      Taps history = initial;
      const float w0 = __bfloat162float(filter[0]), w1 = __bfloat162float(filter[1]);
      const float w2 = __bfloat162float(filter[2]), w3 = __bfloat162float(filter[3]);

#pragma unroll
      for (int t = 0; t < (IsReplay ? count : Steps); ++t) {
        const BFloat x3 = input[t * p.qkvz_row];
        result[t][column] = convolve_sample(w0, w1, w2, w3, history, x3);
        history = {history.second, history.third, x3};
      }

      return history;
    }

    __device__ void commit(const Parameters& p, const BFloat* input, int count, Taps tail) const {
      if constexpr (Steps != 1) {
        if (count <= 0 || count > Steps) return;
        if (count < Steps) tail = prefix(p, input, count);
      }
      write(p, tail);
    }

    __device__ Taps prefix(const Parameters& p, const BFloat* input, int count) const {
      const BFloat* last = input + (count - 1) * p.qkvz_row;
      const BFloat first = count == 1 ? initial.second : initial.third;
      return {count < taps ? first : last[-2 * p.qkvz_row],
              count == 1 ? initial.third : last[-p.qkvz_row], *last};
    }

    __device__ void write(const Parameters& p, Taps tail) const {
      window[0] = tail.first;
      window[p.tap_stride] = tail.second;
      window[2 * p.tap_stride] = tail.third;
    }

   private:
    BFloat* window;
    Taps initial;
    BFloat filter[taps + 1];
  };

  __device__ static void normalize_queries_keys(Vectors& sm, int count = Steps) {
    const int lane = threadIdx.x % warp, first_step = threadIdx.x / warp;
    if (Steps == 1 && first_step != 0) return;

#pragma unroll
    for (int i = 0; i < steps_per_warp; ++i) {
      const int t = first_step + i * head_warps;
      if (t >= count) return;
      auto* row = reinterpret_cast<float4*>(sm.rows[t]);
      constexpr int key_offset = IsReplay ? 0 : width / vector_width;
      const float4 q = row[lane], k = row[key_offset + lane];
      const float q_scale = IsReplay ? 0.f : rsqrtf(sum<warp>(dot(0.f, q, q)) + l2_eps) * rsqrtf(float(width));
      const float k_scale = rsqrtf(sum<warp>(dot(0.f, k, k)) + l2_eps);
      if constexpr (!IsReplay) {
        row[lane] = make_float4(q.x * q_scale, q.y * q_scale, q.z * q_scale, q.w * q_scale);
      }
      row[key_offset + lane] = make_float4(k.x * k_scale, k.y * k_scale, k.z * k_scale, k.w * k_scale);
    }
  }

  __device__ static void load_state(const float* base, float4 (&state)[Rows][chunks]) {
    const int lane = threadIdx.x % row_lanes, row = (threadIdx.x % HeadThreads) / row_lanes;

#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const auto* plane = reinterpret_cast<const float4*>(base + (row + r * row_groups) * width);
#pragma unroll
      for (int c = 0; c < chunks; ++c) {
        const float4* chunk = plane + c * row_lanes + lane;
        if constexpr (HeadThreads == recorded_threads) state[r][c] = __ldcs(chunk);
        else state[r][c] = __ldcg(chunk);
      }
    }
  }

  __device__ static void prepare_values(const Parameters& p, Workspace& sm, int slot, int head, int token, int count) {
    for (int i = threadIdx.x % HeadThreads; i < width; i += HeadThreads) {
      const int channel = (2 * heads + head) * width + i;
      ConvWindow(p, slot, channel).project(p, channel, token, count, i, sm.rows);
    }

    // Spare lanes compute decay and beta while the first lanes convolve the value channels.
    constexpr int first_rate_lane = HeadThreads > width ? width : 0;
    const unsigned t = threadIdx.x % HeadThreads - first_rate_lane;
    if (t >= static_cast<unsigned>(IsReplay ? count : Steps)) return;

    const BFloat* ba = p.ba + (token + t) * p.ba_row + head;
    set_rates(p, sm, ba, t, head);
  }

  __device__ static void set_rates(const Parameters& p, Workspace& sm, const BFloat* ba, int t, int head) {
    const float x = __bfloat162float(ba[value_heads]) + parameter(p.dt_bias, head, p.bias_is_float);
    const float sp = x > softplus_threshold ? x : fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)));
    sm.decay[t] = expf(-expf(p.a_log[head]) * sp);
    sm.beta[t] = sigmoid(__bfloat162float(*ba));
  }

  template <int FirstThread = 0>
  __device__ static void stage_output(const Parameters& p, Workspace& sm, int head, int token, int count = Steps) {
    const unsigned column = threadIdx.x % HeadThreads - FirstThread;
    if (column >= width) return;

#pragma unroll
    for (int t = 0; t < count; ++t) {
      sm.gates[t][column] = p.qkvz[(token + t) * p.qkvz_row + channels + head * width + column];
    }
    sm.norm_weights[column] = parameter(p.norm_weight, column, p.norm_is_float);
  }

  template <bool IsFp8>
  __device__ static void advance_tiles(const Parameters& p, Workspace& sm, const Vectors& qk,
                                       float4 (&state)[Rows][chunks], float* base, int head, int token, int count,
                                       const float* output_scale) {
    advance(sm, qk, state, base, count, 0);
#pragma unroll 1
    for (int row = Rows * row_groups; row < width; row += Rows * row_groups) {
      load_state(base + row * width, state);
      advance(sm, qk, state, base, count, row);
    }
    __syncthreads();
    write_output<IsFp8>(p, sm, head, token, Steps, output_scale);
  }

  template <bool HasNext = false>
  __device__ static void advance(Workspace& sm, const Vectors& vectors, float4 (&state)[Rows][chunks],
                                 float* base, int count, int first_row, int outputs = Steps) {
    const int lane = threadIdx.x % row_lanes, row = (threadIdx.x % HeadThreads) / row_lanes;

#pragma unroll 1
    for (int t = 0; t < (IsReplay ? count : outputs); ++t) {
      float4 k[chunks];
#pragma unroll
      for (int c = 0; c < chunks; ++c) {
        constexpr int key_offset = IsReplay ? 0 : width;
        k[c] = reinterpret_cast<const float4*>(vectors.rows[t] + key_offset)[c * row_lanes + lane];
      }

      const float decay = sm.decay[t], beta = sm.beta[t];
#pragma unroll
      for (int r = 0; r < Rows; r += parallel_rows) {
        advance_rows<HasNext>(sm, vectors, k, state + r, base, first_row + row + r * row_groups, lane, t, count,
                              decay, beta);
      }
    }

    if constexpr (IsReplay) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int c = 0; c < chunks; ++c) store_chunk(base, first_row + row + r * row_groups, c, lane, state[r][c]);
      }
    }
  }

  template <bool HasNext>
  __device__ static void advance_rows(Workspace& sm, const Vectors& vectors, const float4 (&k)[chunks],
                                      float4 (*state)[chunks], float* base, int first_row, int lane, int t, int count,
                                      float decay, float beta) {
    const float2 scale = make_float2(decay, decay);
    float2 prediction_pair[parallel_rows] = {};
#pragma unroll
    for (int c = 0; c < chunks; ++c) {
#pragma unroll
      for (int r = 0; r < parallel_rows; ++r) {
        float4& s = state[r][c];
        const float2 xy = __fmul2_rn(make_float2(s.x, s.y), scale);
        const float2 zw = __fmul2_rn(make_float2(s.z, s.w), scale);
        s = make_float4(xy.x, xy.y, zw.x, zw.y);
        prediction_pair[r] = dot_pair(prediction_pair[r], s, k[c]);
      }
    }
    float prediction[parallel_rows];
#pragma unroll
    for (int r = 0; r < parallel_rows; ++r) prediction[r] = prediction_pair[r].x + prediction_pair[r].y;

    float delta[parallel_rows];
    compute_deltas(sm, prediction, delta, first_row, t, beta);

    float2 output_pair[parallel_rows] = {};
#pragma unroll
    for (int c = 0; c < chunks; ++c) {
      float4 q;
      if constexpr (!IsReplay) q = reinterpret_cast<const float4*>(vectors.rows[t])[c * row_lanes + lane];
#pragma unroll
      for (int r = 0; r < parallel_rows; ++r) {
        float4& s = state[r][c];
        const float2 gain = make_float2(delta[r], delta[r]);
        const float2 xy = __ffma2_rn(gain, make_float2(k[c].x, k[c].y), make_float2(s.x, s.y));
        const float2 zw = __ffma2_rn(gain, make_float2(k[c].z, k[c].w), make_float2(s.z, s.w));
        s = make_float4(xy.x, xy.y, zw.x, zw.y);
        if constexpr (!IsReplay) output_pair[r] = dot_pair(output_pair[r], s, q);
        if constexpr (parallel_rows == 1) {
          if (t + 1 == count) store_chunk(base, first_row, c, lane, s);
        }
      }
    }
    float output[parallel_rows];
    if constexpr (!IsReplay) {
#pragma unroll
      for (int r = 0; r < parallel_rows; ++r) output[r] = output_pair[r].x + output_pair[r].y;
    }

    if constexpr (HasNext) {
      static_assert(Steps == 1 && parallel_rows == 1);
      // Refill the retired decode row while its output reduction is still pending.
      const auto* next = reinterpret_cast<const float4*>(base + (first_row + Rows * row_groups) * width);
#pragma unroll
      for (int c = 0; c < chunks; ++c) state[0][c] = __ldcg(next + c * row_lanes + lane);
    }
    if (!IsReplay && parallel_rows > 1 && t + 1 == count) {
#pragma unroll
      for (int r = 0; r < parallel_rows; ++r) {
        const int v = first_row + r * row_groups;
#pragma unroll
        for (int c = 0; c < chunks; ++c) store_chunk(base, v, c, lane, state[r][c]);
      }
    }

    if constexpr (!IsReplay) publish_rows(sm, output, first_row, t, lane);
  }

  __device__ static void compute_deltas(const Workspace& sm, const float (&prediction)[parallel_rows],
                                        float (&delta)[parallel_rows], int first_row, int t, float beta) {
    if constexpr (parallel_rows == 1) {
      delta[0] = (sm.rows[t][first_row] - sum<lanes_per_result>(prediction[0])) * beta;
    } else {
      const int lane = threadIdx.x % row_lanes;
      const float total = reduce_rows(prediction, lane);
      // The lane that reads the value also publishes the output into that cell.
      const int row = first_row + lane / lanes_per_result * row_groups;
      const float gain = lane % lanes_per_result == 0 ? (sm.rows[t][row] - total) * beta : 0.f;
#pragma unroll
      for (int r = 0; r < parallel_rows; ++r) {
        delta[r] = __shfl_sync(mask, gain, r * lanes_per_result, row_lanes);
      }
    }
  }

  __device__ static void publish_rows(Workspace& sm, const float (&output)[parallel_rows], int first_row, int t,
                                      int lane) {
    if constexpr (parallel_rows == 1) {
      const float value = sum<lanes_per_result>(output[0]);
      if (lane == 0) sm.rows[t + output_row_offset][first_row] = value;
    } else {
      const float value = reduce_rows(output, lane);
      if (lane % lanes_per_result == 0) sm.rows[t][first_row + lane / lanes_per_result * row_groups] = value;
    }
  }

  template <bool fp8 = false>
  __device__ static void write_output(const Parameters& p, const Workspace& sm, int head, int token, int count = Steps,
                                      const float* output_scale = nullptr) {
    const int lane = threadIdx.x % warp, first_step = (threadIdx.x % HeadThreads) / warp;
    if (Steps == 1 && first_step != 0) return;

#pragma unroll
    for (int i = 0; i < steps_per_warp; ++i) {
      const int t = first_step + i * head_warps;
      if (t >= count) return;
      float values[width / warp], squares = 0.f;
#pragma unroll
      for (int e = 0; e < width / warp; ++e) {
        values[e] = sm.rows[t + output_row_offset][e * warp + lane];
        squares = fmaf(values[e], values[e], squares);
      }
      const float scale = rsqrtf(sum<warp>(squares) / width + p.norm_eps);
      const int64_t offset = (int64_t(token) + t) * p.output_row + head * width;
      if constexpr (fp8) {
        write_fp8_word(sm, t, lane, scale, *output_scale, static_cast<unsigned char*>(p.output) + offset);
      } else {
#pragma unroll
        for (int e = 0; e < width / warp; ++e) {
          const int v = e * warp + lane;
          const float z = __bfloat162float(sm.gates[t][v]), weight = sm.norm_weights[v];
          static_cast<BFloat*>(p.output)[offset + v] = gated_output(values[e], scale, weight, z);
        }
      }
    }
  }

  __device__ static void write_fp8_word(const Workspace& sm, int t, int lane, float scale, float output_scale,
                                        unsigned char* output) {
    static_assert(width / warp == vector_width);
    const float gain = StaticFp8Vector<vector_width>::gain(output_scale);

    // Each lane converts four neighboring columns after the strided RMS reduction.
    float components[vector_width];
#pragma unroll
    for (int e = 0; e < vector_width; ++e) {
      const int v = lane * vector_width + e;
      const float z = __bfloat162float(sm.gates[t][v]), weight = sm.norm_weights[v];
      const BFloat value = gated_output(sm.rows[t + output_row_offset][v], scale, weight, z);
      asm("mul.rn.f32 %0, %1, %2;" : "=f"(components[e]) : "f"(__bfloat162float(value)), "f"(gain));
    }
    const __nv_fp8x4_e4m3 pack(make_float4(components[0], components[1], components[2], components[3]));
    auto* dst = output + lane * vector_width;
    if (reinterpret_cast<uintptr_t>(dst) % alignof(__nv_fp8x4_storage_t) == 0) {
      *reinterpret_cast<__nv_fp8x4_storage_t*>(dst) = pack.__x;
    } else {
#pragma unroll
      for (int e = 0; e < vector_width; ++e) dst[e] = reinterpret_cast<const unsigned char*>(&pack)[e];
    }
  }

  __device__ static BFloat gated_output(float value, float scale, float weight, float z) {
    return __float2bfloat16_rn(value * scale * weight * (z * sigmoid(z)));
  }

  __device__ static float reduce_rows(const float (&values)[parallel_rows], int lane) {
    // Each split keeps complementary rows and preserves the XOR reduction order within each row.
    if constexpr (parallel_rows == replay_pair_rows) {
      return sum<lanes_per_result>(fold_rows(values[0], values[1], lane, lanes_per_result));
    } else {
      static_assert(parallel_rows == 4 && row_lanes % parallel_rows == 0);
      const float even = fold_rows(values[0], values[2], lane, row_lanes / 2);
      const float odd = fold_rows(values[1], values[3], lane, row_lanes / 2);
      return sum<lanes_per_result>(fold_rows(even, odd, lane, lanes_per_result));
    }
  }

  __device__ static float fold_rows(float low, float high, int lane, int bit) {
    const bool keeps_high_row = (lane & bit) != 0;
    return (keeps_high_row ? high : low) + __shfl_xor_sync(mask, keeps_high_row ? low : high, bit, row_lanes);
  }

  template <int Lanes>
  __device__ static float sum(float value) {
#pragma unroll
    for (int delta = Lanes / 2; delta; delta /= 2) value += __shfl_xor_sync(mask, value, delta, Lanes);
    return value;
  }

  __device__ static float dot(float acc, const float4& x, const float4& y) {
    return fmaf(x.w, y.w, fmaf(x.z, y.z, fmaf(x.y, y.y, fmaf(x.x, y.x, acc))));
  }

  __device__ static float2 dot_pair(float2 acc, const float4& x, const float4& y) {
    acc = __ffma2_rn(make_float2(x.x, x.y), make_float2(y.x, y.y), acc);
    return __ffma2_rn(make_float2(x.z, x.w), make_float2(y.z, y.w), acc);
  }

  __device__ static void store_chunk(float* base, int row, int chunk, int lane, float4 state) {
    auto* destination = reinterpret_cast<float4*>(base + row * width) + chunk * row_lanes + lane;
    if constexpr (HeadThreads == recorded_threads) __stcs(destination, state);
    else __stcg(destination, state);
  }

  __device__ static float parameter(const void* ptr, int index, bool is_float) {
    return is_float ? static_cast<const float*>(ptr)[index] : __bfloat162float(static_cast<const BFloat*>(ptr)[index]);
  }

  __device__ static float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
};

template <bool IsFp8>
__global__ __launch_bounds__(Shape::group * Shape::decode_head_threads, Shape::decode_residency)
void gdn_decode_group(Parameters p, const float* output_scale) {
  using Tile = HeadTile<1, Shape::decode_head_threads, Shape::decode_rows>;
  __shared__ Tile::DecodeWorkspace sm;
  Tile::run_decode_group<IsFp8>(p, sm, output_scale);
}

template <int Steps, int Threads, bool IsFp8>
__global__ __launch_bounds__(Threads, Threads == Shape::width ? Shape::verify_residency : Shape::whole_head_residency)
__cluster_dims__(Shape::group, 1, 1)
void gdn_head_tile(Parameters p, const float* output_scale) {
  using Tile = HeadTile<Steps, Threads, Shape::register_rows>;
  __shared__ typename Tile::Workspace value;
  __shared__ typename Tile::Vectors qk;
  Tile::template run_head_tile<false, IsFp8>(p, value, qk, output_scale);
}

template <int Threads>
__global__ __launch_bounds__(Threads, Threads == Shape::width ? Shape::verify_residency : Shape::whole_head_residency)
void gdn_preview_tile(Parameters p) {
  using Tile = HeadTile<Shape::verify_steps, Threads, Shape::register_rows>;
  __shared__ typename Tile::Workspace value;
  __shared__ typename Tile::Vectors qk;
  Tile::template run_head_tile<true>(p, value, qk);
}

template <int Threads, int Rows = Shape::register_rows>
__global__ __launch_bounds__(Threads, Rows == Shape::replay_pair_rows ? Shape::verify_residency :
                                      Threads == Shape::width ? Shape::replay_residency : Shape::whole_head_residency)
__cluster_dims__(Shape::group, 1, 1)
void gdn_replay_tile(Parameters p) {
  using Tile = HeadTile<Shape::verify_steps, Threads, Rows, true>;
  __shared__ typename Tile::Workspace value;
  __shared__ typename Tile::Vectors keys;
  Tile::run_replay(p, value, keys);
}

class RecordedHead : public Shape {
  static constexpr int rows = width * row_lanes / recorded_threads;  // Recurrent rows held by a lane group.
  using Tile = HeadTile<verify_steps, recorded_threads, rows>;
  using Prefix = HeadTile<verify_steps, recorded_threads, rows, true>;
  static constexpr int gate_offset = (taps + verify_steps) * channels;  // BF16 entries before the record's gates.

 public:
  struct Workspace {
    typename Tile::Vectors qk;
    typename Tile::Workspace current;
    typename Prefix::Vectors keys;
    typename Prefix::Workspace prior;
  };

  template <bool fp8>
  __device__ static void run(const Parameters& p, const RecordTable& table, Workspace& sm) {
    pdl_wait();
    pdl_launch_next();
    const int seq = blockIdx.y, head = blockIdx.z * group + blockIdx.x;
    const int4 row = reinterpret_cast<const int4*>(table.rows)[seq];
    if (row.y == 0) return;

    // One value head per group fetches the shared query and key lines.
    Tile::prefetch_projections<true>(p, row.x, threadIdx.x, blockIdx.z, head, blockIdx.x == 0, row.y);
    const int* slots = p.slots + seq * p.slot_stride;
    const int count = table.counts[row.z], copy = table.parity[row.z];
    BFloat* records = table.records + row.z * table.request_stride;
    const BFloat* prior = records + copy * table.copy_stride;
    BFloat* next = records + (1 - copy) * table.copy_stride;
    float* state_head = p.state + head * width * width;
    const float* source = state_head + slots[0] * p.state_slot;
    constexpr int line_elements = cache_line_bytes / sizeof(float);
    static_assert(recorded_threads * line_elements == width * width);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(source + threadIdx.x * line_elements));

    const int plane = threadIdx.x / width, lane = threadIdx.x % width, key_head = head / group;
    constexpr int value_plane = 2;  // Q and K fill the first two projection groups.
    if (plane < value_plane) {
      const int channel = (plane * heads + key_head) * width + lane;
      project_channel(p, sm, slots[0], row, count, channel, threadIdx.x, prior, next, false, head % group == 0);
    }
    if (plane == value_plane) {
      project_channel(p, sm, slots[0], row, count, (2 * heads + head) * width + lane, lane, prior, next, true, true);
    } else if (plane == value_plane + 1 && lane < verify_steps) {
      if (lane < count) Prefix::set_rates(p, sm.prior, prior + gate_offset + lane * 2 * value_heads + head, lane, head);
      if (lane < row.y) {
        const BFloat* ba = p.ba + (row.x + lane) * p.ba_row + head;
        Tile::set_rates(p, sm.current, ba, lane, head);
        BFloat* gates = next + gate_offset + lane * 2 * value_heads + head;
        gates[0] = ba[0];
        gates[value_heads] = ba[value_heads];
      }
    }
    Tile::stage_output<(value_plane + 1) * width>(p, sm.current, head, row.x, row.y);
    __syncthreads();
    Prefix::normalize_queries_keys(sm.keys, count);
    Tile::normalize_queries_keys(sm.qk, row.y);
    float4 state[rows][chunks];
    Tile::load_state(source, state);
    __syncthreads();

    // The running slot is the start of this block, after replaying the accepted prefix of the previous record.
    if (count || slots[0] != slots[1]) {
      Prefix::advance(sm.prior, sm.keys, state, state_head + slots[1] * p.state_slot, count, 0);
    }
    const int boundary = slots[2] < 0 ? 0 : table.block_size - row.w % table.block_size;
    float* destination = state_head + (boundary ? slots[2] * p.state_slot : 0);
    Tile::advance(sm.current, sm.qk, state, destination, boundary, 0, row.y);
    __syncthreads();
    Tile::template write_output<fp8>(p, sm.current, head, row.x, row.y, table.output_scale);
  }

 private:
  __device__ static void project_channel(const Parameters& p, Workspace& sm, int source, int4 row, int count,
                                         int channel, int column, const BFloat* prior, BFloat* next,
                                         bool is_value, bool owns_record) {
    const bool is_query = !is_value && column < width;
    // The prior record starts with three taps, so its accepted query window begins at row count.
    const int first_row = is_query ? count : 0;
    const BFloat* window = count ? prior + first_row * channels + channel
                                 : p.conv + source * p.conv_slot + channel * p.channel_stride;
    const int64_t stride = count ? channels : p.tap_stride;
    typename Tile::Taps history{window[0], window[stride], window[2 * stride]};
    const BFloat* weights = p.weight + channel * (taps + 1);
    const float w0 = __bfloat162float(weights[0]), w1 = __bfloat162float(weights[1]);
    const float w2 = __bfloat162float(weights[2]), w3 = __bfloat162float(weights[3]);

    if (!is_query) {
      for (int t = 0; t < count; ++t) {
        const BFloat x = prior[(t + taps) * channels + channel];
        float* projection = is_value ? sm.prior.rows[t] : sm.keys.rows[t];
        projection[column % width] = Tile::convolve_sample(w0, w1, w2, w3, history, x);
        history = {history.second, history.third, x};
      }
    }

    if (owns_record) {
      next[channel] = history.first;
      next[channels + channel] = history.second;
      next[2 * channels + channel] = history.third;
    }

    const BFloat* input = p.qkvz + row.x * p.qkvz_row + channel;
    constexpr int pair_steps = 2;  // Independent samples issued together for a partial verify row.
    if (row.y == verify_steps) {
      project_rows<verify_steps>(p, sm, input, 0, channel, column, next, is_value, owns_record, history, w0, w1, w2, w3);
      return;
    }

    int t = 0;
    for (; t + pair_steps <= row.y; t += pair_steps) {
      project_rows<pair_steps>(p, sm, input, t, channel, column, next, is_value, owns_record, history, w0, w1, w2, w3);
    }
    if (t < row.y) {
      project_rows<1>(p, sm, input, t, channel, column, next, is_value, owns_record, history, w0, w1, w2, w3);
    }
  }

  template <int Steps>
  __device__ static void project_rows(const Parameters& p, Workspace& sm, const BFloat* input, int first,
                                      int channel, int column, BFloat* next, bool is_value, bool owns_record,
                                      Tile::Taps& history, float w0, float w1, float w2, float w3) {
    BFloat samples[Steps];
#pragma unroll
    for (int i = 0; i < Steps; ++i) samples[i] = input[(first + i) * p.qkvz_row];

#pragma unroll
    for (int i = 0; i < Steps; ++i) {
      const int t = first + i;
      const BFloat x = samples[i];
      float* projection = is_value ? sm.current.rows[t] : sm.qk.rows[t];
      projection[column] = Tile::convolve_sample(w0, w1, w2, w3, history, x);
      history = {history.second, history.third, x};
      if (owns_record) next[(t + taps) * channels + channel] = x;
    }
  }
};

template <bool fp8>
__global__ __launch_bounds__(Shape::recorded_threads, Shape::recorded_residency)
void gdn_recorded_head(Parameters p, RecordTable table) {
  __shared__ RecordedHead::Workspace sm;
  RecordedHead::run<fp8>(p, table, sm);
}

class FusedStep : public Shape {
  enum class Action { evaluate, preview, replay, recorded };

 public:
  static void run(const at::Tensor& qkvz, const at::Tensor& ba, const at::Tensor& out, const at::Tensor& conv_weight,
                  const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor& norm_weight,
                  const at::Tensor& state, const at::Tensor& conv, const at::Tensor& slots,
                  const std::optional<at::Tensor>& accepted_len, double norm_eps,
                  const std::optional<at::Tensor>& output_scale) {
    dispatch<Action::evaluate>(qkvz, ba, &out, conv_weight, a_log, dt_bias, &norm_weight, state, conv, slots,
                               accepted_len, norm_eps, output_scale);
  }

  static void preview(const at::Tensor& qkvz, const at::Tensor& ba, const at::Tensor& out,
                      const at::Tensor& conv_weight, const at::Tensor& a_log, const at::Tensor& dt_bias,
                      const at::Tensor& norm_weight, const at::Tensor& state, const at::Tensor& conv,
                      const at::Tensor& slots, double norm_eps) {
    dispatch<Action::preview>(qkvz, ba, &out, conv_weight, a_log, dt_bias, &norm_weight, state, conv, slots,
                              std::nullopt, norm_eps);
  }

  static void replay(const at::Tensor& qkv, const at::Tensor& ba, const at::Tensor& conv_weight,
                     const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor& state,
                     const at::Tensor& conv, const at::Tensor& slots, const at::Tensor& accepted_len) {
    dispatch<Action::replay>(qkv, ba, nullptr, conv_weight, a_log, dt_bias, nullptr, state, conv, slots,
                             accepted_len, 0.);
  }

  static void recorded(const at::Tensor& qkvz, const at::Tensor& ba, const at::Tensor& out,
                       const at::Tensor& conv_weight, const at::Tensor& a_log, const at::Tensor& dt_bias,
                       const at::Tensor& norm_weight, const at::Tensor& state, const at::Tensor& conv,
                       const at::Tensor& records, const at::Tensor& rows, const at::Tensor& slots,
                       const at::Tensor& counts, const at::Tensor& parity, int64_t block_size, double norm_eps,
                       const std::optional<at::Tensor>& output_scale) {
    constexpr int fields = sizeof(int4) / sizeof(int), copies = 2;  // ReplaySSM row fields and alternating records.
    constexpr int record_elements = (taps + verify_steps) * channels + verify_steps * 2 * value_heads;
    for (const auto* tensor : {&records, &rows, &counts, &parity}) {
      TORCH_CHECK(tensor->device() == qkvz.device(), "GDN record tables must share the projection device");
    }
    TORCH_CHECK(rows.dim() == 2 && rows.size(1) == fields && rows.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(rows.data_ptr()) % alignof(int4) == 0 && slots.sizes() == rows.sizes() &&
                    slots.stride(1) == 1 && block_size >= verify_steps && block_size <= INT_MAX,
                "invalid GDN replay row or slot layout");
    TORCH_CHECK(records.dim() == 3 && records.size(1) == copies && records.scalar_type() == at::kByte &&
                    records.is_contiguous() && records.size(2) >= record_elements * sizeof(BFloat) &&
                    records.size(2) % sizeof(BFloat) == 0 &&
                    reinterpret_cast<uintptr_t>(records.data_ptr()) % alignof(BFloat) == 0 &&
                    counts.sizes() == at::IntArrayRef({records.size(0)}) && parity.sizes() == counts.sizes() &&
                    counts.is_contiguous() && parity.is_contiguous(), "invalid GDN replay records or request tables");
    const RecordTable table{reinterpret_cast<BFloat*>(records.data_ptr<uint8_t>()), rows.data_ptr<int>(),
                            counts.data_ptr<int>(), parity.data_ptr<int>(),
                            records.stride(0) / int64_t(sizeof(BFloat)), records.stride(1) / int64_t(sizeof(BFloat)),
                            static_cast<int>(block_size), nullptr};
    dispatch<Action::recorded>(qkvz, ba, &out, conv_weight, a_log, dt_bias, &norm_weight, state, conv, slots,
                               std::nullopt, norm_eps, output_scale, table);
  }

  static void register_fakes(torch::Library& library) {
    library.impl("gdn_tp1_recorded", torch::CppFunction::makeFromBoxedFunction<&FusedStep::fake>());
    library.impl("gdn_tp1", torch::CppFunction::makeFromBoxedFunction<&FusedStep::fake>());
    library.impl("gdn_tp1_preview", torch::CppFunction::makeFromBoxedFunction<&FusedStep::fake>());
    library.impl("gdn_tp1_replay", torch::CppFunction::makeFromBoxedFunction<&FusedStep::fake>());
  }

 private:
  template <Action A>
  static void dispatch(const at::Tensor& qkvz, const at::Tensor& ba, const at::Tensor* out, const at::Tensor& conv_weight,
                       const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor* norm_weight,
                       const at::Tensor& state, const at::Tensor& conv, const at::Tensor& slots,
                       const std::optional<at::Tensor>& accepted_len, double norm_eps,
                       const std::optional<at::Tensor>& output_scale = std::nullopt, RecordTable table = {}) {
    constexpr bool is_replay = A == Action::replay;
    const int steps = A != Action::evaluate || accepted_len ? verify_steps : 1;
    TORCH_CHECK(qkvz.is_cuda(), "GDN projections must be CUDA tensors");
    const c10::cuda::CUDAGuard guard(qkvz.device());
    for (const auto* tensor : {&ba, &conv_weight, &a_log, &dt_bias, &state, &conv, &slots}) {
      TORCH_CHECK(tensor->device() == qkvz.device(), "GDN tensors must share a device");
    }
    TORCH_CHECK(slots.dim() == (A == Action::recorded ? 2 : 1) && slots.scalar_type() == at::kInt, "expected int32 slots");
    if (accepted_len) {
      TORCH_CHECK(accepted_len->device() == slots.device() && accepted_len->sizes() == slots.sizes() &&
                      accepted_len->scalar_type() == at::kInt,
                  "expected one int32 accepted length per sequence");
    }
    const int64_t tokens = A == Action::recorded ? qkvz.size(0) : slots.numel() * steps;
    constexpr int projection_width = is_replay ? channels : channels + value_heads * width;
    TORCH_CHECK(qkvz.sizes() == at::IntArrayRef({tokens, projection_width}) && qkvz.stride(1) == 1 &&
                    ba.sizes() == at::IntArrayRef({tokens, 2 * value_heads}) && ba.stride(1) == 1,
                "invalid packed GDN projection layout");
    const auto [ch, tap] = cache_axes(state, conv);
    TORCH_CHECK(conv_weight.is_contiguous() && conv_weight.size(0) == channels &&
                    conv_weight.numel() == channels * (taps + 1), "expected four weights per convolution channel");
    TORCH_CHECK(a_log.is_contiguous() && a_log.numel() == value_heads &&
                    dt_bias.is_contiguous() && dt_bias.numel() == value_heads, "invalid GDN parameter vectors");
    const bool bias_is_float = dt_bias.scalar_type() == at::kFloat;
    TORCH_CHECK(bias_is_float || dt_bias.scalar_type() == at::kBFloat16, "expected float or bfloat16 decay bias");
    if constexpr (!is_replay) {
      TORCH_CHECK(out->device() == qkvz.device() && norm_weight->device() == qkvz.device(),
                  "GDN tensors must share a device");
      TORCH_CHECK(!output_scale || (output_scale->device() == qkvz.device() && output_scale->scalar_type() == at::kFloat &&
                                    output_scale->numel() == 1), "expected one FP32 output scale on the projection device");
      TORCH_CHECK(out->scalar_type() == (output_scale ? at::kFloat8_e4m3fn : at::kBFloat16),
                  "expected BF16 output or scaled E4M3 output");
      TORCH_CHECK(out->sizes() == at::IntArrayRef({tokens, value_heads, width}) &&
                      (tokens == 0 || (out->stride(2) == 1 && out->stride(1) == width &&
                                       (tokens == 1 || out->stride(0) >= value_heads * width))),
                  "invalid GDN output layout");
      TORCH_CHECK(norm_weight->is_contiguous() && norm_weight->numel() == width &&
                      (norm_weight->scalar_type() == at::kFloat || norm_weight->scalar_type() == at::kBFloat16),
                  "invalid GDN normalization weight");
    }

    const Parameters p{bf16(qkvz), bf16(ba), bf16(conv_weight), a_log.data_ptr<float>(), dt_bias.data_ptr(),
                       is_replay ? nullptr : norm_weight->data_ptr(), is_replay ? nullptr : out->data_ptr(),
                       bf16(conv), state.data_ptr<float>(), slots.data_ptr<int>(),
                       accepted_len ? accepted_len->data_ptr<int>() : nullptr, qkvz.stride(0), ba.stride(0),
                       state.stride(0), conv.stride(0), conv.stride(ch), conv.stride(tap),
                       slots.stride(0), accepted_len ? accepted_len->stride(0) : 0, static_cast<float>(norm_eps),
                       bias_is_float, !is_replay && norm_weight->scalar_type() == at::kFloat,
                       is_replay ? 0 : out->stride(0)};
    if (tokens == 0 || slots.size(0) == 0) return;

    cudaLaunchAttribute attributes[2]{};
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = attributes;
    config.numAttrs = 1;
    const float* scale = output_scale ? output_scale->data_ptr<float>() : nullptr;
    if constexpr (A == Action::recorded) {
      config.gridDim = dim3(group, slots.size(0), heads);
      config.blockDim = dim3(recorded_threads);
      table.output_scale = scale;
      auto kernel = scale ? gdn_recorded_head<true> : gdn_recorded_head<false>;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p, table));
      return;
    }

    const bool grouped_decode = steps == 1 && slots.numel() > decode_tile_max_batch;
    const bool whole_head = steps == 1 || slots.numel() <= whole_head_max_batch;
    config.gridDim = dim3(grouped_decode ? heads : value_heads, slots.numel());
    config.blockDim = dim3(grouped_decode ? group * decode_head_threads : (whole_head ? whole_head_threads : width));
    if (A != Action::preview && steps == verify_steps) {
      attributes[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
      attributes[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
      config.numAttrs = 2;
    }

    if constexpr (A == Action::preview) {
      auto kernel = whole_head ? gdn_preview_tile<whole_head_threads> : gdn_preview_tile<width>;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p));
    } else if constexpr (is_replay) {
      auto kernel = whole_head ? gdn_replay_tile<whole_head_threads> : gdn_replay_tile<width>;
      if (slots.numel() >= replay_pair_min_batch) kernel = gdn_replay_tile<width, replay_pair_rows>;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p));
    } else {
      auto kernel = evaluate_tile<1, whole_head_threads>(scale);
      if (grouped_decode) {
        kernel = scale ? gdn_decode_group<true> : gdn_decode_group<false>;
      } else if (steps == verify_steps) {
        kernel = whole_head ? evaluate_tile<verify_steps, whole_head_threads>(scale)
                            : evaluate_tile<verify_steps, width>(scale);
      }
      C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p, scale));
    }
  }

  template <int Steps, int Threads>
  static auto evaluate_tile(const float* scale) {
    return scale ? gdn_head_tile<Steps, Threads, true> : gdn_head_tile<Steps, Threads, false>;
  }

  static std::pair<int, int> cache_axes(const at::Tensor& state, const at::Tensor& conv) {
    TORCH_CHECK(state.dim() == 4 && state.sizes().slice(1) == at::IntArrayRef({value_heads, width, width}) &&
                    state.stride(3) == 1 && state.stride(2) == width && state.stride(1) == width * width &&
                    state.stride(0) >= value_heads * width * width && state.stride(0) % vector_width == 0 &&
                    reinterpret_cast<uintptr_t>(state.data_ptr()) % alignof(float4) == 0,
                "expected aligned contiguous value-head state planes");
    TORCH_CHECK(conv.dim() == 3 && conv.size(0) == state.size(0), "invalid GDN convolution pool");
    const int ch = conv.size(1) == channels ? 1 : 2, tap = 3 - ch;
    TORCH_CHECK(conv.size(ch) == channels && conv.size(tap) >= taps &&
                    ((conv.stride(ch) == 1 && conv.stride(tap) >= channels) ||
                     (conv.stride(tap) == 1 && conv.stride(ch) >= taps)) &&
                    conv.stride(0) > (channels - 1) * conv.stride(ch) + (taps - 1) * conv.stride(tap),
                "invalid convolution channel or tap stride");

    return {ch, tap};
  }

  static void fake(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
    torch::jit::drop(stack, op.schema().arguments().size());
  }

  static BFloat* bf16(const at::Tensor& tensor) { return reinterpret_cast<BFloat*>(tensor.data_ptr<at::BFloat16>()); }
};

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("gdn_tp1_recorded(Tensor qkvz, Tensor ba, Tensor(a!) out, Tensor conv_weight, Tensor a_log, Tensor dt_bias, "
        "Tensor norm_weight, Tensor(b!) state, Tensor conv, Tensor(c!) records, Tensor rows, Tensor slots, "
        "Tensor counts, Tensor parity, int block_size, float norm_eps, Tensor? output_scale=None) -> ()");
  m.def("gdn_tp1(Tensor qkvz, Tensor ba, Tensor(a!) out, Tensor conv_weight, Tensor a_log, Tensor dt_bias, "
        "Tensor norm_weight, Tensor(b!) state, Tensor(c!) conv, Tensor slots, "
        "Tensor? accepted_len, float norm_eps, Tensor? output_scale=None) -> ()");
  m.def("gdn_tp1_preview(Tensor qkvz, Tensor ba, Tensor(a!) out, Tensor conv_weight, Tensor a_log, Tensor dt_bias, "
        "Tensor norm_weight, Tensor state, Tensor conv, Tensor slots, float norm_eps) -> ()");
  m.def("gdn_tp1_replay(Tensor qkv, Tensor ba, Tensor conv_weight, Tensor a_log, Tensor dt_bias, Tensor(a!) state, "
        "Tensor(b!) conv, Tensor slots, Tensor accepted_len) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("gdn_tp1_recorded", &FusedStep::recorded);
  m.impl("gdn_tp1", &FusedStep::run);
  m.impl("gdn_tp1_preview", &FusedStep::preview);
  m.impl("gdn_tp1_replay", &FusedStep::replay);
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, Meta, m) { FusedStep::register_fakes(m); }

}  // namespace
