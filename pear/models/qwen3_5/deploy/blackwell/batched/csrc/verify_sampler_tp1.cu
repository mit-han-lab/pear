#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>

#ifndef PEAR_VERIFY_TP1_STANDALONE
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#endif

namespace pear::verify_tp1 {

struct Layout {
  static constexpr int resident_blocks = 8;  // Block residency target for the register budget.
  static constexpr int threads = 256;  // Threads in a tile reduction.
  static constexpr int warp_size = 32;  // Lanes in a CUDA warp.
  static constexpr unsigned warp_mask = 0xffffffffu;  // Participating lanes in each reduction.
  static constexpr int warps = threads / warp_size;
  static constexpr int tile_tokens = 8192;  // Vocabulary entries in the reusable producer buffer.
  static constexpr int max_tile_tokens = 32768;  // Maximum vocabulary entries in an explicit producer tile.
  static constexpr int chunk_tokens = 1024;  // Vocabulary entries reduced by one block.
  static constexpr int items = chunk_tokens / threads;
  static constexpr int summary_words = 8;  // Int32 storage words in each tile summary.
  static constexpr int max_vocabulary = 248320;  // Vocabulary supported by the TP1 head contract.
  static constexpr int max_width = 8;  // Verify rows per request, including the bonus row.
  static constexpr int invalid_logits = 1;  // A row contains NaN or positive infinity.
  static constexpr int empty_support = 2;  // A row has no finite candidate.
  static constexpr int invalid_metadata = 4;  // A row or request violates the sampling contract.
};

class Fp32 {
 public:
  static constexpr unsigned fraction_mask = 0x007fffffu;  // Fraction bits in binary32.
  static constexpr unsigned reciprocal_exponent_sum = 0x7f000000u;  // Biased reciprocal exponents sum to 254.
  static constexpr unsigned reciprocal_subnormal = 0x00400000u;  // Reciprocal of the largest normal power of two.

  // Preserve subnormal inputs when the surrounding translation unit enables flush-to-zero.
  __device__ static bool greater(float value, float peer) {
    int result;
    asm("{ .reg .pred p; setp.gt.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }"
        : "=r"(result) : "f"(value), "f"(peer));
    return result;
  }

  __device__ static bool equal(float value, float peer) {
    int result;
    asm("{ .reg .pred p; setp.eq.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }"
        : "=r"(result) : "f"(value), "f"(peer));
    return result;
  }

  __device__ static float maximum(float value, float peer) {
    float result;
    asm("max.f32 %0, %1, %2;" : "=f"(result) : "f"(value), "f"(peer));
    return result;
  }
};

struct Summary {
  float maximum, mass, draft_logit, race_score, sample_logit;
  int argmax, sample, nonfinite;

  __device__ static Summary identity() {
    return {-INFINITY, 0.f, -INFINITY, -INFINITY, -INFINITY, INT_MAX, INT_MAX, 0};
  }

  template <bool is_probabilistic, bool has_shared_peak = false, int summary_lanes = Layout::warp_size,
            int token_stride = 1>
  __device__ void reduce_warp() {
    const float peak = has_shared_peak ? maximum : maximum_warp(maximum);
    if constexpr (!has_shared_peak) {
      mass = peak == -INFINITY ? 0.f : mass * __expf(maximum - peak);
      if constexpr (is_probabilistic) {
        race_score = maximum == -INFINITY ? -INFINITY : race_score + (maximum - peak);
      }
    }
    if constexpr (!is_probabilistic) {
      argmax = __reduce_min_sync(Layout::warp_mask,
                                 has_shared_peak || Fp32::equal(maximum, peak) ? argmax : INT_MAX);
    }
    nonfinite = __reduce_add_sync(Layout::warp_mask, nonfinite);
    maximum = peak;
#pragma unroll
    for (int offset = summary_lanes / 2; offset > 0; offset >>= 1) {
      mass += __shfl_xor_sync(Layout::warp_mask, mass, offset);
    }
    if constexpr (is_probabilistic) {
      draft_logit = maximum_warp(draft_logit);
      const float score = maximum_warp(race_score);
      const int winner = __reduce_min_sync(Layout::warp_mask, race_score == score ? sample : INT_MAX);
      // The winning token identifies its lane in this stage's strided summary layout.
      const int owner = (unsigned(winner) / token_stride) % summary_lanes;
      sample_logit = __shfl_sync(Layout::warp_mask, sample_logit, owner);
      sample = winner;
      race_score = score;
    }
  }

  __device__ void store(Summary* output, int lane) const {
    int word = __float_as_int(maximum);
    if (lane == 1) word = __float_as_int(mass);
    if (lane == 2) word = __float_as_int(draft_logit);
    if (lane == 3) word = __float_as_int(race_score);
    if (lane == 4) word = __float_as_int(sample_logit);
    if (lane == 5) word = argmax;
    if (lane == 6) word = sample;
    if (lane == 7) word = nonfinite;
    if (lane < Layout::summary_words) reinterpret_cast<int*>(output)[lane] = word;
  }

  __device__ static float maximum_warp(float value) {
    const int bits = __float_as_int(value);
    const int key = bits ^ (bits < 0 ? INT_MAX : 0);
    const int peak = __reduce_max_sync(Layout::warp_mask, key);
    return __int_as_float(peak ^ (peak < 0 ? INT_MAX : 0));
  }
};

static_assert(sizeof(Summary) == Layout::summary_words * sizeof(int));
static_assert(Layout::tile_tokens % Layout::chunk_tokens == 0);

class Random {
 public:
  static constexpr int words_per_counter = 4;  // Output words in one Philox counter.
  static constexpr int rounds = 10;  // Rounds of Philox4x32.
  static constexpr uint32_t multiplier_a = 0xD2511F53u;
  static constexpr uint32_t multiplier_b = 0xCD9E8D57u;
  static constexpr uint32_t increment_a = 0x9E3779B9u;
  static constexpr uint32_t increment_b = 0xBB67AE85u;
  static constexpr int word_bits = 32;
  static constexpr float complement_scale = 0x1p-32f;  // Preserve small exponential draws for rare tokens.
  static constexpr float uniform_midpoint = 0.5f;
  static constexpr float series_limit = 0x1p-4f;  // Bound the sixth-order exponential inverse-CDF series.
  static constexpr unsigned acceptance_domain = 0;
  static constexpr unsigned sample_domain = 1;  // Disjoint counters for residual races and acceptance.

  __device__ static float gumbel(uint32_t word) {
    return -__logf(exponential(word));
  }

  __device__ static float exponential(uint32_t word) {
    const float complement = (float(word) + uniform_midpoint) * complement_scale;
    const float uniform = (float(~word) + uniform_midpoint) * complement_scale;
    float exponential = -__logf(uniform);
    if (complement < series_limit) {
      // The log1p series retains the small draws lost by subtracting a rounded uniform from one.
      const float polynomial = 0.5f + complement * (1.f / 3.f + complement *
          (0.25f + complement * (0.2f + complement * (1.f / 6.f))));
      exponential = complement + complement * complement * polynomial;
    }
    return exponential;
  }

  template <bool uses_wide_products = false>
  __device__ static uint4 words(uint64_t seed, uint64_t position, unsigned token, unsigned domain) {
    uint4 counter = make_uint4(uint32_t(position), uint32_t(position >> word_bits), token, domain);
    uint32_t key_a = uint32_t(seed), key_b = uint32_t(seed >> word_bits);
#pragma unroll
    for (int round = 0; round < rounds; ++round) {
      if constexpr (uses_wide_products) {
        const uint64_t product_a = uint64_t(multiplier_a) * counter.x;
        const uint64_t product_b = uint64_t(multiplier_b) * counter.z;
        counter = make_uint4(uint32_t(product_b >> word_bits) ^ counter.y ^ key_a, uint32_t(product_b),
                             uint32_t(product_a >> word_bits) ^ counter.w ^ key_b, uint32_t(product_a));
      } else {
        const uint32_t product_a = multiplier_a * counter.x, product_b = multiplier_b * counter.z;
        counter = make_uint4(__umulhi(multiplier_b, counter.z) ^ counter.y ^ key_a, product_b,
                             __umulhi(multiplier_a, counter.x) ^ counter.w ^ key_b, product_a);
      }
      key_a += increment_a;
      key_b += increment_b;
    }
    return counter;
  }
};

// Each lane consumes one Philox counter per reduction chunk.
static_assert(Layout::items == Random::words_per_counter);

template <class Logit>
class TileInput {
 public:
  using Input = Logit;
  static constexpr int bf16_shift = 16;  // BF16 stores the high half of an IEEE binary32 word.
  static_assert(std::is_same_v<Logit, float> || std::is_same_v<Logit, uint16_t>);

  struct Params {
    const Logit* logits;
    const int* drafts;
    const float* temperature;
    const int64_t* seeds;
    const int64_t* positions;
    Summary* summaries;
    int columns, vocabulary_start, tiles;
  };

  __device__ static void run(Params params) {
    __shared__ Summary warp_summaries[Layout::warps];
    cudaGridDependencySynchronize();
    const float temperature = params.temperature[blockIdx.x];
    if (!Fp32::greater(temperature, 0.f) || !isfinite(temperature)) {
      consume<false>(params, temperature, warp_summaries);
    } else if (temperature == 1.f) {
      consume<true, true>(params, temperature, warp_summaries);
    } else if ((__float_as_uint(temperature) & Fp32::fraction_mask) == 0) {
      consume<true, false, true>(params, temperature, warp_summaries);
    } else {
      consume<true>(params, temperature, warp_summaries);
    }
  }

 private:
  template <bool is_probabilistic, bool is_unit_temperature = false, bool is_power_two_temperature = false>
  __device__ static void consume(Params params, float temperature, Summary* warp_summaries) {
    const int row = blockIdx.x;
    const Logit* row_logits = params.logits + int64_t(row) * params.columns;
    const int chunk_start = blockIdx.y * Layout::chunk_tokens;
    const int lane = threadIdx.x % Layout::warp_size, warp = threadIdx.x / Layout::warp_size;
    const int draft = params.drafts[row];
    Summary summary = Summary::identity();
    float logits[Layout::items];
    float multiplier = 0.f;
    if constexpr (is_power_two_temperature) {
      const unsigned bits = max(Fp32::reciprocal_exponent_sum - __float_as_uint(temperature),
                                Fp32::reciprocal_subnormal);
      multiplier = __uint_as_float(bits);
    }

    // Each input is consumed once before the producer reuses the tile storage.
    if constexpr (is_probabilistic) {
#pragma unroll
      for (int item = 0; item < Layout::items; ++item) {
        const int column = chunk_start + threadIdx.x + item * Layout::threads;
        logits[item] = column < params.columns ? load(row_logits + column) : -INFINITY;
      }
      cudaTriggerProgrammaticLaunchCompletion();
    }

#pragma unroll
    for (int item = 0; item < Layout::items; ++item) {
      const int column = chunk_start + threadIdx.x + item * Layout::threads;
      float value;
      if constexpr (is_probabilistic) value = logits[item];
      else value = column < params.columns ? load(row_logits + column) : -INFINITY;
      if constexpr (is_probabilistic) {
        const bool is_masked = value == -INFINITY;
        if constexpr (is_power_two_temperature) {
          asm("mul.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(value), "f"(multiplier));
        } else if constexpr (!is_unit_temperature) {
          asm("div.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(value), "f"(temperature));
        }
        summary.nonfinite += value == -INFINITY && !is_masked;
      }
      summary.nonfinite += !(value < INFINITY);
      value = value < INFINITY ? value : -INFINITY;
      logits[item] = value;
      const int token = params.vocabulary_start + column;
      // Greedy ties retain the first token visited in each lane.
      if constexpr (is_probabilistic) {
        summary.maximum = Fp32::maximum(summary.maximum, value);
      } else if (Fp32::greater(value, summary.maximum)) {
        summary.maximum = value;
        summary.argmax = token;
      }
      if constexpr (is_probabilistic) {
        if (token == draft) summary.draft_logit = value;
      }
    }
    if constexpr (!is_probabilistic) cudaTriggerProgrammaticLaunchCompletion();
    uint4 random_words{};
    if constexpr (is_probabilistic) {
      const unsigned token = params.vocabulary_start + chunk_start + threadIdx.x;
      const unsigned counter = token / (Layout::threads * Random::words_per_counter) * Layout::threads +
                               token % Layout::threads;
      random_words = Random::words<is_unit_temperature>(uint64_t(params.seeds[row]), uint64_t(params.positions[row]),
                                                        counter, Random::sample_domain);
    }
    const float warp_peak = Summary::maximum_warp(summary.maximum);
    if constexpr (!is_probabilistic) {
      if (!Fp32::equal(summary.maximum, warp_peak)) summary.argmax = INT_MAX;
    }
    summary.maximum = warp_peak;

#pragma unroll
    for (int item = 0; item < Layout::items; ++item) {
      const int column = chunk_start + threadIdx.x + item * Layout::threads;
      const int token = params.vocabulary_start + column;
      const float value = logits[item];
      if (summary.maximum != -INFINITY && (!is_probabilistic || token != draft)) {
        summary.mass += __expf(value - summary.maximum);
      }
      if (is_probabilistic && column < params.columns && token != draft && value != -INFINITY) {
        const uint32_t words[Random::words_per_counter] = {
            random_words.x, random_words.y, random_words.z, random_words.w};
        const uint32_t word = words[item % Random::words_per_counter];
        const float score = (value - summary.maximum) + Random::gumbel(word);
        // Ascending token IDs retain the first equal race score in each lane.
        if (score > summary.race_score) {
          summary.race_score = score;
          summary.sample_logit = value;
          summary.sample = token;
        }
      }
    }
    summary.reduce_warp<is_probabilistic, true>();
    if (lane == 0) warp_summaries[warp] = summary;
    __syncthreads();

    if (warp == 0) {
      summary = lane < Layout::warps ? warp_summaries[lane] : Summary::identity();
      // Only the lanes holding warp summaries contribute probability mass.
      summary.reduce_warp<is_probabilistic, false, Layout::warps, Layout::warp_size>();
      const int tile = (params.vocabulary_start + chunk_start) / Layout::chunk_tokens;
      summary.store(params.summaries + int64_t(row) * params.tiles + tile, lane);
    }
  }

  __device__ static float load(const Logit* pointer) {
    if constexpr (std::is_same_v<Logit, float>) return __ldlu(pointer);
    else return __uint_as_float(unsigned(__ldlu(pointer)) << bf16_shift);
  }
};

using Tile = TileInput<float>;
using Bf16Tile = TileInput<uint16_t>;

class Rows {
 public:
  // Bound the unrolled lane turns by the supported vocabulary extent.
  static constexpr int summary_turns = (Layout::max_vocabulary + Layout::chunk_tokens * Layout::warp_size - 1) /
                                       (Layout::chunk_tokens * Layout::warp_size);

  struct Params {
    const Summary* summaries;
    const int* drafts;
    const float* temperature;
    const int64_t* seeds;
    const int64_t* positions;
    int64_t* tokens;
    float* logprobs;
    int* accepted;
    int* status;
    int rows, tiles, vocabulary;
  };

  __device__ static void run(Params params) {
    const int row = blockIdx.x * Layout::warps + threadIdx.x / Layout::warp_size;
    const int lane = threadIdx.x % Layout::warp_size;
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    if (row >= params.rows) return;
    const int draft = params.drafts[row];
    const float temperature = params.temperature[row];
    const bool is_probabilistic = Fp32::greater(temperature, 0.f) && isfinite(temperature);
    Summary summary = is_probabilistic ? reduce<true>(params, row, lane) : reduce<false>(params, row, lane);
    if (lane != 0) return;
    int status = summary.nonfinite ? Layout::invalid_logits : 0;
    if (summary.maximum == -INFINITY) status |= Layout::empty_support;
    if (draft < -1 || draft >= params.vocabulary || Fp32::greater(0.f, temperature) || !isfinite(temperature)) {
      status |= Layout::invalid_metadata;
    }
    float log_mass = __logf(summary.mass);
    if (is_probabilistic && summary.draft_logit != -INFINITY) {
      // Keep the residual mass separate from the draft's unit mass near certain acceptance.
      const float draft_shift = summary.draft_logit - summary.maximum;
      log_mass = draft_shift == 0.f ? log1pf(summary.mass) : __logf(summary.mass + __expf(draft_shift));
    }
    bool is_accepted = false;
    int token = summary.argmax;
    float logit = summary.maximum;
    if (is_probabilistic) {
      const uint32_t word = Random::words(uint64_t(params.seeds[row]), uint64_t(params.positions[row]), 0,
                                           Random::acceptance_domain).x;
      const float log_uniform = -Random::exponential(~word);
      is_accepted = draft >= 0 && (summary.draft_logit - summary.maximum) - log_mass > log_uniform;
      token = is_accepted ? draft : summary.sample;
      logit = is_accepted ? summary.draft_logit : summary.sample_logit;
    } else {
      is_accepted = draft >= 0 && draft == summary.argmax;
    }
    if (token == INT_MAX || logit == -INFINITY) status |= Layout::empty_support;
    params.tokens[row] = status ? -1 : token;
    params.logprobs[row] = status ? NAN : (logit - summary.maximum) - log_mass;
    params.accepted[row] = status ? 0 : int(is_accepted);
    params.status[row] = status;
  }

 private:
  template <bool is_probabilistic>
  __device__ static Summary reduce(Params params, int row, int lane) {
    Summary summary = Summary::identity();
    float peaks[summary_turns];
    const Summary* summaries = params.summaries + int64_t(row) * params.tiles;

#pragma unroll
    for (int turn = 0; turn < summary_turns; ++turn) {
      const int tile = lane + turn * Layout::warp_size;
      if (tile >= params.tiles) continue;
      peaks[turn] = summaries[tile].maximum;
      summary.maximum = Fp32::maximum(summary.maximum, peaks[turn]);
    }
    summary.maximum = Summary::maximum_warp(summary.maximum);

#pragma unroll
    for (int turn = 0; turn < summary_turns; ++turn) {
      const int tile = lane + turn * Layout::warp_size;
      if (tile >= params.tiles) continue;
      const Summary peer = summaries[tile];
      const float peak = peaks[turn];
      const float shift = peak == -INFINITY ? -INFINITY : peak - summary.maximum;
      summary.mass += peer.mass * __expf(shift);
      if constexpr (!is_probabilistic) {
        if (Fp32::equal(peak, summary.maximum)) summary.argmax = min(summary.argmax, peer.argmax);
      }
      summary.nonfinite += peer.nonfinite;
      if constexpr (is_probabilistic) {
        summary.draft_logit = Fp32::maximum(summary.draft_logit, peer.draft_logit);
        const float score = peer.race_score + shift;
        if (score > summary.race_score || (score == summary.race_score && peer.sample < summary.sample)) {
          summary.race_score = score;
          summary.sample_logit = peer.sample_logit;
          summary.sample = peer.sample;
        }
      }
    }
    summary.reduce_warp<is_probabilistic, true, Layout::warp_size, Layout::chunk_tokens>();

    return summary;
  }
};

class Requests {
 public:
  struct Params {
    const int64_t* row_tokens;
    const int* row_accepted;
    const int* row_status;
    const int* row_offsets;
    const int* active;
    int64_t* sampled;
    int* counts;
    int* rejected;
    int* status;
    int requests, rows, width;
  };

  __device__ static void run(Params params) {
    const int request = blockIdx.x * Layout::threads + threadIdx.x;
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    if (request >= params.requests) return;
    const Outcome outcome = evaluate(params, request);

#pragma unroll
    for (int column = 0; column < Layout::max_width; ++column) {
      if (column >= params.width) break;
      const int64_t token = column < outcome.count ? params.row_tokens[outcome.first + column] : -1;
      params.sampled[int64_t(request) * params.width + column] = token;
    }

    params.counts[request] = outcome.count;
    params.rejected[request] = outcome.rejected;
    params.status[request] = outcome.status;
  }

 private:
  struct Outcome { int first, count, rejected, status; };

  __device__ static Outcome evaluate(Params params, int request) {
    if (!params.active[request]) return {};

    const int first = params.row_offsets[request], end = params.row_offsets[request + 1];
    if (first < 0 || end <= first || end > params.rows || end - first > params.width) {
      return {0, 0, 0, Layout::invalid_metadata};
    }
    int status = 0, count = 0, acceptance = 0;
    bool has_stop = false;

#pragma unroll
    for (int column = 0; column < Layout::max_width; ++column) {
      const int row = first + column;
      if (row >= end) break;
      status |= params.row_status[row];
      count += !has_stop;
      acceptance = params.row_accepted[row];
      has_stop |= !acceptance;
    }
    if (acceptance) status |= Layout::invalid_metadata;
    if (status) return {0, 0, 0, status};

    return {first, count, end - first - count, 0};
  }
};

// CUDA requires a namespace-scope kernel entry point.
template <class Operation>
__global__ void __launch_bounds__(Layout::threads, Layout::resident_blocks)
kernel(typename Operation::Params params) { Operation::run(params); }

#ifdef PEAR_VERIFY_TP1_STANDALONE
template __global__ void kernel<Tile>(Tile::Params);
template __global__ void kernel<Bf16Tile>(Bf16Tile::Params);
template __global__ void kernel<Rows>(Rows::Params);
template __global__ void kernel<Requests>(Requests::Params);
#endif

#ifndef PEAR_VERIFY_TP1_STANDALONE
class Launch {
 public:
  template <class Operation>
  static void run(typename Operation::Params params, dim3 blocks, cudaStream_t stream) {
    if (!blocks.x) return;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = blocks;
    config.blockDim = dim3(Layout::threads);
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel<Operation>, params));
  }
};

#include "verify_greedy.cuh"

// Derive each verify row's draft, temperature, seed and position from the serving batch metadata.
class RowOperands {
 public:
  static constexpr int invalid_draft = -2;  // Row finalization reports this draft as invalid metadata.

  struct Params {
    const int* ids;
    const int64_t* positions;
    const int64_t* indices;
    const int* offsets;
    const int64_t* slots;
    const int* seq_lens;
    const int* prefill;
    const float* slot_temperature;
    const int64_t* slot_seeds;
    int* drafts;
    float* temperature;
    int64_t* seeds;
    int64_t* row_positions;
    int* active;
    int rows, width;
    int64_t tokens, capacity;
  };

  __device__ static void run(Params p) {
    const int request = blockIdx.x, column = threadIdx.x;
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    const int first = p.offsets[request], end = p.offsets[request + 1];
    const int64_t slot = p.slots[request];
    const bool has_rows = first >= 0 && first < end && end <= p.rows && end - first <= p.width;
    const bool has_slot = slot >= 0 && slot < p.capacity;
    // A request with invalid metadata stays active so that its request status reports the violation.
    if (!column) p.active[request] = !has_rows || !has_slot || p.seq_lens[request] >= p.prefill[slot];
    if (!has_rows || column >= end - first) return;

    const int row = first + column;
    const int64_t index = p.indices[row];
    const bool has_index = index >= 0 && index < p.tokens;
    int draft = has_slot && has_index ? -1 : invalid_draft;
    if (draft == -1 && row + 1 < end) {
      const int64_t next = p.indices[row + 1];
      if (next < 0 || next >= p.tokens) draft = invalid_draft;
      // vLLM pads drafts with placeholders when the step starts inside the prefill.
      else if (p.positions[next] >= int64_t(p.prefill[slot]) + column + 1) draft = p.ids[next];
    }
    p.drafts[row] = draft;
    p.temperature[row] = has_slot ? p.slot_temperature[slot] : 0.f;
    p.seeds[row] = has_slot ? p.slot_seeds[slot] : 0;
    p.row_positions[row] = has_index ? p.positions[index] : 0;
  }
};

class Operators {
 public:
  static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> greedy(
      const at::Tensor& logits, const at::Tensor& input_ids, const at::Tensor& positions,
      const at::Tensor& logits_indices, const at::Tensor& row_offsets, const at::Tensor& slots,
      const at::Tensor& seq_lens, const at::Tensor& prefill_len, int64_t width) {
    const auto device = logits.device();
    TORCH_CHECK(logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16);
    check(logits, logits.scalar_type(), device);
    TORCH_CHECK(logits.dim() == 2 && width >= 1 && width <= Layout::max_width);
    const bool uses_fp32 = logits.scalar_type() == at::kFloat;
    const int wide_tokens = uses_fp32 ? GreedyWidePacket<uint32_t>::tokens : GreedyWidePacket<uint16_t>::tokens;
    const bool has_wide_packets = logits.size(1) % wide_tokens == 0 &&
                                  reinterpret_cast<uintptr_t>(logits.data_ptr()) % 32 == 0;
    const int wide_vecs = uses_fp32 ? (logits.size(0) > 256 ? 8 : logits.size(0) > 64 ? 4 : 2)
                                    : (logits.size(0) > 64 ? 2 : 1);
    const int packet_tokens = uses_fp32 ? GreedyPacket<uint32_t>::tokens : GreedyPacket<uint16_t>::tokens;
    const bool has_packets = !has_wide_packets && logits.size(1) % packet_tokens == 0 &&
                             reinterpret_cast<uintptr_t>(logits.data_ptr()) % alignof(uint4) == 0;
    const int chunk_width = has_wide_packets ? Layout::threads * wide_tokens * wide_vecs
                                             : has_packets ? Layout::threads * packet_tokens : Layout::chunk_tokens;
    const int chunks = tile_count(logits.size(1), chunk_width);
    TORCH_CHECK(logits.size(0) <= INT_MAX / chunks && slots.numel() < INT_MAX);
    const int rows = logits.size(0), requests = slots.numel();
    check_vector(logits_indices, at::kLong, rows, device);
    check_vector(row_offsets, at::kInt, requests + 1, device);
    check_vector(slots, at::kLong, requests, device);
    check(input_ids, at::kInt, device);
    check(positions, at::kLong, device);
    check(prefill_len, at::kInt, device);
    check(seq_lens, at::kInt, device);
    TORCH_CHECK(input_ids.dim() == 1 && positions.sizes() == input_ids.sizes() && prefill_len.dim() == 1);
    TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.numel() >= requests);

    const at::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto words = logits.options().dtype(at::kInt);
    static_assert(sizeof(GreedyPeak) == 2 * sizeof(int));
    auto peaks = at::empty({rows, chunks, 2}, words);
    auto* peak_data = reinterpret_cast<GreedyPeak*>(peaks.data_ptr<int>());
    auto sampled = at::empty({requests, width}, slots.options());
    auto counts = at::empty({requests}, words), rejected = at::empty_like(counts), status = at::empty_like(counts);

    auto tile = [&]<typename Word, int Vecs = 1>() {
      typename GreedyTiles<Word, Vecs>::Params params{static_cast<const Word*>(logits.data_ptr()), peak_data,
                                                      int(logits.size(1)), chunks};
      Launch::run<GreedyTiles<Word, Vecs>>(params, rows * chunks, stream);
    };
    if (has_wide_packets && uses_fp32) {
      if (wide_vecs == 8) tile.template operator()<GreedyWidePacket<uint32_t>, 8>();
      else if (wide_vecs == 4) tile.template operator()<GreedyWidePacket<uint32_t>, 4>();
      else tile.template operator()<GreedyWidePacket<uint32_t>, 2>();
    } else if (has_wide_packets) {
      if (wide_vecs == 2) tile.template operator()<GreedyWidePacket<uint16_t>, 2>();
      else tile.template operator()<GreedyWidePacket<uint16_t>, 1>();
    } else if (has_packets && uses_fp32) tile.template operator()<GreedyPacket<uint32_t>>();
    else if (has_packets) tile.template operator()<GreedyPacket<uint16_t>>();
    else if (uses_fp32) tile.template operator()<uint32_t>();
    else tile.template operator()<uint16_t>();

    GreedyRequests::Params params{peak_data, input_ids.data_ptr<int>(), positions.data_ptr<int64_t>(),
        logits_indices.data_ptr<int64_t>(), row_offsets.data_ptr<int>(), slots.data_ptr<int64_t>(),
        seq_lens.data_ptr<int>(), prefill_len.data_ptr<int>(), sampled.data_ptr<int64_t>(), counts.data_ptr<int>(),
        rejected.data_ptr<int>(), status.data_ptr<int>(), rows, chunks, int(width), input_ids.numel(), prefill_len.numel()};
    Launch::run<GreedyRequests>(params, requests, stream);
    return {sampled, counts, rejected, status};
  }

  // Verify greedy drafts at each request's temperature with one tile launch over the complete vocabulary.
  static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> sample(
      const at::Tensor& logits, const at::Tensor& input_ids, const at::Tensor& positions,
      const at::Tensor& logits_indices, const at::Tensor& row_offsets, const at::Tensor& slots,
      const at::Tensor& seq_lens, const at::Tensor& prefill_len, const at::Tensor& slot_temperature,
      const at::Tensor& slot_seeds, int64_t width) {
    const auto device = logits.device();
    TORCH_CHECK(logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16);
    check(logits, logits.scalar_type(), device);
    TORCH_CHECK(logits.dim() == 2 && logits.size(0) <= INT_MAX - Layout::warps);
    TORCH_CHECK(width >= 1 && width <= Layout::max_width && slots.numel() <= INT_MAX - Layout::threads);
    const int rows = logits.size(0), requests = slots.numel(), tiles = tile_count(logits.size(1));
    check_vector(logits_indices, at::kLong, rows, device);
    check_vector(row_offsets, at::kInt, requests + 1, device);
    check_vector(slots, at::kLong, requests, device);
    check(input_ids, at::kInt, device);
    check(positions, at::kLong, device);
    check(prefill_len, at::kInt, device);
    check(seq_lens, at::kInt, device);
    check(slot_temperature, at::kFloat, device);
    check(slot_seeds, at::kLong, device);
    TORCH_CHECK(input_ids.dim() == 1 && positions.sizes() == input_ids.sizes() && prefill_len.dim() == 1);
    TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.numel() >= requests);
    TORCH_CHECK(slot_temperature.dim() == 1 && slot_seeds.sizes() == slot_temperature.sizes());

    const at::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto words = logits.options().dtype(at::kInt);
    auto drafts = at::empty({rows}, words), accepted = at::empty_like(drafts), row_status = at::empty_like(drafts);
    auto temperature = at::empty({rows}, words.dtype(at::kFloat)), logprobs = at::empty_like(temperature);
    auto seeds = at::empty({rows}, slots.options()), row_positions = at::empty_like(seeds);
    auto tokens = at::empty_like(seeds);
    auto summaries = at::empty({rows, tiles, Layout::summary_words}, words);
    auto active = at::empty({requests}, words), counts = at::empty_like(active);
    auto rejected = at::empty_like(active), status = at::empty_like(active);
    auto sampled = at::empty({requests, width}, slots.options());

    const int64_t capacity = std::min(prefill_len.numel(), slot_temperature.numel());
    RowOperands::Params operands{input_ids.data_ptr<int>(), positions.data_ptr<int64_t>(),
        logits_indices.data_ptr<int64_t>(), row_offsets.data_ptr<int>(), slots.data_ptr<int64_t>(),
        seq_lens.data_ptr<int>(), prefill_len.data_ptr<int>(), slot_temperature.data_ptr<float>(),
        slot_seeds.data_ptr<int64_t>(), drafts.data_ptr<int>(), temperature.data_ptr<float>(),
        seeds.data_ptr<int64_t>(), row_positions.data_ptr<int64_t>(), active.data_ptr<int>(), rows, int(width),
        input_ids.numel(), capacity};
    Launch::run<RowOperands>(operands, requests, stream);
    if (logits.scalar_type() == at::kFloat) {
      launch_tile<Tile>(logits, drafts, temperature, seeds, row_positions, summaries, 0, tiles);
    } else {
      launch_tile<Bf16Tile>(logits, drafts, temperature, seeds, row_positions, summaries, 0, tiles);
    }
    Rows::Params row_params{reinterpret_cast<const Summary*>(summaries.data_ptr<int>()), drafts.data_ptr<int>(),
                            temperature.data_ptr<float>(), seeds.data_ptr<int64_t>(),
                            row_positions.data_ptr<int64_t>(), tokens.data_ptr<int64_t>(),
                            logprobs.data_ptr<float>(), accepted.data_ptr<int>(), row_status.data_ptr<int>(), rows,
                            tiles, int(logits.size(1))};
    Launch::run<Rows>(row_params, (rows + Layout::warps - 1) / Layout::warps, stream);
    Requests::Params request_params{tokens.data_ptr<int64_t>(), accepted.data_ptr<int>(),
                                    row_status.data_ptr<int>(), row_offsets.data_ptr<int>(),
                                    active.data_ptr<int>(), sampled.data_ptr<int64_t>(), counts.data_ptr<int>(),
                                    rejected.data_ptr<int>(), status.data_ptr<int>(), requests, rows, int(width)};
    Launch::run<Requests>(request_params, (requests + Layout::threads - 1) / Layout::threads, stream);
    return {sampled, counts, rejected, status};
  }

  // Fill each vocabulary tile once on the producer's stream before finalizing the summaries.
  static void tile(at::Tensor logits, at::Tensor drafts, at::Tensor temperature, at::Tensor seeds,
                   at::Tensor positions, at::Tensor summaries, int64_t vocabulary_start, int64_t vocabulary) {
    TORCH_CHECK(logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16);
    check(logits, logits.scalar_type(), logits.device());
    TORCH_CHECK(logits.dim() == 2 && logits.size(0) <= INT_MAX);
    const int rows = logits.size(0), tiles = tile_count(vocabulary);
    check_rows(drafts, temperature, seeds, positions, rows, logits.device());
    check_summaries(summaries, rows, tiles, logits.device());
    TORCH_CHECK(vocabulary_start >= 0 && vocabulary_start < vocabulary &&
                vocabulary_start % Layout::chunk_tokens == 0);
    const int64_t columns = logits.size(1);
    TORCH_CHECK(columns > 0 && columns <= Layout::max_tile_tokens && columns <= vocabulary - vocabulary_start);
    TORCH_CHECK(columns % Layout::chunk_tokens == 0 || columns == vocabulary - vocabulary_start);
    const at::cuda::CUDAGuard guard(logits.device());
    if (logits.scalar_type() == at::kFloat) {
      launch_tile<Tile>(logits, drafts, temperature, seeds, positions, summaries, vocabulary_start, tiles);
    } else {
      launch_tile<Bf16Tile>(logits, drafts, temperature, seeds, positions, summaries, vocabulary_start, tiles);
    }
  }

  // A draft of -1 denotes a bonus row and temperature zero selects the lowest-ID argmax.
  static void rows(at::Tensor summaries, at::Tensor drafts, at::Tensor temperature, at::Tensor seeds,
                   at::Tensor positions, at::Tensor tokens, at::Tensor logprobs, at::Tensor accepted,
                   at::Tensor status, int64_t vocabulary) {
    TORCH_CHECK(drafts.dim() == 1 && drafts.numel() <= INT_MAX - Layout::warps);
    const int rows = drafts.numel(), tiles = tile_count(vocabulary);
    const auto device = drafts.device();
    check_rows(drafts, temperature, seeds, positions, rows, device);
    check_summaries(summaries, rows, tiles, device);
    check_vector(tokens, at::kLong, rows, device);
    check_vector(logprobs, at::kFloat, rows, device);
    check_vector(accepted, at::kInt, rows, device);
    check_vector(status, at::kInt, rows, device);
    const at::cuda::CUDAGuard guard(device);
    Rows::Params params{reinterpret_cast<const Summary*>(summaries.data_ptr<int>()), drafts.data_ptr<int>(),
                        temperature.data_ptr<float>(), seeds.data_ptr<int64_t>(), positions.data_ptr<int64_t>(),
                        tokens.data_ptr<int64_t>(), logprobs.data_ptr<float>(), accepted.data_ptr<int>(),
                        status.data_ptr<int>(), rows, tiles, int(vocabulary)};
    Launch::run<Rows>(params, (rows + Layout::warps - 1) / Layout::warps, at::cuda::getCurrentCUDAStream());
  }

  // The final row of each active request is a bonus row and all output storage belongs to the caller.
  static void requests(at::Tensor row_tokens, at::Tensor row_accepted, at::Tensor row_status,
                       at::Tensor row_offsets, at::Tensor active, at::Tensor sampled, at::Tensor counts,
                       at::Tensor rejected, at::Tensor status) {
    TORCH_CHECK(row_tokens.dim() == 1 && row_tokens.numel() <= INT_MAX);
    TORCH_CHECK(active.dim() == 1 && active.numel() <= INT_MAX - Layout::threads);
    TORCH_CHECK(sampled.dim() == 2 && sampled.size(1) >= 1 && sampled.size(1) <= Layout::max_width);
    const int rows = row_tokens.numel(), requests = active.numel(), width = sampled.size(1);
    const auto device = row_tokens.device();
    check_vector(row_tokens, at::kLong, rows, device);
    check_vector(row_accepted, at::kInt, rows, device);
    check_vector(row_status, at::kInt, rows, device);
    check_vector(row_offsets, at::kInt, requests + 1, device);
    check_vector(active, at::kInt, requests, device);
    check(sampled, at::kLong, device);
    TORCH_CHECK(sampled.size(0) == requests);
    check_vector(counts, at::kInt, requests, device);
    check_vector(rejected, at::kInt, requests, device);
    check_vector(status, at::kInt, requests, device);
    const at::cuda::CUDAGuard guard(device);
    Requests::Params params{row_tokens.data_ptr<int64_t>(), row_accepted.data_ptr<int>(), row_status.data_ptr<int>(),
                            row_offsets.data_ptr<int>(), active.data_ptr<int>(), sampled.data_ptr<int64_t>(),
                            counts.data_ptr<int>(), rejected.data_ptr<int>(), status.data_ptr<int>(),
                            requests, rows, width};
    Launch::run<Requests>(params, (requests + Layout::threads - 1) / Layout::threads,
                          at::cuda::getCurrentCUDAStream());
  }

 private:
  template <class Operation>
  static void launch_tile(const at::Tensor& logits, const at::Tensor& drafts, const at::Tensor& temperature,
                          const at::Tensor& seeds, const at::Tensor& positions, const at::Tensor& summaries,
                          int64_t vocabulary_start, int tiles) {
    const int rows = logits.size(0);
    typename Operation::Params params{
        reinterpret_cast<const typename Operation::Input*>(logits.const_data_ptr()),
        drafts.data_ptr<int>(), temperature.data_ptr<float>(),
        seeds.data_ptr<int64_t>(), positions.data_ptr<int64_t>(),
        reinterpret_cast<Summary*>(summaries.data_ptr<int>()), int(logits.size(1)),
        int(vocabulary_start), tiles};
    const int chunks = (int(logits.size(1)) + Layout::chunk_tokens - 1) / Layout::chunk_tokens;
    Launch::run<Operation>(params, dim3(rows, chunks), at::cuda::getCurrentCUDAStream());
  }

  static void check_rows(const at::Tensor& drafts, const at::Tensor& temperature, const at::Tensor& seeds,
                         const at::Tensor& positions, int rows, const at::Device& device) {
    check_vector(drafts, at::kInt, rows, device);
    check_vector(temperature, at::kFloat, rows, device);
    check_vector(seeds, at::kLong, rows, device);
    check_vector(positions, at::kLong, rows, device);
  }

  static void check_summaries(const at::Tensor& summaries, int rows, int tiles, const at::Device& device) {
    check(summaries, at::kInt, device);
    TORCH_CHECK(summaries.dim() == 3 && summaries.size(0) == rows && summaries.size(1) == tiles &&
                summaries.size(2) == Layout::summary_words);
  }

  static void check_vector(const at::Tensor& tensor, at::ScalarType dtype, int size, const at::Device& device) {
    check(tensor, dtype, device);
    TORCH_CHECK(tensor.dim() == 1 && tensor.numel() == size);
  }

  static void check(const at::Tensor& tensor, at::ScalarType dtype, const at::Device& device) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == device && tensor.scalar_type() == dtype && tensor.is_contiguous());
  }

  static int tile_count(int64_t vocabulary, int chunk_tokens = Layout::chunk_tokens) {
    TORCH_CHECK(vocabulary >= 1 && vocabulary <= Layout::max_vocabulary);
    return (vocabulary + chunk_tokens - 1) / chunk_tokens;
  }
};
#endif

}  // namespace pear::verify_tp1

#ifndef PEAR_VERIFY_TP1_STANDALONE
TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, library) {
  library.def("verify_tp1_greedy(Tensor logits, Tensor input_ids, Tensor positions, Tensor logits_indices, "
              "Tensor row_offsets, Tensor slots, Tensor seq_lens, Tensor prefill_len, int width) "
              "-> (Tensor, Tensor, Tensor, Tensor)");
  library.def("verify_tp1_sample(Tensor logits, Tensor input_ids, Tensor positions, Tensor logits_indices, "
              "Tensor row_offsets, Tensor slots, Tensor seq_lens, Tensor prefill_len, Tensor slot_temperature, "
              "Tensor slot_seeds, int width) -> (Tensor, Tensor, Tensor, Tensor)");
  library.def("verify_tp1_tile(Tensor logits, Tensor drafts, Tensor temperature, Tensor seeds, Tensor positions, "
              "Tensor(a!) summaries, int vocabulary_start, int vocabulary) -> ()");
  library.def("verify_tp1_rows(Tensor summaries, Tensor drafts, Tensor temperature, Tensor seeds, Tensor positions, "
              "Tensor(a!) tokens, Tensor(b!) logprobs, Tensor(c!) accepted, Tensor(d!) status, int vocabulary) -> ()");
  library.def("verify_tp1_requests(Tensor row_tokens, Tensor row_accepted, Tensor row_status, Tensor row_offsets, "
              "Tensor active, Tensor(a!) sampled, Tensor(b!) counts, Tensor(c!) rejected, Tensor(d!) status) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, library) {
  library.impl("verify_tp1_greedy", &pear::verify_tp1::Operators::greedy);
  library.impl("verify_tp1_sample", &pear::verify_tp1::Operators::sample);
  library.impl("verify_tp1_tile", &pear::verify_tp1::Operators::tile);
  library.impl("verify_tp1_rows", &pear::verify_tp1::Operators::rows);
  library.impl("verify_tp1_requests", &pear::verify_tp1::Operators::requests);
}
#endif
