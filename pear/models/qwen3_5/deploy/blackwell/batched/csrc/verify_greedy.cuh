// Dense greedy verify reads the head output once and commits a ragged request from its tile maxima.
struct GreedyPeak {
  unsigned score, token;

  static constexpr unsigned sign_bit = 1u << 31;  // IEEE binary32 sign and ordered-key bias.
  static constexpr unsigned infinity = 0x7f800000u;  // Positive infinity in binary32.

  __device__ void add(GreedyPeak peer) {
    if (peer.score > score || (peer.score == score && peer.token < token)) *this = peer;
  }

  __device__ static unsigned key(unsigned bits) {
    const unsigned magnitude = bits & ~sign_bit;
    if (magnitude >= infinity) return bits == (sign_bit | infinity) ? 0 : UINT_MAX;
    if (!magnitude) return sign_bit;
    return bits & sign_bit ? ~bits : bits ^ sign_bit;
  }

  __device__ GreedyPeak warp() const {
    const unsigned peak = __reduce_max_sync(Layout::warp_mask, score);
    return {peak, __reduce_min_sync(Layout::warp_mask, score == peak ? token : UINT_MAX)};
  }
};

template <typename Element>
struct alignas(uint4) GreedyPacket {
  static constexpr int tokens = sizeof(uint4) / sizeof(Element);  // Logit words in one aligned load.
  Element words[tokens];
};

template <typename Element>
struct alignas(32) GreedyWidePacket {
  static constexpr int tokens = 32 / sizeof(Element);  // Logit words in one 256-bit streaming load.
  uint64_t lanes[4];
};

template <typename Word, int VectorsPerThread = 1>
class GreedyTiles {
 public:
  static constexpr bool has_wide_packets = sizeof(Word) == 32;
  static constexpr bool has_packets = sizeof(Word) == sizeof(uint4);
  static constexpr int chunk_tokens = [] {
    if constexpr (has_wide_packets) return Layout::threads * Word::tokens * VectorsPerThread;
    else if constexpr (has_packets) return Layout::threads * Word::tokens;
    else return Layout::chunk_tokens;
  }();

  struct Params {
    const Word* logits;
    GreedyPeak* peaks;
    int vocabulary, chunks;
  };

  __device__ static void run(Params params) {
    __shared__ GreedyPeak warp_peaks[Layout::warps];
    const int row = blockIdx.x / params.chunks, chunk = blockIdx.x % params.chunks;
    const int lane = threadIdx.x % Layout::warp_size;
    const int first = chunk * chunk_tokens;
    GreedyPeak peak{0, UINT_MAX};

    cudaGridDependencySynchronize();
    if constexpr (has_wide_packets) {
      const auto* row_base = reinterpret_cast<const uint8_t*>(params.logits) +
                             int64_t(row) * params.vocabulary * (32 / Word::tokens);
#pragma unroll
      for (int vec = 0; vec < VectorsPerThread; ++vec) {
        const int column = first + (vec * Layout::threads + threadIdx.x) * Word::tokens;
        if (column < params.vocabulary) {
          const auto* src = row_base + int64_t(column) * (32 / Word::tokens);
          uint64_t r0, r1, r2, r3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
          asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v4.u64 {%0,%1,%2,%3}, [%4];"
                       : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(src));
#else
          const auto* p64 = reinterpret_cast<const uint64_t*>(src);
          r0 = p64[0]; r1 = p64[1]; r2 = p64[2]; r3 = p64[3];
#endif
          const uint64_t lanes[4] = {r0, r1, r2, r3};
          if constexpr (std::is_same_v<Word, GreedyWidePacket<uint32_t>>) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              peak.add({GreedyPeak::key(unsigned(lanes[i])), unsigned(column + 2 * i)});
              peak.add({GreedyPeak::key(unsigned(lanes[i] >> 32)), unsigned(column + 2 * i + 1)});
            }
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint64_t q = lanes[i];
              peak.add({GreedyPeak::key(unsigned(q & 0xffffu) << 16), unsigned(column + 4 * i + 0)});
              peak.add({GreedyPeak::key(unsigned((q >> 16) & 0xffffu) << 16), unsigned(column + 4 * i + 1)});
              peak.add({GreedyPeak::key(unsigned((q >> 32) & 0xffffu) << 16), unsigned(column + 4 * i + 2)});
              peak.add({GreedyPeak::key(unsigned((q >> 48) & 0xffffu) << 16), unsigned(column + 4 * i + 3)});
            }
          }
        }
      }
    } else if constexpr (has_packets) {
      const int column = first + threadIdx.x * Word::tokens;
      if (column < params.vocabulary) {
        const auto packet = params.logits[(int64_t(row) * params.vocabulary + column) / Word::tokens];
#pragma unroll
        for (int i = 0; i < Word::tokens; ++i) {
          unsigned bits = packet.words[i];
          if constexpr (std::is_same_v<Word, GreedyPacket<uint16_t>>) bits <<= 16;
          peak.add({GreedyPeak::key(bits), unsigned(column + i)});
        }
      }
    } else {
      const Word* logits = params.logits + int64_t(row) * params.vocabulary;
#pragma unroll
      for (int item = 0; item < Layout::items; ++item) {
        const int column = first + item * Layout::threads + threadIdx.x;
        if (column < params.vocabulary) {
          unsigned bits = logits[column];
          if constexpr (sizeof(Word) == sizeof(uint16_t)) bits <<= 16;  // BF16 is the upper half of binary32.
          peak.add({GreedyPeak::key(bits), unsigned(column)});
        }
      }
    }
    cudaTriggerProgrammaticLaunchCompletion();

    peak = peak.warp();
    if (!lane) warp_peaks[threadIdx.x / Layout::warp_size] = peak;
    __syncthreads();
    if (threadIdx.x < Layout::warp_size) {
      peak = lane < Layout::warps ? warp_peaks[lane] : GreedyPeak{0, UINT_MAX};
      peak = peak.warp();
      if (!lane) params.peaks[blockIdx.x] = peak;
    }
  }
};

class GreedyRequests {
 public:
  struct Params {
    const GreedyPeak* peaks;
    const int* ids;
    const int64_t* positions;
    const int64_t* indices;
    const int* offsets;
    const int64_t* slots;
    const int* seq_lens;
    const int* prefill;
    int64_t* sampled;
    int* counts;
    int* rejected;
    int* status;
    int rows, chunks, width;
    int64_t tokens, capacity;
  };

  __device__ static void run(Params p) {
    static_assert(Layout::max_width <= Layout::warps);
    __shared__ int tokens[Layout::warps], drafts[Layout::warps], errors[Layout::warps];
    const int request = blockIdx.x, column = threadIdx.x / Layout::warp_size, lane = threadIdx.x % Layout::warp_size;
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    const int first = p.offsets[request], end = p.offsets[request + 1];
    const int64_t slot = p.slots[request];
    const bool has_rows = first >= 0 && first < end && end <= p.rows && end - first <= p.width;
    const bool has_slot = slot >= 0 && slot < p.capacity;
    const bool is_active = has_rows && has_slot && p.seq_lens[request] >= p.prefill[slot];
    if (threadIdx.x < p.width) p.sampled[int64_t(request) * p.width + threadIdx.x] = -1;

    if (is_active && column < end - first) {
      const int row = first + column;
      GreedyPeak peak{0, UINT_MAX};
      for (int chunk = lane; chunk < p.chunks; chunk += Layout::warp_size) {
        peak.add(p.peaks[int64_t(row) * p.chunks + chunk]);
      }
      peak = peak.warp();
      if (!lane) {
        tokens[column] = int(peak.token);
        errors[column] = peak.score == UINT_MAX ? Layout::invalid_logits : (!peak.score ? Layout::empty_support : 0);
        drafts[column] = -1;
        if (row + 1 < end) {
          const int64_t index = p.indices[row + 1];
          if (index < 0 || index >= p.tokens) errors[column] |= Layout::invalid_metadata;
          // vLLM pads drafts with placeholders when the step starts inside the prefill.
          else if (p.positions[index] >= int64_t(p.prefill[slot]) + column + 1) drafts[column] = p.ids[index];
        }
      }
    }
    __syncthreads();
    if (threadIdx.x) return;

    int count = 0, status = has_rows && has_slot ? 0 : Layout::invalid_metadata;
    if (is_active) {
      for (int i = 0; i < end - first; ++i) {
        status |= errors[i];
        if (count == i && (i == 0 || tokens[i - 1] == drafts[i - 1])) ++count;
      }
    }
    if (status) count = 0;
    for (int i = 0; i < count; ++i) p.sampled[int64_t(request) * p.width + i] = tokens[i];
    p.counts[request] = count;
    p.rejected[request] = is_active && !status ? end - first - count : 0;
    p.status[request] = status;
  }
};
