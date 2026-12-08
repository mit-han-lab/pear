// E4M3 x[M,K] @ w[N,K]^T with per-tensor dequantization and BF16 output.
// Persistent tiles alternate TMEM accumulators while the epilogue stores the preceding result.
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/detail/IntegerDivider.cuh>
#include <ATen/ops/empty.h>
#include <c10/core/impl/COW.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/TypeCast.h>
#include <torch/library.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <bit>
#include <iterator>

#include "sync.cuh"
#include "tcgen05.cuh"

namespace {

struct Fp8Tile {
  static constexpr int kTmemLanes = 128;  // Four warp subpartitions per TMEM column.
  static constexpr int kBlockK = 128;  // One K-major swizzle atom per operand row.
  static constexpr int kMapAlignment = 16;  // Tensor-map base and row-stride alignment in bytes.
  static constexpr int kWarp = 32;
  static constexpr int kWarpsPerGroup = kTmemLanes / kWarp;
  static constexpr int kSwizzleAlignment = 1024;  // Eight rows of a swizzle atom.
  static constexpr int kPlaneChannels = 64;  // BF16 channels in a 128-byte swizzle atom.
  static constexpr int kSmallRows = 8;
  static constexpr int kShortRows = 16;
  static constexpr int kThreeStripeRows = kShortRows + kSmallRows;  // Three eight-token TMEM reads.
  static constexpr int kMediumRows = 32;
  static constexpr int kCompactRows = kMediumRows + kShortRows;  // Token rows in a compact two-reader verify tile.
  static constexpr int kLargeRows = 64;
  static constexpr int kFiveStripeRows = kLargeRows + kShortRows;  // Five passes by two TMEM reader groups.
  static constexpr int kMiddleRows = kLargeRows + kMediumRows;  // Token rows in the intermediate narrow tile.
  static constexpr int kSevenStripeRows = kMiddleRows + kShortRows;  // Seven passes by two TMEM reader groups.
  static constexpr int kVerifyRows = 128;
  static constexpr int kLongVerifyRows = kVerifyRows + kMediumRows;  // Also used by the short striped pair.
  static constexpr int kWaveQuarters = 4;  // Allow one quarter of a resident wave to sit idle.
  static constexpr int kIntermediateRows = kVerifyRows + kLargeRows;  // Token tile shared by verify and prefill.
  static constexpr int kPrefillRowAtom = 32;  // Token columns in a full-width prefill TMEM read.
  static constexpr int kPrefillRows = 256;  // Largest token tile.
  static constexpr int kLongPrefillRows = kPrefillRows - kPrefillRowAtom;  // One MMA row atom below the largest pair.
  static constexpr int kTileBudget = 224 * 1024;  // Dynamic shared bytes available for operands and output.
  static constexpr int kCompactCtasPerSm = 2;  // Compact mapped tiles sharing one SM in a single wave.
  static constexpr int kShallowStages = 2;  // Operand slots per shallow persistent CTA.
  static constexpr int kShallowBlocks = 3;  // Reduction blocks served by the shallow prefill tile.
  static constexpr int kTmemCapacity = 512;  // TMEM columns per SM.
  static constexpr int kSingleCtaBlocks = 2;  // Depth limit for independent tiles across a prefill grid.
  static constexpr int kWeightTurns = 4;  // Target row tiles per CTA with stationary weights and strided stores.
  static constexpr int kDirectWeightBlocks = 2 * kShallowStages;  // Weight blocks retained across two input-ring turns.
  static constexpr int kBufferedBlocks = 6;  // Reduction depth when every mapped tile fits a resident accumulator.
  static constexpr int kWeightReuseBlocks = 24;  // Minimum reduction blocks per resident CTA to pin its channel tile.
  static constexpr int kWeightWaveDivisor = 8;  // Allow one eighth of the resident CTAs to be idle per retained block.
};

struct Projection {
  int rows;
  int channels;
  int k_blocks;
  const float* input_scale;
  const float* weight_scale;
  __nv_bfloat16* output;

  bool has_channel_planes() const {
    return channels % Fp8Tile::kPlaneChannels == 0;
  }

  __host__ __device__ bool has_output_map() const {
    return channels % (Fp8Tile::kMapAlignment / sizeof(__nv_bfloat16)) == 0;
  }
};

struct ChannelPanels {
  static constexpr unsigned kWidth = 32;  // Channel tiles per panel traversed by a CTA pair.
  static constexpr unsigned kBandRows = 8;  // Row tiles per band of adjacent CTA pairs.
  using Divider = at::cuda::detail::IntDivider<unsigned>;

  unsigned tail_channel;
  unsigned tail_start;
  Divider row_tiles;
  Divider tail_width;
  unsigned band_end;
};

enum class TileBuffer { Standard, DeepOperands, FullOutput, ResidentWeight, DirectOutput, ResidentDirect, SingleOutput,
                        MatrixOutput, MatrixStripe, SingleMatrix, ResidentMatrix, SingleStripe, SingleMatrixStripe,
                        DeepSingleMatrix, SinglePassOperands, SinglePassMatrix };
enum class StoreExtent { Partial, FullMma, Interior };

template <int Rows, bool IsPair = false, TileBuffer Buffer = TileBuffer::Standard>
class ProjectionTile : public Fp8Tile {
 public:
  static constexpr bool kIsPair = IsPair;
  static constexpr bool kSinglePass = Buffer == TileBuffer::SinglePassOperands || Buffer == TileBuffer::SinglePassMatrix;
  static constexpr bool kDeepOperands = Buffer == TileBuffer::DeepOperands || Buffer == TileBuffer::SinglePassOperands;
  static constexpr bool kWeightStore = Buffer == TileBuffer::ResidentWeight || Buffer == TileBuffer::ResidentMatrix;
  static constexpr bool kRetainsWeight = kWeightStore || Buffer == TileBuffer::ResidentDirect;
  static constexpr bool kReusesOperands = Buffer == TileBuffer::DeepSingleMatrix ||
                                          Buffer == TileBuffer::SinglePassMatrix;
  static constexpr bool kSingleOutput = Buffer == TileBuffer::SingleOutput || Buffer == TileBuffer::SingleMatrix ||
                                        kReusesOperands;
  static constexpr bool kMatrixStore = Buffer == TileBuffer::MatrixOutput || Buffer == TileBuffer::MatrixStripe ||
                                       Buffer == TileBuffer::SingleMatrix || Buffer == TileBuffer::ResidentMatrix ||
                                       Buffer == TileBuffer::SingleMatrixStripe || kReusesOperands;
  static constexpr bool kFullStore = kSingleOutput || kWeightStore || Buffer == TileBuffer::FullOutput ||
                                     Buffer == TileBuffer::MatrixOutput;
  static constexpr bool kDirectStore = Buffer == TileBuffer::DirectOutput || Buffer == TileBuffer::ResidentDirect;
  static constexpr bool kMappedStore = (kIsPair && !kDirectStore) || kFullStore;
  static constexpr bool kPrefillStore = kMappedStore || kDirectStore;
  static constexpr bool kPersistent = kPrefillStore && !kSingleOutput && Buffer != TileBuffer::SingleStripe &&
                                      Buffer != TileBuffer::SingleMatrixStripe;
  static constexpr int kCtas = kIsPair ? 2 : 1;
  static constexpr int kBanks = kPersistent ? 2 : 1;  // Alternate prefill accumulators while the previous tile stores.
  static constexpr bool kWideVerify = !kIsPair && !kDeepOperands && Rows >= kLargeRows;
  static constexpr int kChannels = kIsPair || kWideVerify ? kTmemLanes : kTmemLanes / 2;
  static constexpr int kInputRows = Rows / kCtas;
  static constexpr int kWeightBytes = kChannels * kBlockK;
  static constexpr int kInputBytes = kInputRows * kBlockK;
  static constexpr int kStageBytes = kWeightBytes + kInputBytes;
  static constexpr int kStoreRows = kFullStore ? Rows : Rows / 2;  // Token rows in one tensor-map store.
  static constexpr int kStoreBytes = kMappedStore ? kStoreRows * kChannels * sizeof(__nv_bfloat16) : 0;
  // Short wide tiles keep the full verify tile's ring depth.
  static constexpr int kWideStages = kTileBudget / ((kTmemLanes + std::max(Rows, kVerifyRows)) * kBlockK);
  static constexpr int kVerifyStages = 8;  // Operand slots in a standard narrow ring.
  static constexpr int kDeepStages = std::min(2 * kVerifyStages, kTileBudget / kStageBytes);
  static constexpr int kNarrowStages = kDeepOperands ? kDeepStages : kVerifyStages;
  // Fit the operand ring beside either a full output tile or one output stripe.
  static constexpr int kPairStages = (kTileBudget - (kReusesOperands ? 0 : kStoreBytes)) / kStageBytes;
  static constexpr int kSingleStages = kPersistent ? kShallowStages : (kWideVerify ? kWideStages : kNarrowStages);
  static constexpr int kFullOutputBytes = Rows * kChannels * sizeof(__nv_bfloat16);
  static constexpr int kCompactStages = (kTileBudget / kCompactCtasPerSm - kFullOutputBytes) / kStageBytes;
  static constexpr int kOutputStages = kReusesOperands ? kTileBudget / kStageBytes : kCompactStages;
  static constexpr int kStages = kIsPair ? kPairStages : (kSingleOutput ? kOutputStages : kSingleStages);
  // A narrow verify CTA streams every operand slot from one warp.
  static constexpr int kLoadWarps = kIsPair || kWideVerify ? kStages : 1;
  static constexpr bool kSinglePairReader = kFullStore ? Rows == kVerifyRows : Rows == kPrefillRows;
  static constexpr int kPairReaderGroups = kSinglePairReader ? 1 : 2;
  static constexpr int kNarrowReaderGroups = Rows == kThreeStripeRows || Rows >= kCompactRows ? 2 : 1;
  static constexpr int kVerifyReaderGroups = kWideVerify ? (Rows <= kVerifyRows ? 2 : 4) : kNarrowReaderGroups;
  static constexpr int kReaderGroups = kIsPair ? kPairReaderGroups : kVerifyReaderGroups;
  static constexpr int kStoreWarps = kReaderGroups * kWarpsPerGroup;
  static constexpr int kMmaWarp = kStoreWarps + kLoadWarps;
  static constexpr int kThreads = (kMmaWarp + 1) * kWarp;
  static constexpr bool kNarrowVerify = kChannels < kTmemLanes;
  static constexpr int kMatrixRows = 16;  // Token columns drained by one transposed matrix fragment.
  static constexpr int kRowAtom = kMatrixStore && (!kIsPair || !kPersistent) ? kMatrixRows :
                                  kPrefillStore ? kPrefillRowAtom : (kWideVerify ? kMatrixRows : kSmallRows);
  static constexpr int kAllocWarp = kNarrowVerify ? kMmaWarp : 0;
  // TMEM allocates a power of two columns per accumulator bank.
  static constexpr int kTmemColumns = std::bit_ceil(static_cast<unsigned>(std::max(Rows, kWarp)));

  struct OutputTile {
    int row;
    int channel;
    int mma_rows;

    __device__ OutputTile(int first_row, int first_channel, int rows) : row(first_row), channel(first_channel) {
      const int live_rows = min(Rows, rows - row);
      mma_rows = ((live_rows - 1) / kRowAtom + 1) * kRowAtom;
    }

    __device__ bool is_interior(const Projection& projection) const {
      return row <= projection.rows - Rows && channel <= projection.channels - kChannels;
    }
  };

  struct Pipeline {
    uint64_t full[kStages];
    uint64_t empty[kStages];
    uint64_t result[kBanks];
    uint64_t consumed[kBanks];
    uint32_t accumulator;
  };

  // Each issuer carries its slot and barrier parity across output tiles.
  struct RingPosition {
    int slot;
    int phase = 0;

    template <int Step>
    __device__ bool advance() {
      if constexpr (Step < kStages) {
        slot += Step;
        if (slot < kStages) return false;
        slot -= kStages;
      }
      phase ^= 1;
      return true;
    }
  };

  struct Loader {
    int block;
    RingPosition ring;
    bool has_previous_stage = false;
  };

  struct OperandStage {
    uint32_t weight;
    uint32_t input;

    __device__ OperandStage(uint32_t base, int slot, int block, int blocks) {
      if constexpr (kRetainsWeight) {
        weight = base + block * kWeightBytes;
        input = base + blocks * kWeightBytes + slot * kInputBytes;
      } else {
        weight = base + slot * kStageBytes;
        input = weight + kWeightBytes;
      }
    }
  };

  __device__ static void run(const CUtensorMap& weight, const CUtensorMap& input, const CUtensorMap& output,
                             const Projection& projection, const ChannelPanels& panels) {
    extern __shared__ __align__(kSwizzleAlignment) uint8_t storage[];
    __shared__ Pipeline pipeline;
    const int warp = threadIdx.x / kWarp;
    const int initializer = kNarrowVerify ? kStoreWarps * kWarp : 0;

    if (threadIdx.x == initializer) initialize(pipeline, weight, input);

    // Paired TMEM allocation accesses shared state in both CTAs.
    if constexpr (kIsPair) synchronize();
    if (warp == kAllocWarp) tc_alloc<kIsPair>(&pipeline.accumulator, kBanks * kTmemColumns);
    tc_fence_before();

    if constexpr (kNarrowVerify) {
      // Issue the first operand copies while the MMA warp allocates the single-turn accumulator.
      pdl_wait();
      if (threadIdx.x == initializer) {
        const auto bounds = output_tile(blockIdx.x, channel_tiles(projection.channels), projection.rows, panels);
        Loader front{0, {0}};
        load(weight, input, 1, smem_u32(storage), pipeline, 0, bounds, front, true);
      }
    }

    const int rank = blockIdx.x % kCtas;
    if constexpr (!kNarrowVerify) {
      // Idle issuer lanes exit before the persistent loop reuses warp-uniform TMA and MMA operands.
      if (warp >= kStoreWarps && (!elect_one() || (warp == kMmaWarp && rank != 0))) return;
    }

    synchronize();
    tc_fence_after();

    const uint32_t base = smem_u32(storage);
    const uint32_t accumulator = pipeline.accumulator;
    if constexpr (!kNarrowVerify) pdl_wait();
    const int channel_count = channel_tiles(projection.channels);
    const unsigned row_tiles = (projection.rows - 1) / Rows + 1;
    const unsigned total_tiles = channel_count * row_tiles;

    // A narrow tile keeps its MMA warp intact to deallocate TMEM after its single turn.
    const bool is_issuer = !kNarrowVerify || elect_one();

    const int first_slot = kNarrowVerify ? 1 : warp - kStoreWarps;
    Loader loader{first_slot, {first_slot}};
    RingPosition mma{0};
    const float scale = warp < kStoreWarps ? scale_product(*projection.input_scale, *projection.weight_scale) : 0.0f;

    for (unsigned tile = blockIdx.x, turn = 0; !kPersistent || tile < total_tiles; tile += gridDim.x, ++turn) {
      const OutputTile bounds = output_tile(tile, channel_count, projection.rows, panels);
      const int bank = turn % kBanks;
      const int phase = (turn / kBanks) & 1;
      const uint32_t destination = accumulator + bank * kTmemColumns;

      if (warp < kStoreWarps) {
        if constexpr (kNarrowVerify && kReaderGroups > 1) {
          if (threadIdx.x % kWarp == 0) wait(&pipeline.result[bank], phase);
          __syncwarp();
        } else {
          wait(&pipeline.result[bank], phase);
        }
        tc_fence_after();
        if (!kPersistent || tile + gridDim.x >= total_tiles) pdl_launch_next();
        if constexpr (kPrefillStore) {
          store_prefill(projection, output, destination, storage, bounds, scale, pipeline.consumed + bank, turn != 0);
        } else if constexpr (kWideVerify) {
          if (bounds.is_interior(projection)) store_wide<StoreExtent::Interior>(projection, destination, bounds, scale);
          else store_wide(projection, destination, bounds, scale);
        } else {
          if (bounds.is_interior(projection))
            store_verify<StoreExtent::Interior>(projection, destination, bounds, scale);
          else store_verify(projection, destination, bounds, scale);
        }
      } else if (warp < kMmaWarp && is_issuer) {
        load(weight, input, projection.k_blocks, base, pipeline, rank, bounds, loader, turn == 0);
      } else if (warp == kMmaWarp && is_issuer) {
        if constexpr (kPersistent) {
          if (turn >= kBanks) {
            wait(&pipeline.consumed[bank], phase ^ 1);
            tc_fence_after();
          }
        }
        multiply(projection.k_blocks, base, destination, pipeline, mma, bounds.mma_rows);
        tc_commit<kIsPair>(&pipeline.result[bank]);
      }
      if constexpr (!kPersistent) break;
    }

    if constexpr (kMappedStore) {
      // The issuer drains the final global write before the CTA retires.
      if (threadIdx.x == 0 && (kMatrixStore || projection.has_output_map()))
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    tc_fence_before();
    synchronize();
    if (warp == kAllocWarp) {
      tc_fence_after();
      tc_dealloc<kIsPair>(accumulator, kBanks * kTmemColumns);
    }
  }

  __host__ __device__ static int channel_tiles(int channels) {
    // A paired MMA needs both CTAs even when the follower's entire channel tile lies outside the tensor map.
    return ((channels - 1) / (kCtas * kChannels) + 1) * kCtas;
  }

  __host__ __device__ static bool channels_on_x(int rows) {
    constexpr int kMaxGridY = 65535;  // Maximum row tiles on the grid's shorter axis.
    return rows <= Rows * kMaxGridY;
  }

  static constexpr int shared_bytes(int stages, int blocks, bool has_output_map) {
    const int operands = stages * kInputBytes + (kRetainsWeight ? blocks : stages) * kWeightBytes;
    const int output = has_output_map ? kStoreBytes : 0;
    // The final MMA has consumed every operand before a single deep matrix tile stages its result.
    return kReusesOperands ? std::max(operands, output) : operands + output;
  }

 private:
  __device__ static void initialize(Pipeline& pipeline, const CUtensorMap& weight, const CUtensorMap& input) {
#pragma unroll
    for (int slot = 0; slot < kStages; ++slot) {
      mbar_init(&pipeline.full[slot], 1);
      if constexpr (!kSinglePass) mbar_init(&pipeline.empty[slot], 1);
    }
#pragma unroll
    for (int bank = 0; bank < kBanks; ++bank) {
      mbar_init(&pipeline.result[bank], 1);
      if constexpr (kPersistent) mbar_init(&pipeline.consumed[bank], kCtas);
    }
    mbar_init_fence();
    tma_prefetch_map(&weight);
    tma_prefetch_map(&input);
  }

  __device__ static void load(const CUtensorMap& weight, const CUtensorMap& input, int blocks, uint32_t base,
                              Pipeline& pipeline, int rank, OutputTile bounds, Loader& loader, bool is_first_turn) {
    // The paired MMA reads half its live token columns from each CTA.
    const int input_row = bounds.row + rank * (bounds.mma_rows / kCtas);
    const uint64_t input_policy = l2_evict_last();
    // Intermediate matrix pairs stream weight panels while retaining their input rows in L2.
    constexpr bool kStreamsWeights = !kIsPair || (Rows == kIntermediateRows && Buffer == TileBuffer::MatrixOutput);
    const uint64_t weight_policy = kStreamsWeights ? l2_evict_first() : l2_evict_last();
    const bool needs_weight = !kRetainsWeight || is_first_turn;
    const int stage_bytes = needs_weight ? kStageBytes : kInputBytes;

    for (; loader.block < blocks; loader.block += kLoadWarps) {
      const int slot = kSinglePass ? loader.block : loader.ring.slot;
      if constexpr (!kSinglePass) {
        if (loader.has_previous_stage) wait(&pipeline.empty[slot], loader.ring.phase ^ 1);
      }
      const OperandStage stage(base, slot, loader.block, blocks);
      if (rank == 0) mbar_expect_tx(&pipeline.full[slot], kCtas * stage_bytes);
      if (needs_weight)
        tma_load_3d<kIsPair>(stage.weight, &weight, 0, bounds.channel, loader.block, &pipeline.full[slot], weight_policy);
      tma_load_3d<kIsPair>(stage.input, &input, 0, input_row, loader.block, &pipeline.full[slot], input_policy);

      // Each wide single-pass issuer owns one packet for the lifetime of its CTA.
      if constexpr (kSinglePass && !kNarrowVerify) return;
      if constexpr (!kSinglePass) {
        if (loader.ring.template advance<kLoadWarps>()) loader.has_previous_stage = true;
      }
    }

    // The next owned block may lie several short output tiles ahead.
    loader.block -= blocks;
  }

  __device__ static void multiply(int blocks, uint32_t base, uint32_t accumulator, Pipeline& pipeline,
                                  RingPosition& mma, int mma_rows) {
    // Both K-major E4M3 formats encode as zero. The remaining fields select FP32, N/8 and M/16.
    const uint32_t descriptor = (1u << 4) | ((mma_rows / 8) << 17) | ((kCtas * kChannels / 16) << 24);
    constexpr int kMmaK = 32;            // E4M3 elements per MMA.
    constexpr int kDescriptorUnit = 16;  // Bytes per shared descriptor address unit.

    for (int block = 0; block < blocks; ++block) {
      const int slot = kSinglePass ? block : mma.slot;
      wait(&pipeline.full[slot], kSinglePass ? 0 : mma.phase);
      tc_fence_after();
      const OperandStage stage(base, slot, block, blocks);
      const uint64_t weight = sw128_desc(stage.weight, 0);
      const uint64_t input = sw128_desc(stage.input, 0);
#pragma unroll
      for (int k = 0; k < kBlockK; k += kMmaK) {
        const uint32_t has_sum = block != 0 || k != 0;
        const uint64_t a = weight + k / kDescriptorUnit;
        const uint64_t b = input + k / kDescriptorUnit;
        if constexpr (kIsPair) {
          asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
                       "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p; }"
                       :: "r"(accumulator), "l"(a), "l"(b), "r"(descriptor), "r"(has_sum) : "memory");
        } else {
          asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
                       "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }"
                       :: "r"(accumulator), "l"(a), "l"(b), "r"(descriptor), "r"(has_sum) : "memory");
        }
      }
      if constexpr (!kSinglePass) {
        tc_commit<kIsPair>(&pipeline.empty[slot]);
        mma.template advance<1>();
      }
    }
  }

  __device__ static void store_prefill(const Projection& projection, const CUtensorMap& output, uint32_t accumulator,
                                       uint8_t* storage, OutputTile bounds, float scale,
                                       uint64_t* consumed, bool has_previous_tile) {
    // Matrix stores require complete channel planes and always have an output tensor map.
    if (kDirectStore || (kIsPair && !kMatrixStore && !kSingleOutput && !projection.has_output_map())) {
      // Paired reader groups can store a complete rectangle without per-element bounds checks.
      if (kIsPair && !kFullStore && kReaderGroups > 1 && bounds.is_interior(projection))
        store_wide<StoreExtent::Interior>(projection, accumulator, bounds, scale);
      else if (bounds.mma_rows == Rows) store_wide<StoreExtent::FullMma>(projection, accumulator, bounds, scale);
      else store_wide(projection, accumulator, bounds, scale);
      tc_fence_before();
      if constexpr (kPersistent) {
        epilogue_sync();
        if (threadIdx.x == 0) release_bank(consumed);
      }
      return;
    }

    // The mapped output stripe ends at the top of the launch's shared allocation.
    uint32_t shared_bytes;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(shared_bytes));
    storage += shared_bytes - kStoreBytes;

    auto* tile = reinterpret_cast<__nv_bfloat16*>(storage);
    const int store_extent = kFullStore ? Rows : bounds.mma_rows;

    for (int start = 0; start < store_extent; start += kStoreRows) {
      const int stripe_rows = min(kStoreRows, bounds.mma_rows - start);
      // Every writer waits for TMA to finish reading the previous stripe before reusing its shared storage.
      if (has_previous_tile || start != 0) {
        if (threadIdx.x == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        epilogue_sync();
      }

      if constexpr (kMatrixStore) write_matrices(tile, accumulator + start, stripe_rows, scale);
      else write_stripe(tile, accumulator + start, stripe_rows, scale);

      tc_fence_before();
      fence_async_smem();
      epilogue_sync();
      if (threadIdx.x == 0) {
        if (kPersistent && start + kStoreRows >= store_extent) release_bank(consumed);
        if constexpr (kMatrixStore)
          tma_store_3d(&output, smem_u32(tile), 0, bounds.row + start, bounds.channel / kPlaneChannels);
        else tma_store_2d(&output, smem_u32(tile), bounds.channel, bounds.row + start);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  }

  __device__ static void write_matrices(__nv_bfloat16* tile, uint32_t accumulator, int rows, float scale) {
    constexpr int kMatrix = 8;  // Rows and columns in a BF16 shared-memory matrix.
    constexpr int kHalves = 2;  // Two TMEM half-warps feed each matrix store loop.
    constexpr int kHalfWarp = kWarp / kHalves;
    const int warp_channel = threadIdx.x % kTmemLanes / kWarp * kWarp;
    const int group = threadIdx.x / kTmemLanes;
    const int lane = threadIdx.x % kWarp;
    const int row = lane % kMatrix + lane / kHalfWarp * kMatrix;
    const int channel = warp_channel % kPlaneChannels + lane / kMatrix % 2 * kMatrix;
    tile += warp_channel / kPlaneChannels * kStoreRows * kPlaneChannels;

    for (int token = group * kMatrixRows; token < rows; token += kReaderGroups * kMatrixRows) {
      float values[kHalves][kMatrix];
#pragma unroll
      for (int half = 0; half < kHalves; ++half) {
        const uint32_t address = accumulator + ((warp_channel + half * kHalfWarp) << 16) + token;
        auto& fragment = values[half];
        asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=f"(fragment[0]), "=f"(fragment[1]), "=f"(fragment[2]), "=f"(fragment[3]),
                       "=f"(fragment[4]), "=f"(fragment[5]), "=f"(fragment[6]), "=f"(fragment[7])
                     : "r"(address) : "memory");
      }
      tc_wait_ld();

#pragma unroll
      for (int half = 0; half < kHalves; ++half) {
        uint32_t pairs[kMatrix / 2];
#pragma unroll
        for (int i = 0; i < kMatrix / 2; ++i) {
          asm("{ .reg .b64 lanes, factors; .reg .f32 lo, hi;\n"
              "mov.b64 lanes, {%1, %2}; mov.b64 factors, {%3, %3};\n"
              "mul.rn.f32x2 lanes, lanes, factors; mov.b64 {lo, hi}, lanes;\n"
              "cvt.rn.bf16x2.f32 %0, hi, lo; }"
              : "=r"(pairs[i]) : "f"(values[half][2 * i]), "f"(values[half][2 * i + 1]), "f"(scale));
        }

        // Each 128-byte swizzle row permutes its eight 16-byte matrix columns by the low row bits.
        const int column = (channel + half * kHalfWarp) ^ (row % kMatrix * kMatrix);
        const uint32_t address = smem_u32(tile + (token + row) * kPlaneChannels + column);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};"
                     :: "r"(address), "r"(pairs[0]), "r"(pairs[1]), "r"(pairs[2]), "r"(pairs[3]) : "memory");
      }
    }
  }

  __device__ static void write_stripe(__nv_bfloat16* tile, uint32_t accumulator, int rows, float scale) {
    constexpr int kFullLoad = 32;  // Token columns in a full TMEM read.
    constexpr int kChunk = kStoreRows % kFullLoad == 0 ? kFullLoad : kFullLoad / 2;
    const int lane = threadIdx.x % kTmemLanes;
    const int group = threadIdx.x / kTmemLanes;
    const uint32_t lane_base = (lane / kWarp * kWarp) << 16;

    for (int token = group * kChunk; token < rows; token += kReaderGroups * kChunk) {
      uint32_t values[kChunk];
      const uint32_t address = accumulator + lane_base + token;
      if constexpr (kChunk == kFullLoad) tc_ld_x32(address, values);
      else tc_ld_x16(address, values);
      tc_wait_ld();

#pragma unroll
      for (int i = 0; i < kChunk; ++i)
        tile[(token + i) * kChannels + lane] = __float2bfloat16_rn(scale_product(__uint_as_float(values[i]), scale));
    }
  }

  template <StoreExtent Extent = StoreExtent::Partial>
  __device__ static void store_wide(const Projection& projection, uint32_t accumulator, OutputTile bounds,
                                    float scale) {
    constexpr int kChunk = 16;  // Token columns read together by each channel lane.
    const int lane = threadIdx.x % kTmemLanes;
    const int rows = Extent == StoreExtent::Partial ? bounds.mma_rows : Rows;
    const int group = threadIdx.x / kTmemLanes;
    const int col = bounds.channel + lane;
    const uint32_t lane_base = (lane / kWarp * kWarp) << 16;

    for (int offset = group * kChunk; offset < rows; offset += kReaderGroups * kChunk) {
      uint32_t values[kChunk];
      tc_ld_x16(accumulator + lane_base + offset, values);
      tc_wait_ld();
#pragma unroll
      for (int i = 0; i < kChunk; ++i) {
        const int token = bounds.row + offset + i;
        if (Extent == StoreExtent::Interior || (token < projection.rows && col < projection.channels))
          projection.output[static_cast<size_t>(token) * projection.channels + col] =
              __float2bfloat16_rn(scale_product(__uint_as_float(values[i]), scale));
      }
    }
  }

  template <StoreExtent Extent = StoreExtent::Partial>
  __device__ static void store_verify(const Projection& projection, uint32_t accumulator, OutputTile bounds,
                                      float scale) {
    // Each warp owns sixteen channels. Lane bit one selects the even or odd token in each register pair.
    constexpr int kChunk = 8;
    const int warp = kReaderGroups == 1 ? threadIdx.x / kWarp : threadIdx.x / kWarp % kWarpsPerGroup;
    const int group = kReaderGroups == 1 ? 0 : threadIdx.x / kTmemLanes;
    const int lane = threadIdx.x % kWarp;
    const int col = bounds.channel + warp * 16 + (lane % 2) * 8 + lane / 4;
    const uint32_t lane_base = (warp * kWarp) << 16;
    const int rows = Extent == StoreExtent::Interior ? Rows : bounds.mma_rows;

    for (int offset = group * kChunk; offset < rows; offset += kReaderGroups * kChunk) {
      uint32_t values[kChunk / 2];
      asm volatile("tcgen05.ld.sync.aligned.16x64b.x4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3])
                   : "r"(accumulator + lane_base + offset) : "memory");
      tc_wait_ld();

#pragma unroll
      for (int i = 0; i < kChunk / 2; ++i) {
        const int token = bounds.row + offset + (lane / 2) % 2 + 2 * i;
        if (Extent == StoreExtent::Interior || (token < projection.rows && col < projection.channels))
          projection.output[static_cast<size_t>(token) * projection.channels + col] =
              __float2bfloat16_rn(scale_product(__uint_as_float(values[i]), scale));
      }
    }
  }

  __device__ static void release_bank(uint64_t* consumed) {
    if constexpr (kIsPair) {
      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                   :: "r"(smem_u32(consumed) & kLeaderBarrierMask) : "memory");
    } else {
      mbar_arrive(consumed);
    }
  }

  __device__ static void wait(uint64_t* barrier, uint32_t phase) {
    if constexpr (kIsPair) {
      asm volatile("{ .reg .pred p; WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;"
                   " @!p bra WAIT_%=; }" :: "r"(smem_u32(barrier)), "r"(phase) : "memory");
    } else {
      mbar_wait(barrier, phase);
    }
  }

  __device__ static void epilogue_sync() {
    constexpr int kStoreBarrier = 1;
    asm volatile("bar.sync %0, %1;" :: "n"(kStoreBarrier), "n"(kStoreWarps * kWarp) : "memory");
  }

  __device__ static void synchronize() {
    if constexpr (kIsPair) {
      asm volatile("barrier.cluster.arrive.release; barrier.cluster.wait.acquire;" ::: "memory");
    } else {
      __syncthreads();
    }
  }

  __device__ static OutputTile output_tile(unsigned tile, unsigned channel_tiles, int rows,
                                         const ChannelPanels& panels) {
    if constexpr (!kPersistent) {
      // The grid puts channels on x unless the row count requires the longer x axis.
      const bool has_channel_x = channels_on_x(rows);
      const unsigned row = has_channel_x ? blockIdx.y : blockIdx.x;
      const unsigned channel = has_channel_x ? blockIdx.x : blockIdx.y;
      return {static_cast<int>(row * Rows), static_cast<int>(channel * kChannels), rows};
    }

    if constexpr (kIsPair) {
      // Within a row band, consecutive CTA pairs visit the same channels on adjacent token tiles.
      if (tile < panels.band_end) {
        const auto band = panels.tail_width.divmod(tile / ChannelPanels::kBandRows);
        const unsigned row = band.div * ChannelPanels::kBandRows + tile / kCtas % ChannelPanels::kBandRows;
        const unsigned channel = band.mod / kCtas * kCtas + tile % kCtas;
        return {static_cast<int>(row * Rows), static_cast<int>(channel * kChannels), rows};
      }

      if (tile < panels.tail_start) {
        const auto panel = panels.row_tiles.divmod(tile / ChannelPanels::kWidth);
        const unsigned channel = panel.div * ChannelPanels::kWidth + tile % ChannelPanels::kWidth;
        return {static_cast<int>(panel.mod * Rows), static_cast<int>(channel * kChannels), rows};
      }

      const auto tail = panels.tail_width.divmod(tile - panels.tail_start);
      return {static_cast<int>(tail.div * Rows), static_cast<int>((panels.tail_channel + tail.mod) * kChannels), rows};
    }
    return {static_cast<int>(tile / channel_tiles * Rows), static_cast<int>(tile % channel_tiles * kChannels), rows};
  }

  // Dequantization preserves FP32 subnormals before rounding to BF16.
  __device__ static float scale_product(float value, float factor) {
    float result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(value), "f"(factor));
    return result;
  }
};

template <int Rows, bool IsPair, TileBuffer Buffer>
__global__ void __launch_bounds__(ProjectionTile<Rows, IsPair, Buffer>::kThreads)
    projection_kernel(const __grid_constant__ CUtensorMap weight, const __grid_constant__ CUtensorMap input,
                      const __grid_constant__ CUtensorMap output, Projection projection, ChannelPanels panels) {
  ProjectionTile<Rows, IsPair, Buffer>::run(weight, input, output, projection, panels);
}

class Fp8Projection : private Fp8Tile {
 public:
  static at::Tensor run(const at::Tensor& x, const at::Tensor& w, const at::Tensor& x_scale,
                        const at::Tensor& w_scale) {
    TORCH_CHECK(x.is_cuda() && w.device() == x.device() && x_scale.device() == x.device() &&
                w_scale.device() == x.device(), "fp8_mm requires operands and scales on one CUDA device");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "fp8_mm expects x[M,K] and w[N,K]");
    TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn && w.scalar_type() == at::kFloat8_e4m3fn &&
                x.is_contiguous() && w.is_contiguous(), "fp8_mm requires contiguous E4M3FN operands");
    TORCH_CHECK(x_scale.scalar_type() == at::kFloat && w_scale.scalar_type() == at::kFloat &&
                x_scale.numel() == 1 && w_scale.numel() == 1, "fp8_mm requires scalar FP32 dequantization scales");
    TORCH_CHECK(x.size(0) > 0 && w.size(0) > 0 && x.size(1) > 0 && x.size(1) % kBlockK == 0,
                "fp8_mm requires positive dimensions and K divisible by ", kBlockK);

    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.const_data_ptr()) % kMapAlignment == 0 &&
                reinterpret_cast<uintptr_t>(w.const_data_ptr()) % kMapAlignment == 0,
                "fp8_mm requires 16-byte aligned operands");

    const c10::cuda::CUDAGuard guard(x.device());
    at::Tensor output = at::empty({x.size(0), w.size(0)}, x.options().dtype(at::kBFloat16));
    Projection projection{c10::checked_convert<int>(x.size(0), "M"), c10::checked_convert<int>(w.size(0), "N"),
                          c10::checked_convert<int>(x.size(1) / kBlockK, "K blocks"), graph_read_ptr<float>(x_scale),
                          graph_read_ptr<float>(w_scale), reinterpret_cast<__nv_bfloat16*>(output.mutable_data_ptr())};

    // The checkpoint input projections can store BF16 directly from the reader registers.
    if (x.size(1) == kHiddenChannels &&
        (projection.channels == kQkvChannels || projection.channels == kQkvzChannels)) {
      if (projection.rows == kMiddleRows) {
        launch<kMiddleRows>(x, w, projection);
        return output;
      }
      if (projection.rows == 2 * kIntermediateRows) {
        launch<kIntermediateRows, true, TileBuffer::DirectOutput>(x, w, projection);
        return output;
      }
      if (std::binary_search(std::begin(kDirectPrefillRows), std::end(kDirectPrefillRows), projection.rows)) {
        launch<kPrefillRows, true, TileBuffer::DirectOutput>(x, w, projection);
        return output;
      }
    }

    const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    using Pair = ProjectionTile<kPrefillRows, true>;
    const int pair_tiles = (projection.channels - 1) / Pair::kChannels + 1;
    const int narrow_tiles = ProjectionTile<kSmallRows>::channel_tiles(projection.channels);

    const bool fits_channel_wave = narrow_tiles <= sm_count;
    // Up to sixteen rows need at most two eight-row tiles per channel.
    if (projection.rows <= kShortRows) {
      if (projection.rows <= kSmallRows || narrow_tiles <= sm_count / 2)
        launch_verify<kSmallRows>(x, w, projection, fits_channel_wave);
      else launch_verify<kShortRows>(x, w, projection, fits_channel_wave);
      return output;
    }

    // A second narrow row group fits only when one channel grid occupies at most half the SMs.
    const int64_t row_groups = narrow_tiles > sm_count / 2 ? 1 : sm_count / narrow_tiles;
    const auto fits_narrow = [&](int tile_rows) { return projection.rows <= row_groups * tile_rows; };

    if (fits_narrow(kLargeRows)) {
      if (fits_narrow(kSmallRows)) launch_verify<kSmallRows>(x, w, projection, fits_channel_wave);
      else if (fits_narrow(kShortRows)) launch_verify<kShortRows>(x, w, projection, fits_channel_wave);
      else if (fits_channel_wave && fits_narrow(kThreeStripeRows))
        launch<kThreeStripeRows, false, TileBuffer::DeepOperands>(x, w, projection);
      else if (fits_narrow(kMediumRows)) launch_verify<kMediumRows>(x, w, projection, fits_channel_wave);
      else if (fits_channel_wave && fits_narrow(kCompactRows))
        launch<kCompactRows, false, TileBuffer::DeepOperands>(x, w, projection);
      else launch_verify<kLargeRows>(x, w, projection, fits_channel_wave);
      return output;
    }

    // Each pair covers adjacent channel tiles. Larger row tiles amortize setup when at least half a wave has work.
    const int half_wave_ctas = (sm_count - 1) / Pair::kCtas + 1;
    const int64_t full_verify_tiles = static_cast<int64_t>(projection.rows / kVerifyRows) * pair_tiles;
    const bool has_full_pairs = pair_tiles % Pair::kCtas == 0 && projection.has_output_map();

    // A padded follower or a strided store is worthwhile once a full wave of prefill tiles has work.
    const int64_t full_prefill_tiles = static_cast<int64_t>(projection.rows / kPrefillRows) * pair_tiles;
    const bool has_tail_wave = pair_tiles >= Pair::kCtas && full_prefill_tiles >= sm_count;
    const bool has_pair = projection.rows > kPrefillRows && full_verify_tiles >= half_wave_ctas &&
                          (has_full_pairs || has_tail_wave);

    const int verify_row_tiles = (projection.rows - 1) / kVerifyRows + 1;
    const int64_t verify_tiles = static_cast<int64_t>(verify_row_tiles) * pair_tiles;
    const bool fits_verify_wave = verify_tiles <= sm_count;
    const bool has_long_verify_wave = fits_channel_wave && !fits_narrow(kVerifyRows);

    if (has_long_verify_wave && projection.rows <= kLongVerifyRows) {
      launch<kLongVerifyRows, false, TileBuffer::DeepOperands>(x, w, projection);
    } else if (has_long_verify_wave && projection.rows <= kIntermediateRows &&
               narrow_tiles >= sm_count - sm_count / kWaveQuarters) {
      launch<kIntermediateRows, false, TileBuffer::DeepOperands>(x, w, projection);
    } else if (fits_channel_wave && fits_narrow(kVerifyRows)) {
      if (fits_narrow(kFiveStripeRows)) launch<kFiveStripeRows, false, TileBuffer::DeepOperands>(x, w, projection);
      else if (fits_narrow(kMiddleRows)) launch<kMiddleRows, false, TileBuffer::DeepOperands>(x, w, projection);
      else if (fits_narrow(kSevenStripeRows))
        launch<kSevenStripeRows, false, TileBuffer::DeepOperands>(x, w, projection);
      else launch<kVerifyRows, false, TileBuffer::DeepOperands>(x, w, projection);
    } else if (has_pair) {
      using Stream = ProjectionTile<kVerifyRows, false, TileBuffer::FullOutput>;
      // Both banks on each resident CTA can accept a tile before the MMA waits for a reader to release one.
      constexpr int kBanksPerSm = kTmemCapacity / Stream::kTmemColumns;
      const bool fits_accumulators = verify_tiles <= static_cast<int64_t>(sm_count) * kBanksPerSm;
      const bool has_stream_depth = projection.k_blocks <= kShallowBlocks ||
                                    (fits_accumulators && projection.k_blocks <= kBufferedBlocks);
      if (!fits_verify_wave && has_stream_depth && projection.has_output_map()) {
        const int resident_ctas = sm_count * (kBanksPerSm / Stream::kBanks);
        // Each compact CTA stages one complete output and exits after a single turn.
        const int64_t compact_wave_rows = static_cast<int64_t>(sm_count) * kCompactCtasPerSm / pair_tiles * kMiddleRows;
        const bool has_planes = projection.has_channel_planes();
        const bool has_matrix_ring = has_planes && projection.k_blocks <= kShallowStages;
        const int idle_ctas = resident_ctas % pair_tiles;
        const bool has_weight_wave = idle_ctas * kWeightWaveDivisor <= resident_ctas * projection.k_blocks;
        if (projection.k_blocks <= kShallowBlocks && has_weight_wave &&
            verify_tiles * projection.k_blocks >= static_cast<int64_t>(resident_ctas) * kWeightReuseBlocks)
          launch_mapped<kVerifyRows, false, TileBuffer::ResidentWeight>(x, w, projection, has_matrix_ring);
        else if (projection.rows <= compact_wave_rows)
          launch_mapped<kMiddleRows, false, TileBuffer::SingleOutput>(x, w, projection, has_planes);
        else launch<kVerifyRows, false, TileBuffer::FullOutput>(x, w, projection);
        return output;
      }

      // The shallowest strided reductions spread across independent CTAs once their tiles exceed the resident banks.
      if (!fits_verify_wave && has_stream_depth && (fits_accumulators || projection.k_blocks > kSingleCtaBlocks)) {
        launch<kVerifyRows, false, TileBuffer::DirectOutput>(x, w, projection);
        return output;
      }

      // The deeper strided reduction competes with a CTA pair once half a channel wave has work.
      if (!projection.has_output_map() && projection.k_blocks <= kDirectWeightBlocks &&
          (projection.k_blocks <= kSingleCtaBlocks || pair_tiles >= half_wave_ctas)) {
        const int resident_ctas = sm_count * (kBanksPerSm / Stream::kBanks);
        const int64_t strip_ctas = weight_strip_grid(verify_row_tiles, pair_tiles, resident_ctas);
        if (strip_ctas) {
          launch<kVerifyRows, false, TileBuffer::ResidentDirect>(x, w, projection, strip_ctas);
          return output;
        }
      }

      if (fits_verify_wave || projection.k_blocks <= kSingleCtaBlocks) {
        launch_wide<true>(x, w, projection, sm_count, pair_tiles);
        return output;
      }

      launch_prefill(x, w, projection, sm_count);
    } else launch_wide<false>(x, w, projection, sm_count, pair_tiles);

    return output;
  }

  static at::Tensor meta(const at::Tensor& x, const at::Tensor& w, const at::Tensor&, const at::Tensor&) {
    return at::empty_symint({x.sym_size(0), w.sym_size(0)}, x.options().dtype(at::kBFloat16));
  }

 private:
  static constexpr int kHiddenChannels = 5120;  // Input width of the checkpoint's attention and recurrent projections.
  static constexpr int kQkvChannels = 14336;   // Attention query, key and value channels.
  static constexpr int kQkvzChannels = 16384;  // Recurrent query, key, value and gate channels.
  static constexpr int kDirectPrefillRows[] = {768, 1024, 2048, 3328, 4096, 8192, 8512, 16384};  // Paired prefill stores.

  static int64_t weight_strip_grid(int row_tiles, int channel_tiles, int resident_ctas) {
    const int64_t tiles = static_cast<int64_t>(row_tiles) * channel_tiles;
    if (row_tiles < kWeightTurns || tiles < static_cast<int64_t>(resident_ctas) * kWeightTurns) return 0;

    // A complete channel group lets a CTA reuse its weight blocks on every row turn.
    int64_t groups = (row_tiles - 1) / kWeightTurns + 1;
    int64_t waves = (groups * channel_tiles - 1) / resident_ctas + 1;
    const int64_t previous_groups = (waves - 1) * resident_ctas / channel_tiles;

    // A longer strip can remove the last partial wave and shorten the critical path.
    if (previous_groups && ((row_tiles - 1) / previous_groups + 1) * (waves - 1) < kWeightTurns * waves) {
      groups = previous_groups;
      --waves;
    }

    const int64_t turns = (row_tiles - 1) / groups + 1;
    const int minimum_ctas = resident_ctas - resident_ctas / kWaveQuarters;
    return tiles >= minimum_ctas * waves * turns ? groups * channel_tiles : 0;
  }

  static void launch_prefill(const at::Tensor& x, const at::Tensor& w, const Projection& projection, int sm_count) {
    using Pair = ProjectionTile<kPrefillRows, true>;
    const int resident_ctas = sm_count - sm_count % Pair::kCtas;
    const int channel_ctas = Pair::channel_tiles(projection.channels);
    const auto grid_size = [&](int tile_rows) {
      const int64_t row_tiles = (projection.rows - 1) / tile_rows + 1;
      return row_tiles * channel_ctas;
    };
    const int64_t prefill_ctas = grid_size(kPrefillRows);
    const bool has_single_wave = prefill_ctas <= resident_ctas;

    // The final wave has fewer than one wave of spare CTAs for a shorter height.
    if (grid_size(kLongPrefillRows) - prefill_ctas < resident_ctas) {
      const int64_t waves = (prefill_ctas - 1) / resident_ctas + 1;
      const int64_t cta_capacity = waves * resident_ctas;
      if (grid_size(kVerifyRows) <= cta_capacity) return launch_pair<kVerifyRows>(x, w, projection, has_single_wave);
      if (grid_size(kLongVerifyRows) <= cta_capacity)
        return launch_pair<kLongVerifyRows>(x, w, projection, has_single_wave);
      if (grid_size(kIntermediateRows) <= cta_capacity)
        return launch_pair<kIntermediateRows>(x, w, projection, has_single_wave);
      if (grid_size(kLongPrefillRows) <= cta_capacity)
        return launch_pair<kLongPrefillRows>(x, w, projection, has_single_wave);
    }

    // A shallow strided store uses the shorter pair even when it needs an extra wave.
    if (projection.k_blocks <= Pair::kBanks * Pair::kStages && !projection.has_output_map())
      return launch_pair<kIntermediateRows>(x, w, projection, false);
    launch_pair<kPrefillRows>(x, w, projection, has_single_wave);
  }

  template <bool HasVerifyLimit>
  static void launch_wide(const at::Tensor& x, const at::Tensor& w, const Projection& projection,
                          int sm_count, int channel_tiles) {
    // A channel grid wider than half a wave has at most one resident row group.
    const int row_groups = channel_tiles > sm_count / 2 ? int(channel_tiles <= sm_count) : sm_count / channel_tiles;
    // A channel wave wider than the machine still needs at least one token tile.
    const int64_t groups = std::max(1, row_groups);
    if (projection.rows <= groups * kMiddleRows) launch_wide_tile<kMiddleRows>(x, w, projection, row_groups);
    else if (HasVerifyLimit || projection.rows <= groups * kVerifyRows)
      launch_wide_tile<kVerifyRows>(x, w, projection, row_groups);
    else if (projection.rows <= groups * kLongVerifyRows)
      launch_wide_tile<kLongVerifyRows>(x, w, projection, row_groups);
    else if (projection.rows <= groups * kIntermediateRows)
      launch_wide_tile<kIntermediateRows>(x, w, projection, row_groups);
    else if (projection.rows <= groups * kLongPrefillRows)
      launch_wide_tile<kLongPrefillRows>(x, w, projection, row_groups);
    else launch_wide_tile<kPrefillRows>(x, w, projection, row_groups);
  }

  template <int Rows>
  static void launch_wide_tile(const at::Tensor& x, const at::Tensor& w, const Projection& projection, int row_groups) {
    using Tile = ProjectionTile<Rows>;
    if (projection.has_channel_planes()) {
      if constexpr (Tile::kCompactStages >= kShallowStages) {
        if (projection.k_blocks <= Tile::kCompactStages) {
          launch<Rows, false, TileBuffer::SingleMatrix>(x, w, projection);
          return;
        }
      }

      // One wide CTA per SM can devote the entire operand ring to a single matrix tile.
      if (projection.rows <= static_cast<int64_t>(row_groups) * Rows) {
        using SinglePass = ProjectionTile<Rows, false, TileBuffer::SinglePassMatrix>;
        if (projection.k_blocks <= SinglePass::kStages)
          launch<Rows, false, TileBuffer::SinglePassMatrix>(x, w, projection);
        else launch<Rows, false, TileBuffer::DeepSingleMatrix>(x, w, projection);
        return;
      }
    }
    launch<Rows>(x, w, projection);
  }

  template <int Rows>
  static void launch_pair(const at::Tensor& x, const at::Tensor& w, const Projection& projection,
                          bool has_single_wave) {
    using Tile = ProjectionTile<Rows, true, TileBuffer::FullOutput>;
    using Stripe = ProjectionTile<Rows, true>;
    using DeepPair = ProjectionTile<kPrefillRows, true>;
    const bool has_planes = projection.has_channel_planes();
    constexpr bool kDeepMatrix = Tile::kReaderGroups > 1 && Tile::kStages >= DeepPair::kStages;

    // Two reader groups can drain a complete matrix tile when its operand ring still spans the deep pair's stages.
    constexpr int kMatrixBlocks = Tile::kStages + Tile::kStages / 2;
    const bool has_matrix = has_planes && (kDeepMatrix || projection.k_blocks <= kMatrixBlocks);
    if constexpr (Rows != kVerifyRows) {
      if (!has_matrix && (!projection.has_output_map() || projection.k_blocks > Tile::kBanks * Tile::kStages)) {
        if constexpr (!kDeepMatrix) {
          // A single reader group stages swizzled stripes for up to two and a half operand-ring turns.
          constexpr int kSingleReaderBlocks = 2 * Stripe::kStages + Stripe::kStages / 2;
          if (has_planes && (Stripe::kReaderGroups > 1 || projection.k_blocks <= kSingleReaderBlocks)) {
            if (has_single_wave) launch<Rows, true, TileBuffer::SingleMatrixStripe>(x, w, projection);
            else launch<Rows, true, TileBuffer::MatrixStripe>(x, w, projection);
            return;
          }
        }
        if (has_single_wave) launch<Rows, true, TileBuffer::SingleStripe>(x, w, projection);
        else launch<Rows, true>(x, w, projection);
        return;
      }

      // Each pair in a single wave drains one complete output tile and can retire with a single TMEM bank.
      if (has_single_wave) {
        using SinglePass = ProjectionTile<Rows, true, TileBuffer::SinglePassMatrix>;
        if constexpr (kDeepMatrix || kMatrixBlocks > SinglePass::kStages) {
          if (has_matrix && projection.k_blocks > SinglePass::kStages) {
            launch<Rows, true, TileBuffer::SingleMatrix>(x, w, projection);
            return;
          }
        }
        if (has_matrix) launch<Rows, true, TileBuffer::SinglePassMatrix>(x, w, projection);
        else launch<Rows, true, TileBuffer::SingleOutput>(x, w, projection);
        return;
      }
    }
    launch_mapped<Rows, true, TileBuffer::FullOutput>(x, w, projection, has_matrix);
  }

  template <int Rows, bool IsPair, TileBuffer Buffer>
  static void launch_mapped(const at::Tensor& x, const at::Tensor& w, const Projection& projection, bool has_matrix) {
    constexpr TileBuffer kPersistentMatrix = Buffer == TileBuffer::ResidentWeight ? TileBuffer::ResidentMatrix
                                                                                   : TileBuffer::MatrixOutput;
    constexpr TileBuffer kMatrix = Buffer == TileBuffer::SingleOutput ? TileBuffer::SingleMatrix : kPersistentMatrix;
    if (has_matrix) launch<Rows, IsPair, kMatrix>(x, w, projection);
    else launch<Rows, IsPair, Buffer>(x, w, projection);
  }

  template <int Rows>
  static void launch_verify(const at::Tensor& x, const at::Tensor& w, const Projection& projection,
                            bool has_deep_ring) {
    // Deep tiles use half the TMEM channel lanes and devote the SM operand buffer to one resident CTA.
    using SinglePass = ProjectionTile<Rows, false, TileBuffer::SinglePassOperands>;
    if (has_deep_ring && projection.k_blocks <= SinglePass::kStages)
      launch<Rows, false, TileBuffer::SinglePassOperands>(x, w, projection);
    else if (has_deep_ring) launch<Rows, false, TileBuffer::DeepOperands>(x, w, projection);
    else launch<Rows>(x, w, projection);
  }

  template <int Rows, bool IsPair = false, TileBuffer Buffer = TileBuffer::Standard>
  static void launch(const at::Tensor& x, const at::Tensor& w, const Projection& projection, int64_t strip_ctas = 0) {
    using Tile = ProjectionTile<Rows, IsPair, Buffer>;

    const auto kernel = projection_kernel<Rows, IsPair, Buffer>;
    static thread_local int device = -1;
    if (device != x.get_device()) {
      constexpr int kWeightBlocks = Buffer == TileBuffer::ResidentDirect ? kDirectWeightBlocks : kShallowBlocks;
      constexpr int kSharedBytes = Tile::shared_bytes(Tile::kStages, kWeightBlocks, true);
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
      device = x.get_device();
    }

    cudaLaunchAttribute attributes[2]{};
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    const int channel_tiles = Tile::channel_tiles(projection.channels);
    const unsigned row_tiles = (projection.rows - 1) / Rows + 1;
    const int64_t tiles = static_cast<int64_t>(channel_tiles) * row_tiles;
    const auto tile_count = c10::checked_convert<int>(tiles, "output tiles");
    if constexpr (Tile::kPersistent) {
      config.gridDim = dim3(tile_count);
    } else {
      // The checked tile count guarantees that at least one axis fits in the grid height.
      config.gridDim = Tile::channels_on_x(projection.rows) ? dim3(channel_tiles, row_tiles)
                                                             : dim3(row_tiles, channel_tiles);
    }
    config.blockDim = dim3(Tile::kThreads);
    const bool has_output_map = Tile::kMappedStore && projection.has_output_map();
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = attributes;
    config.numAttrs = 1;

    if constexpr (Buffer == TileBuffer::ResidentDirect) {
      config.gridDim.x = static_cast<unsigned>(strip_ctas);
    } else if constexpr (Tile::kPersistent) {
      const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
      const int resident_ctas = Tile::kIsPair ? sm_count - sm_count % Tile::kCtas
                                              : sm_count * (kTmemCapacity / (Tile::kBanks * Tile::kTmemColumns));
      config.gridDim.x = std::min(config.gridDim.x, static_cast<unsigned>(resident_ctas));
      // With complete channel waves each CTA revisits the same weight while advancing through token rows.
      if constexpr (Tile::kRetainsWeight) config.gridDim.x -= config.gridDim.x % channel_tiles;
    }
    if constexpr (Tile::kIsPair) {
      attributes[1].id = cudaLaunchAttributeClusterDimension;
      attributes[1].val.clusterDim = {Tile::kCtas, 1, 1};
      config.numAttrs = 2;
    }

    // Only a short reduction can visit additional operand slots on later persistent turns.
    const bool needs_turn_count = Tile::kPersistent && projection.k_blocks < Tile::kStages;
    const int64_t turns = needs_turn_count ? (tiles - 1) / config.gridDim.x + 1 : 1;
    const int stages = static_cast<int>(std::min<int64_t>(turns * projection.k_blocks, Tile::kStages));
    config.dynamicSmemBytes = Tile::shared_bytes(stages, projection.k_blocks, has_output_map);

    const CUtensorMap weight = operand_map(w, projection.channels, projection.k_blocks, Tile::kChannels);
    const CUtensorMap input = operand_map(x, projection.rows, projection.k_blocks, Tile::kInputRows);
    CUtensorMap output = weight;
    if constexpr (Tile::kMatrixStore) {
      const cuuint64_t dimensions[] = {kPlaneChannels, static_cast<cuuint64_t>(projection.rows),
                                       static_cast<cuuint64_t>(projection.channels / kPlaneChannels)};
      const cuuint64_t strides[] = {static_cast<cuuint64_t>(projection.channels) * sizeof(__nv_bfloat16),
                                    kPlaneChannels * sizeof(__nv_bfloat16)};
      const cuuint32_t box[] = {kPlaneChannels, Tile::kStoreRows, Tile::kChannels / kPlaneChannels};
      output = encode(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, projection.output, dimensions, strides, box,
                      CU_TENSOR_MAP_SWIZZLE_128B);
    } else if (has_output_map) {
      const cuuint64_t dimensions[] = {static_cast<cuuint64_t>(projection.channels),
                                       static_cast<cuuint64_t>(projection.rows)};
      const cuuint64_t strides[] = {dimensions[0] * sizeof(__nv_bfloat16)};
      const cuuint32_t box[] = {Tile::kChannels, Tile::kStoreRows};
      output = encode(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, projection.output, dimensions, strides, box,
                      CU_TENSOR_MAP_SWIZZLE_NONE);
    }

    ChannelPanels panels{};
    if constexpr (Tile::kIsPair && Tile::kPersistent) {
      bool has_panels = channel_tiles >= config.gridDim.x / Tile::kCtas;
      if constexpr (Tile::kFullStore) {
        // Traverse channels first when the input and one complete output panel exceed L2 capacity.
        const size_t panel_bytes = static_cast<size_t>(projection.rows) * ChannelPanels::kWidth * Tile::kChannels *
                                   sizeof(__nv_bfloat16);
        const size_t cache_bytes = at::cuda::getCurrentDeviceProperties()->l2CacheSize;
        has_panels = has_panels && x.nbytes() + panel_bytes <= cache_bytes;
      }
      const unsigned tail_channel = has_panels ? (channel_tiles - 1) / ChannelPanels::kWidth * ChannelPanels::kWidth : 0;
      // A complete band that fits the resident grid reuses each weight pair across adjacent row tiles.
      const unsigned band_tiles = channel_tiles * ChannelPanels::kBandRows;
      const unsigned band_end = band_tiles <= config.gridDim.x ? row_tiles / ChannelPanels::kBandRows * band_tiles : 0;
      const unsigned tail_width = channel_tiles - tail_channel;
      const ChannelPanels::Divider width = tail_width == ChannelPanels::kWidth
                                               ? ChannelPanels::Divider(ChannelPanels::kWidth)
                                               : ChannelPanels::Divider(tail_width);
      panels = {tail_channel, tail_channel * row_tiles, row_tiles, width, band_end};
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, weight, input, output, projection, panels));
  }

  static CUtensorMap operand_map(const at::Tensor& operand, cuuint64_t rows, cuuint64_t blocks, cuuint32_t tile_rows) {
    // Each operand row contains one swizzled atom per reduction block.
    const cuuint64_t dimensions[] = {kBlockK, rows, blocks};
    const cuuint64_t strides[] = {blocks * kBlockK, kBlockK};
    const cuuint32_t box[] = {kBlockK, tile_rows, 1};
    return encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, const_cast<void*>(graph_read_ptr<void>(operand)), dimensions, strides,
                  box, CU_TENSOR_MAP_SWIZZLE_128B);
  }

  template <typename T>
  static const T* graph_read_ptr(const at::Tensor& tensor) {
    auto& storage = *tensor.storage().unsafeGetStorageImpl();
    if (storage.has_materializer()) prepare_graph_storage(tensor, storage);
    return static_cast<const T*>(tensor.const_data_ptr());
  }

  static void prepare_graph_storage(const at::Tensor& tensor, auto& storage) {
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::Active) return;

    if constexpr (requires { storage.throw_on_mutable_data_ptr(); }) {
      if (storage.throw_on_mutable_data_ptr()) return;
    } else if (c10::impl::cow::is_cow_data_ptr(storage.data_ptr())) {
      // Storage without a mutability query can detach a shared COW allocation without requesting write access.
      c10::impl::cow::materialize_cow(&storage);
      storage.clear_materializer();
      return;
    }
    tensor.mutable_data_ptr();
  }

  template <size_t Rank>
  static CUtensorMap encode(CUtensorMapDataType type, void* data, const cuuint64_t (&dimensions)[Rank],
                            const cuuint64_t* strides, const cuuint32_t* box, CUtensorMapSwizzle swizzle) {
    const cuuint32_t steps[] = {1, 1, 1};
    CUtensorMap map;
    const CUresult result =
        encode_tiled()(&map, type, Rank, data, dimensions, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                       swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(result == CUDA_SUCCESS, "fp8_mm could not encode the operand tensor map: ", static_cast<int>(result));
    return map;
  }
};

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("fp8_mm(Tensor x, Tensor w, Tensor x_scale, Tensor w_scale) -> Tensor");
}
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("fp8_mm", &Fp8Projection::run);
}
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, Meta, m) {
  m.impl("fp8_mm", &Fp8Projection::meta);
}

}  // namespace
