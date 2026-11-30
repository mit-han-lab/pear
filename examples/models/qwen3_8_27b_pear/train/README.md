# Robot-Use RL with Qwen3.8-27B

Three stages of RL in simulation teach [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) to use robots. Each
stage is one recipe:

| Stage | Recipe | Trains on | Starts from |
| --- | --- | --- | --- |
| 1 | `run_stage1.sh` | LIBERO-Goal, -Spatial and -Object | The base model |
| 2 | `run_stage2.sh` | All four LIBERO suites | A checkpoint of stage 1 |
| 3 | `run_stage3.sh` | LIBERO and RoboDojo's general_pickup and align_blocks | A checkpoint of stage 2 |

## Hardware

Our runs use 32 nodes:

| GPUs per node | `GPU` | Stages 1 and 2 | Stage 3 |
| --- | --- | --- | --- |
| 8 H100 | `h100` | 8 trainer, 24 rollout | 8 trainer, 16 rollout, 8 RoboDojo |
| 4 GB300 | `gb300` | 8 trainer, 24 rollout | 8 trainer, 18 rollout, 6 RoboDojo |

## Train

Run a recipe on the head of a Ray cluster: [Quick Start](../../../../docs/getting_started/quickstart.md) shows how to
start one. Each stage starts from a model directory exported from a checkpoint of the stage before:

```bash
export WORK_DIR=<work dir> RAY_ADDRESS=<head ip>:6379
export GPU=h100    # H100 and H200. On GB300: GPU=gb300

TRAINER_NNODES=8 ROLLOUT_NNODES=24 RUN=<run 1> bash examples/models/qwen3_8_27b_pear/train/run_stage1.sh
bash scripts/export_checkpoint.sh <run 1>/ckpt/global_step_<step> <model 1>

TRAINER_NNODES=8 ROLLOUT_NNODES=24 MODEL=<model 1> RUN=<run 2> bash examples/models/qwen3_8_27b_pear/train/run_stage2.sh
bash scripts/export_checkpoint.sh <run 2>/ckpt/global_step_<step> <model 2>

# stage 3 on H100: the table below has its sizes on GB300
TRAINER_NNODES=8 ROLLOUT_NNODES=16 SIM_NNODES=8 \
  MODEL=<model 2> RUN=<run 3> bash examples/models/qwen3_8_27b_pear/train/run_stage3.sh
```

Stage 3 on each GPU:

| GPUs per node | `TRAINER_NNODES` | `ROLLOUT_NNODES` | `SIM_NNODES` | `ROBODOJO_APPS_PER_GPU` |
| --- | --- | --- | --- | --- |
| 8 H100 | 8 | 16 | 8 | 8, the default |
| 4 GB300 | 8 | 18 | 6 | 24 |

The Apps cap RoboDojo's sessions in flight. These sizes give RoboDojo half of a run's sessions: `SIM_NNODES` x GPUs
per node x `ROBODOJO_APPS_PER_GPU` Apps for `ROLLOUT_NNODES` x 2 x `SESSIONS_PER_REPLICA` sessions.

## Variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU` | Required | `h100` for H100 and H200, `gb300` for GB300 |
| `TRAINER_NNODES` | Required | The nodes started as `trainer` |
| `ROLLOUT_NNODES` | Required | The nodes started as `rollout` |
| `SIM_NNODES` | Required in stage 3 | The RoboDojo simulator nodes |
| `ROBODOJO_APPS_PER_GPU` | 8 | The Apps on a simulator GPU, an episode each |
| `SESSIONS_PER_REPLICA` | 64 in stage 1, 32 after | The sessions a vLLM replica keeps generating |
| `MODEL` | The base model in stage 1, required after | The model directory to start from |
| `RUN` | Required | The run directory. An existing one resumes from its last checkpoint |
| `STEPS` | 1000 | The most steps a run takes. A run goes on until you stop it |
| `BATCH`, `N` | 128, 8 | The groups per step and the rollouts per group |
| `MAX_RESPONSE` | 160000 in stage 1, 256000 after | The response tokens of an episode |
| `SPECULATIVE_TOKENS` | 3 | The tokens the model's MTP layer, frozen, proposes per step: speculative decoding in the vLLM replicas; 0 turns it off |
| `DRAFT_MODEL` | `$WORK_DIR/models/Qwen3.8-27B` | The directory of the MTP layer's weights: the base model's in every stage, as a model exported from a checkpoint has none |

Extra arguments are Hydra overrides.

## Evaluate

[Evaluation](../../../eval/README.md) has one recipe per benchmark, for a model directory exported from a checkpoint.

## Tinker

The same stage scripts accept `BACKEND=tinker`; `BACKEND=verl` remains the default. Task files, repetitions,
simulator configs, budgets and training settings come from the existing recipe. Tinker supplies sampling and LoRA
updates; the coordinator needs CPUs only. Local full-model checkpoints cannot be loaded into Tinker.

Tinker uses native [StableReinforce](https://tinker-docs.thinkingmachines.ai/tinker/losses/stable-reinforce/)
with full-length sampling calls and service-recorded stability information. PEAR's rewards, group-standardized
advantages, filtering, token masking, batch-wide normalization and update schedule are retained; the additional
sampler KL penalty is disabled. StableReinforce is a different loss implementation from PEAR's explicit score
correction, so this does not guarantee identical updates or learning results.

For explicit-loss comparisons, set `tinker.objective=pear`. This path exports sampler head probabilities;
top-32 currently limits each request to 31 generated tokens. Full-length reference sampling requires explicitly
setting `actor_rollout_ref.rollout.topk_log_probs` to at most 20, changing the correction's head width.

Install the optional coordinator environment and authenticate:

```bash
WORK_DIR=<work dir> bash scripts/install.sh tinker
<work dir>/envs/tinker/bin/tinker auth login
```

Install the simulators with the existing installer targets. Start the existing Ray launcher on the head and workers,
setting `NUM_CPUS` to the allocation each process actually owns:

```bash
export WORK_DIR=<work dir>
NUM_CPUS=2 bash scripts/start_ray_node.sh cpu
# On a LIBERO worker:
NUM_CPUS=8 bash scripts/start_ray_node.sh libero <head ip>:6379
# On an already prepared Isaac machine; use robodojo or robolab:
RAY_ENV=$WORK_DIR/envs/tinker bash scripts/start_ray_node.sh robodojo <head ip>:6379
```

Ray and Python versions must match across nodes. The simulator installation and GPU requirements stay the same.
On Isaac machines, `SIM_LIBERO_CPUS` can advertise an explicit spare CPU budget for LIBERO. Set
`ROBODOJO_SERVER_N` or `ROBOLAB_SERVER_N` to the simulator GPUs used by the run; alternatively set `SIM_NNODES` and
`SIM_GPUS_PER_NODE`. These counts do not depend on model GPUs. `tinker.max_sessions` controls concurrent episodes
(default 64); an eight-trajectory group can use fewer than eight simulator sessions.

Select the backend on the ordinary recipe invocation:

```bash
export WORK_DIR=<work dir> BACKEND=tinker RAY_ADDRESS=<head ip>:6379
RUN=<run 1> bash examples/models/qwen3_8_27b_pear/train/run_stage1.sh
MODEL=<run 1>/ckpt RUN=<run 2> bash examples/models/qwen3_8_27b_pear/train/run_stage2.sh
ROBODOJO_SERVER_N=1 MODEL=<run 2>/ckpt RUN=<run 3> \
  bash examples/models/qwen3_8_27b_pear/train/run_stage3.sh
```

Reuse `RUN` to resume model, optimizer and task order; increase `STEPS` to continue a finished run. Pending native
rollouts are resampled because their stability records belong to the previous service session.
Use a new `RUN` and `MODEL=<previous run>/ckpt` to initialize the next stage with a fresh optimizer. `MODEL` also
accepts a persistent Tinker training checkpoint path. `tinker.rank` selects the LoRA rank (default 32) and must match
loaded checkpoints. Ordinary configuration overrides still use the shared PEAR keys, including
`actor_rollout_ref.actor.optim.lr`.

All five robotic evaluation scripts accept the same backend selection and write the usual `val_dumps` records:

```bash
BACKEND=tinker MODEL=<run>/ckpt EVAL_STEP=<step> RUN=<evaluation dir> bash examples/eval/eval_libero.sh
```

For base-model evaluation, use `MODEL=Qwen/Qwen3.8-27B`. Evaluation does not request training head probabilities.

Export through the existing command to use the trained model with PEAR's local deployment or verl evaluation:

```bash
WORK_DIR=<work dir> bash scripts/export_checkpoint.sh <run>/ckpt <model directory>
```

This downloads Tinker's external weights and uses Cookbook to merge them into the run's pinned Hugging Face base
model, one shard at a time on CPU. Allow disk space for both the base model and merged output; the output directory
must not already exist. Set `EXPORT_FORMAT=adapter` for a portable PEFT adapter instead. A direct `tinker://.../weights/...`
or `tinker://.../external_weights/...` path also works with `RUN_CONFIG=<run>/training.yaml`. Use the exported model
directory as `MODEL` for the existing verl evaluation or deployment scripts; Tinker resume still uses its service checkpoint.
