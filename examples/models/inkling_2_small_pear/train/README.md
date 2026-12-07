# Robot-Use RL with Inkling 2 Small on Tinker

[Tinker](https://tinker-docs.thinkingmachines.ai) serves and trains Inkling 2 Small: a run needs no GPU. Its driver plays the
episodes in PEAR's simulators on a Ray cluster of CPU machines, samples the model's answers from Tinker and sends it
the updates.

| Recipe | Does |
| --- | --- |
| `train/run_stage1.sh` | Stage 1: RL on LIBERO-Goal, -Spatial and -Object from the base model |
| [`examples/eval/tinker/eval_libero.sh`](../../../eval/tinker/eval_libero.sh) with `MODEL_FILE` of `inkling_2_small.sh` | Evaluates the base model or a checkpoint on LIBERO |

## How it differs from the Qwen3.8-27B recipes

| | Qwen3.8-27B | Inkling 2 Small on Tinker |
| --- | --- | --- |
| Rollout and update | Fully asynchronous, partial rollout on the newest weights | Fully asynchronous, every turn of a group on the weights it was issued on |
| Trained weights | All of the model's | A LoRA adapter |
| Policy loss | REINFORCE with score centering on the sampler's top-32 heads | Tinker's `stable_reinforce` on each turn's sampled sequence, no KL term |
| Episode length | Up to 256K tokens | Up to the model's training context on Tinker |

The conversation, the reward, GRPO and the group filter are the same.

## Install

On a CPU machine, into a work directory every machine sees:

```bash
export WORK_DIR=<work dir>
bash scripts/install.sh tinker   # the driver's and the machines' environment
bash scripts/install.sh libero   # the LIBERO simulator environment
```

Log in to Tinker once on the machine of the driver, or set `TINKER_API_KEY`:

```bash
$WORK_DIR/envs/tinker/bin/tinker auth login
```

## Run

Start Ray on every machine, the head first:

```bash
bash scripts/start_ray_node.sh cpu                   # the first machine: the Ray head
bash scripts/start_ray_node.sh cpu <head ip>:6379    # the other machines
```

On the head, evaluate the base model, then train:

```bash
export WORK_DIR=<work dir> RAY_ADDRESS=<head ip>:6379
export MODEL_FILE=$PWD/examples/models/inkling_2_small_pear/inkling_2_small.sh   # the evaluation's model

EVAL_STEP=0 RUN=$WORK_DIR/runs/eval bash examples/eval/tinker/eval_libero.sh

RUN=$WORK_DIR/runs/stage1 bash examples/models/inkling_2_small_pear/train/run_stage1.sh
```

A training started again on the same `RUN` resumes from its own last checkpoint.

A run directory holds:

| Path | Holds |
| --- | --- |
| `train.log` | The driver's log, a training's or an evaluation's, appended to by every start |
| `metrics.jsonl` | A training's metrics, a line per step |
| `ckpt/` | A training's checkpoints: `state.json` is the one it resumes from, `kept.jsonl` lists the ones that stay |
| `val_dumps/` | An evaluation's records and summary: `eval_<EVAL_STEP>.jsonl`, `eval_<EVAL_STEP>_summary.json` |
| `sim/` | The simulators' logs |
| `hydra/` | The composed config and the overrides of every start |

To evaluate a checkpoint that stays, give its `sampler_path` in `ckpt/kept.jsonl` as `CHECKPOINT`, and its `step` as
`EVAL_STEP`:

```bash
MODEL_FILE=$PWD/examples/models/inkling_2_small_pear/inkling_2_small.sh \
  EVAL_STEP=<step> CHECKPOINT=<sampler_path> RUN=$WORK_DIR/runs/eval bash examples/eval/tinker/eval_libero.sh
```

### How a training runs

- Sampling never waits for an update: `SESSIONS / N` groups sample at once, and a group that ends frees its slot for
  the next episode. Each update trains on the first `BATCH` groups with signal and publishes its weights to the
  `SAMPLING_CLIENTS` sampling workers.
- Every turn of a group samples on the weights it was issued on. A group more than `MAX_STALENESS` updates behind
  starts over on the newest weights if under way, and is dropped if finished.
- The sampling runs in the training's session, since the loss reads each turn's sequence as the service recorded it.
  A group whose oldest turn is older than `algorithm.max_sample_age_s` (20 hours) is dropped before an update, and a
  run without an update for `trainer.max_update_interval_s` (48 hours) ends.
- A training started again on the same `RUN` resumes from its last checkpoint, in a new session, and samples anew the
  groups that were under way or waiting for an update.
- Besides two rolling checkpoints to resume from, a training keeps one every `KEEP_EARLY_EVERY` steps up to
  `KEEP_EARLY_UNTIL`, then every `KEEP_EVERY`, each with its weights saved for sampling.

### Rate limits and other models

Inkling 2 Small is paid only: the service lists no free ID of it. Its defaults are the ones its runs trained with (64
groups of 8 an update, 768 sessions, LoRA rank 16, learning rate 3e-5, token-mean loss aggregation).
`thinkingmachines/Inkling-2-Small:peft:262144` takes episodes of up to 256K tokens. Inkling 2 Mini has recipes of its
own ([`inkling_2_mini_pear`](../../inkling_2_mini_pear/train/README.md)).

## Variables

Of every recipe:

| Variable | Default | Meaning |
| --- | --- | --- |
| `TINKER_MODEL` | `thinkingmachines/Inkling-2-Small` | The model's Tinker ID: 64K or 256K, both paid |
| `EFFORT` | 0.9 | The model's thinking effort, from 0 up to but excluding 1 |
| `RUN` | Required | The run directory. An existing training resumes from its last checkpoint |
| `N` | 8 in training, 1 in evaluation | The rollouts per episode |
| `SESSIONS` | 768 in training, 256 in evaluation | The trajectories that run at once, each holding a session of the service |
| `SAMPLING_CLIENTS` | 32 in training, 1 in evaluation | The sampling worker processes, in the run's session; 1: the run's own process samples |
| `MAX_PROMPT` | 4096 | The tokens of an episode's initial prompt; the rest of the model's context is its response |
| `MAX_RESPONSE` | The model's context minus `MAX_PROMPT` | The response tokens of an episode |
| `LIBERO_SERVERS_PER_NODE` | 32 | A CPU machine's simulator servers (`scripts/start_ray_node.sh`) |
| `NUM_CPUS` | The machine's CPUs (`nproc`) | The CPU slots a CPU machine offers Ray (`scripts/start_ray_node.sh`); its simulator servers take one each |

Sizing: one CPU machine of 144 CPUs and about 950 GB of RAM ran a training's `SESSIONS=768` and
`SAMPLING_CLIENTS=32` with 128 LIBERO servers (`LIBERO_SERVERS_PER_NODE=128`), each simulator process started anew
past `PEAR_SIM_MAX_PROCESS_RSS_GB=3.5` GB, so the simulators stay within about 450 GB (128 x 3.5). A smaller machine
takes proportionally fewer servers and sessions.

Of the training recipes:

| Variable | Default | Meaning |
| --- | --- | --- |
| `EPISODES` | `libero_gso_all.json` | The episode files, comma-separated; a file listed k times weighs k |
| `BATCH` | 64 | The groups with signal per update |
| `STEPS` | 1000 | The most steps a training takes. A run goes on until you stop it |
| `LEARNING_RATE` | 3e-5 | The adapter's learning rate |
| `LORA_RANK` | 16 | The adapter's rank |
| `SUITE_WEIGHTS` | Empty: every episode once | By data source, how many times an episode counts in the draw (0: never; a source not named: 1), as `{libero_spatial: 0}`. An episode's data source is its value of the argument its file's `data_source` key names: the suite in LIBERO's files |
| `KEEP_EVERY` | 10 | A checkpoint that stays every that many steps, after `KEEP_EARLY_UNTIL`; 0: none |
| `KEEP_EARLY_EVERY`, `KEEP_EARLY_UNTIL` | 5, 10 | A checkpoint that stays every that many steps, up to that step |
| `MAX_STALENESS` | 2 | The updates a group may train after the one it was issued on |
| `PEAR_SIM_MAX_PROCESS_RSS_GB` | 3.5 | A LIBERO simulator process past this many GB resident is started anew |

Of the evaluation recipes:

| Variable | Default | Meaning |
| --- | --- | --- |
| `EVAL_STEP` | Required | An integer that names the results, such as the checkpoint's step |
| `CHECKPOINT` | Empty: the base model | The Tinker path of the weights to evaluate: a `sampler_path` of `RUN/ckpt/kept.jsonl` |
| `EPISODES` | `libero_all.json` | The episode files, comma-separated |

Extra arguments are Hydra overrides.
