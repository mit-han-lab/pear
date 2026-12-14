# Deploying Qwen4-35B-A3B

`run_server.sh` serves Qwen4-35B-A3B, as ModelOpt's NVFP4 checkpoint
[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), with vLLM on one GPU. Every
verify step of its DFlash2 draft
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), the draft's next proposal
included, runs as one decode megakernel launch.

## Hardware

| GPU | `GPU` | KV cache | Window |
| --- | --- | --- | --- |
| GB300 | `gb300` | bf16 or FP8 | 1,046,528 tokens (~1M) |
| RTX PRO 6000 | `rtxpro6000` | bf16 or FP8 | 1,046,528 tokens (~1M) |
| DGX Spark | `dgx_spark` | bf16 or FP8 | 523,264 tokens (bf16); up to 1,046,528 with FP8 |
| RTX 5090 | `rtx5090` | FP8 | 262,144 tokens (256K) |

The model is served with a DFlash2 draft of it. On the RTX 5090, the PLE table, the embedding table and the vision
encoder live in pinned host memory. On DGX Spark with an FP8 KV cache, pass
`engine.kv_cache_dtype=fp8_e4m3 engine.max_model_len=1046528` to open the full ~1M window.

## Serve

On the machine of the GPU:

```bash
export WORK_DIR=<work dir>
bash scripts/install.sh qwen4_server

export GPU=gb300 MODEL=<model dir> DRAFT=<draft dir> RUN=<run dir>   # or GPU=rtxpro6000, dgx_spark, rtx5090
bash examples/models/qwen4_35b_a3b/deploy/run_server.sh              # [engine.kv_cache_dtype=bfloat16|fp8_e4m3]
```

`MODEL` and `DRAFT` are the directories the two checkpoints were downloaded to. The server answers at
`http://<host>:8000/v1` under the name `qwen4_35b_a3b`.

The first start on a machine builds the megakernel's library of its GPU and KV cache dtype with CUDA's `nvcc`, under
torch's extensions directory (`TORCH_EXTENSIONS_DIR`), and later starts load it from there. A machine without
`nvcc` serves from copies of those libraries instead: `PEAR_QWEN4_MEGAKERNEL_LIB_DIR` names their directory, and
the server refuses a library that was built for another architecture or with another build's flags.

## Variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU` | Required | `gb300`, `rtxpro6000`, `dgx_spark` or `rtx5090` |
| `MODEL` | Required | The directory of the NVFP4 checkpoint |
| `DRAFT` | Required | The directory of the model's DFlash2 draft |
| `RUN` | Required | The run directory |
| `PORT` | 8000 | The server's port |
| `NAME` | `qwen4_35b_a3b` | The model's name in the API |
| `PEAR_QWEN4_MEGAKERNEL_LIB_DIR` | None | A directory of megakernel libraries (`pear_q4_*.so`) built beforehand |

Extra arguments are Hydra overrides. With
`kernels=pear.models.qwen4_moe.deploy.vllm_kernels.Qwen4MoeVllmKernels`, vLLM's own kernels decode instead of the
megakernel.
