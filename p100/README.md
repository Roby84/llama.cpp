# llama.cpp for Tesla P100 (sm_60)

This is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for the NVIDIA Tesla P100 (GP100, compute capability 6.0). The work lives on the `p100` branch. It stays close to upstream: a few small CUDA patches that only change behaviour on cc 6.0, rebased often.

If you run P100s and this helps you, a star helps other P100 owners find it.

## What is different from upstream

- **fp16 matrix-vector path for batch 1..8** (`mmvq-gp100.cu`). sm_60 has no `__dp4a`, so upstream's int8 MMVQ emulates the dot product and uses only 40-49% of the HBM2 bandwidth. This path doubles token generation on dense models. Kernel by [qr0n](https://github.com/qr0n/p100-llama-cpp), ported onto the current `fusion.cu` layout.
- **Pascal MMVQ parameters and Q4_K block sums from q8_1.** This helps weights that do not take the fp16 path, mainly MoE experts (`MUL_MAT_ID`). Patches by qr0n.
- **Internal AllReduce on Pascal and for N GPUs.** A `clock64()` backoff replaces `__nanosleep`, host-to-device copies run on their own stream, and the reduction works for more than two devices. This makes `-sm tensor` work on 3 and 4 P100s. Patches by qr0n, merged onto the HIP-enabled `allreduce.cu`.
- **MMQ for strided K-quant src0.** This is a fix for [ggml-org/llama.cpp#33196](https://github.com/ggml-org/llama.cpp/issues/33196), where `GGML_ASSERT(convert_func != nullptr)` fires on sm_60.
- **`p100/bench.sh`**, a speed and perplexity benchmark on 1, 2 and 4 cards.

Correctness: perplexity is unchanged within noise. For example, Llama 3.1 8B Q4_K_M at `-ub 1` gives 7.086 with the new path and 7.096 without it. `test-backend-ops` passes for `MUL_MAT` (2815/2815) and `MUL_MAT_ID` (1097/1097).

## Build

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Results

Test machine:
- ASUS Z9PE-D8 WS with 2x Xeon E5-2697 v2 (no AVX2) and 125 GiB RAM.
- 4x Tesla P100 PCIe 16 GB, at a 180 W power limit.
- GPUs 0 and 1 are on socket 0, GPUs 2 and 3 on socket 1.
- No P2P and no NCCL.

Each figure is a single run. Expect some noise.

### llama-bench, token generation (tg128, t/s)

| model | split | upstream b12853 | this fork |
|---|---|---|---|
| Llama 3.1 8B Q4_K_M | 1 GPU | 41.8 | **79.8** |
| Qwen3.8-27B UD-Q5_K_M | 2 GPU layer | 11.9 | **20.6** |
| Qwen3.8-27B UD-Q5_K_M | 2 GPU tensor | 18.9 | **29.9** |
| Qwen3.8-27B UD-Q5_K_M | 3 GPU tensor | 17.1 | **23.2** |
| Qwen3.8-27B UD-Q5_K_M | 4 GPU layer | 11.3 | **20.2** |
| Qwen3.8-27B UD-Q5_K_M | 4 GPU tensor | crash (see below) | **17.2** |
| HIDra-30B-A3B Q5_K_M (Qwen3-30B-A3B MoE) | 2 GPU layer | 62.7 | **77.7** |
| HIDra-30B-A3B Q5_K_M (Qwen3-30B-A3B MoE) | 4 GPU layer | 60.4 | **75.6** |

Prompt processing is unchanged, apart from tensor split with the AllReduce: the 27B on 3 GPUs goes from pp512 287 to 359.

On upstream, `-sm tensor` on all 4 P100s made every card drop off the bus (Xid 79, then "GPU Reset Required"). This happened twice, within a minute of starting. All 2-card and 3-card combinations worked. With the fork's AllReduce, 4-card tensor split runs fine: perplexity completes, with at most 193 W per card.

### llama-server configurations per model

These are measured in `llama-server`. "gen" is generation speed, and "prompt" is prefill speed on a 3.5k-token prompt.

| model | command line (besides `-m`) | gen t/s | prompt t/s |
|---|---|---|---|
| Qwen3.8-27B UD-Q5_K_M | `-ngl 99 -sm tensor -b 2048 -ub 2048` on 2 GPUs | 29.5 | 388 |
| same + built-in MTP head | `--spec-type draft-mtp --spec-draft-n-max 3` | **50-55** | |
| Qwen3-30B-A3B Q4_K_M | `-ngl 99 -sm layer -b 2048 -ub 2048` on 2 GPUs | 80.6 | 814 |
| Qwen3.8-Flash-Next Q4_K_M (177B MoE, about 112 GB) | `--fit on -lm none -sm layer -b 2048 -ub 2048 -t 24 --numa distribute` on 4 GPUs, experts partly in RAM | 18-19 | 213 |
| same + DFlash2 drafter | `-md Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 3 --fit-target 1024,1024,1024,4096` | **28.4** | |
| Inkling-2-Mini UD-Q8_K_XL | `-ngl 99 -sm layer -ts 12/37 -b 512 -ub 128` on 2 GPUs | 16.7 | 125 |
| same + DSpark drafter | `-md <dspark>.gguf -ngld 99 --spec-type draft-dspark --spec-draft-n-max 3` | **21.5** | |

Notes:
- **Speculative decoding.** It was measured on two short coding prompts with thinking off and temperature 0.1. It does not change the output, only the speed. The 27B MTP head is already inside the unsloth GGUF. The Flash-Next drafter is [incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF), and the Inkling drafter is [z-uo/Inkling-2-Mini-GGUF-DSpark](https://huggingface.co/z-uo/Inkling-2-Mini-GGUF-DSpark).
- **Large micro-batches.** Use `-ub 2048` or more for prefill. With the default 512, the 27B prompt runs at 254 t/s instead of 446.
- **Tensor split** is the right choice for dense models on 2 cards. It is the wrong choice for MoE models: the 30B-A3B drops from 80 to 43 t/s, because the copies cost more than the few active weights. On 3-4 cards, generation is slower than on 2 because of the cross-socket reduction, but prompt processing roughly doubles.
- **`--fit`** is not implemented for `-sm tensor`, so use `-ngl 99` there. When a draft model shares the GPUs with `--fit`, reserve room for it with `--fit-target`. Otherwise the draft runs out of memory.
- **Inkling-2-Mini and layer split.** `inkling2_loop` creates 48 layer positions from 24 physical layers, and only the first 24 hold weights. A plain layer split therefore puts all weights on one card. `-ts 12/37` on 2 cards balances it.
- **Power.** At 180 W the numbers match 200 W within 1%.

## Credits

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) for llama.cpp itself (MIT).
- [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp) for the GP100 fp16 kernel, the Pascal MMVQ parameters and the AllReduce patches (MIT). This fork ports a subset of them onto current upstream.
