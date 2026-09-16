# SmolLM2-135M-Instruct — Colab llama.cpp Benchmark Report

**Date:** 2026-11-19
**Platform:** Google Colab (free tier), NVIDIA Tesla T4
**Model:** HuggingFaceTB/SmolLM2-135M-Instruct, converted to GGUF F16
**Purpose:** Compare CPU-only vs GPU-offloaded inference, measure prompt-processing and generation throughput, and measure serving latency (TTFT, ITL, TPOT, Tok/s).

**Status:** Complete except `bench_gpu_batched`, which was not run because the `llama-batched-bench` binary was not present in the local build.

---

## 1. Environment

```
Tesla T4, 580.82.07, 15360 MiB
Cuda compilation tools, release 13.0, V13.0.88
Build cuda_13.0.r13.0/compiler.36424714_0
CPU(s):                                  2
Model name:                              Intel(R) Xeon(R) CPU @ 2.00GHz
Thread(s) per core:                      2
```

| Item | Value |
|---|---|
| GPU | Tesla T4, 15,360 MiB total (14,912 MiB usable), compute capability 7.5 |
| GPU driver | 580.82.07 |
| CUDA toolkit | 13.0 (V13.0.88) |
| CPU | Intel Xeon @ 2.00 GHz, 2 vCPUs |
| llama.cpp build | 8af68d486 (12549), CUDA backend |
| Model file | `model.gguf`, F16, 256.63 MiB |
| Parameters | 134.52 M (llama-bench labels the model "llama 256M F16") |
| Architecture | Llama / SmolLM2-135M-Instruct, 30 transformer layers |

**Note:** `backend CUDA` in the tables means the binary was built with CUDA support. It does **not** mean the GPU was used: in `-ngl 0` rows all layers run on the CPU.

---

## 2. Summary of key results

### 2.1 Baseline, 32-token prompt + 32-token generation

| Configuration | pp32 (t/s) | tg32 (t/s) |
|---|---:|---:|
| CPU, 1 thread (`-ngl 0`) | 398.45 ± 42.46 | 36.43 ± 1.68 |
| CPU, 2 threads (`-ngl 0`) | 391.06 ± 32.34 | 32.73 ± 12.29 |
| CPU, 4 threads (`-ngl 0`) | 343.77 ± 33.32 | 28.23 ± 4.49 |
| CPU, 8 threads (`-ngl 0`) | 343.02 ± 24.36 | 17.25 ± 4.24 |
| GPU, all layers (`-ngl 99`) | 4057.93 ± 725.16 | 315.62 ± 45.63 |

- GPU prompt processing is **~10.2×** faster than the best CPU result.
- GPU generation is **~8.7×** faster than the best CPU result.
- On this 2-vCPU Colab VM, 4 and 8 threads oversubscribe the CPU; those rows do not represent normal multi-core scaling.

### 2.2 Prompt-processing scaling (`bench_gpu_pp`)

| ubatch | pp128 | pp512 | pp1024 | pp2048 | pp4096 |
|---:|---:|---:|---:|---:|---:|
| 256 | 9,418.71 | 21,615.62 | 27,070.46 | 25,020.91 | 21,477.13 |
| 512 | 17,914.92 | 31,497.41 | 28,115.74 | 26,693.98 | 22,574.08 |
| 1024 | 17,238.27 | 29,343.80 | 27,027.47 | 29,291.83 | 25,395.87 |
| 2048 | 17,586.02 | 31,565.03 | **32,142.55** | 26,466.18 | 23,623.60 |

All values are prompt tokens per second (t/s). Peak observed prompt-processing throughput is **32,142.55 t/s** at `pp1024`, `ubatch=2048` — about **7.9×** the 32-token baseline.

### 2.3 Generation vs context depth (`bench_gpu_tg_depth`)

| Context depth | pp512 (t/s) | tg128 (t/s) | tg256 (t/s) |
|---:|---:|---:|---:|
| d=0 | 30,670.36 | 325.11 | 333.39 |
| d=1024 | 26,239.06 | 326.90 | 322.52 |
| d=2048 | 22,249.50 | 310.28 | 306.21 |
| d=4096 | 17,403.82 | 289.05 | 285.96 |

- Prompt processing drops **~43%** from depth 0 to 4096.
- Generation drops only **~11–14%** over the same range.

### 2.4 Serving latency (`latency_bench`)

| Configuration | Prompt / output tokens | TTFT (ms) | ITL (ms) | TPOT (ms) | Tok/s | server pp (t/s) | server tg (t/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU, 1 thread | 31 / 64 | 151.29 ± 19.61 | 28.38 ± 2.57 | 28.38 ± 2.57 | 35.45 ± 2.87 | 210.08 ± 23.52 | 35.45 ± 2.87 |
| CPU, 2 threads | 31 / 64 | 117.59 ± 4.51 | 24.06 ± 0.55 | 24.06 ± 0.55 | 41.58 ± 0.92 | 270.86 ± 11.45 | 41.57 ± 0.92 |
| GPU, all layers | 31 / 256 | **9.19 ± 1.17** | **3.29 ± 0.02** | **3.29 ± 0.02** | **304.37 ± 1.81** | 4,312.85 ± 509.60 | 304.40 ± 1.83 |

- GPU TTFT is **~16.5× lower** than CPU 1-thread TTFT.
- GPU TPOT/ITL is **~8.6× lower** than CPU 1-thread TPOT.
- GPU output throughput is **~8.6× higher** than CPU 1-thread throughput.
- Going from 1 to 2 CPU threads reduces TTFT by ~22%, TPOT by ~15%, and raises Tok/s by ~17%.

**Comparability note:** the CPU latency runs generated 64 output tokens, while the GPU run generated 256. TTFT, ITL, TPOT, and Tok/s are per-token/rate metrics and remain comparable; total request duration is not directly comparable because of the different output lengths.

---

## 3. Test descriptions and raw results

| Result file | Name meaning | Purpose |
|---|---|---|
| `bench_ngl0` | `ngl=0` → zero GPU layers | CPU-only baseline across 1/2/4/8 threads |
| `bench_ngl99` | `ngl=99` → all layers on GPU | GPU baseline with full offload |
| `bench_gpu_pp` | GPU prompt processing | Prefill throughput vs prompt length and ubatch |
| `bench_gpu_tg_depth` | GPU token generation vs depth | Decode throughput with 0–4096 tokens of context |
| `bench_gpu_batched` | Batched/parallel benchmark | Aggregate throughput with 1–16 parallel sequences (not run) |
| `latency_cpu` | Serving latency on CPU | TTFT, ITL, TPOT, Tok/s for 1–2 CPU threads |
| `latency_gpu` | Serving latency on GPU | TTFT, ITL, TPOT, Tok/s with full GPU offload |

### bench_ngl0 — CPU-only baseline

**What it tests:** All model layers stay on the CPU (`ngl=0`). The test sweeps CPU thread counts 1, 2, 4, and 8 with a 32-token prompt (`pp32`) and 32 generated tokens (`tg32`). This is the CPU reference point for the GPU comparison.

```
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 14912 MiB):
  Device 0: Tesla T4, compute capability 7.5, VMM: yes, VRAM: 14912 MiB
| model                          |       size |     params | backend    | ngl | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | --------------: | -------------------: |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |   0 |       1 |            pp32 |       398.45 ± 42.46 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |   0 |       1 |            tg32 |         36.43 ± 1.68 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |   0 |       2 |            pp32 |       391.06 ± 32.34 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |   0 |       2 |            tg32 |        32.73 ± 12.29 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |   0 |       4 |            pp32 |       343.77 ± 33.32 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |   0 |       4 |            tg32 |         28.23 ± 4.49 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |   0 |       8 |            pp32 |       343.02 ± 24.36 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |   0 |       8 |            tg32 |         17.25 ± 4.24 |

build: 8af68d486 (12549)
```

**Reading the result:** Prompt processing is roughly flat (343–398 t/s). Generation is best with 1 thread (36.43 t/s) and degrades with more threads because the Colab VM has only 2 vCPUs; 4 and 8 threads contend for the same resources.

### bench_ngl99 — GPU baseline

**What it tests:** All model layers are offloaded to the GPU (`ngl=99`; the value is clamped to the model's 30 layers). Same 32-token prompt and 32-token generation as the CPU baseline, using llama-bench's default CPU thread count. This is the direct CPU-vs-GPU comparison.

```
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 14912 MiB):
  Device 0: Tesla T4, compute capability 7.5, VMM: yes, VRAM: 14912 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |            pp32 |     4057.93 ± 725.16 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |            tg32 |       315.62 ± 45.63 |

build: 8af68d486 (12549)
```

**Reading the result:** Full GPU offload gives ~10.2× the prompt-processing rate and ~8.7× the generation rate of the best CPU configuration. The ± values are high for this tiny workload because 32 tokens is only a few milliseconds of GPU work.

### bench_gpu_pp — Prompt-processing scaling

**What it tests:** Prompt-processing (prefill) throughput as prompt length and physical micro-batch size grow. Generation is disabled (`-n 0`). Prompts are 128, 512, 1024, 2048, and 4096 tokens; `ubatch` (`-ub`) is 256, 512, 1024, or 2048; 10 repetitions per combination.

```
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 14912 MiB):
  Device 0: Tesla T4, compute capability 7.5, VMM: yes, VRAM: 14912 MiB
| model                          |       size |     params | backend    | ngl | n_ubatch |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -------: | --------------: | -------------------: |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      256 |           pp128 |     9418.71 ± 864.25 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      256 |           pp512 |   21615.62 ± 4569.82 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      256 |          pp1024 |    27070.46 ± 481.21 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      256 |          pp2048 |    25020.91 ± 334.89 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      256 |          pp4096 |    21477.13 ± 143.47 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      512 |           pp128 |   17914.92 ± 2195.35 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      512 |           pp512 |   31497.41 ± 1200.83 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      512 |          pp1024 |    28115.74 ± 2305.41 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      512 |          pp2048 |    26693.98 ± 722.56 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |      512 |          pp4096 |    22574.08 ± 1959.27 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     1024 |           pp128 |   17238.27 ± 2884.92 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     1024 |           pp512 |   29343.80 ± 1861.11 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     1024 |          pp1024 |    27027.47 ± 2779.86 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     1024 |          pp2048 |    29291.83 ± 1617.35 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     1024 |          pp4096 |    25395.87 ± 218.02 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     2048 |           pp128 |   17586.02 ± 3158.27 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     2048 |           pp512 |   31565.03 ± 1351.43 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     2048 |          pp1024 |    32142.55 ± 632.14 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     2048 |          pp2048 |    26466.18 ± 587.84 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |     2048 |          pp4096 |    23623.60 ± 902.24 |

build: 8af68d486 (12549)
```

**Reading the result:** Larger micro-batches raise prompt throughput substantially: `ubatch=256` peaks around 27k t/s, while `ubatch=512–2048` peaks at ~31–32k t/s. Peak throughput occurs at moderate prompt length (`pp1024`); 4096-token prompts are slightly slower. Small-prompt results (`pp128`) have the highest relative variance.

### bench_gpu_tg_depth — Generation vs context depth

**What it tests:** Token-generation speed when the model already has a KV cache of a given depth. `-d N` pre-fills N context tokens before the timed test. Prompt processing (512 tokens) and generation (128 or 256 tokens) are both measured at depths 0, 1024, 2048, and 4096; 10 repetitions.

```
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 14912 MiB):
  Device 0: Tesla T4, compute capability 7.5, VMM: yes, VRAM: 14912 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |           pp512 |   30670.36 ± 1931.49 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |           tg128 |       325.11 ± 29.07 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |           tg256 |        333.39 ± 4.41 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |   pp512 @ d1024 |   26239.06 ± 1244.46 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |   tg128 @ d1024 |        326.90 ± 0.46 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |   tg256 @ d1024 |        322.52 ± 2.31 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |   pp512 @ d2048 |    22249.50 ± 695.60 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |   tg128 @ d2048 |        310.28 ± 1.50 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |   tg256 @ d2048 |        306.21 ± 1.94 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |   pp512 @ d4096 |    17403.82 ± 561.38 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |   tg128 @ d4096 |        289.05 ± 0.48 |
| llama 256M F16                 | 256.63 MiB |  134.52 M | CUDA       |  99 |   tg256 @ d4096 |        285.96 ± 1.90 |

build: 8af68d486 (12549)
```

**Reading the result:** Deeper context hurts prompt processing much more than generation. Prompt processing falls from ~30.7k t/s at depth 0 to ~17.4k t/s at depth 4096 (~43% lower), while generation falls only from ~325 to ~289 t/s (~11–14% lower). This is expected: prefill processes a large batch of tokens and is more sensitive to attention/KV work, while decode is dominated by per-token memory traffic.

### bench_gpu_batched — Parallel throughput (not run)

**What it should test:** Aggregate prompt and generation throughput with multiple concurrent sequences (`npl` = 1, 2, 4, 8, 16), reported by `llama-batched-bench`. This is where a T4 can show much higher aggregate token rates than single-stream `llama-bench`.

**Status:** Not executed. The command failed because the binary was not present at the expected path:

```
bash: line 2: /content/llama.cpp/build/bin/llama-batched-bench: No such file or directory
```

To complete this test, build the target and rerun:

```bash
cmake --build /content/llama.cpp/build --target llama-batched-bench -j4

/content/llama.cpp/build/bin/llama-batched-bench \
  -m /content/model.gguf -ngl 99 \
  -c 32768 -b 2048 -ub 1024 \
  -npp 512,1024 -ntg 128 -npl 1,2,4,8,16
```

### latency_cpu — TTFT / ITL / TPOT on CPU

**What it tests:** Client-observed serving latency with the native `/completion` streaming endpoint. Prompt = 31 tokens, generation = 64 tokens, 2 warmup requests + 5 measured requests, temperature 0, `ignore_eos` enabled, prompt cache disabled. CPU thread counts 1 and 2.

```
[latency] starting ngl=0,threads=1 ...
[latency] ngl=0,threads=1: TTFT 151.29 ± 19.61 ms | ITL 28.38 ± 2.57 ms | TPOT 28.38 ± 2.57 ms | 35.45 ± 2.87 tok/s
[latency] starting ngl=0,threads=2 ...
[latency] ngl=0,threads=2: TTFT 117.59 ± 4.51 ms | ITL 24.06 ± 0.55 ms | TPOT 24.06 ± 0.55 ms | 41.58 ± 0.92 tok/s
| ngl | threads | prompt tok | out tok | TTFT (ms) | ITL (ms) | TPOT (ms) | Tok/s | server pp (t/s) | server tg (t/s) |
| --: | ------: | ---------: | ------: | --------: | -------: | --------: | ----: | --------------: | --------------: |
| 0 | 1 | 31 | 64 | 151.29 ± 19.61 | 28.38 ± 2.57 | 28.38 ± 2.57 | 35.45 ± 2.87 | 210.08 ± 23.52 | 35.45 ± 2.87 |
| 0 | 2 | 31 | 64 | 117.59 ± 4.51 | 24.06 ± 0.55 | 24.06 ± 0.55 | 41.58 ± 0.92 | 270.86 ± 11.45 | 41.57 ± 0.92 |
```

**Reading the result:** Two CPU threads improve all metrics versus one thread on this VM: TTFT −22%, TPOT −15%, Tok/s +17%. Higher thread counts were not measured here because the VM has only 2 vCPUs.

### latency_gpu — TTFT / ITL / TPOT on GPU

**What it tests:** The same streaming-latency measurement with all layers on the GPU (`ngl=99`). Prompt = 31 tokens, generation = 256 tokens, 2 warmups + 10 measured requests. The longer generation makes ITL/TPOT more stable than the 32-token benchmark.

```
[latency] starting ngl=99,threads=default ...
[latency] ngl=99,threads=default: TTFT 9.19 ± 1.17 ms | ITL 3.29 ± 0.02 ms | TPOT 3.29 ± 0.02 ms | 304.37 ± 1.81 tok/s
| ngl | threads | prompt tok | out tok | TTFT (ms) | ITL (ms) | TPOT (ms) | Tok/s | server pp (t/s) | server tg (t/s) |
| --: | ------: | ---------: | ------: | --------: | -------: | --------: | ----: | --------------: | --------------: |
| 99 | default | 31 | 256 | 9.19 ± 1.17 | 3.29 ± 0.02 | 3.29 ± 0.02 | 304.37 ± 1.81 | 4312.85 ± 509.60 | 304.40 ± 1.83 |
```

**Reading the result:** GPU TTFT is 9.19 ms for a 31-token prompt, and each subsequent token takes 3.29 ms (304.37 tokens/s). The server-reported generation throughput (304.40 t/s) matches the client-side measurement (304.37 t/s), validating the harness.

---

## 4. Units and terminology

- **t/s (tokens per second):** Throughput. In `pp` tests it is **prompt tokens processed per second**; in `tg` tests it is **output tokens generated per second**. `tok/s` is the same unit.
- **pp (prompt processing):** The prefill phase that processes the input prompt. `pp32`, `pp512`, etc. indicate the prompt length in tokens.
- **tg (token generation):** The decode phase that generates output tokens one at a time. `tg32`, `tg128`, etc. indicate the number of generated tokens.
- **ngl (n_gpu_layers):** Number of model layers offloaded to the GPU. `0` = CPU only; `99` = offload everything (clamped to the model's 30 layers).
- **ub / n_ubatch:** Physical micro-batch size used during prompt processing. Larger values can improve throughput but use more memory.
- **b / n_batch:** Logical batch size.
- **d / n_depth:** Context depth in tokens already present in the KV cache before the timed test starts.
- **±:** Standard deviation across repeated runs.
- **TTFT (time to first token):** Time from sending the request to receiving the first output token. Includes prompt processing and server/network overhead.
- **ITL (inter-token latency):** Mean time between consecutive output tokens.
- **TPOT (time per output token):** `(time of last token − time of first token) / (output_tokens − 1)`. For single-stream decoding, `TPOT ≈ ITL`.
- **Tok/s:** Output token throughput; in these single-stream tests it is the reciprocal of TPOT.
- **server pp / server tg:** Timings reported internally by `llama-server`; included as a cross-check against the client-side measurements.
- **`pp512 @ d1024`:** Prompt-processing test using a 512-token prompt with 1024 tokens of context already in the KV cache.
- **F16:** 16-bit floating-point model weights.

---

## 5. Test methodology and reproducibility

- **Model conversion:** `SmolLM2-135M-Instruct` was converted with llama.cpp's `convert_hf_to_gguf.py --outtype f16`, producing a 256.63 MiB GGUF file.
- **Single-stream tests:** All `llama-bench` runs are single-request; no concurrent clients.
- **Repetitions:** `llama-bench` uses 5 repetitions by default for the baseline tests and 10 repetitions for the prompt/depth sweeps.
- **Latency tests:** 2 warmup requests followed by measured requests (5 for CPU, 10 for GPU), streaming responses, temperature 0, `ignore_eos` enabled, prompt cache disabled.
- **Test commands:**

```bash
# CPU baseline (thread sweep)
llama-bench -m model.gguf -t 1,2,4,8 -p 32 -n 32 -ngl 0

# GPU baseline
llama-bench -m model.gguf -p 32 -n 32 -ngl 99

# Prompt-processing scaling
llama-bench -m model.gguf -ngl 99 -p 128,512,1024,2048,4096 -n 0 \
  -b 2048 -ub 256,512,1024,2048 -r 10

# Generation vs context depth
llama-bench -m model.gguf -ngl 99 -p 512 -n 128,256 \
  -d 0,1024,2048,4096 -r 10

# Serving latency
python latency_bench.py --server ./llama-server --model model.gguf \
  --ngl 99 --gpu-ngl 99 --n-predict 256 --reps 10 --ctx 2048
```

---

## 6. Limitations and notes

- **CPU scaling is limited by the Colab VM:** only 2 vCPUs are available. The 4- and 8-thread rows reflect oversubscription and should not be used as a general CPU-scaling result.
- **`bench_gpu_batched` is not complete:** aggregate multi-sequence throughput was not measured. The command and build step are provided in Section 3.
- **Short-prompt variance:** `pp32` and `tg32` are very small workloads; their standard deviations are high relative to the mean. The larger sweeps are more reliable for throughput comparisons.
- **Absolute numbers are platform-specific:** results depend on the T4, Colab CPU allocation, CUDA/driver versions, and the llama.cpp build. Use relative comparisons rather than treating the absolute values as universal.
- **GPU offload note:** all 30 layers fit in the T4's 15 GB of VRAM; no memory pressure or layer spilling was observed.
- **Build note:** GPU tests used locally compiled binaries built with the Colab CUDA toolkit and `sm_75` architecture. An upstream prebuilt `llama-server` failed at CUDA initialization with a PTX/toolkit mismatch (`the provided PTX was compiled with an unsupported toolchain`) and was not used for these results.
