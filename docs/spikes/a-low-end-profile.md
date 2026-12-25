# Spike A: base models on a two-vCPU Linux VM

- **Date:** 2026-12-25
- **Status:** Measured on the VM target with a pinned engine; the 8 GB laptop is still open
- **Informs:** [ADR-0003](../adr/0003-one-shared-base-with-adapters.md) and
  [ADR-0008](../adr/0008-resource-budgets-are-part-of-the-contract.md), both Proposed
- **Before this:** [preselection and earlier one-host profiles](a-model-preselection.md)

## Result

A machine with **1 GiB of memory and one physical core** runs SmolLM2-135M and SmolLM2-360M
at a 4k context, without swap and without reading model pages from disk again. Qwen3-0.6B is
over the edge. It runs only without the repacked copy of its weights, and it still reads the
model from disk again and again (22,598 major page faults in the 2k profile). An answer of 100
tokens takes 10 to 33 seconds at 2k; at 4k it writes 0.4 tokens per second.

| Model (4-bit) | Context | Peak RSS | Of which anonymous | Prompt tokens/s | Output tokens/s | Valid / exact, of 40 |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | 2,048 | 235 MiB | 130 MiB | 262 | 48 | 40 / 37 |
| SmolLM2-135M | 4,096 | 262 MiB | 156 MiB | 209 | 29 | 40 / 37 |
| SmolLM2-360M | 2,048 | 503 MiB | 267 MiB | 104 | 22 | 40 / 40 |
| SmolLM2-360M | 4,096 | 548 MiB | 312 MiB | 85 | 13 | 40 / 40 |
| Qwen3-0.6B, `--no-repack` | 2,048 | 645 MiB | 227 MiB | 73 | 7 | 40 / 40 |
| Qwen3-0.6B, `--no-repack` | 4,096 | 651 MiB | 325 MiB | 57 | 0.4 | not run |

Speeds are for a prompt that fills 82 to 84 percent of the context, the slowest case. The
JSON corpus is synthetic and nearly saturated: the three wrong answers of the 135M model all
read `pending` as `error`, and 40 of 40 does not show that the 360M model is good enough for
real work.

The first-token budget is a budget of **fresh tokens**. With a cached prefix of 509 tokens and
a 2k context:

| Model | Fresh prompt tokens | First token | Answer of 100 tokens |
|---|---:|---:|---:|
| SmolLM2-135M | 264 | 0.95 s | 2.3 s |
| SmolLM2-135M | 966 | 3.9 s | 5.8 s |
| SmolLM2-360M | 264 | 2.4 s | 5.3 s |
| SmolLM2-360M | 966 | 9.6 s | 13.9 s |
| Qwen3-0.6B, `--no-repack` | 267 | 3.9 s | 9.7 s |
| Qwen3-0.6B, `--no-repack` | 969 | 14.6 s | 32.7 s |

Against the provisional budgets (first token 1 s, 100-token answer 5 s, 1.5 GB resident),
memory is far inside. Time is met only by the 135M model with about 280 fresh tokens or
fewer. A retrieval prompt of four passages (up to 900 tokens in the draft manifest) misses it
with every model on this machine.

## Target and method

- Two vCPUs that are two threads of **one** core of an AMD EPYC 7763 (AVX2, no AVX-512);
  887 MiB of usable memory; no swap; Ubuntu 24.04. The guest saw no stolen CPU time.
- Engine: `llama-server` from the official llama.cpp release `b13694`, Linux x64 CPU build,
  two threads, one slot, no GPU layers, `nice 10`. Archive SHA-256
  `a78a9f70e38e0742c5ac0304416a8e91f53963711505a101d2b8b9b751c18815`.
- Flags for every row above: `--cache-ram 0 -ctk q8_0 -ctv q8_0`, and `--no-repack` where the
  row says so.
- [`lab/spikes/model_profile.py`](../../lab/spikes/model_profile.py) runs one server at a time.
  Peak RSS is the kernel's own high-water mark. Anonymous memory (KV cache, compute buffers,
  repacked weights) is sampled every 50 ms; without swap the kernel cannot reclaim it.
- Long-prompt speed is the mean of two requests, which differed by less than 1 percent. The
  answer times are medians of three requests after one that fills the cache.

| Model file | Bytes | SHA-256 |
|---|---:|---|
| SmolLM2-135M-Instruct F16, Ollama Library `smollm2:135m` | 270,885,952 | `f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57` |
| the same, quantized to Q4_0 | 91,731,776 | `a5e36d8e82ae268c8be17e3abf602166d3c2bc53d37e0b75ac69cd1204442c9b` |
| SmolLM2-360M-Instruct F16, `smollm2:360m` | 725,553,792 | `7d23be4097d67c5c43c3df62ebc19609a25f483c7d0b77d3989e1d94e36ccab6` |
| the same, quantized to Q4_0 | 229,123,744 | `dbe71b28bc66d3cf5a9fa6f143c58fc9c1cb7df423b32766c586d79f361953bd` |
| Qwen3-0.6B Q4_K_M, `qwen3:0.6b`, thinking disabled | 522,640,096 | `7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa` |

The Q4_0 files were made from the F16 files with `llama-quantize` of the same release. No
third-party conversion is used, so the scanner warning in the preselection does not apply.
All three licences are Apache-2.0, as shipped in the model metadata.

## Q4_0 rather than Q4_K_M for the SmolLM2 pair

`llama-bench`, SmolLM2-135M, 256 prompt tokens and 32 output tokens:

| File | Bytes | Prompt tokens/s | Output tokens/s |
|---|---:|---:|---:|
| Q4_0 | 91,731,776 | 344 | 156 |
| Q8_0 | 144,815,936 | 291 | 125 |
| Q4_K_M | 105,454,144 | 237 | 107 |
| F16 | 270,885,952 | 147 | 96 |
| Q4_0, one thread | | 314 | 146 |

K-quants need rows that are a multiple of 256 wide. SmolLM2 is 576 and 960 wide, so most
tensors of a "Q4_K_M" file fall back to slower types and the file grows. The second thread
adds only 10 percent, because both vCPUs share one core.

## Where the memory goes

SmolLM2-360M, Q4_0, 4k context. Each row changes one thing against the row above it, except
the last two, which start from `--cache-ram 0`.

| Flags | Peak RSS | Anonymous | Prompt tokens/s |
|---|---:|---:|---:|
| defaults | 607 MiB | 377 MiB | 86 |
| `--cache-ram 0` | 601 MiB | 377 MiB | 84 |
| `--cache-ram 0 --no-repack` | 446 MiB | 208 MiB | 69 |
| `--cache-ram 0 -ub 128` | 598 MiB | 362 MiB | 85 |
| `--cache-ram 0 -ctk q8_0 -ctv q8_0` | 540 MiB | 304 MiB | 86 |

- **Repacking** copies the weights into anonymous memory in a faster layout. It buys about 22
  percent of prompt speed and costs 168 MiB here. It decides whether a model at the edge runs at
  all: with it, Qwen3-0.6B did not finish one 1,697-token prompt in 60 s; without it, that took
  25 s.
- **An 8-bit KV cache** saves 73 MiB at 4k and cost no speed.
- **`--cache-ram`** defaults to 8,192 MiB, which is more than the machine has. This table cannot
  show it, because its requests do not use the prompt cache. [Spike C](c-adapter-switching.md)
  measured it: 15 MiB for each new prompt of 1,300 tokens, until the machine is full.

`MemAvailable` is not a safe check while the server runs. It still showed 280 MiB while
Qwen3-0.6B stalled, because the model's own mapped pages count as available. What predicts the
stall is peak anonymous memory plus the size of the model file, against the memory available
before the server starts (about 700 MiB here): 899 MiB for Qwen3-0.6B with repacking, 725 MiB
without, 530 MiB for SmolLM2-360M at 4k.

## Processors without AVX2

The same engine with only its older kernels left in place, on the same core. This shows what
the instruction set costs, not what an old processor's clock and memory add to that.

| Kernels | 135M prompt / output tokens/s | 360M prompt / output tokens/s |
|---|---:|---:|
| AVX2 (this machine) | 359 / 157 | 132 / 67 |
| AVX only | 145 / 90 | 51 / 37 |
| SSE4.2 only | 101 / 63 | 37 / 27 |

## What this means for the design

- **The `nano` profile can generate.** The README allows generation there as an option, with
  2 GB of memory. The 135M model needs a quarter of a gigabyte, and the 360M model runs in
  1 GiB with room for the router: the Go benchmark of
  [Spike E](e-go-inference-parity.md) peaks at 68 MiB here and routes in 40 us (p50) and 49 us
  (p95).
- **Budget fresh tokens, not only context.** Prompt speed sets the first token: 250 to 280 fresh
  tokens per second for 135M here, 100 to 110 for 360M, and 70 for Qwen3-0.6B. A manifest that
  allows 900 tokens of retrieved passages cannot promise a first token within one second on
  this profile.
- **The runtime should set the engine's memory flags itself**: a bounded `--cache-ram`, an
  8-bit KV cache, and `--no-repack` when the repacked copy does not fit.
- The 135M model is the candidate for `nano`. Between SmolLM2-360M and Qwen3-0.6B this spike
  measured cost, not quality; Spike B's held-out sentences are the first quality signal.

## Limits

- One virtual machine and one processor generation. Burstable credits did not run out during
  these runs, but a sustained load on this size would be throttled.
- The 8 GB laptop target was not measured, so Spike A stays open for that half.
- The corpus tests schema validity and simple extraction, not a real task.

## Reproduce

```bash
llama-quantize smollm2-135m-F16.gguf smollm2-135m-Q4_0.gguf Q4_0
python3 -I lab/spikes/model_profile.py --server llama-b13694/llama-server --out report.json \
  --model smollm2-135m-Q4_0.gguf --ctx 2048 --ctx 4096 --long-runs 2 \
  --server-args "--cache-ram 0 -ctk q8_0 -ctv q8_0"
```
