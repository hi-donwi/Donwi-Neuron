# Spike B: training LoRA adapters on a CPU

- **Date:** 2026-12-25
- **Status:** Measured for PyTorch with PEFT on two vCPUs; the MLX path is open
- **Informs:** [ADR-0003](../adr/0003-one-shared-base-with-adapters.md) and
  [ADR-0008](../adr/0008-resource-budgets-are-part-of-the-contract.md), both Proposed
- **Before this:** [preflight of the training and export paths](b-training-preflight.md)

## Result

**An adapter for a 135M base trains on 1,000 short examples in 17 to 20 minutes on two vCPUs
with 1 GiB of memory, and one for a 360M base in about an hour.** They become GGUF files of 4.9
and 8.7 MB that the pinned engine loads; with the 135M adapters it answers as PEFT does.

| Adapter | Tokens | Time | Tokens/s | Peak RSS | Of which anonymous | Loss, first step / last ten |
|---|---:|---:|---:|---:|---:|---|
| 135M, `record` | 56,731 | 19.9 min | 47.5 | 665 MiB | 486 MiB | 3.66 / 0.10 |
| 135M, `line` | 46,250 | 17.1 min | 45.1 | 657 MiB | 434 MiB | 5.27 / 0.17 |
| 135M, `record`, varied set | 56,871 | 19.7 min | 48.2 | 664 MiB | 489 MiB | 3.81 / 0.10 |
| 360M, `record`, varied set | 56,871 | 62.7 min | 15.1 | 678 MiB | 554 MiB | 2.97 / 0.004 |

The 360M training outlasted the CPU credits of this burstable VM: its last five steps or so ran
at less than a quarter of the speed. Before them it ran at 17.3 tokens/s, or 55 minutes for the
whole set. Its base does not stay in memory beside the rest on 1 GiB, so the run keeps reading it
from the disk, at 80 to 90 MiB/s in two samples: a slower disk makes it slower.

The loss of the 135M adapters stops near 0.1 because of the end token, not because of the answer
(`adapter_training.py score`). On known phrasings `record` has a loss of 2.1 on `<|im_end|>` and
0.01 on all the tokens before it together; for the 360M adapter the two are 0.05 and 0.07. At
temperature 0 the end token still comes first. With sampling, an answer over the 135M base would
stop where it should only about one time in eight.

The examples are short, 57 tokens on average for `record`. The cost follows the tokens: one step
on an example of 1,024 tokens runs at 53 tokens/s, so 1,000 examples with retrieved passages of
that size would take a little over 5 hours on this machine.

### What the adapters learned

Answers that are exactly right, from the engine, with the 4-bit base and temperature 0:

| Weights and prompt | Known phrasings, of 60 | New phrasings, of 60 | Median time |
|---|---:|---:|---:|
| 135M, adapter `record` | 57 | 2 | 0.30 s |
| 135M, adapter `line` | 60 | 0 | 0.21 s |
| 135M, adapter `record`, varied training set | 57 | 28 | 0.30 s |
| 360M, adapter `record`, varied training set | 56 | 36 | 0.68 s |
| 135M instruct, instruction and JSON schema | 4 | 0 | 0.49 s |
| the same with three worked examples | 19 | 8 | 0.40 s |
| 360M instruct, instruction and JSON schema | 4 | 1 | 0.91 s |
| the same with three worked examples | 19 | 10 | 0.88 s |

- **On phrasings like those in training, 1,000 examples beat a prompt by a wide margin**, and
  the prompt no longer has to carry instructions. Without an adapter the base answers in
  neither format (0 of 20).
- **On new phrasings the adapters fail at the two numbers.** `record` keeps the format and the job
  in 52 of 60 answers and the status in 39, but gets both numbers right in 2; in 42 they are
  swapped. Every training sentence gives the done count just before the total; every new
  sentence gives the total first. The adapters learned a position, not a meaning: in "got
  through 460 by 01:25" both take the time for the total.
- **Neither the loss nor a test on known phrasings shows this failure.** The loss fell to 0.1,
  nearly all of it the end token, and 57 of 60 answers were right.
- **Varied training data repairs much of it at no extra cost.** The varied set also has 1,000
  examples, but a third of them give the total first, in other words than the test. On new
  phrasings the exact answers rise from 2 to 28 of 60 and the swapped numbers fall from 42 to
  17; the known phrasings stay at 57.
- **A larger base adds less than the varied data did.** On the same varied set the 360M adapter
  gives 36 of 60 exact answers on new phrasings instead of 28, a small difference for 60
  sentences, at 2.3 times the answer time. The status is always right (48 for the 135M base),
  but the numbers are still swapped in 18, and in 9 the job is wrong: "the migration of shift 8"
  became the job `shift`.
- **The 4-bit base costs a few answers on known phrasings.** On the unquantized base both 135M
  `record` adapters are right in 60 of 60 and the 360M adapter in 59; on the 4-bit base in 57, 57,
  and 56. Eight of those ten misses are done counts that came out too short: 270 became 27, 509
  became 5. On new phrasings there is no clear loss (26 and 31 of 60 unquantized, 28 and 36 at 4
  bits, for the varied set). The 135M base in F16 takes 1.7 times as long to answer.

## What was trained

[`lab/spikes/adapter_training.py`](../../lab/spikes/adapter_training.py) writes a synthetic
dataset of job reports ("Run 12 of backup: 310 out of 400 rows handled, 3 retries; it
crashed.") with two answers for each sentence:

| Task | Answer |
|---|---|
| `record` | `{"job":"backup","status":"error","done":310,"total":400}` |
| `line` | `ERROR backup 310/400` |

The prompt is only the sentence; it never names the task. So an answer in the right format
can come only from the adapter, which is also what
[Spike C](c-adapter-switching.md) needs to notice an answer from the wrong adapter.

Each adapter saw 1,000 examples once. The 120 test sentences are new; 60 of them use the
training templates ("known phrasings") and 60 use templates and status phrases that never
occur in training ("new phrasings"). The varied training set adds three templates that give
the total first, in other words than the test uses; 333 of its 1,000 sentences use them.

| Pin | Value |
|---|---|
| Base checkpoints, Apache-2.0 | `HuggingFaceTB/SmolLM2-135M` at `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`; `HuggingFaceTB/SmolLM2-360M` at `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` |
| Training set, SHA-256 | `dbca7cfb37a47a5922ef0d1da81afb717f801bc164e5843fa4748bd4fae16fb6` |
| Varied training set, SHA-256 | `8ffce64c247961af0855ee7341af081f2567d4702f1ab3ddb72ed7838b19a364` |
| Test set, SHA-256 | `92b6e5a94dd1476fc79667c81010cfd688a0c99b3fc1d577816b88fcf3ba98ed` |
| Environment | Python 3.12, PyTorch 2.15.0 (CPU), transformers 5.26.0, PEFT 0.22.0; all 52 packages locked in `adapter_training.py.lock` |
| LoRA | rank 8, alpha 16, all seven linear layers of every block, no dropout; 2,442,240 parameters for the 135M base, 4,341,760 for the 360M base |
| Optimizer | AdamW, learning rate 1e-3, 10 warm-up steps, linear decay, batch 8, loss on the answer tokens only |

The checkpoints are the pre-trained ones, not the instruct variants that Spike A profiles.

## Training below 1 GiB

The plain path holds the frozen base in fp32, because AVX2 has no fast bf16 kernels. For the
135M model that is 513 MiB beside the 262 MiB that PyTorch, transformers, and PEFT take once
they are imported: more than the 700 MiB that the 1 GiB machine has free, before the first
step. Three changes made it fit (`--mapped --checkpointing`):

1. **Leave the base on disk in bf16.** The checkpoint is mapped (257 MiB) and each weight is
   widened into one 4 MiB buffer just before it is used, in the forward and in the backward
   pass. The kernel can drop these pages; nothing writes to them. `load_file` of `safetensors`
   0.8.0 does not map: it copies into anonymous memory, which cannot be dropped without swap.
2. **Checkpoint the activations.** A step keeps only the inputs of each block and computes the
   rest again. For batches of eight short examples that saves 749 MiB (table below).
3. **Make the allocator return freed buffers.** glibc keeps them for reuse, which is faster but
   takes 131 MiB more, measured on 4 GiB. `--keep-buffers` leaves glibc alone.

The result is the same. On the same VM with 4 GiB, where every path below fits, the 135M model
was trained on the same 80 examples each way. The loss of each of the ten steps agrees to
0.0001, the last digit that the harness records.

| Path, on 4 GiB | Tokens/s | Peak RSS | Of which anonymous |
|---|---:|---:|---:|
| 135M, plain fp32 | 133 | 2,046 MiB | 1,905 MiB |
| 135M, plain fp32, `--checkpointing` | 94 | 1,285 MiB | 1,156 MiB |
| 135M, `--mapped --checkpointing --keep-buffers` | 92 | 993 MiB | 600 MiB |
| 135M, `--mapped --checkpointing` | 61 | 850 MiB | 469 MiB |
| 360M, plain fp32, `--checkpointing` | 40 | 2,419 MiB | 2,112 MiB |
| 360M, `--mapped --checkpointing` | 29 | 1,354 MiB | 513 MiB |

Mapping the base costs almost no speed. Computing the activations again costs 30 percent, and
returning the buffers takes another third. On 1 GiB that last step decides: with
`--keep-buffers` the kernel killed the same run in its first steps, at 688 MiB of anonymous
memory. With the buffers returned it peaked at 464 MiB and left 233 MiB of the machine free.

With 4 GiB the plain paths fit: at these speeds 1,000 examples take about 7 minutes for 135M, and
24 minutes for 360M with checkpointing.

## From PEFT to the engine

The llama.cpp converters at the engine's commit run in the same locked environment. They ask for
transformers 4.57.6, which has known vulnerabilities; 5.26.0 converts these models too.

| Step | Time | Peak RSS | Output |
|---|---:|---:|---|
| `convert_hf_to_gguf.py`, 135M base to F16 | 10.8 s | 476 MiB | 270,885,408 bytes |
| `llama-quantize`, 135M F16 to Q4_0 | 2.8 s | 215 MiB | 91,731,200 bytes |
| `convert_lora_to_gguf.py`, one 135M adapter to F16 | 4 to 6 s | 330 MiB | 4,913,728 bytes |
| `convert_hf_to_gguf.py`, 360M base to F16, on 4 GiB | 6.8 s | 632 MiB | 725,553,248 bytes |
| `llama-quantize`, 360M F16 to Q4_0, on 4 GiB | 3.1 s | 341 MiB | 229,123,200 bytes |
| `convert_lora_to_gguf.py`, the 360M adapter to F16 | 7.5 s | 330 MiB | 8,714,688 bytes |

The converted 135M adapters do what they do in PEFT. On 40 test sentences, with the F16 base, the
engine saw the same prompt tokens every time and gave the same answer in 39 (`record`) and 40
(`line`) cases. On the 4-bit base, which PEFT does not use, the same answers drop to 32 and 36.
The 360M adapter was not compared this way.

## What this means for the design

- **Adapters can be trained on the smallest machine.** The roadmap asks for 8 GB; 1 GiB is enough
  for both bases, once the base stays on disk. The 360M base takes three times as long.
- **An adapter is a few megabytes, not tens**: at rank 8 it is 4.9 MB for the 135M base and
  8.7 MB for the 360M base, against the "tens of megabytes" in ADR-0003.
- **The training data must vary everything that the answer must not depend on**, the order of the
  facts as well as the words. Here another order in a third of the examples took the right
  answers on new phrasings from 2 to 28 of 60, without more examples or time.
- **Improve the data before taking a larger base.** The 360M base added 8 right answers to those
  28, for twice the memory, 2.3 times the answer time, and 3 times the training time.
- **The frozen evaluation set needs phrasings that the training set does not have.** Here neither
  the loss nor the known phrasings showed the failure.
- **Evaluate on the quantized base that ships.** The same adapter was right in 60 of 60 known
  phrasings on the unquantized base and in 57 on Q4_0.
- **Plan the time by tokens, not by examples.** An example of 1,024 tokens takes 16 times as long
  as one of these short ones.

## Limits

- The task is synthetic, with 120 test sentences, one seed, and one set of LoRA settings. The
  scores compare ways to build a neuron; they do not predict the quality of a real one.
- One virtual machine and one processor generation.
- The MLX path and the 8 GB laptop were not measured, so Spike B stays open for that half. The
  larger base here has 360M parameters; the roadmap asks for one near 0.5B.
- `--mapped` is code in this harness, not an option of PEFT. It handles bf16 checkpoints in one
  file whose linear layers have no bias, which is what SmolLM2 has.

## Reproduce

```bash
cd lab
RUN="uv run --locked --script spikes/adapter_training.py"
$RUN data --out data
$RUN train --base SmolLM2-135M --data data --task record --out adapters/record \
  --mapped --checkpointing

# In the same environment, with llama.cpp checked out at the engine's commit:
python convert_hf_to_gguf.py SmolLM2-135M --outtype f16 --outfile base-F16.gguf
llama-quantize base-F16.gguf base-Q4_0.gguf Q4_0
python convert_lora_to_gguf.py --base SmolLM2-135M --outtype f16 \
  --outfile record.gguf adapters/record

python3 -I spikes/adapter_serving.py evaluate --server llama-b13694/llama-server \
  --model base-Q4_0.gguf --adapter record=record.gguf --test data/test.jsonl \
  --out evaluate.json --server-args "--cache-ram 0 -ctk q8_0 -ctv q8_0"

# Without the engine: exact answers on the unquantized base, and where the loss sits
$RUN score --base SmolLM2-135M --data data --adapter adapters/record --task record --mapped
```
