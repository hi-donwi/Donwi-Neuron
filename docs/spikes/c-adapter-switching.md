# Spike C: switching adapters in the engine

- **Date:** 2026-12-25
- **Status:** Measured against the pinned engine with trained adapters
- **Informs:** [ADR-0003](../adr/0003-one-shared-base-with-adapters.md), still Proposed
- **Before this:** [source preflight and empty-adapter probe](c-adapter-api-preflight.md)

## Result

**Selection per request is reliable, on one condition: every request carries its own full
`lora` list.** Then every answer came from the adapter that the request named:

- 48 of 48 requests that alternated between two adapters on the same cached prompt;
- 240 of 240 concurrent requests with one, two, and four slots. Each answer was also identical
  to the answer to the same request sent alone.

**A request without the list does not get the base model**, even when the server was started
with `--lora-init-without-apply`:

| Request | Which weights answered, 12 of 12 each |
|---|---|
| `lora` names one adapter with scale 1 and the other with 0 | that adapter |
| `lora` gives every adapter scale 0 | the base |
| no `lora` field, or `lora: []` | both adapters at once |
| `lora` with an ID that is not loaded | the base, with HTTP 200 and no error |
| no `lora` field, after `POST /lora-adapters` with `[]` | the base |
| no `lora` field, after `POST /lora-adapters` with one adapter | that adapter |

The engine's README says that the flag sets every scale to 0. In this build it only skips the
first application of the adapters: `GET /lora-adapters` still reports 1.0, and a request whose
list is missing or empty gets those configured scales. Nothing reports the difference: with both
adapters applied, the answers had the format of `line` or of neither adapter.

### What a change of adapter costs

Each request had a 502-token prefix that was already cached, 32 fresh tokens, and an answer of
at most 8 tokens. Median time of the whole request, measured by the client:

| Slots | `--cache-ram` | Same adapter | Other adapter | Peak RSS |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0.34 s | **2.07 s** | 242 MiB |
| 1 | 64 MiB | 0.33 s | 0.33 s | 260 MiB |
| 2 | 0 | 0.33 s | 0.33 s | 266 MiB |
| 2 | 64 MiB | 0.33 s | 0.33 s | 335 MiB |

With one slot and no cache in RAM, a change throws the prefix away and all 534 tokens are
evaluated again. A second slot or a small `--cache-ram` avoids that for 18 to 24 MiB. A change
then takes no measurable time, the copy of the saved prompt included.

### Concurrent requests

Forty requests per row, two clients per slot. "Mixed" picks `record`, `line`, or no adapter at
random.

| Slots | Requests/s, one adapter | Requests/s, mixed | p95, one adapter | p95, mixed |
|---:|---:|---:|---:|---:|
| 1 | 3.4 | 2.9 | 0.6 s | 0.9 s |
| 2 | 3.7 | 3.1 | 1.2 s | 2.1 s |
| 4 | 4.1 | 3.1 | 2.2 s | 3.9 s |

The engine does not put different adapters in one batch. Four slots therefore raise the
throughput of a single adapter by 22 percent, and that of the mix by 7 percent.

### What an adapter costs

| | No adapter | One adapter applied |
|---|---:|---:|
| Prompt tokens/s | 332 | 282 |
| Output tokens/s | 89 | 79 |

Each loaded adapter adds 5 to 6 MiB, applied or not: the idle server takes 214 MiB with none,
224 MiB with two, and 261 MiB with eight. Loading eight takes at most 0.1 s more than loading
none. Over the 360M base an adapter is 8.7 MB and adds 10 MiB: 474 MiB with none, 494 MiB with
two, and 552 MiB with eight.

### The prompt cache in RAM needs a limit

`--cache-ram` defaults to 8,192 MiB. Resident memory after a number of distinct prompts of
about 1,300 tokens, sent one after another to one slot:

| Limit | 1 prompt | 5 | 10 | 15 | 20 | 25 |
|---|---:|---:|---:|---:|---:|---:|
| default | 238 MiB | 300 MiB | 377 MiB | 453 MiB | 531 MiB | 608 MiB |
| 64 MiB | 238 MiB | 301 MiB | 300 MiB | 316 MiB | 332 MiB | 318 MiB |

With the default, every prompt adds 15 MiB. After 25 of them 176 MiB of the machine was left,
enough for about eleven more.

## What this means for the design

- **One shared base with many adapters works in the pinned engine.** An adapter costs 5 to 6
  MiB of memory, well below the tens of megabytes that ADR-0003 assumes, so memory is not what
  limits the number of sub-domains on the `nano` profile.
- **The runtime must send the full list on every request**, one entry per loaded adapter. It
  should also call `POST /lora-adapters` with `[]` once after start, so that a request that
  forgets the list gets the base and not a blend.
- **The runtime must map names to IDs from `GET /lora-adapters` and refuse an unknown one.** The
  engine answers it with the base model, which would be a silent wrong answer.
- **It must also bound `--cache-ram`.** Two slots or a cache of a few tens of megabytes keep a
  change of adapter cheap; the default limit is larger than the machine.
- `POST /lora-adapters` changes the default for all requests. It belongs to startup, not to
  routing.

## Method

- Machine and engine: the two-vCPU VM with 1 GiB of memory and `llama-server` `b13694`, as in
  [Spike A](a-low-end-profile.md), with `-ctk q8_0 -ctv q8_0` and, unless a table says
  otherwise, `--cache-ram 0`.
- Base: SmolLM2-135M, converted from the pre-trained checkpoint and quantized to Q4_0. Two
  adapters from [Spike B](b-adapter-training.md): `record` answers with JSON, `line` with a
  short text line. The prompt never names the task, so the format of an answer shows which
  adapter wrote it.
- [`lab/spikes/adapter_serving.py`](../../lab/spikes/adapter_serving.py) starts one server per
  case. Requests go to `/v1/chat/completions` with temperature 0. "The base" means the same
  text as an explicit list with every scale at 0; "that adapter" means the same text as an
  explicit list that names it.

| File | Bytes | SHA-256 |
|---|---:|---|
| base, Q4_0 | 91,731,200 | `5abdb83c938d5bbd4bef42c90a1e3c73a8b222a2a0118f40bc9e762e997bde44` |
| adapter `record` | 4,913,728 | `10b8b3ee7da726e2a059d7c5280467372cf61dcaec4270218fe9c0677a460e16` |
| adapter `line` | 4,913,728 | `13b3c8db52825995350f51ea68cf8fc626ae487a3de7ad5c84d86b7489970e33` |

## Limits

- One base and one adapter shape (rank 8, all linear layers). The eight adapters of the memory
  test are four copies of the two files.
- The two adapters have the same size and base. An adapter for another base, or a damaged file,
  was not tried.
- `POST /lora-adapters` was not tested while other requests were running.
- Activated LoRA (aLoRA), which keeps the prompt cache by design, was not tested.

## Reproduce

```bash
python3 -I lab/spikes/adapter_serving.py switch --server llama-b13694/llama-server \
  --model smollm2-135m-base-Q4_0.gguf --adapter record=135m-record.gguf \
  --adapter line=135m-line.gguf --test data/test.jsonl --out switch.json \
  --server-args "--cache-ram 0 -ctk q8_0 -ctv q8_0"
```

`crowd` and `growth` take the same flags. [Spike B](b-adapter-training.md) shows how to make the
data and the adapters.
