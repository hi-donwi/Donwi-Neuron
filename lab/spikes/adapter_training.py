#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "gguf==0.19.0",
#     "peft==0.22.0",
#     "safetensors==0.8.0",
#     "sentencepiece==0.2.3",
#     "torch==2.15.0",
#     "transformers==5.26.0",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-11T00:00:00Z"
# exclude-newer-package = { torch = false }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""Spike B harness: train a LoRA adapter on a CPU and record what it costs.

The same environment runs the llama.cpp converters. They ask for transformers 4.57.6, which has
known vulnerabilities; the version pinned here has none on record and converts these models too.

    uv run --script --locked adapter_training.py data  --out <dir>
    uv run --script --locked adapter_training.py cost  --base <checkpoint> --tokens 1024 ...
    uv run --script --locked adapter_training.py train --base <checkpoint> --data <dir> \\
        --task record --out <adapter dir>
    uv run --script --locked adapter_training.py generate --base <checkpoint> --data <dir> \\
        --adapter <adapter dir> --task record --out <answers.json>
    uv run --script --locked adapter_training.py score --base <checkpoint> --data <dir> \\
        --adapter <adapter dir> --task record

`data` writes a synthetic, public-safe dataset with two tasks over the same sentences. The
prompt never names the task, so only the adapter can decide which answer comes out. That is
also what lets Spike C see an answer that came from the wrong adapter.
"""

import argparse
import ctypes
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_profile import MemorySampler, host_facts  # noqa: E402

JOBS = ["import", "export", "backup", "restore", "reindex", "cleanup", "sync", "migration"]
UNITS = ["files", "records", "rows", "items", "pages", "batches"]

PHRASES = {
    "ok": ["finished cleanly", "completed without errors", "ended normally", "succeeded"],
    "error": ["crashed", "aborted", "failed with a timeout", "stopped on a fatal error"],
    "pending": ["is still running", "has not finished yet", "is waiting for a lock", "is paused"],
}
TEMPLATES = [
    "The {job} job on host {host} {phrase} after {done} of {total} {unit}.",
    "Run {host} of {job}: {done} out of {total} {unit} handled, {retries} retries; it {phrase}.",
    "At {hour}:{minute} the {job} task {phrase}. Progress was {done}/{total} {unit}.",
    "After {retries} retries the nightly {job} {phrase}, with {done} of its {total} {unit} done.",
    "Status of {job} on node {host}: {done} {unit} done, {total} planned. The run {phrase}.",
    "Operator note: {job} {phrase}. We counted {done} {unit} of {total}, attempt {retries}.",
]

# In the "varied" training set only: the total comes before the done count, as in the unseen
# half of the test set, but in other words.
TOTAL_FIRST = [
    "{total} {unit} were planned for {job} on node {host} and {done} are done. The run {phrase}.",
    "The {job} queue held {total} {unit}. So far {done} were handled, and the job {phrase}.",
    "The plan for {job} run {host} was {total} {unit}; {done} are complete and it {phrase}.",
]

# Never seen in training: other words for each status, and the total before the done count.
UNSEEN_PHRASES = {
    "ok": ["wrapped up without a problem", "closed successfully"],
    "error": ["broke down halfway", "died with an exception"],
    "pending": ["is yet to complete", "remains in progress"],
}
UNSEEN_TEMPLATES = [
    "Out of {total} {unit}, the {job} step got through {done} by {hour}:{minute}; it {phrase}.",
    "Host {host} says its {job} {phrase}: {total} {unit} were queued and {done} are through.",
    "With {total} {unit} to do and {done} behind it, the {job} of shift {retries} {phrase}.",
]

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def example(rng, templates, phrases, split):
    status = rng.choice(sorted(phrases))
    total = rng.randint(20, 999)
    done = rng.randint(1, total)
    job = rng.choice(JOBS)
    text = rng.choice(templates).format(
        job=job,
        phrase=rng.choice(phrases[status]),
        done=done,
        total=total,
        unit=rng.choice(UNITS),
        host=rng.randint(1, 40),
        retries=rng.randint(2, 9),
        hour=f"{rng.randint(0, 23):02}",
        minute=f"{rng.randint(0, 59):02}",
    )
    record = {"job": job, "status": status, "done": done, "total": total}
    return {
        "split": split,
        "text": text,
        "record": json.dumps(record, separators=(",", ":")),
        "line": f"{status.upper()} {job} {done}/{total}",
    }


def write_data(a):
    rng = random.Random(a.seed)
    train = [example(rng, TEMPLATES, PHRASES, "train") for _ in range(a.examples)]
    known = {x["text"] for x in train}
    test = []
    for split, templates, phrases in (
        ("seen", TEMPLATES, PHRASES),
        ("unseen", UNSEEN_TEMPLATES, UNSEEN_PHRASES),
    ):
        want = len(test) + a.test_examples // 2
        while len(test) < want:
            x = example(rng, templates, phrases, split)
            if x["text"] not in known:
                known.add(x["text"])
                test.append(x)
    rng = random.Random(a.seed + 1)  # its own stream, so the two sets above never change
    varied, reserved = [], {x["text"] for x in test}
    while len(varied) < a.examples:
        x = example(rng, TEMPLATES + TOTAL_FIRST, PHRASES, "train")
        if x["text"] not in reserved:
            varied.append(x)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("train-varied", varied), ("test", test)):
        body = "".join(json.dumps(x) + "\n" for x in rows).encode()
        (a.out / f"{name}.jsonl").write_bytes(body)
        print(f"{hashlib.sha256(body).hexdigest()}  {name}.jsonl  {len(rows)}")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def chat_prompt(text):
    """ChatML, exactly as llama-server renders it with `--chat-template chatml`."""
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def mapped_weights(checkpoint):
    """The tensors of a bf16 checkpoint as pages of its own file, read when they are used."""
    import numpy
    import torch

    path = checkpoint / "model.safetensors"
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    pages = torch.from_numpy(numpy.memmap(path, numpy.int16, "c", 8 + size)).view(torch.bfloat16)
    weights = {}
    for name, t in header.items():
        if name != "__metadata__":
            assert t["dtype"] == "BF16", (name, t["dtype"])
            begin, end = (x // 2 for x in t["data_offsets"])
            weights[name] = pages[begin:end].view(t["shape"])
    return weights


def widen_on_use(model):
    """Let a frozen bf16 model compute in fp32, with one small buffer instead of an fp32 copy.

    AVX2 has no fast bf16 kernels, so each weight is widened just before it is used, in the
    forward and again in the backward pass, and never kept.
    """
    import torch

    buffer = torch.empty(1 << 20)

    def wide(weight):
        return buffer[: weight.numel()].view(weight.shape).copy_(weight)

    class FrozenLinear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            ctx.weight = weight
            return torch.nn.functional.linear(x, wide(weight))

        @staticmethod
        def backward(ctx, grad):
            return grad @ wide(ctx.weight), None

    def linear(module):
        assert module.bias is None
        parts = module.weight.detach().split(buffer.numel() // module.in_features)
        return lambda x: torch.cat([FrozenLinear.apply(x, part) for part in parts], -1)

    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = linear(module)
        elif isinstance(module, torch.nn.Embedding):
            table = module.weight.detach()
            module.forward = lambda ids, table=table: table[ids].float()


def return_freed_memory():
    """Make glibc give freed buffers back at once. It saves memory and costs speed."""
    libc = ctypes.CDLL(None)
    if hasattr(libc, "mallopt"):
        for option, value in ((-3, 1 << 18), (-1, 1 << 18), (-8, 1)):  # mmap, trim, arenas
            libc.mallopt(option, value)


def load_base(a):
    """The frozen base, computing in fp32.

    Mapped, its pages belong to a file, so the kernel can drop them under pressure instead of
    killing the job. Nothing writes to them, because only the adapter is trained.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    if not a.mapped:
        return AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    if not a.keep_buffers:
        return_freed_memory()
    config = AutoConfig.from_pretrained(a.base)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model.load_state_dict(mapped_weights(a.base), strict=False, assign=True)
    model.tie_weights()
    # Not part of a checkpoint, so it is still on the meta device.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
    widen_on_use(model)
    return model


def with_adapter(model, a):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=a.rank,
        lora_alpha=2 * a.rank,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.train()
    if a.checkpointing:
        model.activation_checkpointing_enable({"use_reentrant": False})
    return model


def loss_of(model, batch, pad_id):
    """Cross-entropy over the answer tokens only; the other logits are never computed."""
    import torch

    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    answer = torch.zeros((len(batch), width), dtype=torch.bool)
    for i, (row, start) in enumerate(batch):
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
        answer[i, start : len(row)] = True
    causal = model.get_base_model()
    hidden = causal.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    logits = causal.lm_head(hidden[:, :-1][answer[:, 1:]])
    return torch.nn.functional.cross_entropy(logits, ids[:, 1:][answer[:, 1:]])


def fit(model, batches, lr, pad_id):
    """One optimizer step per batch, linear warm-up over 10 steps, then linear decay."""
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    losses, seconds = [], []
    for step, batch in enumerate(batches):
        t0 = time.time()
        scale = min(1.0, (step + 1) / 10) * (1 - step / len(batches))
        for group in opt.param_groups:
            group["lr"] = lr * scale
        loss = loss_of(model, batch, pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(round(loss.item(), 4))
        seconds.append(time.time() - t0)
        if step % 10 == 0:
            print(f"step {step} loss {losses[-1]} {seconds[-1]:.2f} s", file=sys.stderr, flush=True)
    return losses, seconds


def report(a, model, sampler, batches, losses, seconds, extra):
    import peft
    import torch
    import transformers

    sampler.done.set()
    sampler.join()
    tokens = sum(len(ids) for b in batches for ids, _ in b)
    # The first step also pays for page faults and kernel selection.
    steady = sum(seconds[1:]) or seconds[0]
    steady_tokens = sum(len(ids) for b in batches[1:] for ids, _ in b) or tokens
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    r = {
        "date": time.strftime("%Y-%m-%d"),
        "host": host_facts(),
        "versions": {m.__name__: m.__version__ for m in (torch, transformers, peft)},
        "base": a.base.name,
        "base_sha256": sha256(a.base / "model.safetensors"),
        "mapped_base": a.mapped,
        "keep_buffers": a.keep_buffers,
        "checkpointing": a.checkpointing,
        "threads": a.threads,
        "rank": a.rank,
        "batch": a.batch,
        "trained_parameters": trained,
        "steps": len(batches),
        "examples": sum(len(b) for b in batches),
        "tokens": tokens,
        "train_s": round(sum(seconds), 1),
        "tokens_per_s": round(steady_tokens / steady, 1),
        "loss_first": losses[0],
        "loss_last10_mean": round(sum(losses[-10:]) / len(losses[-10:]), 4),
        **sampler.report(),
        **extra,
    }
    print(json.dumps(r, indent=1))
    return r


def start(a):
    import torch

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    sampler = MemorySampler(os.getpid())
    sampler.start()
    return with_adapter(load_base(a), a), sampler


def cost(a):
    """Time a few steps on examples of a fixed length: a prompt of filler and a real answer."""
    model, sampler = start(a)
    rng = random.Random(a.seed)
    rows = [
        ([rng.randrange(300, 40000) for _ in range(a.tokens)], a.tokens - a.answer_tokens)
        for _ in range(a.steps * a.batch)
    ]
    batches = [rows[i : i + a.batch] for i in range(0, len(rows), a.batch)]
    losses, seconds = fit(model, batches, a.lr, 0)
    report(a, model, sampler, batches, losses, seconds, {"tokens_per_example": a.tokens})


def train(a):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.base)
    rows = []
    source = a.data / ("train-varied.jsonl" if a.varied else "train.jsonl")
    for x in read_jsonl(source)[: a.examples]:
        prompt = tokenizer.encode(chat_prompt(x["text"]))
        rows.append((prompt + tokenizer.encode(x[a.task] + "<|im_end|>"), len(prompt)))
    random.Random(a.seed).shuffle(rows)
    batches = [rows[i : i + a.batch] for i in range(0, len(rows), a.batch)]
    model, sampler = start(a)
    losses, seconds = fit(model, batches, a.lr, tokenizer.eos_token_id)
    model.save_pretrained(a.out)
    weights = a.out / "adapter_model.safetensors"
    extra = {
        "task": a.task,
        "learning_rate": a.lr,
        "train_set": source.stem,
        "train_sha256": sha256(source),
        "adapter_sha256": sha256(weights),
        "adapter_bytes": weights.stat().st_size,
    }
    r = report(a, model, sampler, batches, losses, seconds, extra)
    (a.out / "report.json").write_text(json.dumps({**r, "losses": losses}, indent=1) + "\n")


def load_trained(a):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    torch.set_num_threads(a.threads)
    model = PeftModel.from_pretrained(load_base(a), a.adapter).eval()
    return AutoTokenizer.from_pretrained(a.base), model


def generate(a):
    """Greedy answers from the PEFT model, the reference the engine is compared with."""
    import torch

    tokenizer, model = load_trained(a)
    answers = []
    with torch.inference_mode():
        for x in read_jsonl(a.data / "test.jsonl")[:: a.every]:
            ids = tokenizer(chat_prompt(x["text"]), return_tensors="pt")
            out = model.generate(
                **ids, max_new_tokens=48, do_sample=False, eos_token_id=2, pad_token_id=0
            )
            new = out[0, ids["input_ids"].shape[1] :].tolist()
            answers.append(
                {
                    "text": x["text"],
                    "want": x[a.task],
                    "got": tokenizer.decode(new, skip_special_tokens=True),
                    "prompt_ids": ids["input_ids"][0].tolist(),
                }
            )
    a.out.write_text(json.dumps(answers, indent=1) + "\n")
    print(f"{sum(x['got'] == x['want'] for x in answers)} of {len(answers)} exact")


def score(a):
    """Exact answers on the unquantized base, and how much of the loss is the end token.

    An answer counts as exact when the wanted token is the most likely one at every position,
    because greedy decoding then writes it. That takes one forward pass per test sentence.
    """
    import torch

    tokenizer, model = load_trained(a)
    result = {}
    with torch.inference_mode():
        for x in read_jsonl(a.data / "test.jsonl"):
            prompt = tokenizer.encode(chat_prompt(x["text"]))
            want = torch.tensor(tokenizer.encode(x[a.task] + "<|im_end|>"))
            ids = torch.cat([torch.tensor(prompt), want])[None]
            logits = model(input_ids=ids).logits[0, len(prompt) - 1 : -1]
            loss = torch.nn.functional.cross_entropy(logits, want, reduction="none")
            r = result.setdefault(
                x["split"], {"n": 0, "exact": 0, "end_token_loss": 0.0, "other_tokens_loss": 0.0}
            )
            r["n"] += 1
            r["exact"] += int((logits.argmax(-1) == want).all())
            r["end_token_loss"] += loss[-1].item()
            r["other_tokens_loss"] += loss[:-1].sum().item()
    for r in result.values():  # the losses as means per answer
        for key in ("end_token_loss", "other_tokens_loss"):
            r[key] = round(r[key] / r["n"], 4)
    adapter = sha256(a.adapter / "adapter_model.safetensors")
    head = {"base": a.base.name, "adapter_sha256": adapter, "task": a.task}
    print(json.dumps({**head, **result}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--examples", type=int, default=1000)
    p.add_argument("--test-examples", type=int, default=120)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(run=write_data)

    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--base", type=Path, required=True, help="Hugging Face checkpoint directory")
    model.add_argument("--threads", type=int, default=2)
    model.add_argument("--mapped", action="store_true", help="map the frozen base from disk")
    model.add_argument(
        "--keep-buffers",
        action="store_true",
        help="with --mapped: let glibc keep freed buffers, which is faster but takes more memory",
    )

    fitting = argparse.ArgumentParser(add_help=False, parents=[model])
    fitting.add_argument("--rank", type=int, default=8)
    fitting.add_argument("--batch", type=int, default=8)
    fitting.add_argument("--lr", type=float, default=1e-3)
    fitting.add_argument("--seed", type=int, default=7)
    fitting.add_argument("--checkpointing", action="store_true")

    p = sub.add_parser("cost", parents=[fitting])
    p.add_argument("--tokens", type=int, required=True, help="tokens per example")
    p.add_argument("--answer-tokens", type=int, default=64)
    p.add_argument("--steps", type=int, default=4)
    p.set_defaults(run=cost)

    p = sub.add_parser("train", parents=[fitting])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--task", choices=["record", "line"], required=True)
    p.add_argument("--varied", action="store_true", help="train on train-varied.jsonl")
    p.add_argument("--examples", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=train)

    trained = argparse.ArgumentParser(add_help=False, parents=[model])
    trained.add_argument("--data", type=Path, required=True)
    trained.add_argument("--adapter", type=Path, required=True)
    trained.add_argument("--task", choices=["record", "line"], required=True)

    p = sub.add_parser("score", parents=[trained])
    p.set_defaults(run=score)

    p = sub.add_parser("generate", parents=[trained])
    p.add_argument("--every", type=int, default=3, help="use every n-th test example")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=generate)

    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
