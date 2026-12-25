#!/usr/bin/env python3
"""Spikes B and C harness: what llama-server does with trained LoRA adapters.

Standard library only; it installs nothing. The adapters and the test set come from
adapter_training.py: two tasks over the same sentences, where the prompt never names the task.
An answer in the wrong format therefore means that the wrong adapter was used.

    python3 -I adapter_serving.py evaluate --server <llama-server> --model <base.gguf> \\
        --test <test.jsonl> --adapter record=<r.gguf> --adapter line=<l.gguf> --out <report.json>
    python3 -I adapter_serving.py evaluate --model <instruct.gguf> --shots <train.jsonl> ...
    python3 -I adapter_serving.py switch ...
    python3 -I adapter_serving.py crowd ... --slots 1 --slots 4
    python3 -I adapter_serving.py growth ...
"""

import argparse
import concurrent.futures
import http.client
import json
import random
import re
import shlex
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_profile import Server, host_facts, memory_kib, post, sha256  # noqa: E402

JOBS = ["import", "export", "backup", "restore", "reindex", "cleanup", "sync", "migration"]
SCHEMA = {
    "type": "object",
    "properties": {
        "job": {"type": "string", "enum": JOBS},
        "status": {"type": "string", "enum": ["ok", "error", "pending"]},
        "done": {"type": "integer"},
        "total": {"type": "integer"},
    },
    "required": ["job", "status", "done", "total"],
    "additionalProperties": False,
}
INSTRUCTION = (
    "Extract the job, its status, and how many units are done and in total, as JSON. Status is "
    "ok when the job finished without problems, error when it failed, and pending when it has "
    "not finished. "
)


class Engine(Server):
    """A server with named adapters. All are loaded; each request says which one it uses.

    `--lora-init-without-apply` is on unless `apply` is set. It does not make "no adapter" the
    default for a request (see `switch`), so everything here sends the full list.
    """

    def __init__(self, a, adapters, ctx=2048, slots=1, extra=(), apply=False):
        self.names = [name for name, _ in adapters]
        args = [*shlex.split(a.server_args), *extra]
        if adapters:
            args += ["--chat-template", "chatml", "--lora", ",".join(p for _, p in adapters)]
            args += [] if apply else ["--lora-init-without-apply"]
        super().__init__(a.server, a.model, ctx, a.threads, args, slots)
        self.load_s = self.wait()

    def only(self, name):
        """The request field that applies one adapter, or none of them."""
        return [{"id": i, "scale": float(n == name)} for i, n in enumerate(self.names)]

    def ask(self, text, lora=None, before=(), max_tokens=48, **more):
        messages = [*before, {"role": "user", "content": text}]
        body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, **more}
        if lora is not None:
            body["lora"] = lora
        t0 = time.time()
        r = post(self.port, "/v1/chat/completions", body)
        return r["choices"][0]["message"]["content"], r["timings"], time.time() - t0


def looks_like(text):
    """Which adapter wrote this answer, judged by its format alone."""
    if text.startswith('{"job":'):
        return "record"
    if text.split(" ")[0] in ("OK", "ERROR", "PENDING"):
        return "line"
    return None


def fields(text):
    """Job, status, done, and total of an answer in either format; None when it has neither."""
    try:
        x = json.loads(text)
        return x["job"], x["status"], x["done"], x["total"]
    except (ValueError, KeyError, TypeError):
        m = re.fullmatch(r"(OK|ERROR|PENDING) (\w+) (\d+)/(\d+)", text)
        return (m[2], m[1].lower(), int(m[3]), int(m[4])) if m else None


def right_parts(answers):
    """Which parts of the answers are right, so that a failure can be explained."""
    count = dict.fromkeys(["format", "job", "status", "numbers", "numbers_swapped"], 0)
    for got, want in answers:
        g, w = fields(got), fields(want)
        if g:
            count["format"] += 1
            count["job"] += g[0] == w[0]
            count["status"] += g[1] == w[1]
            count["numbers"] += g[2:] == w[2:]
            count["numbers_swapped"] += g[2:] == (w[3], w[2])
    return count


def median(values):
    return round(statistics.median(values), 3)


def p95(values):
    return round(sorted(values)[max(0, -(-len(values) * 95 // 100) - 1)], 3)


def ask_by_prompt(engine, text, shots):
    """The same task without an adapter: instruction, worked examples, and a JSON schema."""
    before = []
    for x in shots:
        before.append({"role": "user", "content": INSTRUCTION + x["text"]})
        before.append({"role": "assistant", "content": x["record"]})
    schema = {"name": "r", "strict": True, "schema": SCHEMA}
    got, t, s = engine.ask(
        INSTRUCTION + text,
        before=before,
        response_format={"type": "json_schema", "json_schema": schema},
        chat_template_kwargs={"enable_thinking": False},
    )
    try:
        got = json.dumps(json.loads(got), separators=(",", ":"))
    except ValueError:
        pass
    return got, t, s


def against_peft(engine, name, rows):
    """Does the converted adapter do what PEFT does? Prompt tokens and greedy answers, compared."""
    tokens = answers = 0
    for x in rows:
        messages = [{"role": "user", "content": x["text"]}]
        prompt = post(engine.port, "/apply-template", {"messages": messages})["prompt"]
        body = {"content": prompt, "add_special": True, "parse_special": True}
        tokens += post(engine.port, "/tokenize", body)["tokens"] == x["prompt_ids"]
        answers += engine.ask(x["text"], engine.only(name))[0] == x["got"]
    exact = sum(x["got"] == x["want"] for x in rows)
    return {"n": len(rows), "same_prompt": tokens, "same_answer": answers, "peft_exact": exact}


def evaluate(a, adapters, rows):
    """Exact answers on held-out sentences, per adapter or, without one, for a prompt."""
    arms, shots = {}, []
    if a.shots:
        shots = [json.loads(line) for line in a.shots.read_text().splitlines()[: a.shot_count]]
    with Engine(a, adapters) as engine:
        for name in engine.names or ["record"]:
            answers, times, wrong = {"seen": [], "unseen": []}, [], []
            for x in rows:
                if engine.names:
                    got, _, s = engine.ask(x["text"], engine.only(name))
                else:
                    got, _, s = ask_by_prompt(engine, x["text"], shots)
                times.append(s)
                answers[x["split"]].append((got, x[name]))
                if got != x[name]:
                    wrong.append({"text": x["text"], "want": x[name], "got": got[:120]})
            arms[name if engine.names else f"prompt, {len(shots)} examples"] = {
                **{
                    f"exact_{k}": f"{sum(g == w for g, w in v)}/{len(v)}"
                    for k, v in answers.items()
                },
                "right_parts": {k: right_parts(v) for k, v in answers.items()},
                "latency_p50_s": median(times),
                "sample_failures": wrong[:5],
            }
        for name, path in (x.split("=", 1) for x in a.peft):
            arms[name]["against_peft"] = against_peft(engine, name, json.loads(open(path).read()))
        if engine.names:
            bare = [engine.ask(x["text"], engine.only(None))[0] for x in rows[:20]]
            arms["no adapter"] = {
                "in_either_format": sum(looks_like(b) is not None for b in bare),
                "n": len(bare),
                "sample": bare[0][:120],
            }
    return {"arms": arms, **engine.sampler.report()}


def switch(a, adapters, rows):
    """Selection rules, the cost of changing adapter, and what each adapter adds in memory."""
    r = {}
    first, second = (name for name, _ in adapters)
    sample = rows[:: max(1, len(rows) // 12)][:12]
    with Engine(a, adapters) as engine:
        r["inventory"] = post_get(engine.port, "/lora-adapters")
        want = {
            n: [engine.ask(x["text"], engine.only(n), cache_prompt=False)[0] for x in sample]
            for n in (first, second, None)
        }
        both = [{"id": 0, "scale": 1.0}, {"id": 1, "scale": 1.0}]
        want["both"] = [engine.ask(x["text"], both, cache_prompt=False)[0] for x in sample]

        def same(name, lora, **more):
            """How many answers equal the reference answers of `name`."""
            got = [engine.ask(x["text"], lora, **more)[0] for x in sample]
            return sum(g == w for g, w in zip(got, want[name], strict=True))

        r["selection"] = {
            "n": len(sample),
            "formats_differ": sum(
                looks_like(x) == first and looks_like(y) == second
                for x, y in zip(want[first], want[second], strict=True)
            ),
            "no_field_is_base": same(None, None, cache_prompt=False),
            "empty_list_is_base": same(None, [], cache_prompt=False),
            "no_field_is_both": same("both", None, cache_prompt=False),
            "empty_list_is_both": same("both", [], cache_prompt=False),
            "unknown_id_is_base": same(None, [{"id": 99, "scale": 1.0}], cache_prompt=False),
            "both_at_once_formats": sorted({str(looks_like(x)) for x in want["both"]}),
        }
        # The same prompt under each adapter in turn: a cache that ignored the adapter would
        # carry the state of one into the answer of the other.
        turns = [(x, w, n) for i, x in enumerate(sample) for n, w in ((first, i), (second, i))] * 2
        r["selection"]["alternating_with_cache_ok"] = sum(
            engine.ask(x["text"], engine.only(n), cache_prompt=True)[0] == want[n][i]
            for x, i, n in turns
        )
        r["selection"]["alternating_with_cache_n"] = len(turns)

        post(engine.port, "/lora-adapters", [{"id": 0, "scale": 1.0}])
        r["selection"]["global_endpoint_sets_default"] = same(first, None, cache_prompt=False)
        r["selection"]["empty_list_follows_default"] = same(first, [], cache_prompt=False)
        post(engine.port, "/lora-adapters", [])
        r["selection"]["global_endpoint_resets"] = same(None, None, cache_prompt=False)

    with Engine(a, adapters, apply=True) as engine:
        got = [engine.ask(x["text"], cache_prompt=False)[0] for x in sample]
        r["selection"]["default_start_applies_both"] = sum(
            g == b for g, b in zip(got, want["both"], strict=True)
        )

    # Each request carries a cached prefix of about 500 tokens and one fresh sentence.
    rules = " ".join(f"Rule {i}: state only what note {i + 10} says." for i in range(36))
    prefix = [{"role": "system", "content": rules}]
    order = [first, first, first, first, second, first, second, first, second, second]
    for slots, ctx, label in ((1, 2048, "one_slot"), (2, 4096, "two_slots")):
        with Engine(a, adapters, ctx=ctx, slots=slots) as engine:
            for name in (second, first):
                engine.ask("Warm up.", engine.only(name), prefix, cache_prompt=True)
            cost, last = {"same": [], "changed": []}, first
            for i, name in enumerate(order * 2):
                _, t, wall = engine.ask(
                    rows[i]["text"], engine.only(name), prefix, max_tokens=8, cache_prompt=True
                )
                cost["same" if name == last else "changed"].append((t, wall))
                last = name
            r[f"switch_{label}"] = {
                k: {
                    "n": len(v),
                    "cached_tokens": median([t["cache_n"] for t, _ in v]),
                    "fresh_tokens": median([t["prompt_n"] for t, _ in v]),
                    "first_token_s": median([t["prompt_ms"] / 1000 for t, _ in v]),
                    # prompt_ms starts after a saved prompt was stored and restored; this does not.
                    "request_s": median([wall for _, wall in v]),
                }
                for k, v in cost.items()
            }
            r[f"switch_{label}"].update(engine.sampler.report())

    r["speed"], r["memory"] = {}, {}
    many = [(f"{n}{i}", path) for i in range(4) for n, path in adapters]
    for label, loaded in (("0", []), ("2", adapters), ("8", many)):
        with Engine(a, loaded) as engine:
            m = memory_kib(engine.proc.pid) or {}
            r["memory"][label] = {"load_s": engine.load_s, "idle_kib": m}
            if label != "2":
                continue
            for name in (None, first):
                runs = []
                for i in range(3):
                    text = f"Case {i}. " + rules
                    _, t, _ = engine.ask(
                        text, engine.only(name), max_tokens=64, ignore_eos=True, cache_prompt=False
                    )
                    runs.append(t)
                r["speed"][name or "no adapter"] = {
                    "prompt_tps": median([t["prompt_per_second"] for t in runs]),
                    "output_tps": median([t["predicted_per_second"] for t in runs]),
                }
    return r


def post_get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("GET", path)
    return json.loads(conn.getresponse().read())


def crowd(a, adapters, rows):
    """Concurrent requests that name different adapters: is every answer from the right one?"""
    first, second = (name for name, _ in adapters)
    out = []
    for slots in a.slots or [1, 2, 4]:
        with Engine(a, adapters, ctx=1024 * slots, slots=slots) as engine:
            for mix in ((first, second, None), (first,)):
                rng = random.Random(7)
                jobs = [(rng.choice(rows), rng.choice(mix)) for _ in range(a.requests)]
                want = [engine.ask(x["text"], engine.only(n))[0] for x, n in jobs]

                def send(job, engine=engine):
                    return engine.ask(job[0]["text"], engine.only(job[1]))

                t0 = time.time()
                with concurrent.futures.ThreadPoolExecutor(2 * slots) as pool:
                    got = list(pool.map(send, jobs))
                wall = time.time() - t0
                wrong = [
                    (n, g[0])
                    for (_, n), g in zip(jobs, got, strict=True)
                    if n and looks_like(g[0]) != n or not n and looks_like(g[0])
                ]
                out.append(
                    {
                        "slots": slots,
                        "clients": 2 * slots,
                        "adapters": len(mix),
                        "n": len(jobs),
                        "wrong_adapter": len(wrong),
                        "same_as_serial": sum(g[0] == w for g, w in zip(got, want, strict=True)),
                        "requests_per_s": round(len(jobs) / wall, 2),
                        "latency_p50_s": median([g[2] for g in got]),
                        "latency_p95_s": p95([g[2] for g in got]),
                        "sample_wrong": wrong[:3],
                    }
                )
    return {"runs": out}


def growth(a, adapters, rows):
    """Memory while distinct long prompts arrive, which is when the prompt cache in RAM fills."""
    seen = []
    with Engine(a, adapters) as engine:
        for i in range(a.requests):
            text = " ".join(x["text"] for x in (rows[i:] + rows[:i])[:50])
            try:
                _, t, _ = engine.ask(text, engine.only(None), max_tokens=1, cache_prompt=True)
            except (OSError, http.client.HTTPException) as e:
                time.sleep(1)
                seen.append({"failed": str(e), "server_exit": engine.proc.poll()})
                break
            seen.append({"prompt": t["prompt_n"] + t["cache_n"], **memory_kib(engine.proc.pid)})
    return {"requests": seen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["evaluate", "switch", "crowd", "growth"])
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--slots", type=int, action="append", help="crowd: slot counts to try")
    ap.add_argument("--requests", type=int, default=60, help="crowd and growth: request count")
    ap.add_argument(
        "--peft",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="evaluate: answers from `adapter_training.py generate` to compare with",
    )
    ap.add_argument("--shots", type=Path, help="evaluate without adapters: train.jsonl")
    ap.add_argument("--shot-count", type=int, default=3)
    ap.add_argument("--server-args", default="", help="more llama-server flags, one string")
    a = ap.parse_args()
    adapters = [tuple(x.split("=", 1)) for x in a.adapter]
    rows = [json.loads(line) for line in a.test.read_text().splitlines()]
    report = {
        "date": time.strftime("%Y-%m-%d"),
        "host": host_facts(),
        "command": a.command,
        "server_args": a.server_args,
        "model": {"path": a.model, "sha256": sha256(a.model)},
        "adapters": {n: {"path": p, "sha256": sha256(p)} for n, p in adapters},
        "test_sha256": sha256(a.test),
    }
    run = {"evaluate": evaluate, "switch": switch, "crowd": crowd, "growth": growth}[a.command]
    report["result"] = run(a, adapters, rows)
    a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
