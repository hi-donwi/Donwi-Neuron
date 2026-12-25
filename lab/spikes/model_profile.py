#!/usr/bin/env python3
"""Spike A harness: profile a GGUF model under llama-server on CPU.

Standard library only; it installs nothing. For each model and context size it starts one
llama-server, samples its memory every 50 ms, and sends a long synthetic prompt, a small
schema-constrained extraction corpus, and answers shaped like the composer's. It writes one
JSON report. A server that dies or a request that times out is a result, not a crash.

    python3 -I model_profile.py --store <ollama-store> --server <llama-server> \
        --out <report.json> --model smollm2:135m --model path/to/model.gguf \
        --server-args "--cache-ram 0"
"""

import argparse
import hashlib
import http.client
import json
import os
import platform
import shlex
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok", "error", "pending"]},
        "count": {"type": "integer"},
    },
    "required": ["status", "count"],
    "additionalProperties": False,
}

# Synthetic, public-safe extraction corpus: (text, expected object).
CORPUS = []
for n, s in [
    (1, "ok"),
    (2, "error"),
    (3, "pending"),
    (4, "ok"),
    (5, "error"),
    (6, "pending"),
    (7, "ok"),
    (8, "error"),
    (9, "pending"),
    (10, "ok"),
    (12, "error"),
    (15, "pending"),
    (20, "ok"),
    (25, "error"),
    (31, "pending"),
    (42, "ok"),
    (50, "error"),
    (64, "pending"),
    (77, "ok"),
    (99, "error"),
]:
    CORPUS.append(
        (
            f"The batch finished with status {s} after processing {n} items.",
            {"status": s, "count": n},
        )
    )

# Harder cases: distractor numbers; the count is the number of items processed, not the date,
# the batch size, or the retry count.
for n, s_ in [
    (26, "error"),
    (8, "ok"),
    (131, "pending"),
    (47, "ok"),
    (3, "error"),
    (58, "pending"),
    (12, "ok"),
    (90, "error"),
    (19, "pending"),
    (66, "ok"),
    (5, "pending"),
    (73, "error"),
    (28, "ok"),
    (14, "error"),
    (101, "ok"),
    (35, "pending"),
    (2, "ok"),
    (81, "error"),
    (44, "pending"),
    (9, "error"),
]:
    CORPUS.append(
        (
            f"On 3 Dec, {n + 14} of {n + 40} jobs were retried twice. The run ended with "
            f"status {s_}; the processed count was {n}.",
            {"status": s_, "count": n},
        )
    )


# The static prefix is the cached part of a neuron's prompt. Fresh tokens are what each request
# adds: a short question, or the 900-token retrieval budget drafted in docs/architecture.md.
PREFIX_TOKENS = 500
FRESH_TOKENS = (256, 900)
ANSWER_TOKENS = 100


def resolve_blob(store, name):
    if name.endswith(".gguf"):
        return name, None
    repo, tag = name.split(":")
    mpath = os.path.join(store, "manifests/registry.ollama.ai/library", repo, tag)
    with open(mpath) as f:
        man = json.load(f)
    for layer in man["layers"]:
        if layer["mediaType"] == "application/vnd.ollama.image.model":
            digest = layer["digest"]
            return os.path.join(store, "blobs", digest.replace(":", "-")), digest
    raise SystemExit(f"no model layer in {mpath}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def proc_fields(path, names):
    """Read `Name: value kB` lines from a /proc file."""
    found = {}
    with open(path) as f:
        for line in f:
            key, _, rest = line.partition(":")
            if key in names:
                found[key] = int(rest.split()[0])
    return found


def memory_kib(pid):
    """Memory of one process in KiB, or None once it is gone.

    RSS counts mapped model pages, which the kernel can drop and read again. Anonymous memory
    (KV cache, compute buffers, repacked weights) cannot be dropped without swap, so on a small
    machine it is the number that decides whether a model fits. Only Linux reports the split.
    """
    try:
        if sys.platform == "linux":
            f = proc_fields(f"/proc/{pid}/status", {"VmRSS", "VmHWM", "RssAnon"})
            avail = proc_fields("/proc/meminfo", {"MemAvailable"})["MemAvailable"]
            return {"rss": f["VmRSS"], "hwm": f["VmHWM"], "anon": f["RssAnon"], "avail": avail}
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
        return {"rss": int(out.stdout.strip())}
    except (OSError, KeyError, ValueError):
        return None


class MemorySampler(threading.Thread):
    """Samples one process every 50 ms and keeps the extremes."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.done = pid, threading.Event()
        self.rss = self.hwm = self.anon = 0
        self.avail = None

    def run(self):
        while not self.done.wait(0.05):
            m = memory_kib(self.pid)
            if m is None:
                continue
            self.rss = max(self.rss, m["rss"])
            self.hwm = max(self.hwm, m.get("hwm", 0))
            self.anon = max(self.anon, m.get("anon", 0))
            if "avail" in m:
                self.avail = min(m["avail"], self.avail or m["avail"])

    def report(self):
        r = {"rss_peak_sampled_kib": self.rss}
        if self.hwm:
            r["rss_peak_kernel_kib"] = self.hwm
            r["anon_peak_sampled_kib"] = self.anon
            r["host_available_min_kib"] = self.avail
        return r


def major_faults(pid):
    """Pages the process had to read from disk again (Linux)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rpartition(")")[2].split()[9])
    except (OSError, IndexError, ValueError):
        return None


def cpu_ticks():
    """Host CPU time per state (Linux): user nice system idle iowait irq softirq steal."""
    try:
        with open("/proc/stat") as f:
            return [int(x) for x in f.readline().split()[1:9]]
    except OSError:
        return None


def host_facts():
    facts = {"machine": platform.machine(), "system": platform.system(), "cpus": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as f:
            facts["cpu"] = next(x.split(":")[1].strip() for x in f if x.startswith("model name"))
        facts["memory_kib"] = proc_fields("/proc/meminfo", {"MemTotal"})["MemTotal"]
        facts["swap_kib"] = proc_fields("/proc/meminfo", {"SwapTotal"})["SwapTotal"]
    except (OSError, StopIteration):
        pass
    return facts


def post(port, path, body, timeout=900):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(port, prompt, max_tokens, schema=True, timeout=900):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "r", "strict": True, "schema": SCHEMA},
        }
    return post(port, "/v1/chat/completions", body, timeout)


def answer_probe(port, fresh_tokens, runs, timeout):
    """Time a 100-token answer behind a cached prefix and `fresh_tokens` of new text."""

    def filler(unit, tokens):
        n = len(post(port, "/tokenize", {"content": unit.format(1, 11)})["tokens"])
        return max(1, round(tokens / n))

    rule = "Rule {}: state only what note {} says. "
    note = "Note {}: pump {} was checked. "
    prefix = "".join(rule.format(i, i + 10) for i in range(filler(rule, PREFIX_TOKENS)))
    count = filler(note, fresh_tokens)
    rows = []
    for run in range(runs + 1):
        text = "".join(note.format(i, run * 100 + i) for i in range(count))
        t0 = time.time()
        r = post(
            port,
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": prefix},
                    {"role": "user", "content": text},
                ],
                "temperature": 0,
                "max_tokens": ANSWER_TOKENS,
                "ignore_eos": True,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout,
        )
        tm = r["timings"]
        rows.append(
            {
                "cached_tokens": tm["cache_n"],
                "fresh_tokens": tm["prompt_n"],
                "first_token_s": round(tm["prompt_ms"] / 1000, 2),
                "output_tokens": tm["predicted_n"],
                "answer_s": round(time.time() - t0, 2),
            }
        )
    first, *warm = rows  # the first request fills the cache, unless an earlier probe did
    return {
        "cached_tokens": warm[-1]["cached_tokens"],
        "fresh_tokens": warm[-1]["fresh_tokens"],
        "output_tokens": warm[-1]["output_tokens"],
        "first_token_p50_s": statistics.median(x["first_token_s"] for x in warm),
        "answer_p50_s": statistics.median(x["answer_s"] for x in warm),
        "first_request": {k: first[k] for k in ("cached_tokens", "fresh_tokens", "first_token_s")},
    }


class Server:
    """One CPU-only llama-server on a free loopback port, with its memory sampled."""

    def __init__(self, binary, model, ctx, threads, args=(), slots=1):
        self.port = free_port()
        cmd = ["nice", "-n", "10", binary, "-m", model, "-c", str(ctx), "-np", str(slots)]
        cmd += ["-t", str(threads), "--device", "none", "--n-gpu-layers", "0"]
        cmd += ["--host", "127.0.0.1", "--port", str(self.port), "--jinja", "--no-webui", *args]
        self.started = time.time()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.sampler = MemorySampler(self.proc.pid)
        self.sampler.start()

    def wait(self, timeout=900):
        """Return the seconds until the server was healthy."""
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError("the server exited")
            if time.time() - self.started > timeout:
                raise RuntimeError("the server did not become healthy")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2).read()
                return round(time.time() - self.started, 2)
            except OSError:
                time.sleep(0.1)

    def stop(self):
        self.sampler.done.set()
        self.sampler.join()
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()


def run_one(server, blob, ctx, long_runs, threads, cases, server_args, timeout):
    ticks = cpu_ticks()
    running = Server(server, blob, ctx, threads, server_args)
    proc, port = running.proc, running.port
    result = {"ctx": ctx}
    phase, faults = "load", None
    try:
        result["load_s"] = running.wait(timeout)
        idle = memory_kib(proc.pid) or {}
        result["rss_idle_kib"] = idle.get("rss")
        result["anon_idle_kib"] = idle.get("anon")
        loaded_faults = major_faults(proc.pid)

        # Calibrate filler so the prompt is about 90 percent of the context.
        phase = "long prompt"
        unit = "The quick brown fox jumps over the lazy dog. "
        toks = len(post(port, "/tokenize", {"content": unit})["tokens"])
        reps = int(ctx * 0.9 / toks)
        prompt = (unit * reps) + '\nReply with the JSON object {"status":"ok","count":1}.'
        runs = []
        for _ in range(long_runs):
            t1 = time.time()
            r = chat(port, prompt, 24, timeout=timeout)
            tm = r.get("timings", {})
            runs.append(
                {
                    "wall_s": round(time.time() - t1, 2),
                    "prompt_tokens": r["usage"]["prompt_tokens"],
                    "completion_tokens": r["usage"]["completion_tokens"],
                    "prompt_tps": round(tm.get("prompt_per_second", 0), 1),
                    "gen_tps": round(tm.get("predicted_per_second", 0), 1),
                    "finish": r["choices"][0]["finish_reason"],
                }
            )
        result["long_runs"] = runs

        # Schema-constrained extraction corpus: validity and accuracy.
        phase = "corpus"
        valid = exact = trunc = 0
        fails = []
        lat = []
        for text, want in CORPUS[:cases]:
            t1 = time.time()
            r = chat(port, "Extract status and item count as JSON. " + text, 48, timeout=timeout)
            lat.append(time.time() - t1)
            ch = r["choices"][0]
            if ch["finish_reason"] == "length":
                trunc += 1
            try:
                got = json.loads(ch["message"]["content"])
                ok = (
                    isinstance(got, dict)
                    and set(got) == {"status", "count"}
                    and got["status"] in SCHEMA["properties"]["status"]["enum"]
                    and isinstance(got["count"], int)
                    and not isinstance(got["count"], bool)
                )
            except Exception:
                got, ok = None, False
            valid += ok
            if ok and got == want:
                exact += 1
            elif len(fails) < 3:
                fails.append({"text": text, "got": ch["message"]["content"][:120]})
        if lat:
            result["corpus"] = {
                "n": len(lat),
                "schema_valid": valid,
                "exact_match": exact,
                "truncated": trunc,
                "latency_p50_s": round(statistics.median(lat), 2),
                "latency_max_s": round(max(lat), 2),
                "sample_failures": fails,
            }
            phase = "answers"
            result["answers"] = [answer_probe(port, n, 3, timeout) for n in FRESH_TOKENS]
        faults = major_faults(proc.pid)
    except (OSError, RuntimeError, http.client.HTTPException) as e:
        time.sleep(1)  # let a killed server be reaped, so its signal is known
        result["failed"] = {"phase": phase, "error": str(e), "server_exit": proc.poll()}
        faults = major_faults(proc.pid)
    finally:
        running.stop()
        result.update(running.sampler.report())
        if faults is not None and "load_s" in result:
            result["major_faults_after_load"] = faults - (loaded_faults or 0)
        now = cpu_ticks()
        if ticks and now:
            spent = [b - a for a, b in zip(ticks, now, strict=True)]
            result["cpu_steal_share"] = round(spent[7] / max(1, sum(spent)), 4)
            result["cpu_iowait_share"] = round(spent[4] / max(1, sum(spent)), 4)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="", help="Ollama store that holds the name:tag models")
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True, help="name:tag or a .gguf path")
    ap.add_argument("--ctx", type=int, action="append")
    ap.add_argument("--long-runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cases", type=int, default=len(CORPUS), help="0 skips corpus and answers")
    ap.add_argument("--server-args", default="", help="more llama-server flags, one string")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per request")
    a = ap.parse_args()
    server_args = shlex.split(a.server_args)
    report = {
        "date": time.strftime("%Y-%m-%d"),
        "host": host_facts(),
        "server": a.server,
        "server_args": server_args,
        "threads": a.threads,
        "load_avg_start": os.getloadavg(),
        "models": [],
    }
    ver = subprocess.run([a.server, "--version"], capture_output=True, text=True)
    report["server_version"] = (ver.stdout + ver.stderr).strip().splitlines()[:2]
    for name in a.model:
        blob, digest = resolve_blob(a.store, name)
        m = {
            "model": name,
            "manifest_digest": digest,
            "blob_bytes": os.path.getsize(blob),
            "blob_sha256": sha256(blob),
            "runs": [],
        }
        for ctx in a.ctx or [2048, 4096]:
            if os.getloadavg()[0] > 8:
                print("load above 8, waiting", file=sys.stderr)
                while os.getloadavg()[0] > 8:
                    time.sleep(10)
            print(f"{name} ctx={ctx}", file=sys.stderr, flush=True)
            m["runs"].append(
                run_one(
                    a.server, blob, ctx, a.long_runs, a.threads, a.cases, server_args, a.timeout
                )
            )
            with open(a.out, "w") as f:
                json.dump({**report, "models": report["models"] + [m]}, f, indent=1)
        report["models"].append(m)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
