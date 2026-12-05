#!/usr/bin/env python3
"""Spike A harness: profile a GGUF model under llama-server on CPU.

Standard library only; it installs nothing. For each model and context size it starts one
llama-server, samples process RSS every 50 ms, sends a long synthetic prompt and a small
schema-constrained extraction corpus, and writes one JSON report.

    python3 -I model_profile.py --store <ollama-store> --server <llama-server> \
        --out <report.json> --model smollm2:135m --model qwen3:0.6b
"""

import argparse
import hashlib
import json
import os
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


def resolve_blob(store, name):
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


def rss_kib(pid):
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    try:
        return int(out.stdout.strip())
    except ValueError:
        return 0


def post(port, path, body, timeout=900):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(port, prompt, max_tokens, schema=True):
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
    return post(port, "/v1/chat/completions", body)


def run_one(server, blob, ctx, long_runs, threads):
    port = free_port()
    cmd = [
        "nice",
        "-n",
        "10",
        server,
        "-m",
        blob,
        "-c",
        str(ctx),
        "-np",
        "1",
        "-t",
        str(threads),
        "--device",
        "none",
        "--n-gpu-layers",
        "0",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--jinja",
        "--no-webui",
    ]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    peak = [0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], rss_kib(proc.pid))
            time.sleep(0.05)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    result = {"ctx": ctx}
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("server did not become healthy")
        result["load_s"] = round(time.time() - t0, 2)
        result["rss_idle_kib"] = rss_kib(proc.pid)

        # Calibrate filler so the prompt is about 90 percent of the context.
        unit = "The quick brown fox jumps over the lazy dog. "
        toks = len(post(port, "/tokenize", {"content": unit})["tokens"])
        reps = int(ctx * 0.9 / toks)
        prompt = (unit * reps) + '\nReply with the JSON object {"status":"ok","count":1}.'
        runs = []
        for _ in range(long_runs):
            t1 = time.time()
            r = chat(port, prompt, 24)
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
        valid = exact = trunc = 0
        fails = []
        lat = []
        for text, want in CORPUS:
            t1 = time.time()
            r = chat(port, "Extract status and item count as JSON. " + text, 48)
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
        n = len(CORPUS)
        lat.sort()
        result["corpus"] = {
            "n": n,
            "schema_valid": valid,
            "exact_match": exact,
            "truncated": trunc,
            "latency_p50_s": round(statistics.median(lat), 2),
            "latency_max_s": round(lat[-1], 2),
            "sample_failures": fails,
        }
    finally:
        stop.set()
        th.join()
        result["rss_peak_sampled_kib"] = peak[0]
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--ctx", type=int, action="append")
    ap.add_argument("--long-runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    report = {
        "date": time.strftime("%Y-%m-%d"),
        "server": a.server,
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
            m["runs"].append(run_one(a.server, blob, ctx, a.long_runs, a.threads))
            with open(a.out, "w") as f:
                json.dump({**report, "models": report["models"] + [m]}, f, indent=1)
        report["models"].append(m)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
