"""Long-context test, one cold request per trial, CPS E.5."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


MODEL = os.getenv("MODEL", "gemma-4-31B-v2")
BASE = os.getenv("BASE", "http://localhost:8000")
INPUT = 261120
OUTPUT = 1024
HERE = Path(__file__).resolve().parent


def api(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(BASE + path, data, {
        "Authorization": "Bearer " + os.environ["VLLM_API_KEY"],
        "Content-Type": "application/json",
    })
    return urllib.request.urlopen(request, timeout=900)


def snapshot(name):
    with api("/metrics") as response:
        metrics = [line.decode().strip() for line in response if line.startswith((
            b"vllm:num_requests_running{", b"vllm:num_requests_waiting{", b"vllm:request_success_total{",
            b"vllm:prefix_cache_hits_total{", b"vllm:kv_cache_usage_perc{", b"vllm:num_preemptions_total{"))]
    (HERE / name).write_text("\n".join(metrics))
    if any(float(x.split()[-1]) for x in metrics if x.startswith("vllm:num_requests_")):
        raise RuntimeError("Concurrent traffic detected")


def measure(index, tokens):
    snapshot(f"before-{index}.txt")
    row = dict(index=index, timestamp=time.time())
    parts = []
    start = time.perf_counter()
    try:
        with api("/v1/completions",dict(model=MODEL, prompt=tokens, temperature=0,
                 stream=True, stream_options={"include_usage":True}, ignore_eos=True,
                 max_tokens=OUTPUT)) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    row["done"] = True
                    break
                event = json.loads(line[6:])
                if event.get("error"):
                    raise ValueError("Server signalled a streaming error")
                if event.get("id"):
                    row["id"] = event["id"]
                if event.get("choices"):
                    choice = event["choices"][0]
                    if choice.get("text") and "ttft_s" not in row:
                        row["ttft_s"] = time.perf_counter()-start
                    parts.append(choice.get("text") or "")
                    if choice.get("finish_reason"):
                        row["reason"] = choice["finish_reason"]
                if event.get("usage"):
                    row["usage"] = event["usage"]
        if "id" not in row:
            row["id"] = event.get("id")
    except Exception as exc:
        row["error"] = str(exc)[:240]
    row["total_s"] = time.perf_counter()-start
    row["text"] = "".join(parts)
    usage = row.get("usage",{})
    row["complete"] = bool(row.get("text") and row.get("done") and row.get("reason") == "length" and row.get("ttft_s") and usage.get("prompt_tokens")==INPUT
                           and usage.get("completion_tokens")==OUTPUT and "error" not in row)
    row["within_704s"] = row["complete"] and row["total_s"] <= 704
    print(json.dumps(row), flush=True)
    return row


if __name__ == "__main__":
    with api("/v1/models") as response:
        limit = next(m["max_model_len"] for m in json.load(response)["data"] if m["id"]==MODEL)
    if limit < INPUT + OUTPUT:
        raise ValueError("Context too short")
    config = Path("/model/tokenizer.json")
    if hashlib.sha256(config.read_bytes()).hexdigest() != "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f":
        raise ValueError("Tokenizer differs from the reference run")
    prompts = [json.loads((HERE / f"input-{i}.json").read_bytes()) for i in range(1, 4)]
    if any(len(prompt) != INPUT for prompt in prompts):
        raise ValueError("Prompt length mismatch")
    gpu = subprocess.check_output(["nvidia-smi", "-L"], text=True).strip()
    details = dict(model=MODEL, max_model_len=limit, gpu=gpu, pod=os.environ.get("HOSTNAME"),
                   tokenizer_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                   input_tokens=INPUT, output_tokens=OUTPUT, temperature=0, ignore_eos=True,
                   concurrency=1, prefix_caching=False, warmups=0)
    (HERE / "config.json").write_text(json.dumps(details,indent=2))
    for trial, prompt in enumerate(prompts, 1):
        measure(trial,prompt)
    snapshot("after.txt")

