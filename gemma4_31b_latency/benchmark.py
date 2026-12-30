import hashlib
import json
import os
import random
import time
import urllib.request

MODEL = os.getenv("MODEL", "gemma-4-31B")
BASE = os.getenv("BASE", "http://localhost:8000")


def api(path, payload):
    request = urllib.request.Request(BASE + path, json.dumps(payload).encode(), {
        "Authorization": "Bearer " + os.environ["VLLM_API_KEY"],
        "Content-Type": "application/json",
    })
    return urllib.request.urlopen(request, timeout=600)


def generate():
    rng = random.Random(314159)
    prefixes = set()
    for index in range(255):
        records = [
            f"Station {station}: temperature {rng.randrange(10, 45)} C, humidity {rng.randrange(20, 95)} percent."
            for station in range(150)
        ]
        prompt = f"{rng.getrandbits(96):024x} Weather survey. Analyze trends and anomalies in these synthetic observations.\n" + "\n".join(records)
        with api("/tokenize", dict(model=MODEL, prompt=prompt, add_special_tokens=True)) as response:
            tokens = json.load(response)["tokens"][:2048]
        prefix = tuple(tokens[:16])
        if len(tokens) != 2048 or prefix in prefixes:
            raise ValueError("Invalid length or repeated first cache block")
        prefixes.add(prefix)
        print(json.dumps(tokens), flush=True)


def measure(tokens):
    payload = dict(model=MODEL, prompt=tokens, max_tokens=4096, ignore_eos=True,
                   temperature=0, stream=True, stream_options={"include_usage": True})
    done = False
    request_id = reason = None
    parts = []
    first = None
    usage = None
    start = time.perf_counter()
    with api("/v1/completions", payload) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if event.get("error"):
                raise ValueError("Server signalled a streaming error")
            request_id = request_id or event.get("id")
            if event.get("choices"):
                choice = event["choices"][0]
                parts.append(choice.get("text") or "")
                reason = choice.get("finish_reason") or reason
            if first is None and event.get("choices") and event["choices"][0]["text"]:
                first = time.perf_counter() - start
            if event.get("usage"):
                usage = event["usage"]
    elapsed = time.perf_counter() - start
    row = dict(ttft_s=first, total_s=elapsed, usage=usage, text="".join(parts),
               done=done, id=request_id, reason=reason)
    if (not done or reason != "length" or not first or not usage or
            usage.get("prompt_tokens") != 2048 or usage.get("completion_tokens") != 4096):
        row["error"] = "Incomplete response"
    return row


if __name__ == "__main__":
    if os.getenv("GENERATE"):
        generate()
    else:
        with open(os.getenv("PROMPTS_FILE", "/tmp/gemma_latency_inputs.jsonl"), "rb") as source:
            data = source.read()
        assert hashlib.sha256(data).hexdigest() == os.environ["INPUT_HASH"]
        assert len(data.splitlines()) == 255
        for index, line in enumerate(data.splitlines()):
            row = dict(index=index, warmup=index < 5, timestamp=time.time())
            try:
                row.update(measure(json.loads(line)))
            except Exception as error:
                row["error"] = str(error)[:200]
            print(json.dumps(row), flush=True)
            if index < 5 and "error" in row:
                raise SystemExit(1)
