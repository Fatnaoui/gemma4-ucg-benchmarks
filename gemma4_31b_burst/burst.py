"""Single-server Gemma latency under synchronized arrival of 250 requests."""
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import aiohttp

base = os.getenv("BASE", "http://localhost:8000")
model = os.getenv("MODEL", "gemma-4-31B-v4")
folder = Path(__file__).resolve().parent


async def complete(session, body, index, gate):
    await gate.wait()
    start = time.monotonic()
    row = dict(index=index, warmup=index < 5, timestamp=time.time(), start=start)
    parts = []
    try:
        async with session.post(base + "/v1/completions", data=body) as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}: {(await response.text())[:170]}")
            async for line in response.content:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    row["done"] = True
                    break
                event = json.loads(line[6:])
                if event.get("error"):
                    raise ValueError("Server signalled a streaming error")
                if event.get("choices"):
                    choice = event["choices"][0]
                    if choice.get("text") and "ttft_s" not in row:
                        row["ttft_s"] = time.monotonic() - start
                    parts.append(choice.get("text") or "")
                    if choice.get("finish_reason"):
                        row["reason"] = choice["finish_reason"]
                if event.get("usage"):
                    row["usage"] = event["usage"]
                if event.get("id"):
                    row["id"] = event["id"]
        if not row.get("done") or row.get("reason") != "length":
            raise ValueError("Missing end of stream or invalid finish reason")
        usage = row["usage"]
        if "ttft_s" not in row or usage["prompt_tokens"] != 2048 or usage["completion_tokens"] != 4096:
            raise ValueError("Invalid response length or empty text")
    except Exception as exc:
        row["error"] = repr(exc)[:240]
    row["total_s"] = time.monotonic() - start
    row["text"] = "".join(parts)
    print(json.dumps(row), flush=True)
    return row


async def metrics(session, name):
    async with session.get(base + "/metrics") as res:
        res.raise_for_status()
        lines = (await res.text()).splitlines()
    (folder / name).write_text("\n".join(line for line in lines if line.startswith(
        ("vllm:num_requests_", "vllm:request_success_total", "vllm:prefix_cache_hits_total",
         "vllm:prompt_tokens_total", "vllm:generation_tokens_total", "vllm:num_preemptions_total"))))
    return sum(float(l.split()[-1]) for l in lines if l.startswith("vllm:request_success_total{"))


async def run():
    raw = (folder / "prompts.jsonl").read_bytes()
    prompts = [json.loads(line) for line in raw.splitlines()]
    assert len(prompts) == 255 and all(len(p) == 2048 for p in prompts)
    assert len({tuple(p[:16]) for p in prompts}) == 255
    gpu = subprocess.check_output(["nvidia-smi", "-L"], text=True).strip()
    (folder / "config.json").write_text(json.dumps(dict(model=model, gpu=gpu, pod=os.getenv("HOSTNAME"),
        sha256=hashlib.sha256(raw).hexdigest(), settings=os.getenv("SETTINGS","")), indent=2))
    headers = {"Authorization": "Bearer " + os.environ["VLLM_API_KEY"], "Content-Type": "application/json"}
    payloads = [json.dumps(dict(model=model,prompt=p,max_tokens=4096,ignore_eos=True,
        temperature=0,stream=True,stream_options={"include_usage":True})).encode() for p in prompts]
    async with aiohttp.ClientSession(headers=headers,connector=aiohttp.TCPConnector(limit=260),
                                    timeout=aiohttp.ClientTimeout(total=5400)) as session:
        initial = await metrics(session, "before.txt")
        gate = asyncio.Event()
        gate.set()
        for i in range(5):
            if "error" in await complete(session, payloads[i], i, gate):
                raise RuntimeError("Warm-up failed")
        if await metrics(session, "warm.txt") != initial + 5:
            raise RuntimeError("Unrelated traffic before release")
        gate.clear()
        tasks = [asyncio.create_task(complete(session, payloads[i], i, gate)) for i in range(5,255)]
        await asyncio.sleep(0)
        gate.set()
        rows = await asyncio.gather(*tasks)
        count = await metrics(session, "after.txt") - initial
    starts = [r["start"] for r in rows]
    duration = max(r["start"] + r["total_s"] for r in rows) - min(starts)
    valid = [r for r in rows if "error" not in r]
    summary = dict(completed=len(valid), failures=250-len(valid), server_requests=count,
                   dispatch_s=max(starts)-min(starts), batch_s=duration, completed_per_min=60*len(valid)/duration)
    if valid:
        for key in ["ttft_s","total_s"]:
            values = sorted(r[key] for r in valid)
            summary[key] = {f"p{p}":values[math.ceil(p*len(valid)/100)-1] for p in (50,90,95,99,100)}
    (folder / "summary.json").write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    asyncio.run(run())
