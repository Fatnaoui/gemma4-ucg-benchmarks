# Gemma 4 31B — 250 simultaneous arrivals

One UCG on a single H200 NVL for this reference. The driver runs inside the
inference pod over loopback. Use an idle, dedicated vLLM server with Python 3,
aiohttp, nvidia-smi and VLLM_API_KEY. Set MODEL to the served alias and BASE
to its local URL. Run in a fresh directory containing burst.py and the exact
prompts.jsonl. Record the server flags (excluding secrets) in SETTINGS.

    python3 burst.py > results.jsonl

Five sequential warmups precede the release of 250 requests from one barrier.
Temperature 0, ignore_eos true, 2048 input and 4096 output tokens per request.
Copy ../gemma4_31b_latency/prompts.jsonl here if absent. The saved input is identical to the single-request reference. Keep the server
idle before the test and start with no matching prefix blocks. Record traffic
and cache counters before and after. A 250-request burst measures arrivals,
including queueing. The server schedules prefill and decoding in batches.

For each request the first nonempty streamed text and stream completion are
timed from dispatch in seconds. Percentiles use nearest rank on complete
responses. The batch interval starts at first dispatch and ends at the last
completion. Check all 250 results, 255 server completions including warmups,
zero unrelated traffic, dispatch spread, and exact usage before acceptance.
Keep errors and timeouts in the report. Check both p95 limits and throughput against the [Test 4 criteria](../README.md#acceptance-criteria-per-ucg).

The local run.sh is specific to the reserved v4 Kubernetes endpoint. It changes
service routing temporarily. Suppliers use the Python command above in their
own isolated environment. For multi-GPU groups supply request-to-GPU traces
from the server or dispatcher alongside the client results.
