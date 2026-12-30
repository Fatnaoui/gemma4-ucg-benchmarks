# Gemma 4 31B benchmarks

The contracting authority runs **Tests 3, 4 and 5** on every delivered UCG
before acceptance. Each month it selects only UCGs whose GPUs are idle and
runs all three tests on each selected UCG. An allocated GPU is busy even at
0% utilization. Record the selected UUIDs or record that none were idle.

Suppliers may replay these tests voluntarily. The contracting authority uses
its own measurements for acceptance under CPS Articles 24.3 and 24.5 and
Annex E.5. Before replaying, check out the commit named in the tender and run
`sha256sum -c inputs.sha256` from the repository root.

## Acceptance criteria per UCG

Each UCG must pass separately. The limits include the agreed margin. Compare
unrounded timings. The scripts collect measurements for the authority to review.

| Test | Runner | Required result |
| --- | --- | --- |
| 3 — Sequential | [benchmark.py](gemma4_31b_latency/benchmark.py) | 250/250 complete. First text p95 ≤ 0.327 s and full response p95 ≤ 90.886 s. |
| 4 — Burst | [burst.py](gemma4_31b_burst/burst.py) | 250/250 complete. First text p95 ≤ 467.4 s, full response p95 ≤ 827.1 s and throughput ≥ 18.14 complete responses/min. |
| 5 — Long context | [long_context.py](gemma4_31b_long_context/long_context.py) | Three cold requests, one at a time. Each must finish within 704 s without errors or truncation. |

Tests 3 and 4 each start with five warm-ups excluded from the 250 measured
requests. Test 3 waits for each completion. Test 4 releases all 250 requests
together. Test 5 uses uncached inputs with the model loaded and no warm-ups.

## Verified replay

Start with [the supplier runbook](REPLAY.md) and [the evidence template](EVIDENCE.md).
The [reference manifest](reference.json) identifies the exact model, hashes, server image
and settings. The checkpoint has BF16 weights and a separate FP8 KV cache.

Run `python3 run.py TEST DIRECTORY` on a dedicated local server for the preflight,
measurements and raw evidence. Run `python3 report.py DIRECTORY` after review to
compare each value with its limit. Use `python3 report.py --reference` to rescore
all three historical runs offline. The direct commands below are for diagnostics.

## Reference runs

Each reference run used one NVIDIA H200 NVL. Times are in seconds.

| Profile | Input + output tokens | Completed | First text p95 | Full response p95 |
| --- | --- | --- | --- | --- |
| [Sequential](gemma4_31b_latency/summary.txt) | 2,048 + 4,096 | 250/250 | 0.297 | 82.623 |
| [Burst](gemma4_31b_burst/summary.json) | 2,048 + 4,096 | 250/250 | 424.908 | 751.864 |
| [Long context](gemma4_31b_long_context/results.jsonl) | 261,120 + 1,024 | 3/3 | 601.540 | 639.919 |

The burst launched in 7.1 ms and finished in 751.947 s at 19.95 responses/min.
All three long-context runs met the 704 s limit (639.919, 638.860 and 638.860 s). For three samples, nearest-rank p95 is the maximum.

The sequential server was shared. Its exclusive use is unverified. The
servers also had different batching and memory settings. Treat these as
reference observations. Repeat on isolated servers with matched settings
when investigating differences from the reference.

## Prepare a run

Use a dedicated vLLM server with the checkpoint and tokenizer from [reference.json](reference.json).
Run the client inside the inference container so timing includes local HTTP
and queueing. The commands below use Kubernetes from this directory. Set
POD to the isolated pod name and MODEL to its served alias. The container
needs Python 3, VLLM_API_KEY already in its environment, and the API at
http://localhost:8000. Burst needs aiohttp. Burst and long context need
nvidia-smi. Long context also needs /model/tokenizer.json.
Use a fresh server or clear the prefix cache between profiles.

Record the model revision, weight precision, engine version, GPU UUIDs and
server flags without secrets. FP8 KV cache alone does not establish weight
precision. The reference runs used tensor parallelism 1, FP8 KV cache and
chunked prefill. The following settings reproduce the original profiles.

| Profile | Max model length | Max batched tokens | GPU memory fraction | Prefix caching |
| --- | ---: | ---: | ---: | --- |
| Sequential | 131072 | 4096 | 0.90 | Enabled |
| Burst | 131072 | 8192 | 0.97 | Enabled |
| Long context | 262144 | 8192 | 0.97 | Disabled |

Tests 3 and 4 use the same [fixed corpus](gemma4_31b_latency/prompts.jsonl).
The first five requests warm up the server. The remaining 250 use distinct
prefixes. All profiles use temperature zero and ignore EOS to enforce a fixed
generation length. The clients retain generated text locally. They check the final stream marker, finish reason and token counts. See [output review](EVIDENCE.md#verify-outputs) for the limits of fixed-length generation.

## Manual diagnostics

Run the following setup in Bash for each profile. Use a fresh directory for
each GPU or UCG and month. The server must be idle and reserved for this run.

```bash
set -euo pipefail
: "${POD:?Set POD}" "${MODEL:?Set MODEL}"
mkdir -p runs
run=$(mktemp -d runs/run.XXXXXXXX)
remote=$(kubectl exec "$POD" -- mktemp -d /tmp/gemma.XXXXXXXX)
hash=5b9c699e91d0bced1709595ffc343993f15f951154e338e965d2826f51d82d9f
sha256sum -c inputs.sha256
```

### Sequential

The client waits for each response to finish. Use a fresh pod because the
script reads a fixed path in /tmp. Allow about six hours at the reference rate.

```bash
kubectl exec -i "$POD" -- sh -c 'cat > /tmp/gemma_latency_inputs.jsonl' < gemma4_31b_latency/prompts.jsonl
kubectl exec -i "$POD" -- env MODEL="$MODEL" INPUT_HASH="$hash" python3 - < gemma4_31b_latency/benchmark.py > "$run/results.jsonl"
python3 gemma4_31b_latency/report.py "$run/results.jsonl" | tee "$run/summary.txt"
```

### Burst

All 250 requests start from one barrier. Check dispatch spread, token usage,
errors and the server counters. Expect 255 completions including warm-ups
and no increase in prefix cache hits. The client writes the summary and
metrics beside the script.

```bash
cp gemma4_31b_burst/{burst.py,prompts.jsonl} "$run/"
tar -C "$run" -cf - burst.py prompts.jsonl | kubectl exec -i "$POD" -- tar -C "$remote" -xf -
kubectl exec "$POD" -- env MODEL="$MODEL" python3 "$remote/burst.py" > "$run/results.jsonl"
kubectl exec "$POD" -- tar -C "$remote" -cf - summary.json config.json before.txt warm.txt after.txt | tar -C "$run" -xf -
cat "$run/summary.json"
```

### Long context

The script replays the three saved token sequences and checks the tokenizer hash. Cold means uncached input with the model already loaded. Run one
request at a time. Check that every row has complete and within_704s set to
true. A single late response fails E.5.

```bash
tar -C gemma4_31b_long_context -cf - long_context.py input-{1,2,3}.json | kubectl exec -i "$POD" -- tar -C "$remote" -xf -
kubectl exec "$POD" -- env MODEL="$MODEL" python3 "$remote/long_context.py" | tee "$run/results.jsonl"
kubectl exec "$POD" -- tar -C "$remote" -cf - config.json input-{1,2,3}.json before-{1,2,3}.txt after.txt | tar -C "$run" -xf -
```

## Compare and retain results

First text starts at client dispatch and ends at the first nonempty streamed
text. Full response includes queueing through stream completion. Report p50, p90, p95, p99 and maximum for both timings.
Percentiles use nearest rank over valid measured responses. Keep failures visible.
For a multi-GPU UCG, share each 250-request profile across the group and retain
request-to-GPU UUID traces. Compute percentiles over the combined requests.
Each request must stay within the selected group. All selected GPUs must
participate across the measured requests of each profile. A request may
use a subset of the group. The report does not grade how requests are routed.
The single-endpoint clients require server-side traces to establish placement.

Git keeps the Python drivers, runbooks, all five original input files, reference timings and
summaries. Local procurement files, deployment scripts, machine identifiers,
diagnostic snapshots and new runs stay outside Git.
