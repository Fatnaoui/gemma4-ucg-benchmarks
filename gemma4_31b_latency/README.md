# Gemma 4 31B monthly single-GPU latency

For acceptance, use [the verified replay](../REPLAY.md) and the
[evidence checklist](../EVIDENCE.md). The commands below are for diagnostics.


Use a quiet single-GPU vLLM pod. Record GPU UUID, model revision, precision,
server version and cache settings. Run from this directory with kubectl access.
The pod must have python3, VLLM_API_KEY and localhost:8000.
Use a unique RUN name for each GPU and month. Run once per selected UCG, sequentially.
Keep the pod alive until collection finishes.

The fixed prompts.jsonl contains 5 warmups then 250 measured synthetic weather
analysis prompts as raw token IDs, including special tokens. Each starts with
a distinct identifier before the first 16-token cache boundary. Use the same
tokenizer and empty prefix cache for each run. Do not regenerate the
file. Each request forces 4096 output tokens including any tokens after EOS.
This measures fixed-length generation, not answer quality.

Set POD to the chosen pod and RUN to a unique filename stem. Start with

    kubectl exec -i "$POD" -- sh -c 'cat > /tmp/gemma_latency_inputs.jsonl' < prompts.jsonl
    kubectl exec -i "$POD" -- env INPUT_HASH=5b9c699e91d0bced1709595ffc343993f15f951154e338e965d2826f51d82d9f MODEL=gemma-4-31B python3 - < benchmark.py > "$RUN.jsonl"
    python3 report.py "$RUN.jsonl"

Keep the terminal connected. Use a fresh isolated server for a retry.
Report nearest-rank percentiles in seconds. TTFT starts before the local HTTP
request and ends at first nonempty streamed text. Total ends at stream completion.
p100 is the maximum. Check completeness and both p95 limits against the [Test 3 criteria](../README.md#acceptance-criteria-per-ucg).
