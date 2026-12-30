# Test 5 — Gemma 4 31B, long context (CPS E.5)

For acceptance, use [the verified replay](../REPLAY.md) and the
[evidence checklist](../EVIDENCE.md). The commands below are for diagnostics.


Run three requests on an isolated, idle replica with prefix caching disabled.
Set vLLM --max-model-len 262144 --no-enable-prefix-caching. Use a single
GPU for the reference, tensor parallelism 1, KV cache FP8, chunked prefill
enabled, 8192 batched tokens and GPU memory utilization 0.97.
The local runner requires Python, nvidia-smi, /model/tokenizer.json,
and VLLM_API_KEY. Set MODEL to the deployed alias and BASE to the local
server URL if they differ from the defaults. Run inside a clean directory.

    python3 long_context.py | tee results.jsonl

Copy input-1.json, input-2.json and input-3.json beside the script.
The runner replays these exact token IDs and checks the tokenizer hash.
No measured prefix is reused between
requests. Cold here means uncached input with the model already loaded.
The client sends raw token IDs to the local completions API, so template
tokens are included in the 261120-token budget. Each run forces 1024 output
tokens. The server reports "length" at the requested fixed output count.
Review the saved text, usage, stream termination, traffic and timing for every run.
Evaluate the fixed token budget separately from semantic answer quality.

Timing starts at the client before JSON serialization. TTFT ends at first
nonempty streamed text, and total time ends at stream completion. All three
runs must each finish within 704 seconds. No averaging across runs.
