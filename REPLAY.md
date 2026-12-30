# Supplier replay and verification — Tests 3, 4 and 5

Run the **same Git commit** as the one in CPS E.6. Suppliers may rehearse.
The contracting authority runs the official tests. Use one private directory per
UCG, profile, month and attempt. Never upload live outputs, customer traces,
credentials, hardware IDs, cluster names or weights to this public repository.

## 1. Prepare a dedicated replica

Use a trusted checkout. Fetch the model separately from the publisher under
its terms. [reference.json](reference.json) pins the revision, model files,
tokenizer, weight and cache dtypes, reference runtime packages, image digest,
hardware and three serving profiles. Use the served alias only for routing.
The hashes identify the artifact. They were verified on the restored
deployment after the baseline runs. The historical records did not capture
a weight digest, image ID or full placement history at measurement time.
The reference image digest identifies the observed deployment. Obtain access
to a compatible image separately. A digest alone does not grant registry access.

On an authorized staging host with the Hugging Face CLI and model access,
download the pinned files into a new directory. Transfer this directory
to the isolated environment and mount it read-only at /model.

```bash
set -e
mkdir model-files
read -r checkpoint revision < <(python3 -c 'import json; r=json.load(open("reference.json")); print(r["checkpoint"],r["revision"])')
hf download "$checkpoint" --revision "$revision" --local-dir model-files
```

Use Python 3.11+ with the matching packages in reference.json, local vLLM
and nvidia-smi. Test 4 uses aiohttp. Run inside the isolated inference container
with server PID 1 (override SERVER_PID if necessary) and mount the verified
immutable model directory as /model. Expose only the selected GPU UUIDs.
Check the scheduler allocation and dedicated routing independently. Start
**a fresh server for each profile** with the model already loaded. Avoid all
other inference traffic including probes that generate tokens. Configure
vLLM with the profile's settings, for example inside a dedicated test environment:

```bash
export MODEL=gemma-reference
export TEST=5
# The server must already receive VLLM_API_KEY through a secret.
mapfile -t flags < <(python3 - "$TEST" <<'PY'
import json,sys
ref=json.load(open("reference.json"))
profile=ref["profiles"][sys.argv[1]]
for key,value in profile.items():
    flag=key.replace("_","-")
    if isinstance(value,bool):
        print("--"+("" if value else "no-")+flag)
    else:
        print("--"+flag+"="+str(value))
PY
)
python3 -m vllm.entrypoints.openai.api_server --model /model \
  --host 127.0.0.1 --port 8000 --served-model-name "$MODEL" \
  --dtype bfloat16 --tensor-parallel-size 1 --kv-cache-dtype fp8 \
  --enable-chunked-prefill "${flags[@]}"
```

The example uses one full GPU and one local replica. Set the flags in the
deployment before starting it. Use a supported tensor-parallel size for an
approved indivisible group. The authority controls placement and routing.
The client sends one workload to one endpoint. For independent replicas, expose
one dedicated endpoint for the selected group and collect the actual mapping
across replicas. The standard preflight expects the selected devices and
server processes to be visible locally. For a separate gateway or remote
replicas use equivalent documented instrumentation subject to CPS E.6 review.
The report checks group participation, not the routing strategy. Keep one
combined record of all requests and compute percentiles on that record.
Do not average GPU percentiles or multiply the 250 requests by the card count.
A different engine or accelerator can use equivalent documented instrumentation
subject to CPS E.6 review. This NVIDIA/vLLM preflight checks the reference path.

## 2. Select the UCG and run

At delivery include every UCG. Monthly, the authority chooses idle UCGs only.
Check allocation before reserving them. An assigned GPU with idle counters
remains busy. Retain the scheduler allocation, request logs and workload
timeline throughout the run, including warm-ups. Collect real engine queue
times and placement for each request. Keep the clocks synchronized to UTC.

From the checkout inside the inference container, use a second shell. Read
IMAGE_DIGEST from the resolved container image ID in the deployment inventory.
Use the bare sha256 digest with its prefix. Verify it independently. The runner
reads the operator's declaration. Use a local API at localhost:8000 with its
API key already in the environment. Never include credentials in SETTINGS.

```bash
set -euo pipefail
export MODEL=gemma-reference TEST=5
: "${VLLM_API_KEY:?Supply via container secret}" "${IMAGE_DIGEST:?Resolved image digest}"
: "${UCG:?Inventory identifier}" "${GPU_UUIDS:?Comma-separated GPU UUIDs}"
export BENCHMARK_ISOLATED=yes
sha256sum -c inputs.sha256
# Optional standalone check. It reads every shard, so allow time for storage I/O.
python3 preflight.py "$TEST" runs/check-05
# Change the output paths for every attempt. run.py checks again before dispatch.
python3 run.py "$TEST" runs/trial-05
```

Use 3, 4 or 5 for TEST. Store the run directory on durable storage.
If the model alias, context, weights, tokenizer, inputs, precision, cache
policy, effective batching, physical GPU inventory or initial traffic differ,
inspect the error before any replay. A utilization and process snapshot cannot
demonstrate exclusive use for the entire run. Explicitly verify the server’s
weight format, immutable mount, image attestation and GPU assignment.
A fully loaded model with uncached input is cold for Test 5.

## 3. Review the evidence and issue the report

The [evidence checklist](EVIDENCE.md) describes each file and the review
fields. The first report should say REVIEW: only server-side logs can establish
the actual execution path and a human must review the response evidence.
A client-side UUID list alone is only an expectation.

```bash
cd runs/trial-05
sha256sum -c evidence.sha256
# Attach allocation-trace.jsonl and edit review.json after reviewing the evidence.
sha256sum allocation-trace.jsonl
cd ../..
python3 report.py runs/trial-05
```

Supply several run directories to the same command for a monthly report.
Each directory gets its own report.json. Check all three profiles for each
selected UCG. The command exits nonzero on FAIL, REVIEW or INTERRUPTED and
rejects a damaged evidence bundle. Neither a missing file nor a historical
result grants acceptance. Retain individual reports, traces, raw output,
errors and reviewer sign-off. A failed measurement does not automatically
trigger billing adjustments. The authority applies the CPS procedure.

For a quick check without hardware:

```bash
python3 report.py --reference
python3 -m unittest -q test_replay
```

The first command recalculates the archived timings under the current limits.
The second uses local synthetic HTTP responses. Neither starts inference.
