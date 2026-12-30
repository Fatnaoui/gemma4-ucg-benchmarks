# Private evidence for one UCG and one test

Retain a private copy of this form with the tender revision, date, supplier,
UCG, test, attempt, time zone and earlier failure reference, if applicable.
Use a new directory for each retry. Keep the original evidence.
Only the contracting authority signs the final finding.

| File | What to verify |
| --- | --- |
| preflight.json | Captured aliases and model hashes, runtime, profile, UCG, hardware, engine counters and source checksums. Check the image digest against the scheduler. |
| results.jsonl | Per-request index, first nonempty text time, stream completion time, server ID, finish reason, end marker, usage, generated text and errors when available. Include warm-ups in the evidence and exclude them from scoring. |
| end.json | End time, driver exit status, counter deltas relative to preflight and process check. |
| placement.jsonl | Client estimate of the request window and selected GPU set. The controller must reconcile this with server data. |
| allocation-trace.jsonl | Normalized supplier evidence, one row per request including warm-ups. Include the actual server request ID and list of physical UUIDs. |
| evidence.sha256 | Integrity checks for the original packet. Keep an independently timestamped, signed copy with the authority. |
| review.json | Human verification, allocation trace digest and any incident reference. |
| report.json | Per-test counters, per-threshold comparisons, timing percentiles, dispatch and throughput for burst, evidence flags and decision. |

### Attach the supplier trace

Save the issuer's original signed scheduler events, request logs and GPU
telemetry alongside the packet. Use a common clock. Link the server ID to
the request start and end, pod, worker, workload identity, device list,
server-side queue time, retries, counters and process activity. Preserve
rejected and timed-out requests, cancellations and failures in the audit log.
Copy the actual server mapping into allocation-trace.jsonl. Example of **one**
entry on a replica using two GPUs for tensor parallelism:

```json
{"id":"cmpl-example","uuids":["GPU-example-a","GPU-example-b"],"worker":"worker-example","queue_s":0.05,"source":"scheduler-export:row-14"}
```

For one UCG, each request must list one or more actual GPU UUIDs from the
selected group. Record each request ID exactly once, including warm-ups.
The report checks that every selected GPU appears in at least one measured
request for that profile. Warm-ups alone do not establish participation.
A request can use all GPUs together or a subset. No routing pattern or equal
split is required. Use server-side evidence of actual participation, never
a copy of the client's expected placement.jsonl. Missing IDs, duplicates,
unassigned GPUs or missing participation trigger REVIEW.

### Verify outputs

The workload deliberately suppresses early EOS. A successful fixed-length
generation ends with finish reason `length`, the requested usage counts,
visible text, and the final SSE marker. A disconnected stream, wrong count,
error or empty result fails this check. The first text timer stops at the
first nonempty streamed text, which can differ from the first internal token.

The raw response text is kept locally to review output, including the last
part of every long response. A response may end mid-sentence at the requested
budget. Record this observation separately. Fixed-token replay measures
delivery of the requested token sequence. Semantic quality or factual
correctness requires a separately specified review. Keep both the unrounded
records and the signed decision. The historical files lack the new text and
stream evidence and cannot establish those checks retrospectively.

### Example review.json

Fill the generated review only after verifying the evidence. The reviewer
should work for the contracting authority. Keep the trace digest and reviewer
attestation separately from the supplier's raw telemetry.

```json
{
  "reviewer":"authority-reviewer-01",
  "trace_sha256":"replace with SHA-256 of allocation-trace.jsonl",
  "placement_verified":true,
  "stream_reviewed":true,
  "foreign_workload":false,
  "incident_ref":""
}
```

Run `python3 report.py runs/trial-05` from the release directory. Example
excerpt for a simulated cold run, showing two of the checks:

```json
{
  "ucg":"example-01",
  "test":5,
  "performance":"FAIL",
  "decision":"REVIEW",
  "checks":[
    {"metric":"trial_1_s","measured":690.1,"operator":"<=","target":704,"passed":true},
    {"metric":"trial_2_s","measured":705.3,"operator":"<=","target":704,"passed":false}
  ],
  "evidence_flags":["Missing or unverified allocation trace"]
}
```

- **PASS / FAIL**: measured criteria with the required evidence. Always review
  the report before signing the acceptance record. Assess every UCG separately.
- **REVIEW**: evidence is missing, inconsistent or requires equivalence review.
  A changed counter alone cannot prove outside traffic. Check timestamps,
  scheduler records, engine logs and UUIDs. Missing placement evidence blocks validation.
- **INTERRUPTED**: for a monthly check or its retest, document confirmed overlap
  with another workload. Set foreign_workload to true, identify the timestamped
  incident in incident_ref, and attach the verified trace. Replay just that
  profile when idle. An interruption leaves an earlier valid failure open.
- **HISTORICAL**: timings recalculated from saved baselines. For Test 5,
  the frozen within_300s field reflects the earlier protocol. Use the raw times
  and the current 704 s limit.

Record raw errors, failed warm-ups, queue time, traffic and resource series,
proxy and engine rejections and the review action. Hashing detects changes
against a trusted copy. It cannot authenticate a supplier or establish that
the supplier has provided all of the workload records.
