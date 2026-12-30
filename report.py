"""Compute per-UCG acceptance separately from measurement validity. Python 3.11+."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

LIMITS = {
    3: {"ttft_s": 0.327, "total_s": 90.886},
    4: {"ttft_s": 467.4, "total_s": 827.1},
    5: {"total_s": 704},
}
REFERENCE = {
    3: "gemma4_31b_latency/baseline.jsonl",
    4: "gemma4_31b_burst/results.jsonl",
    5: "gemma4_31b_long_context/results.jsonl",
}


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def score(test, rows, historical=False):
    long = test == 5
    inputs, outputs = (261120, 1024) if long else (2048, 4096)
    errors = []
    measured = []
    ids = set()
    indexes = set()
    for row in rows:
        i = row.get("index")
        if (
            type(i) is not int
            or i not in (range(1, 4) if long else range(255))
            or i in indexes
        ):
            raise ValueError("Duplicate or invalid request index")
        indexes.add(i)
        warm = not long and i < 5
        usage = row.get("usage") or {}
        first, total = row.get("ttft_s"), row.get("total_s")
        valid = (
            not row.get("error")
            and numeric(first)
            and numeric(total)
            and 0 < first <= total
            and usage.get("prompt_tokens") == inputs
            and usage.get("completion_tokens") == outputs
            and row.get("warmup", False) is warm
        )
        if not historical or long:
            valid = valid and row.get("done") is True and row.get("reason") == "length"
        if not historical:
            valid = (
                valid
                and bool(row.get("text"))
                and bool(row.get("id"))
                and row["id"] not in ids
            )
            ids.add(row.get("id"))
        if not valid:
            errors.append(i)
        elif not warm:
            measured.append(row)
    checks = []

    def check(metric, value, op, target):
        passed = {"<=": value <= target, ">=": value >= target, "==": value == target}[
            op
        ]
        checks.append(
            dict(
                metric=metric, measured=value, operator=op, target=target, passed=passed
            )
        )

    check("complete", len(measured), "==", 3 if long else 250)
    if not long:
        check(
            "warmups", sum(i in indexes and i not in errors for i in range(5)), "==", 5
        )
    percentiles = {}
    if measured:
        for key in ("ttft_s", "total_s"):
            values = sorted(r[key] for r in measured)
            percentiles[key] = {
                f"p{p}": values[math.ceil(p * len(values) / 100) - 1]
                for p in (50, 90, 95, 99, 100)
            }
            if not long:
                check("p95_" + key, percentiles[key]["p95"], "<=", LIMITS[test][key])
    result = dict(
        test=test,
        attempts=len(rows),
        errors=errors,
        percentiles=percentiles,
        checks=checks,
    )
    if long:
        for row in sorted(measured, key=lambda r: r["index"]):
            check(f"trial_{row['index']}_s", row["total_s"], "<=", 704)
    if test == 4 and measured:
        if any(not numeric(r.get("start")) for r in measured):
            raise ValueError("Missing monotonic burst timestamps")
        first = min(r["start"] for r in measured)
        duration = max(r["start"] + r["total_s"] for r in measured) - first
        result["dispatch_s"] = max(r["start"] for r in measured) - first
        result["batch_s"] = duration
        check("complete_per_min", 60 * len(measured) / duration, ">=", 18.14)
    if not long and measured:
        begin = min(r["timestamp"] for r in measured)
        elapsed = max(r["timestamp"] + r["total_s"] for r in measured) - begin
        if test == 4:
            elapsed = result["batch_s"]
        result["measured_duration_s"] = elapsed
        if elapsed > 0:
            result["completed_per_min"] = 60 * len(measured) / elapsed
            result["generated_tokens_per_s"] = outputs * len(measured) / elapsed
    result["performance"] = "PASS" if all(c["passed"] for c in checks) else "FAIL"
    return result


def traffic(before, after, count):
    flags = []
    for field in ("num_requests_running", "num_requests_waiting"):
        if before.get(field) != 0 or after.get(field) != 0:
            flags.append(field + " missing or nonzero")
    for field, expected in [
        ("request_success_total", count),
        ("prefix_cache_hits_total", 0),
    ]:
        if (
            field not in before
            or field not in after
            or after[field] - before[field] != expected
        ):
            flags.append(field + " unexpected delta")
    return flags


def allocation_issue(trace, rows, uuids):
    """Match every request to its actual GPUs and check measured group coverage."""
    expected = {row.get("id") for row in rows}
    selected = set(uuids)
    observed = {}
    invalid = "Invalid or duplicate request UUID mapping"
    for line in trace.splitlines():
        try:
            entry = json.loads(line)
        except (ValueError, UnicodeError):
            return invalid
        if not isinstance(entry, dict):
            return invalid
        request_id = entry.get("id")
        devices = entry.get("uuids")
        if (
            not isinstance(request_id, str)
            or not request_id
            or request_id in observed
            or not isinstance(devices, list)
            or not devices
            or not all(isinstance(device, str) for device in devices)
            or len(set(devices)) != len(devices)
        ):
            return invalid
        if not selected.issuperset(devices):
            return "Request used a GPU UUID outside the selected UCG"
        observed[request_id] = devices
    if set(observed) != expected or len(observed) != len(rows):
        return "Request IDs do not match the GPU UUID trace"
    used = {
        device
        for row in rows
        if not row.get("warmup")
        for device in observed[row["id"]]
    }
    if used != selected:
        return "Not every selected GPU UUID participated in measured requests"
    return None


def assess(folder):
    cfg = json.loads((folder / "preflight.json").read_text())
    end = json.loads((folder / "end.json").read_text())
    rows = [json.loads(l) for l in (folder / "results.jsonl").read_text().splitlines()]
    test = cfg["profile"]
    bundle = (folder / "evidence.sha256").read_text().splitlines()
    sealed = set()
    for line in bundle:
        digest, name = line.split("  ", 1)
        if (
            Path(name).name != name
            or sha256((folder / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError("Evidence integrity failure: " + name)
        sealed.add(name)
    if not {"results.jsonl", "preflight.json", "end.json", "placement.jsonl"} <= sealed:
        raise ValueError("Incomplete evidence bundle")
    report = score(test, rows)
    report["input_tokens"] = 261120 if test == 5 else 2048
    report["output_tokens"] = 1024 if test == 5 else 4096
    flags = traffic(cfg["before"], end["after"], 3 if test == 5 else 255)
    from preflight import DRIVERS, REF, ROOT, sha

    if (
        cfg["sha256"] != REF["sha256"]
        or cfg["revision"] != REF["revision"]
        or cfg["manifest"] != REF["inputs_sha256"]
        or any(
            cfg["sources"].get(name) != sha(ROOT / name)
            for name in (
                "run.py",
                "preflight.py",
                "report.py",
                "inputs.sha256",
                "reference.json",
                DRIVERS[test],
            )
        )
    ):
        flags.append("Unexpected model, input manifest or runner release")
    if not all(r.get("id") for r in rows) or len({r.get("id") for r in rows}) != len(
        rows
    ):
        flags.append("Missing or duplicate server request IDs")
    if not all(
        numeric(r.get("timestamp"))
        and numeric(r.get("total_s"))
        and cfg["started"]
        <= r["timestamp"]
        <= r["timestamp"] + r["total_s"]
        <= end["ended"] + 0.001
        for r in rows
    ):
        flags.append("Check request time window")
    if test == 4 and len(rows) == 255 and not report["errors"]:
        warm_end = max(r["timestamp"] + r["total_s"] for r in rows if r["warmup"])
        if min(r["timestamp"] for r in rows if not r["warmup"]) + 0.001 < warm_end:
            flags.append("Warm-ups overlap the burst")
    if test == 3 and len(rows) == 255 and not report["errors"]:
        if any(
            a["index"] + 1 != b["index"]
            or b["timestamp"] + 0.001 < a["timestamp"] + a["total_s"]
            for a, b in zip(rows, rows[1:])
        ):
            flags.append("Sequential requests overlap or are out of order")
    if test == 5:
        if len(rows) == 3 and (
            [r["index"] for r in rows] != [1, 2, 3]
            or any(
                b.get("timestamp", 0) + 0.001
                < a.get("timestamp", 0) + a.get("total_s", 0)
                for a, b in zip(rows, rows[1:])
            )
        ):
            flags.append("Long context must run in order at concurrency one")
    if test == 4 and len(rows) == 255 and not report["errors"]:
        if max(r["start"] for r in rows if not r.get("warmup")) >= min(
            r["start"] + r["total_s"] for r in rows if not r.get("warmup")
        ):
            flags.append("Measured arrivals did not overlap")
    if end["exit_code"] or report["attempts"] != (3 if test == 5 else 255):
        flags.append("Incomplete run or runner failure; inspect the raw records")
    if cfg.get("versions") != REF["versions"]:
        flags.append("Review exact package versions")
    if not cfg["same_engine"] or not cfg["same_image"]:
        flags.append("Verify equivalent engine or image")
    if not end.get("same_processes"):
        flags.append("GPU process placement changed or unavailable")
    proof = folder / "review.json"
    review = json.loads(proof.read_text()) if proof.exists() else {}
    placements = [
        json.loads(x) for x in (folder / "placement.jsonl").read_text().splitlines()
    ]
    uuids = sorted(cfg["gpus"])
    if len(placements) != len(rows) or any(
        link.get("id") != row.get("id")
        or link.get("uuids") != uuids
        or link.get("index") != row["index"]
        for link, row in zip(placements, rows)
    ):
        flags.append("Request placement map mismatch")
    evidence = folder / "allocation-trace.jsonl"
    trace = evidence.read_bytes() if evidence.is_file() else b""
    if not trace or review.get("trace_sha256") != sha256(trace).hexdigest():
        flags.append("Missing or unverified allocation trace")
    else:
        issue = allocation_issue(trace, rows, uuids)
        if issue:
            flags.append(issue)
    if not review.get("reviewer") or review.get("placement_verified") is not True:
        flags.append("Check scheduling and UUID evidence")
    if review.get("stream_reviewed") is not True:
        flags.append("Review output and stream evidence")
    if review.get("foreign_workload") is not False:
        flags.append("Check GPU workload overlap")
    if (
        review.get("foreign_workload") is True
        and review.get("incident_ref")
        and trace
        and (
            review.get("trace_sha256") == sha256(trace).hexdigest()
            and review.get("reviewer")
            and review.get("placement_verified") is True
        )
    ):
        status = (
            "INTERRUPTED" if not any("UUID" in flag for flag in flags) else "REVIEW"
        )
    else:
        status = "REVIEW" if flags else report["performance"]
    report.update(
        ucg=cfg["ucg"],
        uuids=uuids,
        started=cfg["started"],
        ended=end["ended"],
        evidence_flags=flags,
        decision=status,
        reference=cfg["revision"],
        reviewer=review.get("reviewer"),
        incident_ref=review.get("incident_ref"),
        trace_sha256=review.get("trace_sha256"),
        model=cfg.get("model"),
        image_digest=cfg.get("image_digest"),
        engine=cfg.get("engine"),
        metric_delta={
            k: v - cfg["before"][k]
            for k, v in end["after"].items()
            if k in cfg["before"]
        },
    )
    report["counts"] = {
        "issued": len(rows),
        "completed": len(rows) - len(report["errors"]),
        "invalid_indices": report["errors"],
        "server_completions": end["after"].get("request_success_total"),
        "warmups": sum(bool(r.get("warmup")) for r in rows),
        "errors": [
            {
                "index": r["index"],
                "reason": r.get("error", "invalid stream, time, or usage"),
            }
            for r in rows
            if r["index"] in report["errors"]
        ],
    }
    report["capacity"] = cfg["gpus"]
    report["executed_scripts"] = cfg["sources"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    results = []
    if args.reference:
        for test, path in REFERENCE.items():
            rows = [
                json.loads(line)
                for line in (Path(__file__).parent / path).read_text().splitlines()
            ]
            results.append(dict(score(test, rows, True), decision="HISTORICAL"))
    for folder in args.folders:
        report = assess(folder)
        (folder / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        results.append(report)
    if not results:
        parser.error("Supply run directories or --reference")
    print(json.dumps(results, indent=2, allow_nan=False))
    if any(r["decision"] not in ("PASS", "HISTORICAL") for r in results):
        raise SystemExit(1)
