"""Run one profile against a fresh, dedicated local replica and retain private evidence."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from preflight import DRIVERS, ROOT, counters, get, gpu_processes, preflight, sha
from report import assess


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run(test, out):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=False)
    manifest = preflight(test)
    manifest["sources"] = {
        p: sha(ROOT / p)
        for p in (
            "run.py",
            "preflight.py",
            "report.py",
            "reference.json",
            "inputs.sha256",
            DRIVERS[test],
        )
    }
    save(out / "preflight.json", manifest)
    driver = ROOT / DRIVERS[test]
    shutil.copyfile(driver, out / driver.name)
    env = os.environ.copy()
    env.pop("GENERATE", None)
    env.pop("SETTINGS", None)
    if test == 5:
        for i in range(1, 4):
            shutil.copyfile(driver.parent / f"input-{i}.json", out / f"input-{i}.json")
    else:
        shutil.copyfile(driver.parent / "prompts.jsonl", out / "prompts.jsonl")
        env["PROMPTS_FILE"] = str(out / "prompts.jsonl")
        env["INPUT_HASH"] = sha(out / "prompts.jsonl")
    # Verify quiescence again after preparing the files.
    before = counters(get("/metrics"))
    if any(
        before[k]
        for k in (
            "num_requests_running",
            "num_requests_waiting",
            "request_success_total",
        )
    ):
        raise RuntimeError("Traffic after preflight")
    log = out / "results.jsonl"
    with log.open("x") as stream, (out / "client.log").open("x") as errors:
        rc = subprocess.call(
            [sys.executable, str(out / driver.name)],
            cwd=out,
            env=env,
            stdout=stream,
            stderr=errors,
        )
    ended = time.time()
    time.sleep(6)  # let the server update statistics outside timed requests
    try:
        after = counters(get("/metrics"))
    except (ValueError, OSError):
        after = {}
    try:
        unchanged = gpu_processes(manifest["gpus"]) == manifest["compute_pids"]
    except (OSError, ValueError, subprocess.CalledProcessError):
        unchanged = False
    save(
        out / "end.json",
        dict(ended=ended, after=after, exit_code=rc, same_processes=unchanged),
    )
    with (out / "placement.jsonl").open("x") as trace:
        for line in log.read_text().splitlines():
            row = json.loads(line)
            record = dict(
                index=row["index"],
                id=row.get("id"),
                uuids=sorted(manifest["gpus"]),
                source="dedicated replica; corroborate with supplier traces",
                start=row["timestamp"],
                end=row["timestamp"] + row["total_s"],
            )
            trace.write(json.dumps(record) + "\n")
    save(
        out / "review.json",
        dict(
            reviewer="",
            trace_sha256="",
            placement_verified=None,
            stream_reviewed=None,
            foreign_workload=None,
            incident_ref="",
        ),
    )
    (out / "evidence.sha256").write_text(
        "".join(
            f"{sha(p)}  {p.name}\n"
            for p in sorted(out.iterdir())
            if p.name != "review.json"
        )
    )
    result = assess(out)
    save(out / "report.json", result)
    print(json.dumps(result, indent=2))
    return rc or int(result["performance"] == "FAIL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=int, choices=DRIVERS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sys.exit(run(args.test, args.out.resolve()))
