"""Read-only preflight in a dedicated vLLM container. No credentials in output."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import time
import urllib.parse
import urllib.request
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = json.loads((ROOT / "reference.json").read_text())
DRIVERS = {
    3: "gemma4_31b_latency/benchmark.py",
    4: "gemma4_31b_burst/burst.py",
    5: "gemma4_31b_long_context/long_context.py",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_inputs():
    manifest = ROOT / "inputs.sha256"
    if sha(manifest) != REF["inputs_sha256"]:
        raise ValueError("Unexpected input manifest")
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        if sha(ROOT / name) != digest:
            raise ValueError(f"Input mismatch: {name}")


def get(path):
    base = os.getenv("BASE", "http://localhost:8000")
    url = urllib.parse.urlparse(base)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username
        or url.password
    ):
        raise ValueError("Use a local inference endpoint")
    req = urllib.request.Request(
        base + path, headers={"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        return response.read().decode()


def counters(body):
    # Keep aggregate values only. Never store arbitrary server labels or headers.
    names = {
        "num_requests_running",
        "num_requests_waiting",
        "request_success_total",
        "prefix_cache_hits_total",
        "num_preemptions_total",
        "kv_cache_usage_perc",
    }
    values = {}
    for line in body.splitlines():
        key = line.split("{")[0].removeprefix("vllm:")
        if line.startswith("vllm:") and key in names:
            values[key] = values.get(key, 0) + float(line.split()[-1])
    required = names - {"num_preemptions_total", "kv_cache_usage_perc"}
    if not required <= values.keys():
        raise ValueError(f"Missing engine metrics: {sorted(required - values.keys())}")
    return values


def server_flags(cmd):
    argv = cmd.split("\0")
    if "vllm" not in " ".join(argv[:4]):
        raise ValueError("Set SERVER_PID to the local vLLM server PID")
    flags = {}
    for i, arg in enumerate(argv):
        if not arg.startswith("--"):
            continue
        key, sep, value = arg.partition("=")
        if key in {
            "--model",
            "--max-num-batched-tokens",
            "--gpu-memory-utilization",
            "--dtype",
            "--tensor-parallel-size",
            "--quantization",
            "--max-model-len",
            "--kv-cache-dtype",
            "--max-num-seqs",
            "--pipeline-parallel-size",
            "--data-parallel-size",
            "--speculative-config",
            "--lora-modules",
        }:
            flags[key[2:].replace("-", "_")] = value if sep else argv[i + 1]
        if key in (
            "--enable-chunked-prefill",
            "--no-enable-chunked-prefill",
            "--enable-prefix-caching",
            "--no-enable-prefix-caching",
        ):
            flags[key.removeprefix("--").removeprefix("no-").replace("-", "_")] = (
                not key.startswith("--no-") and value.lower() != "false"
            )
    return flags


def gpu_processes(inventory):
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpu_pids = {k: [] for k in inventory}
    for line in processes.splitlines():
        uuid, pid_text = [x.strip() for x in line.split(",")]
        if uuid in gpu_pids:
            gpu_pids[uuid].append(int(pid_text))
    if any(len(pids) != 1 for pids in gpu_pids.values()):
        raise ValueError("Expected one dedicated inference process per selected GPU")
    return gpu_pids


def preflight(test):
    if os.environ.get("BENCHMARK_ISOLATED") != "yes":
        raise ValueError("Reserve an idle dedicated replica before running")
    verify_inputs()
    profile = REF["profiles"][str(test)]
    alias = os.environ["MODEL"]
    pid = int(os.getenv("SERVER_PID", "1"))
    flags = server_flags(Path(f"/proc/{pid}/cmdline").read_text())
    if int(flags.get("max_model_len", 0)) != profile["max_model_len"]:
        raise ValueError("Check server context setting")
    if flags.get("model") != "/model":
        raise ValueError("Serve the local /model checkpoint")
    root = Path(flags["model"]).resolve(strict=True)
    if not root.is_dir() or root != Path("/model").resolve():
        raise ValueError("Expected the server checkpoint at /model")
    actual = {file: sha(root / file) for file in REF["sha256"]}
    mismatches = [k for k, h in actual.items() if h != REF["sha256"][k]]
    if mismatches or {p.name for p in root.glob("*.safetensors")} != {
        k for k in actual if k.endswith(".safetensors")
    }:
        raise ValueError(f"Model files differ from the reference: {mismatches}")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    files = {k for k in actual if k.endswith(".safetensors")}
    if set(index["weight_map"].values()) != files:
        raise ValueError("Unexpected shard index")
    config = json.loads((root / "config.json").read_text())
    if config.get("dtype") != REF["weight_dtype"] or config.get("quantization_config"):
        raise ValueError("Unexpected model dtype or quantization")
    if flags.get("dtype", "auto") not in ("auto", "bfloat16", "bf16") or any(
        k in flags for k in ("quantization", "speculative_config", "lora_modules")
    ):
        raise ValueError("Check weight precision, adapters or speculative decoding")
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,driver_version,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    inventory = {}
    for line in gpu.splitlines():
        uuid, name, driver, util = [x.strip() for x in line.split(",")]
        if int(util):
            raise ValueError("GPU in use")
        inventory[uuid] = {"name": name, "driver": driver}
    chosen = sorted(s.strip() for s in os.environ["GPU_UUIDS"].split(","))
    if not os.environ["UCG"].strip() or not inventory or sorted(inventory) != chosen:
        raise ValueError("Visible devices differ from selected GPU_UUIDS")
    gpu_pids = gpu_processes(inventory)
    if len({d["name"] for d in inventory.values()}) > 1:
        raise ValueError("Check GPU family and worker assignment")
    if not all(uuid.startswith("GPU-") for uuid in inventory):
        raise ValueError("Full GPUs required")
    model = next(
        (m for m in json.loads(get("/v1/models"))["data"] if m["id"] == alias), None
    )
    if (
        not model
        or model.get("root") != str(root)
        or model["max_model_len"] != profile["max_model_len"]
    ):
        raise ValueError("Check served alias, root and context limit")
    body = get("/metrics")
    cache = [l for l in body.splitlines() if l.startswith("vllm:cache_config_info{")]
    if not cache:
        raise ValueError("Missing cache configuration")
    for line in cache:
        labels = dict(re.findall(r'(\w+)="([^"]*)"', line))
        if (
            labels["cache_dtype"] != REF["kv_cache_dtype"]
            or labels["enable_prefix_caching"].lower()
            != str(profile["enable_prefix_caching"]).lower()
            or float(labels["gpu_memory_utilization"])
            != profile["gpu_memory_utilization"]
        ):
            raise ValueError("Unexpected cache settings")
    if (
        int(flags["max_num_batched_tokens"]) != profile["max_num_batched_tokens"]
        or not flags.get("enable_chunked_prefill")
        or int(flags.get("tensor_parallel_size", 1)) != len(inventory)
        or int(flags.get("pipeline_parallel_size", 1)) != 1
        or int(flags.get("data_parallel_size", 1)) != 1
    ):
        raise ValueError("Check placement, prefill or batching settings")
    metrics = counters(body)
    if not REF["profiles"][str(test)]["enable_prefix_caching"] and flags.get(
        "enable_prefix_caching"
    ):
        raise ValueError("Cold profile requires prefix caching disabled")
    if any(
        metrics.get(key, 0)
        for key in ("kv_cache_usage_perc", "prefix_cache_hits_total")
    ):
        raise ValueError("Cache is not cold")
    if (
        metrics["num_requests_running"]
        or metrics["num_requests_waiting"]
        or metrics["request_success_total"]
    ):
        raise ValueError(
            "Start a fresh dedicated replica with no other generation traffic"
        )
    if not alias.strip():
        raise ValueError("Missing served model name")
    image = os.environ["IMAGE_DIGEST"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Supply the resolved OCI image digest from the scheduler")
    engine = json.loads(get("/version"))["version"]
    versions = {k: version(k) for k in REF["versions"]}
    return dict(
        checkpoint=REF["checkpoint"],
        python=platform.python_version(),
        versions=versions,
        model_dir="/model",
        weight_dtype=REF["weight_dtype"],
        kv_cache_dtype=REF["kv_cache_dtype"],
        cache_profile=profile,
        profile=test,
        ucg=os.environ["UCG"],
        model=alias,
        image_digest=image,
        same_image=image == REF["image_digest"],
        engine=engine,
        same_engine=engine == REF["versions"]["vllm"].split(".cu")[0],
        revision=REF["revision"],
        sha256=actual,
        flags=flags,
        gpus=inventory,
        compute_pids=gpu_pids,
        before=metrics,
        started=time.time(),
        manifest=REF["inputs_sha256"],
        script=sha(ROOT / DRIVERS[test]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test", type=int, choices=DRIVERS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    config = preflight(args.test)
    (args.out / "preflight.json").write_text(json.dumps(config, indent=2))
    print("Preflight passed for", config["ucg"], "Test", args.test)
