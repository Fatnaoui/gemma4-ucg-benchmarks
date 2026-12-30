"""Offline tests. The HTTP fixture exercises the drivers without a GPU."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase, mock

import preflight
import report
import run


def historical(number):
    return [
        json.loads(line)
        for line in (preflight.ROOT / report.REFERENCE[number]).read_text().splitlines()
    ]


def metrics(n):
    return dict(
        num_requests_running=0,
        num_requests_waiting=0,
        request_success_total=n,
        prefix_cache_hits_total=0,
    )


class Scoring(TestCase):
    def test_replay(self):
        preflight.verify_inputs()
        for test, path in report.REFERENCE.items():
            rows = historical(test)
            self.assertEqual(report.score(test, rows, True)["performance"], "PASS")
            self.assertEqual(report.score(test, rows)["performance"], "FAIL")

    def test_percentile_and_failures(self):
        rows = historical(3)
        for r in rows:
            r.update(ttft_s=0.327, total_s=90.886)
        for r in rows[-12:]:
            r["total_s"] = 100
        self.assertEqual(report.score(3, rows, True)["performance"], "PASS")
        rows[-13]["total_s"] += 0.000001
        self.assertEqual(report.score(3, rows, True)["performance"], "FAIL")
        with self.assertRaises(ValueError):
            report.score(3, rows + [rows[0]], True)
        rows[-13]["total_s"] = 90
        rows[-1]["error"] = "timeout"
        self.assertEqual(report.score(3, rows, True)["performance"], "FAIL")

    def test_group_participation(self):
        group = ["GPU-a", "GPU-b"]
        rows = [
            {"id": "warm", "warmup": True},
            {"id": "one"},
            {"id": "two"},
        ]

        def check(*entries):
            trace = b"\n".join(json.dumps(entry).encode() for entry in entries)
            return report.allocation_issue(trace, rows, group)

        warm = {"id": "warm", "uuids": group}
        first = {"id": "one", "uuids": ["GPU-a"]}
        second = {"id": "two", "uuids": ["GPU-b"]}
        self.assertIsNone(check(second, warm, first))
        self.assertIsNone(check(warm, first, dict(second, uuids=group)))
        self.assertIsNone(
            check(warm, dict(first, uuids=group), dict(second, uuids=group))
        )
        self.assertIn("participated", check(warm, first, dict(second, uuids=["GPU-a"])))
        self.assertIn("outside", check(warm, first, dict(second, uuids=["GPU-c"])))
        self.assertIn("outside", check(dict(warm, uuids=["GPU-c"]), first, second))
        for invalid in ([], None, "GPU-b", ["GPU-b", "GPU-b"], [{}]):
            self.assertIn("UUID", check(warm, first, dict(second, uuids=invalid)))
        self.assertIn("UUID", check(warm, first))
        self.assertIn("UUID", check(warm, first, first))
        self.assertIn("UUID", check(warm, first, second, dict(second, id="extra")))
        self.assertIn("UUID", report.allocation_issue(b"not-json", rows, group))

    def test_long_deadline(self):
        rows = historical(5)
        for value, expected in [(704, "PASS"), (704.0001, "FAIL")]:
            rows[2]["total_s"] = value
            self.assertEqual(report.score(5, rows, True)["performance"], expected)
        rows[2].update(total_s=700, done=False)
        self.assertEqual(report.score(5, rows, True)["performance"], "FAIL")

    def test_stream_evidence(self):
        rows = historical(5)
        for index, row in enumerate(rows):
            row.update(id=str(index), text="example", done=True, reason="length")
        self.assertEqual(report.score(5, rows)["performance"], "PASS")
        for key, value in [
            ("id", "0"),
            ("text", ""),
            ("done", False),
            ("usage", {}),
            ("reason", "stop"),
        ]:
            with self.subTest(key=key), mock.patch.dict(rows[1], {key: value}):
                self.assertEqual(report.score(5, rows)["performance"], "FAIL")

    def test_burst_rate(self):
        rows = historical(4)
        for row in rows:
            row["start"] = 1
            row["total_s"] = 827.0
        self.assertEqual(report.score(4, rows, True)["performance"], "FAIL")

    def test_metrics_and_flags(self):
        text = "\n".join(f'vllm:{k}{{engine="0"}} {v}' for k, v in metrics(0).items())
        self.assertEqual(preflight.counters(text), metrics(0))
        with self.assertRaises(ValueError):
            preflight.counters("")
        parsed = preflight.server_flags(
            "python\0-m\0vllm.entrypoints.openai.api_server\0--api-key\0sensitive\0--max-model-len=262144\0--no-enable-prefix-caching\0"
        )
        self.assertNotIn("sensitive", str(parsed))
        self.assertEqual(parsed["max_model_len"], "262144")
        self.assertFalse(parsed["enable_prefix_caching"])
        self.assertTrue(report.traffic(metrics(0), metrics(256), 255))

    def test_preflight_and_wrong_placement(self):
        cfg = json.dumps({"dtype": "bfloat16"})
        index = json.dumps({"weight_map": {"a": "mock.safetensors"}})
        with TemporaryDirectory() as temp:
            p = Path(temp)
            for name, data in [
                ("config.json", cfg),
                ("model.safetensors.index.json", index),
                ("mock.safetensors", "fixture"),
                ("tokenizer.json", "test"),
            ]:
                (p / name).write_text(data)
            hashes = {name.name: preflight.sha(name) for name in p.iterdir()}
            cli = (
                "python3 -m vllm.entrypoints.openai.api_server --model /model --max-model-len 262144 --enable-chunked-prefill "
                "--max-num-batched-tokens 8192 --no-enable-prefix-caching"
            ).replace(" ", "\0")

            def fake_get(route):
                if route == "/v1/models":
                    return json.dumps(
                        {
                            "data": [
                                {"id": "test", "root": str(p), "max_model_len": 262144}
                            ]
                        }
                    )
                if route == "/version":
                    return json.dumps(
                        {"version": preflight.REF["versions"]["vllm"].split(".cu")[0]}
                    )
                return (
                    'vllm:cache_config_info{cache_dtype="fp8",enable_prefix_caching="False",gpu_memory_utilization="0.97"} 1\n'
                    + "\n".join(
                        f'vllm:{k}{{engine="0"}} {v}' for k, v in metrics(0).items()
                    )
                )

            def smi(args, **kwargs):
                if "--query-compute-apps" in args[1]:
                    return "GPU-demo, 18\n"
                return "GPU-demo, simulated, driver, 0\n"

            old = Path.read_text

            def read_text(path, *args, **kwargs):
                return cli if path.name == "cmdline" else old(path, *args, **kwargs)

            def resolve(path, **kwargs):
                if str(path) == "/model":
                    return p
                return path

            env = dict(
                MODEL="test",
                GPU_UUIDS="GPU-demo",
                BENCHMARK_ISOLATED="yes",
                UCG="trial",
                IMAGE_DIGEST=preflight.REF["image_digest"],
            )
            with (
                mock.patch.dict(os.environ, env),
                mock.patch.dict(preflight.REF, sha256=hashes),
                mock.patch.object(Path, "read_text", read_text),
                mock.patch.object(Path, "resolve", resolve),
                mock.patch.object(
                    preflight, "version", side_effect=preflight.REF["versions"].get
                ),
                mock.patch.object(preflight, "get", side_effect=fake_get),
                mock.patch.object(
                    preflight.subprocess, "check_output", side_effect=smi
                ),
            ):
                data = preflight.preflight(5)
                self.assertEqual(data["compute_pids"], {"GPU-demo": [18]})
                os.environ["GPU_UUIDS"] = "GPU-other"
                with self.assertRaises(ValueError):
                    preflight.preflight(5)
                os.environ["GPU_UUIDS"] = "GPU-demo"
                (p / "mock.safetensors").write_text("modified")
                with self.assertRaises(ValueError):
                    preflight.preflight(5)


class DummyServer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/v1/models":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"fixture","max_model_len":262144}]}')
        else:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                f'vllm:request_success_total{{engine="0"}} {self.server.calls}\n'.encode()
            )

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls += 1
        count = req["max_tokens"]
        event = dict(
            id="test-" + str(self.server.calls),
            choices=[dict(text="example", finish_reason="length")],
            usage=dict(prompt_tokens=len(req["prompt"]), completion_tokens=count),
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(
            ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode()
        )


class Replay(TestCase):
    def test_local_run(self):
        class HTTP(ThreadingHTTPServer):
            request_queue_size = 300
            calls = 0

        with TemporaryDirectory() as tmp, HTTP(("127.0.0.1", 0), DummyServer) as srv:
            thread = Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(srv.shutdown)
            folder = Path(tmp)
            tool = folder / "nvidia-smi"
            tool.write_text("#!/bin/sh\necho GPU-fixture\n")
            tool.chmod(0o700)
            env = dict(
                BASE=f"http://127.0.0.1:{srv.server_port}",
                MODEL="fixture",
                VLLM_API_KEY="simulated",
                PATH=tmp + os.pathsep + os.environ["PATH"],
            )
            original = run.subprocess.call

            def call(argv, **kwargs):
                if argv[1].endswith("long_context.py"):
                    p = Path(argv[1])
                    p.write_text(
                        p.read_text()
                        .replace(
                            'Path("/model/tokenizer.json")', 'Path("input-1.json")'
                        )
                        .replace(
                            preflight.REF["sha256"]["tokenizer.json"],
                            preflight.sha(p.parent / "input-1.json"),
                        )
                    )
                return original(argv, **kwargs)

            for test in (3, 4, 5):
                with self.subTest(test=test):
                    srv.calls = 0
                    n = 3 if test == 5 else 255
                    cfg = dict(
                        ucg="demo",
                        profile=test,
                        gpus={"GPU-fixture": {}, "GPU-second": {}},
                        before=metrics(0),
                        started=0,
                        revision=preflight.REF["revision"],
                        sha256=preflight.REF["sha256"],
                        same_image=True,
                        same_engine=True,
                        versions=preflight.REF["versions"],
                        compute_pids={},
                        manifest=preflight.REF["inputs_sha256"],
                    )
                    out = folder / str(test)
                    with (
                        mock.patch.dict(os.environ, env),
                        mock.patch.object(run, "preflight", return_value=cfg),
                        mock.patch.object(run, "get", return_value=""),
                        mock.patch.object(
                            run, "counters", side_effect=[metrics(0), metrics(n)]
                        ),
                        mock.patch.object(run, "gpu_processes", return_value={}),
                        mock.patch.object(run.time, "sleep"),
                        mock.patch.object(run.subprocess, "call", side_effect=call),
                        mock.patch("run.print"),
                    ):
                        code = run.run(test, out)
                    self.assertEqual(code, 0, (out / "client.log").read_text()[-250:])
                    r = report.assess(out)
                    self.assertEqual(r["decision"], "REVIEW")
                    data = (out / "results.jsonl").read_text()
                    self.assertNotIn("simulated", data)
                    rows = [json.loads(x) for x in data.splitlines()]
                    self.assertEqual(len(rows), n)
                    self.assertTrue(all(row["text"] == "example" for row in rows))
                    evidence = out / "allocation-trace.jsonl"
                    evidence.write_text(
                        "".join(
                            json.dumps(
                                dict(
                                    id=row["id"],
                                    uuids=["GPU-fixture", "GPU-second"]
                                    if test == 3
                                    else [
                                        "GPU-fixture"
                                        if row["index"] % 2
                                        else "GPU-second"
                                    ],
                                )
                            )
                            + "\n"
                            for row in rows
                        )
                    )
                    review = dict(
                        reviewer="tester",
                        placement_verified=True,
                        stream_reviewed=True,
                        foreign_workload=False,
                        trace_sha256=preflight.sha(evidence),
                    )
                    (out / "review.json").write_text(json.dumps(review))
                    self.assertEqual(
                        report.assess(out)["decision"],
                        "PASS",
                        report.assess(out)["evidence_flags"],
                    )
                    review.update(foreign_workload=True, incident_ref="log-1")
                    (out / "review.json").write_text(json.dumps(review))
                    self.assertEqual(report.assess(out)["decision"], "INTERRUPTED")
                    (out / "results.jsonl").write_text(data + " ")
                    with self.assertRaises(ValueError):
                        report.assess(out)
