"""The whole pipeline through the CLI entry point, against the mock running
in a background thread: workload -> schedule -> run -> summarize, then
smoke -> compare, cancel-test and scrape."""

import json

import mock_server
import pytest
from pilot_test_helpers import ThreadedMock, make_text

from pilot_client import cli
from pilot_client.util import read_json, read_jsonl


@pytest.fixture()
def mock():
    cfg = mock_server.MockConfig(ttfc_s=0.03, inter_chunk_s=0.005, tokens_per_chunk=[1, 2])
    with ThreadedMock(cfg) as m:
        yield m


@pytest.fixture()
def workdir(tmp_path, mock):
    """Corpus, prompts, classes, schedule and SLO files built through the CLI."""
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(make_text(9000), encoding="utf-8")
    prompts = tmp_path / "prompts.jsonl"
    rc = cli.main([
        "workload", "--tokenize-url", mock.base_url + "/tokenize", "--source", str(corpus),
        "--spec", "short:48:40", "--spec", "long:200:25", "--out", str(prompts),
        "--chat-template-kwargs", '{"enable_thinking": false}',
    ])
    assert rc == 0
    classes = tmp_path / "classes.json"
    classes.write_text(json.dumps({
        "prefill_heavy": {"weight": 1, "prompt_class": "long", "max_tokens": 4},
        "decode_heavy": {"weight": 1, "prompt_class": "short", "max_tokens": 12},
    }))
    sched = tmp_path / "sched.jsonl"
    args = ["schedule", "--prompts", str(prompts), "--classes", str(classes), "--rate", "20",
            "--window-s", "1.0", "--seed", "5"]
    assert cli.main(args + ["--out", str(sched)]) == 0
    assert cli.main(args + ["--out", str(tmp_path / "sched2.jsonl")]) == 0
    slo = tmp_path / "slo.json"
    slo.write_text(json.dumps({"classes": {
        "prefill_heavy": {"ttft_s": 0.5, "tpot_s": 0.05},
        "decode_heavy": {"ttft_s": 0.5, "tpot_s": 0.05},
    }}))
    return tmp_path


def test_workload_schedule_run_summarize(workdir, mock, capsys):
    prompts, sched, slo = workdir / "prompts.jsonl", workdir / "sched.jsonl", workdir / "slo.json"
    # schedule determinism through the CLI: byte-identical files and hashes
    assert sched.read_bytes() == (workdir / "sched2.jsonl").read_bytes()
    assert (workdir / "sched.jsonl.sha256").read_text() == (workdir / "sched2.jsonl.sha256").read_text()
    meta = read_json(str(sched) + ".meta.json")
    rows = read_jsonl(str(sched))
    assert meta["n_requests"] == len(rows) > 5 and meta["window_s"] == 1.0

    out = workdir / "runA"
    rc = cli.main([
        "run", "--base-url", mock.base_url, "--prompts", str(prompts), "--schedule", str(sched),
        "--schedule-sha256", meta["sha256"], "--drain-s", "1.0", "--out", str(out),
        "--greedy", "--run-id", "A",
    ])
    assert rc == 0
    recs = read_jsonl(str(out) + ".jsonl")
    man = read_json(str(out) + ".manifest.json")
    assert len(recs) == len(rows)
    assert all(r["status"] == "success" for r in recs)
    # the token IDs built by `workload` are what the server counted as the prompt
    assert all(r["prompt_tokens_match"] is True for r in recs)
    assert all(r["server_id"] == "cmpl-A-" + r["request_id"] for r in recs)
    assert {r["n_out"] for r in recs} == {4, 12}
    assert man["schedule_sha256"] == meta["sha256"] and man["window_s"] == 1.0
    assert man["config"]["payload_template"] == {"temperature": 0}
    assert man["config"]["return_token_ids"] is False and man["config"]["continuous_usage"] is True
    assert man["versions"]["python"] and man["start_wall_time"] > 1.7e9
    assert max(r["lag"] for r in recs) < 0.1

    summary_path = workdir / "summary.json"
    capsys.readouterr()
    rc = cli.main([
        "summarize", "--records", str(out) + ".jsonl", "--slo", str(slo), "--n-gpu", "2",
        "--schedule", str(sched), "--out", str(summary_path),
    ])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    s = read_json(str(summary_path))
    assert printed["G"] == s["G"]
    assert s["window_s"] == 1.0 and s["drain_s"] == 1.0 and s["denominator_s"] == 2.0  # from the manifest
    assert s["n_scheduled"] == len(rows) and s["status_counts"]["success"] == len(rows)
    assert s["n_qualified"] == len(rows)  # the mock is fast; loose SLOs
    assert s["G"] == pytest.approx(len(rows) / 2.0) and s["G_per_gpu"] == pytest.approx(len(rows) / 4.0)
    assert s["offered_rate"] == pytest.approx(len(rows) / 1.0)
    assert s["content_rule"] == "token"  # default since the natural-EOS fix (P1-1)
    assert set(s["by_class"]) == {"prefill_heavy", "decode_heavy"}
    # multi-token chunks were reported by the server and kept per event
    assert set(s["gaps_by_later_chunk_tokens"]) <= {"1", "2"}


def test_run_refuses_implicit_sampling_and_mismatched_schedule(workdir, mock):
    prompts, sched = workdir / "prompts.jsonl", workdir / "sched.jsonl"
    base = ["run", "--base-url", mock.base_url, "--prompts", str(prompts), "--schedule", str(sched),
            "--drain-s", "0.5", "--out", str(workdir / "x")]
    with pytest.raises(SystemExit, match="no temperature given"):
        cli.main(base)
    with pytest.raises(SystemExit, match="hash mismatch"):
        cli.main(base + ["--greedy", "--schedule-sha256", "0" * 64])
    with pytest.raises(SystemExit, match="differs from the schedule"):
        cli.main(base + ["--greedy", "--window-s", "2.0"])
    with pytest.raises(SystemExit, match="must not set 'max_tokens'"):
        cli.main(base + ["--params", '{"temperature": 0, "max_tokens": 3}'])
    assert not (workdir / "x.jsonl").exists()  # nothing was sent or written


def test_smoke_compare_cancel_and_scrape(workdir, mock, capsys):
    prompts = workdir / "prompts.jsonl"
    snap1, snap2 = workdir / "m1.json", workdir / "m2.json"
    assert cli.main(["scrape", "--url", mock.base_url + "/metrics", "--out", str(snap1)]) == 0
    common = ["--base-url", mock.base_url, "--prompts", str(prompts), "--n", "3",
              "--prompt-class", "short", "--max-tokens", "6", "--greedy"]
    assert cli.main(["smoke"] + common + ["--out", str(workdir / "sA"), "--run-id", "sa"]) == 0
    assert cli.main(["smoke"] + common + ["--out", str(workdir / "sB"), "--run-id", "sb",
                                          "--concurrency", "3"]) == 0
    a = read_jsonl(str(workdir / "sA.jsonl"))
    assert all(r["output_token_ids"] and len(r["output_token_ids"]) == 6 for r in a)  # smoke asks for ids
    assert all(r["mode"] == "closed_loop" for r in a)
    capsys.readouterr()
    assert cli.main(["compare", "--a", str(workdir / "sA.jsonl"), "--b", str(workdir / "sB.jsonl")]) == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["exact_match_rate"] == 1.0 and cmp_out["units"] == ["token_ids"]
    assert "pairs" not in cmp_out

    rc = cli.main(["cancel-test", "--base-url", mock.base_url, "--prompts", str(prompts),
                   "--n", "2", "--prompt-class", "short", "--max-tokens", "40", "--greedy",
                   "--cancel-after-events", "2", "--settle-s", "0.05", "--out", str(workdir / "cx")])
    assert rc == 0
    cx = read_jsonl(str(workdir / "cx.jsonl"))
    assert [r["status"] for r in cx] == ["cancelled_by_client"] * 2 + ["success"] * 2

    assert cli.main(["scrape", "--url", mock.base_url + "/metrics", "--out", str(snap2)]) == 0
    capsys.readouterr()
    assert cli.main(["scrape", "--before", str(snap1), "--after", str(snap2)]) == 0
    d = json.loads(capsys.readouterr().out)
    gen = [v for k, v in d["counters"].items() if k.startswith("vllm:generation_tokens_total")]
    # 3 + 3 smoke requests of 6 tokens and 2 resends of 40; cancelled ones are not completions
    assert gen[0]["delta"] == 6 * 6 + 2 * 40
    assert d["any_reset"] is False


def test_smoke_exit_code_is_nonzero_when_a_request_fails(workdir, capsys):
    cfg = mock_server.MockConfig(
        ttfc_s=0.01, overrides_by_request_id={"s000001": {"error": {"kind": "http", "status": 500}}}
    )
    with ThreadedMock(cfg) as m:
        capsys.readouterr()  # drop what the fixtures printed
        rc = cli.main(["smoke", "--base-url", m.base_url, "--prompts", str(workdir / "prompts.jsonl"),
                       "--n", "2", "--max-tokens", "3", "--greedy", "--out", str(workdir / "f")])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status_counts"]["http_error"] == 1 and out["status_counts"]["success"] == 1


# ------------------------------------------------- review fixes (2026-12-02)


def test_smoke_fail_fast_writes_records_so_far_and_exits_nonzero(workdir, capsys):
    cfg = mock_server.MockConfig(
        ttfc_s=0.01, overrides_by_request_id={"s000001": {"error": {"kind": "http", "status": 500}}}
    )
    prefix = workdir / "ff"
    with ThreadedMock(cfg) as m:
        capsys.readouterr()
        rc = cli.main(["smoke", "--base-url", m.base_url, "--prompts", str(workdir / "prompts.jsonl"),
                       "--n", "4", "--max-tokens", "3", "--greedy", "--fail-fast",
                       "--request-timeout-s", "30", "--out", str(prefix)])
    assert rc != 0
    recs = read_jsonl(str(prefix) + ".jsonl")
    man = read_json(str(prefix) + ".manifest.json")
    assert [r["status"] for r in recs] == ["success", "http_error"]
    assert man["fail_fast"] is True and man["stopped_early"] is True
    assert man["n_not_dispatched"] == 2 and man["first_failure"]["request_id"] == "s000001"
    assert man["config"]["request_timeout_s"] == 30.0
    assert not (workdir / "ff.partial.jsonl").exists()  # replaced by the final file
    out = json.loads(capsys.readouterr().out)
    assert out["stopped_early"] is True


def _run_once(workdir, mock, out):
    prompts, sched = workdir / "prompts.jsonl", workdir / "sched.jsonl"
    meta = read_json(str(sched) + ".meta.json")
    assert cli.main([
        "run", "--base-url", mock.base_url, "--prompts", str(prompts), "--schedule", str(sched),
        "--schedule-sha256", meta["sha256"], "--drain-s", "1.0", "--out", str(out), "--greedy",
    ]) == 0
    return str(out) + ".jsonl"


def test_summarize_refuses_arguments_that_contradict_the_manifest(workdir, mock):
    recs = _run_once(workdir, mock, workdir / "runS")
    slo = str(workdir / "slo.json")
    base = ["summarize", "--records", recs, "--slo", slo, "--n-gpu", "1"]
    with pytest.raises(SystemExit, match="--window-s 2.0 differs from the run manifest"):
        cli.main(base + ["--window-s", "2.0"])
    with pytest.raises(SystemExit, match="--drain-s 5.0 differs from the run manifest"):
        cli.main(base + ["--drain-s", "5.0"])
    assert cli.main(base + ["--window-s", "1.0", "--drain-s", "1.0"]) == 0  # repeating is fine
    # a different schedule than the one the run replayed
    other = workdir / "other.jsonl"
    assert cli.main(["schedule", "--prompts", str(workdir / "prompts.jsonl"), "--classes",
                     str(workdir / "classes.json"), "--rate", "20", "--window-s", "1.0",
                     "--seed", "6", "--out", str(other)]) == 0
    with pytest.raises(SystemExit, match="schedule_sha256"):
        cli.main(base + ["--schedule", str(other)])
    assert cli.main(base + ["--schedule", str(workdir / "sched.jsonl")]) == 0
    # a manifest that is not an open-loop run
    man = read_json(recs[: -len(".jsonl")] + ".manifest.json")
    man["mode"] = "closed_loop"
    (workdir / "runS.manifest.json").write_text(json.dumps(man))
    with pytest.raises(SystemExit, match="manifest mode"):
        cli.main(base)


def test_summarize_refuses_smoke_records(workdir, mock):
    prefix = workdir / "sm"
    assert cli.main(["smoke", "--base-url", mock.base_url, "--prompts", str(workdir / "prompts.jsonl"),
                     "--n", "2", "--max-tokens", "3", "--greedy", "--out", str(prefix)]) == 0
    with pytest.raises(SystemExit, match="open_loop"):
        cli.main(["summarize", "--records", str(prefix) + ".jsonl", "--slo", str(workdir / "slo.json"),
                  "--n-gpu", "1", "--window-s", "1", "--drain-s", "1"])


def test_ctrl_c_keeps_the_records_collected_so_far(workdir):
    """Real SIGINT to a real `run` process: completed records survive in
    <out>.partial.jsonl, no <out>.jsonl is written, exit code 130."""
    import os
    import signal
    import subprocess
    import sys
    import time

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = mock_server.MockConfig(ttfc_s=60.0, inter_chunk_s=0.005,
                                 overrides_by_request_id={"r000000": {"ttfc_s": 0.01}})
    prefix = workdir / "intr"
    partial = workdir / "intr.partial.jsonl"
    with ThreadedMock(cfg) as m:
        proc = subprocess.Popen(
            [sys.executable, "-m", "pilot_client", "run", "--base-url", m.base_url,
             "--prompts", str(workdir / "prompts.jsonl"), "--schedule", str(workdir / "sched.jsonl"),
             "--drain-s", "120", "--greedy", "--out", str(prefix)],
            cwd=root, env=dict(os.environ, PYTHONPATH=root), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.time() + 20
            while time.time() < deadline:
                if partial.exists() and partial.read_text().count("\n") >= 1:
                    break
                time.sleep(0.02)
            time.sleep(0.3)
            proc.send_signal(signal.SIGINT)
            _out, err = proc.communicate(timeout=20)
        finally:
            if proc.poll() is None:
                proc.kill()
    assert proc.returncode == 130, err
    lines = [json.loads(x) for x in partial.read_text().splitlines()]
    by = {r["request_id"]: r for r in lines}
    assert by["r000000"]["status"] == "success"
    assert len(lines) >= 2 and all(
        r["status"] == "connection_error" and r["error_kind"] == "client_interrupted"
        for r in lines if r["request_id"] != "r000000")
    assert not (workdir / "intr.jsonl").exists() and not (workdir / "intr.manifest.json").exists()
    pm = read_json(str(workdir / "intr.partial.manifest.json"))
    assert pm["interrupted"] is True and pm["n_records_kept"] == len(lines)
