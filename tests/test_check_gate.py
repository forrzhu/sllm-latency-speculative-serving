"""Tests for gates/check_gate.py, gates/thresholds.json and gates/RUNBOOK.md.

Every evidence file used here is synthetic (tests/fixtures/check_gate/, built by
tests/gate_fixture_builder.py). What these tests establish:

  * with complete, consistent evidence each gate's frozen verdict is pass;
  * each named failure makes the gate fail (negative controls);
  * a criterion without evidence is not_evaluable and the gate is then never pass;
  * provisional criteria are reported apart from frozen ones and never change the
    frozen verdict or the exit code;
  * every quote in thresholds.json and in RUNBOOK.md is verbatim in the document it cites;
  * every command in RUNBOOK.md parses with the real argument parsers of this package.

They do not establish anything about a real vLLM server, Mooncake or a GPU: nothing in
this package has run on one.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "gates"), os.path.join(ROOT, "instrumentation"), os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_gate as cg  # noqa: E402
import gate_fixture_builder as fb  # noqa: E402
import mock_server  # noqa: E402
from pilot_test_helpers import make_prompts, run as run_async  # noqa: E402

from pilot_client import cli as pc_cli  # noqa: E402
from pilot_client import loadgen, promscrape  # noqa: E402

G = os.path.join(ROOT, "tests", "fixtures", "check_gate")
PROJECT = os.path.dirname(ROOT)  # holds Execution-2026-10-30/ and Final Project/ on the authoring machine
PASS, FAIL, NE = cg.PASS, cg.FAIL, cg.NE


def fx(*parts: str) -> str:
    return os.path.join(G, *parts)


# ------------------------------------------------------------------ invocation helpers
# Earlier gates' verdicts are produced at test time (they carry a generation timestamp), in
# a throw-away directory inside tests/ that is removed when the test process exits.
_PRIOR_DIR = tempfile.mkdtemp(prefix=".tmp_prior_verdicts_", dir=os.path.dirname(os.path.abspath(__file__)))
atexit.register(shutil.rmtree, _PRIOR_DIR, True)
_PRIORS: dict[str, str] = {}


def prior(gate: str) -> str:
    """Path of the passing verdict of an earlier gate (A, B or C) on the pass fixtures."""
    if gate not in _PRIORS:
        path = os.path.join(_PRIOR_DIR, f"{gate}.json")
        code, v = check(gate.lower(), dict(base_args(gate.lower()), **{"--out": path}))
        assert code == 0, (gate, not_passing(v))
        _PRIORS[gate] = path
    return _PRIORS[gate]


def base_args(gate: str) -> dict:
    common = {"--budget-log": fx("common", "budget_log.json"), "--as-of": fb.AS_OF}
    if gate == "a":
        return dict(common, **{
            "--manifest": fx("gate_a_pass", "manifest"),
            "--m1-smoke": fx("gate_a_pass", "m1_smoke.jsonl"),
            "--m3-smoke": [fx("gate_a_pass", "m3_smoke_gpu0.jsonl"), fx("gate_a_pass", "m3_smoke_gpu1.jsonl")],
        })
    if gate == "b":
        return dict(common, **{
            "--manifest": fx("gate_b_pass", "manifest"),
            "--gate-a-verdict": prior("A"),
            "--prompts": fx("common", "prompts.jsonl"),
            "--m1-records": fx("gate_b_pass", "m1.jsonl"),
            "--m3-records": fx("gate_b_pass", "m3_c1.jsonl"),
            "--m3-records-c4": fx("gate_b_pass", "m3_c4.jsonl"),
            "--m3-sampled-records": fx("gate_b_pass", "m3_sampled.jsonl"),
            "--m3-trace": fx("gate_b_pass", "m3_trace.jsonl"),
            "--m3-prom": fx("gate_b_pass", "m3_prom.json"),
            "--m3-prom-idle": [fx("gate_b_pass", "m3_prom_idle.json")],
        })
    if gate == "c":
        return dict(common, **{
            "--manifest": fx("gate_c_pass", "manifest"),
            "--gate-b-verdict": prior("B"),
            "--prompts": fx("common", "prompts.jsonl"),
            "--m2-records": fx("gate_c_pass", "m2.jsonl"),
            "--m1-records": fx("gate_b_pass", "m1.jsonl"),
            "--trace": fx("gate_c_pass", "trace.jsonl"),
            "--prom-prefill": fx("gate_c_pass", "prom_prefill.json"),
            "--prom-decode": fx("gate_c_pass", "prom_decode.json"),
            "--prom-prefill-idle": [fx("gate_c_pass", "prom_prefill_idle1.json")],
            "--prom-decode-idle": [fx("gate_c_pass", "prom_decode_idle1.json")],
        })
    if gate == "d":
        return dict(common, **{
            "--manifest": fx("gate_d_pass", "manifest"),
            "--gate-b-verdict": prior("B"),
            "--gate-c-verdict": prior("C"),
            "--prompts": fx("common", "prompts.jsonl"),
            "--m4-records": fx("gate_d_pass", "m4.jsonl"),
            "--m4-concurrent-records": fx("gate_d_pass", "m4_conc.jsonl"),
            "--m4-cancel-records": fx("gate_d_pass", "m4_cancel.jsonl"),
            "--m3-records": fx("gate_b_pass", "m3_c1.jsonl"),
            "--m2-records": fx("gate_c_pass", "m2.jsonl"),
            "--trace": fx("gate_d_pass", "trace.jsonl"),
            "--prom-prefill": fx("gate_d_pass", "prom_prefill.json"),
            "--prom-decode": fx("gate_d_pass", "prom_decode.json"),
            "--prom-prefill-idle": [fx("gate_d_pass", f"prom_prefill_idle{i}.json") for i in (1, 2, 3)],
            "--prom-decode-idle": [fx("gate_d_pass", f"prom_decode_idle{i}.json") for i in (1, 2, 3)],
            "--failure-control-id": [fb.CONTROL_ID],
            "--failure-control-records": fx("gate_d_pass", "m4_control.jsonl"),
        })
    raise AssertionError(gate)


def to_argv(gate: str, opts: dict) -> list[str]:
    argv = [gate]
    for k, v in opts.items():
        for item in v if isinstance(v, list) else [v]:
            argv += [k, item]
    return argv


def check(gate: str, opts: dict) -> tuple[int, dict]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cg.main(to_argv(gate, opts))
    verdict = json.loads(out.getvalue())
    assert verdict["exit_code"] == code
    return code, verdict


def by_id(verdict: dict, block: str = "frozen") -> dict:
    return {c["id"]: c for c in verdict[block]["criteria"]}


def results(verdict: dict, block: str = "frozen") -> dict:
    return {c["id"]: c["result"] for c in verdict[block]["criteria"]}


def not_passing(verdict: dict, block: str = "frozen") -> dict:
    return {k: v for k, v in results(verdict, block).items() if v != PASS}


@pytest.fixture
def scratch():
    """A throw-away directory inside the deliverable folder (removed afterwards)."""
    d = tempfile.mkdtemp(prefix=".tmp_check_gate_", dir=os.path.dirname(os.path.abspath(__file__)))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def mutated(scratch_dir: str, src: str, fn, name: str | None = None) -> str:
    """Copy a JSON or JSONL evidence file (and its run manifest) with one change applied."""
    dst = os.path.join(scratch_dir, name or os.path.basename(src))
    if src.endswith(".jsonl"):
        rows = cg.load_jsonl(src)
        fn(rows)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
        side = src[: -len(".jsonl")] + ".manifest.json"
        if os.path.isfile(side):
            shutil.copy(side, dst[: -len(".jsonl")] + ".manifest.json")
    else:
        obj = cg.load_json(src)
        fn(obj)
        with open(dst, "w", encoding="utf-8") as fh:
            json.dump(obj, fh)
    return dst


def requests_of(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("record") == "request" and r.get("transfer_id") != fb.CONTROL_ID]


# ------------------------------------------------------------------ fixtures and thresholds
def test_fixtures_on_disk_are_what_the_builder_produces():
    """The trace fixtures come from the real parse_trace.py and the Prometheus fixtures from
    the real promscrape.diff; if either tool changes its output this test fails."""
    built = fb.build_all()
    on_disk = {}
    for dirpath, _dirs, files in os.walk(G):
        for f in files:
            p = os.path.join(dirpath, f)
            with open(p, encoding="utf-8") as fh:
                on_disk[os.path.relpath(p, G).replace(os.sep, "/")] = fh.read()
    assert sorted(on_disk) == sorted(built)
    changed = [k for k in built if built[k] != on_disk[k]]
    assert not changed, f"regenerate with tests/gate_fixture_builder.py: {changed[:5]}"


def test_every_fixture_says_it_is_synthetic():
    assert "SYNTHETIC" in open(fx("README.txt"), encoding="utf-8").read()
    for rel in ("common/budget_log.json", "gate_d_pass/m4.manifest.json", "gate_a_pass/manifest/manifest.txt"):
        assert "SYNTHETIC" in open(fx(*rel.split("/")), encoding="utf-8").read(), rel


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("*", "").replace("`", "")).strip()


def _source_text(rel: str) -> str | None:
    path = os.path.join(PROJECT, rel)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return _norm(fh.read())


def test_thresholds_statuses_and_sources():
    th = cg.Thresholds(cg.DEFAULT_THRESHOLDS)
    statuses = {c["status"] for c in th.by_id.values()}
    assert statuses == {cg.FROZEN, cg.READING, cg.PROVISIONAL}
    for c in th.by_id.values():
        files = {os.path.basename(s["file"]) for s in c["source"]}
        if c["status"] in cg.DECIDING:
            assert files <= {"pilot-plan.md", "m4-source-audit.md"}, c["id"]
            assert ".prov." not in c["id"], c["id"]
        else:
            assert files == {"final.md"}, c["id"]
            assert c["id"].startswith(("D.prov.", "B.prov.")), c["id"]
        if c["status"] == cg.READING:
            assert c["reading"].strip(), c["id"]
    # numbers this package read into the frozen texts are marked as readings (P1-x review)
    for cid in ("W.frozen.length_classes", "W.frozen.context_cap", "BUDGET.frozen.request_timeout_s",
                "D.frozen.d_first_draft_passes_bounded", "OUT.frozen.no_degenerate_output", "BUDGET.frozen.log_current"):
        assert th.by_id[cid]["status"] == cg.READING, cid
    assert th.value("D.frozen.d_first_draft_passes_bounded") == 1 + th.value("D.frozen.k")[0]
    assert prov_all_final_items(th)
    # the numbers of the unadopted revision's Gate D table are all present and provisional
    prov = {c["id"]: c["value"] for c in th.by_id.values() if c["status"] == cg.PROVISIONAL}
    assert prov["D.prov.target_reuse_fraction"] == 0.99 and prov["D.prov.draft_reuse_max_tokens"] == 16
    assert prov["D.prov.residual_median"] == 0.05 and prov["D.prov.residual_p95"] == 0.10
    assert prov["D.prov.bytes_within_one_block_fraction"] == 0.95
    assert prov["D.prov.acceptance_rel_err_overall"] == 0.10 and prov["D.prov.reclamation_window_s"] == 30
    assert th.value("BUDGET.frozen.gpu_hours_cap") == 12 and th.value("W.frozen.max_output_tokens") == 128
    assert th.value("D.frozen.k") == [3]


def prov_all_final_items(th) -> bool:
    """The final.md section 12 items the review asked for are present, provisional, never deciding."""
    want = {"B.prov.per_iteration_prefill_control": True, "B.prov.per_position_probability_capture": True,
            "D.prov.tier1_positions": [1, 2, 4, 8, 16], "D.prov.tier2_prompts": 10, "D.prov.tier2_prompt_tokens": 512,
            "D.prov.tier2_output_tokens": 8, "D.prov.tier2_temperature": 0.7, "D.prov.tier2_binning_top_k": 20,
            "D.prov.fault_null_passes": True, "D.prov.fault_dropped_block_fails": True,
            "D.prov.fault_swapped_layer_fails": True, "D.prov.fault_zeroed_draft_kv_fails_acceptance": True,
            "D.prov.cancellations_spread_around_transfer": True, "D.prov.cost_estimate_gpu_hours": 2.7}
    return all(th.by_id[k]["status"] == cg.PROVISIONAL and th.value(k) == v for k, v in want.items())


def test_the_shipped_thresholds_file_is_the_canonical_one():
    th = cg.Thresholds(cg.DEFAULT_THRESHOLDS)
    assert th.canonical and th.sha256 == cg.CANONICAL_THRESHOLDS_SHA256


def test_every_threshold_quote_is_verbatim_in_its_source():
    th = cg.Thresholds(cg.DEFAULT_THRESHOLDS)
    texts, missing, n = {}, [], 0
    for c in th.by_id.values():
        for s in c["source"]:
            if s["file"] not in texts:
                texts[s["file"]] = _source_text(s["file"])
            if texts[s["file"]] is None:
                pytest.skip(f"{s['file']} is not next to this folder (the project documents were not copied)")
            n += 1
            if _norm(s["quote"]) not in texts[s["file"]]:
                missing.append((c["id"], s["quote"][:80]))
    assert n > 150 and not missing, missing


def test_checker_and_thresholds_name_the_same_automated_criteria():
    th = cg.Thresholds(cg.DEFAULT_THRESHOLDS)
    src = open(os.path.join(ROOT, "gates", "check_gate.py"), encoding="utf-8").read()
    used = set(re.findall(r'"((?:A|B|C|D|W|PD|BUDGET|CFG|OUT)\.(?:frozen|prov)\.[a-z0-9_]+)"', src))
    auto = {c["id"] for c in th.by_id.values() if c["evaluated_by"] in (cg.AUTO, cg.PARAM)}
    assert used == auto, (sorted(used - auto), sorted(auto - used))


def test_a_provisional_number_cannot_be_relabelled_frozen(scratch):
    def relabel(doc):
        for c in doc["criteria"]:
            if c["id"] == "D.prov.draft_reuse_max_tokens":
                c["status"] = cg.FROZEN

    bad = mutated(scratch, cg.DEFAULT_THRESHOLDS, relabel)
    with pytest.raises(cg.InputError, match="frozen but cites"):
        cg.Thresholds(bad)
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        assert cg.main(["d", "--thresholds", bad]) == 64


# ------------------------------------------------------------------ passing cases
@pytest.mark.parametrize("gate,n_frozen", [("a", 28), ("b", 34), ("c", 35), ("d", 53)])
def test_gate_passes_on_complete_consistent_evidence(gate, n_frozen):
    code, v = check(gate, base_args(gate))
    assert not_passing(v) == {}
    assert code == 0 and v["frozen"]["verdict"] == PASS
    assert v["frozen"]["counts"] == {PASS: n_frozen, FAIL: 0, NE: 0}
    for c in v["frozen"]["criteria"]:
        assert c["status"] in cg.DECIDING and c["source"], c["id"]
        assert c["evidence"], f"{c['id']} passed without an evidence file"
        assert all(os.path.exists(e) for e in c["evidence"]), c["id"]
        assert c["measured"] is not None, c["id"]
    assert v["manual_evidence_required"], "manual items must be listed even when everything automated passes"
    readings = {c["id"] for c in v["frozen"]["criteria"] if c["status"] == cg.READING}
    assert readings and set(v["readings_needing_user_confirmation"]) == readings
    assert v["thresholds_canonical"] is True and v["checker_sha256"] == sha256(cg.CHECKER_PATH)
    assert "pass candidate" in v["gate_decision_rule"] and "waives it in writing" in v["gate_decision_rule"]
    if gate == "d":  # P1-3: both acceptance rates and their difference are always put before the user
        assert len(v["attention"]) == 1 and "S5" in v["attention"][0] and "relative difference" in v["attention"][0]
    else:
        assert v["attention"] == []


def sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def test_gate_d_pass_reports_the_expected_measurements():
    _code, v = check("d", base_args("d"))
    f = by_id(v)
    assert f["D.frozen.k"]["measured"] == [3]
    assert f["D.frozen.draft_layers_registered_p"]["measured"] == 1
    assert f["PD.frozen.no_recompute_after_claimed_import"]["measured"] == 0
    assert f["D.frozen.drafts_accepted"]["measured"] == 2 * (18 + 20 + 21) + (18 + 18 + 20 + 20)
    assert f["D.frozen.acceptance_compared_with_m3"]["measured"]["rel_err"] == 0
    assert f["D.frozen.failure_control_identified"]["measured"][fb.CONTROL_ID]["state_reuse_ok"] is False
    assert f["BUDGET.frozen.gpu_hours_cap"]["measured"] == 8.0
    assert f["PD.frozen.kv_usage_returns_to_baseline"]["measured"] == 0.0


# ------------------------------------------------------------------ negative controls: Gate D
def d_with(case: str, *names: str) -> dict:
    """Passing Gate D arguments with the named evidence taken from a failing fixture."""
    opts = base_args("d")
    table = {
        "trace": ("--trace", "trace.jsonl"),
        "m4": ("--m4-records", "m4.jsonl"),
        "conc": ("--m4-concurrent-records", "m4_conc.jsonl"),
        "prom_decode": ("--prom-decode", "prom_decode.json"),
    }
    for n in names:
        key, f = table[n]
        opts[key] = fx(case, f)
    return opts


def test_gate_d_fails_when_decode_recomputes_the_prompt_after_a_claimed_import():
    code, v = check("d", d_with("gate_d_full_recompute", "trace"))
    bad = not_passing(v)
    assert code == 1 and v["frozen"]["verdict"] == FAIL
    assert bad["PD.frozen.no_recompute_after_claimed_import"] == FAIL
    assert bad["PD.frozen.boundary_resume"] == FAIL
    assert by_id(v)["PD.frozen.no_recompute_after_claimed_import"]["measured"] == 1
    # the request produced output and moved the right bytes: only the resume evidence catches it
    assert results(v)["PD.frozen.bytes_moved"] == PASS and results(v)["D.frozen.outputs_finite"] == PASS
    assert results(v, "provisional")["D.prov.target_reuse_fraction"] == FAIL


def test_gate_d_fails_when_no_draft_token_is_accepted():
    code, v = check("d", d_with("gate_d_no_accept", "m4", "conc", "prom_decode"))
    bad = not_passing(v)
    assert code == 1
    assert bad["D.frozen.drafts_accepted"] == FAIL and bad["D.frozen.accepted_counter"] == FAIL
    assert by_id(v)["D.frozen.drafts_accepted"]["measured"] == 0
    assert results(v)["D.frozen.drafts_proposed"] == PASS  # drafts were proposed, none accepted
    assert results(v, "provisional")["D.prov.acceptance_rel_err_overall"] == FAIL


def test_gate_d_fails_on_zero_acceptance_even_if_only_the_client_evidence_shows_it():
    code, v = check("d", d_with("gate_d_no_accept", "m4", "conc"))  # counter still says accepted > 0
    assert code == 1 and not_passing(v)["D.frozen.drafts_accepted"] == FAIL


def test_gate_d_fails_when_draft_layers_are_absent_from_registration():
    code, v = check("d", d_with("gate_d_no_draft_layers", "trace"))
    bad = not_passing(v)
    assert code == 1
    assert bad["D.frozen.draft_layers_registered_p"] == FAIL and bad["D.frozen.draft_layers_registered_d"] == FAIL
    assert by_id(v)["D.frozen.draft_layers_registered_p"]["measured"] == 0
    assert bad["D.frozen.draft_bytes_ledger"] == FAIL  # and no draft bytes moved
    assert results(v)["PD.frozen.target_bytes_ledger"] == PASS


def test_gate_d_fails_when_the_draft_layer_is_registered_on_one_worker_only():
    code, v = check("d", d_with("gate_d_draft_missing_on_p", "trace"))
    bad = not_passing(v)
    assert code == 1
    assert bad["D.frozen.draft_layers_registered_p"] == FAIL
    assert results(v)["D.frozen.draft_layers_registered_d"] == PASS
    assert bad["PD.frozen.layout_compatible"] == FAIL and bad["D.frozen.draft_bytes_ledger"] == FAIL


def test_gate_d_fails_when_transferred_bytes_do_not_match_the_ledger():
    code, v = check("d", d_with("gate_d_ledger_mismatch", "trace"))
    bad = not_passing(v)
    assert code == 1
    # P's plan is internally consistent and non-zero; only the ledger against D's
    # registration and requested blocks sees the two missing draft blocks.
    assert bad == {"D.frozen.draft_bytes_ledger": FAIL}
    assert by_id(v)["D.frozen.draft_bytes_ledger"]["measured"] == 1
    # two blocks short is outside the provisional one-block tolerance for that request: 11 of 12
    within = by_id(v, "provisional")["D.prov.bytes_within_one_block_fraction"]
    assert within["measured"] == pytest.approx(11 / 12, abs=1e-6) and within["result"] == FAIL


def test_gate_d_target_ledger_catches_a_short_target_transfer(scratch):
    def shorten(rows):
        t = requests_of(rows)[0]["transfer"]
        t["bytes_target"] -= fb.PAGE[fb.T0]

    opts = dict(base_args("d"), **{"--trace": mutated(scratch, fx("gate_d_pass", "trace.jsonl"), shorten)})
    code, v = check("d", opts)
    assert code == 1 and not_passing(v) == {"PD.frozen.target_bytes_ledger": FAIL}


def test_ledger_is_not_evaluable_when_kernel_and_scheduler_block_counts_differ(scratch):
    def split(rows):
        for r in requests_of(rows):
            t = r["transfer"]
            t["src_blocks_by_group_kernel"] = t["dst_blocks_by_group_kernel"] = [2 * t["dst_blocks_by_group_logical"][0]]

    opts = dict(base_args("d"), **{"--trace": mutated(scratch, fx("gate_d_pass", "trace.jsonl"), split)})
    code, v = check("d", opts)
    assert code == 2
    assert not_passing(v)["PD.frozen.target_bytes_ledger"] == NE


@pytest.mark.parametrize(
    "change,criterion,expected",
    [
        (lambda r: r["decode"].__setitem__("free", None), "PD.frozen.blocks_freed", FAIL),
        (lambda r: r["prefill"]["draft_steps"][0].__setitem__("k", 1), "D.frozen.k", FAIL),
        (lambda r: r["decode"].__setitem__("draft_steps", []), "D.frozen.d_draft_step_recorded", FAIL),
        (lambda r: r["decode"]["draft_pass_tokens_first_two_steps"].__setitem__(0, r["prompt_tokens"]["d"]),
         "D.frozen.d_draft_not_full_prompt", FAIL),
        (lambda r: r["transfer"].__setitem__("recv_done_mono", None), "PD.frozen.receive_complete", FAIL),
        (lambda r: r["transfer"].__setitem__("src_ready_mono", None), "PD.frozen.receive_complete", FAIL),
        (lambda r: r["decode"].__setitem__("ext_tokens_reported", 0), "PD.frozen.external_tokens_reported", FAIL),
        (lambda r: r["prompt_tokens"].__setitem__("p", r["prompt_tokens"]["d"] - 1), "PD.frozen.prompt_tokens_consistent", FAIL),
        (lambda r: r["transfer"].__setitem__("dst_blocks_by_group_kernel", [1]), "PD.frozen.block_counts_equal", FAIL),
        (lambda r: r["transfer"].__setitem__("bytes", 0), "PD.frozen.bytes_moved", FAIL),
    ],
)
def test_one_bad_request_in_the_trace_fails_gate_d(scratch, change, criterion, expected):
    def apply(rows):
        change(requests_of(rows)[3])

    opts = dict(base_args("d"), **{"--trace": mutated(scratch, fx("gate_d_pass", "trace.jsonl"), apply)})
    code, v = check("d", opts)
    assert code == 1
    assert not_passing(v)[criterion] == expected


def test_k_is_not_evaluable_when_it_was_not_observed_on_the_prefill_worker(scratch):
    """No draft_step on P (Model Runner V1, or a missing hunk) is missing evidence about
    P's K. D reporting K=3 does not answer for P."""
    def no_p_draft_steps(rows):
        for r in requests_of(rows):
            r["prefill"]["draft_steps"] = []

    opts = dict(base_args("d"), **{"--trace": mutated(scratch, fx("gate_d_pass", "trace.jsonl"), no_p_draft_steps)})
    code, v = check("d", opts)
    assert code == 2 and not_passing(v) == {"D.frozen.k": NE}


def test_valid_output_rule():
    ok = {"status": "success", "n_out": 16, "max_tokens_requested": 128, "token_count_mismatch": False}
    assert cg.valid_output(ok)
    for change in ({"n_out": 0}, {"n_out": 129}, {"n_out": None}, {"n_out": True}, {"token_count_mismatch": True},
                   {"status": "invalid_zero_tokens"}, {"status": "connection_error"}, {"max_tokens_requested": None}):
        assert not cg.valid_output(dict(ok, **change)), change
    assert cg.valid_output(dict(ok, n_out=1)) and cg.valid_output(dict(ok, n_out=128))
    assert cg.valid_output(dict(ok, token_count_mismatch=None))  # no second count to compare with


def test_registration_problems_fail_or_block_gate_d(scratch):
    def proto(rows):
        rows[0]["trace"]["d"]["native"]["protocol"] = "rdma"

    def malformed(rows):
        rows[0]["trace"]["p"]["malformed"] = 2

    def unknown(rows):
        for side in ("p", "d"):
            rows[0]["sides"][side]["n_unknown"], rows[0]["sides"][side]["n_draft"] = 1, 0

    src = fx("gate_d_pass", "trace.jsonl")
    code, v = check("d", dict(base_args("d"), **{"--trace": mutated(scratch, src, proto)}))
    assert code == 1 and not_passing(v) == {"PD.frozen.protocol_recorded": FAIL}
    code, v = check("d", dict(base_args("d"), **{"--trace": mutated(scratch, src, malformed)}))
    assert code == 1 and not_passing(v) == {"PD.frozen.trace_integrity": FAIL}
    code, v = check("d", dict(base_args("d"), **{"--trace": mutated(scratch, src, unknown)}))
    bad = not_passing(v)
    assert code == 1 and bad["D.frozen.layer_classes_known"] == FAIL
    # unknown classes (Model Runner V1) are never read as "draft layers present"
    assert bad["D.frozen.draft_layers_registered_p"] == NE and bad["D.frozen.draft_layers_registered_d"] == NE


def test_failure_control_must_be_identified_and_never_scored_as_reuse(scratch):
    src = fx("gate_d_pass", "trace.jsonl")

    def control(rows):
        return next(r for r in rows if r.get("transfer_id") == fb.CONTROL_ID)

    # the real parser output for the control request: failed, not reused
    c = control(cg.load_jsonl(src))
    assert c["state_reuse_ok"] is False and "transfer_failed" in c["flags"] and c["decode"]["resume"] == "no_step"

    def silent(rows):
        control(rows)["state_reuse_ok"] = True

    def unflagged(rows):
        control(rows)["flags"] = ["no_import_event"]

    for change in (silent, unflagged):
        code, v = check("d", dict(base_args("d"), **{"--trace": mutated(scratch, src, change)}))
        assert code == 1 and not_passing(v) == {"D.frozen.failure_control_identified": FAIL}

    opts = base_args("d")
    opts["--failure-control-id"] = ["xfer-not-in-the-trace"]
    code, v = check("d", opts)
    bad = not_passing(v)
    assert code == 2 and bad == {"D.frozen.failure_control_identified": NE}
    # without the declaration the failed control request is an ordinary stray trace record
    assert any("join no supplied client record" in a for a in v["attention"])


def test_recompute_in_a_request_the_client_did_not_record_still_fails(scratch):
    """The stop criterion is counted over the whole trace, not only over joined requests."""
    donor = requests_of(cg.load_jsonl(fx("gate_d_full_recompute", "trace.jsonl")))
    bad_rec = next(r for r in donor if "recompute_after_claimed_success" in r["flags"])

    def add_stray(rows):
        rows.append(dict(bad_rec, transfer_id="xfer-stray", d_req_id="x", p_req_id="y"))

    code, v = check("d", dict(base_args("d"), **{"--trace": mutated(scratch, fx("gate_d_pass", "trace.jsonl"), add_stray)}))
    assert code == 1 and not_passing(v) == {"PD.frozen.no_recompute_after_claimed_import": FAIL}
    assert any("xfer-stray" in a for a in v["attention"])


def test_client_side_problems_fail_gate_d(scratch):
    src = fx("gate_d_pass", "m4.jsonl")

    def zero(rows):
        rows[1].update(status="invalid_zero_tokens", n_out=0)

    def big(rows):
        rows[0]["max_tokens_requested"] = 256

    def mismatch(rows):
        rows[2]["prompt_tokens_match"] = False

    def other_prompt(rows):
        rows[0]["prompt_tokens_expected"] -= 1

    code, v = check("d", dict(base_args("d"), **{"--m4-records": mutated(scratch, src, zero)}))
    assert code == 1 and not_passing(v)["D.frozen.outputs_finite"] == FAIL
    code, v = check("d", dict(base_args("d"), **{"--m4-records": mutated(scratch, src, big)}))
    assert code == 1 and not_passing(v) == {"W.frozen.max_output_tokens": FAIL}
    code, v = check("d", dict(base_args("d"), **{"--m4-records": mutated(scratch, src, mismatch)}))
    assert code == 1 and not_passing(v) == {"W.frozen.prompt_tokens_match": FAIL}
    code, v = check("d", dict(base_args("d"), **{"--m4-records": mutated(scratch, src, other_prompt)}))
    bad = not_passing(v)
    assert code == 1 and bad["D.frozen.same_prompts_as_m3"] == FAIL and bad["D.frozen.same_prompts_as_m2"] == FAIL
    assert bad["D.frozen.acceptance_compared_with_m3"] == NE  # not the same requests: no comparison is claimed


def test_concurrent_and_cancel_cases_are_checked(scratch):
    def serial(man):
        man["concurrency"] = 1

    src = fx("gate_d_pass", "m4_conc.jsonl")
    dst = os.path.join(scratch, "m4_conc.jsonl")
    shutil.copy(src, dst)
    mutated(scratch, fx("gate_d_pass", "m4_conc.manifest.json"), serial)
    code, v = check("d", dict(base_args("d"), **{"--m4-concurrent-records": dst}))
    assert code == 1 and not_passing(v) == {"D.frozen.concurrent_batch": FAIL}

    def nobody_cancelled(rows):
        for r in rows:
            if r["status"] == "cancelled_by_client":
                r.update(status="success", n_out=16, max_tokens_requested=128, token_count_mismatch=False,
                         prompt_tokens=r["prompt_tokens_expected"], prompt_tokens_match=True)

    code, v = check("d", dict(base_args("d"), **{"--m4-cancel-records": mutated(scratch, fx("gate_d_pass", "m4_cancel.jsonl"), nobody_cancelled)}))
    assert code == 1 and not_passing(v)["D.frozen.cancel_reuse"] == FAIL


# ------------------------------------------------------------------ negative controls: Gates A, B, C
def test_gate_c_fails_on_recompute_after_claimed_import():
    opts = dict(base_args("c"), **{"--trace": fx("gate_c_recompute", "trace.jsonl")})
    code, v = check("c", opts)
    bad = not_passing(v)
    assert code == 1
    assert bad == {"PD.frozen.no_recompute_after_claimed_import": FAIL, "PD.frozen.boundary_resume": FAIL}


def test_gate_c_fails_when_the_ordinary_control_was_launched_with_a_drafter():
    opts = dict(base_args("c"), **{"--trace": fx("gate_d_pass", "trace.jsonl")})
    code, v = check("c", opts)
    bad = not_passing(v)
    assert code == 1 and bad["C.frozen.m2_has_no_draft"] == FAIL
    assert bad["PD.frozen.join_complete"] == FAIL  # and it is another run's trace


def test_gate_b_fails_when_no_draft_token_is_accepted():
    opts = dict(base_args("b"), **{
        "--m3-records": fx("gate_b_no_accept", "m3_c1.jsonl"),
        "--m3-records-c4": fx("gate_b_no_accept", "m3_c4.jsonl"),
        "--m3-prom": fx("gate_b_no_accept", "m3_prom.json"),
    })
    code, v = check("b", opts)
    bad = not_passing(v)
    assert code == 1
    assert bad == {"B.frozen.drafts_accepted": FAIL, "B.frozen.accepted_counter": FAIL}
    assert results(v)["B.frozen.drafts_proposed"] == PASS


def test_gate_b_fails_when_blocks_are_not_released():
    opts = dict(base_args("b"), **{"--m3-prom-idle": [fx("gate_b_leak", "m3_prom_idle.json")]})
    code, v = check("b", opts)
    assert code == 1 and not_passing(v) == {"B.frozen.kv_usage_returns_to_baseline": FAIL}
    assert by_id(v)["B.frozen.kv_usage_returns_to_baseline"]["measured"] == pytest.approx(0.0125)


def test_gate_b_other_failures(scratch):
    def hot(man):
        man["config"]["payload_template"]["temperature"] = 0.7

    def greedy(man):
        man["config"]["payload_template"]["temperature"] = 0

    def no_metrics(rows):
        rows[0]["server_metrics"] = None

    def different_output(rows):
        rows[0]["output_token_ids"][5] += 1

    shutil.copy(fx("gate_b_pass", "m3_c4.jsonl"), os.path.join(scratch, "m3_c4.jsonl"))
    mutated(scratch, fx("gate_b_pass", "m3_c4.manifest.json"), hot)
    code, v = check("b", dict(base_args("b"), **{"--m3-records-c4": os.path.join(scratch, "m3_c4.jsonl")}))
    assert code == 1 and not_passing(v) == {"B.frozen.greedy_diagnostic": FAIL}

    shutil.copy(fx("gate_b_pass", "m3_sampled.jsonl"), os.path.join(scratch, "m3_sampled.jsonl"))
    mutated(scratch, fx("gate_b_pass", "m3_sampled.manifest.json"), greedy)
    code, v = check("b", dict(base_args("b"), **{"--m3-sampled-records": os.path.join(scratch, "m3_sampled.jsonl")}))
    assert code == 1 and not_passing(v) == {"B.frozen.sampled_run": FAIL}

    # a request without per-request metrics makes the totals not evaluable, not smaller
    code, v = check("b", dict(base_args("b"), **{"--m3-records": mutated(scratch, fx("gate_b_pass", "m3_c1.jsonl"), no_metrics)}))
    bad = not_passing(v)
    assert bad["B.frozen.drafts_accepted"] == NE and bad["B.frozen.k"] == NE
    # and a speculative run with a success lacking speculative metrics is not the M3 cell it claims to be
    assert code == 1 and bad["CFG.frozen.records_provenance"] == FAIL

    # a greedy mismatch is surfaced for investigation, as pilot-plan.md asks; it is not an automatic failure
    code, v = check("b", dict(base_args("b"), **{"--m1-records": mutated(scratch, fx("gate_b_pass", "m1.jsonl"), different_output)}))
    assert code == 0 and by_id(v)["B.frozen.m1_m3_greedy_compared"]["measured"]["exact_match"] == 5
    assert len(v["attention"]) == 1 and "must be investigated" in v["attention"][0]


def test_gate_a_negative_controls():
    code, v = check("a", dict(base_args("a"), **{"--manifest": fx("gate_a_mismatched_gpus", "manifest")}))
    assert code == 1 and not_passing(v) == {"A.frozen.gpu_models_identical": FAIL}

    code, v = check("a", dict(base_args("a"), **{"--manifest": fx("gate_a_wrong_draft_revision", "manifest")}))
    assert code == 1 and not_passing(v) == {"A.frozen.draft_revision": FAIL}
    assert by_id(v)["A.frozen.draft_revision"]["measured"] == "f" * 40

    # a missing image digest is missing evidence: not a failure, and never a pass
    code, v = check("a", dict(base_args("a"), **{"--manifest": fx("gate_a_no_image_digest", "manifest")}))
    assert code == 2 and not_passing(v) == {"A.frozen.image_digest_recorded": NE}

    opts = base_args("a")
    opts["--m3-smoke"] = opts["--m3-smoke"][:1]  # only one replica answered
    code, v = check("a", opts)
    assert code == 1 and not_passing(v) == {"A.frozen.both_gpus_operate": FAIL}


def edit_file(md: str, rel: str, old: str, new: str) -> None:
    p = os.path.join(md, *rel.split("/"))
    text = open(p, encoding="utf-8").read()
    assert old in text, (rel, old)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text.replace(old, new))


def edit_common_env(md: str, old: str, new: str) -> None:
    """Change every copy of common.env in a manifest the way a changed common.env would
    appear: the snapshots and the sha256 recorded in each run's deployment.txt."""
    for dirpath, _dirs, files in os.walk(md):
        if "common.env.snapshot" in files:
            edit_file(dirpath, "common.env.snapshot", old, new)
            dep = os.path.join(dirpath, "deployment.txt")
            if os.path.isfile(dep):
                text = open(dep, encoding="utf-8").read()
                text = re.sub(r"common_env_sha256=\w+", "common_env_sha256=" + sha256(os.path.join(dirpath, "common.env.snapshot")), text)
                with open(dep, "w", encoding="utf-8") as fh:
                    fh.write(text)


def copy_tree(scratch_dir: str, src: str, name: str = "manifest") -> str:
    dst = os.path.join(scratch_dir, name)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    return dst


V2_SEEN = "SEEN      [vllm/v1/worker/gpu_worker.py:517-518 (absent means Model Runner V1)]"
V2_NOT_SEEN = "NOT SEEN  [vllm/v1/worker/gpu_worker.py:517-518 (absent means Model Runner V1)]"


def test_gate_a_manifest_details(scratch):
    spec_ok = '"num_speculative_tokens":3'
    cases = [
        ("gpu_query_name.txt", "NVIDIA RTX A6000", "NVIDIA GeForce RTX 4090", {"A.frozen.gpu_model_allowed": FAIL}),
        ("vllm_pin_check.txt", "installed_version=0.32.0+cu130", "installed_version=0.33.1", {"A.frozen.vllm_version": FAIL}),
        ("python_torch_mooncake.txt", '"mooncake_engine_import": "ok"',
         '"mooncake_engine_import": "FAILED: ImportError(libcudart.so.12)"', {"A.frozen.mooncake_import_ok": FAIL}),
        # P1-5: prefix caching, draft revision and K are read from every worker command line
        ("runs/gateA-m3/replica-gpu1.argv.txt", "--no-enable-prefix-caching", "--enable-prefix-caching",
         {"CFG.frozen.launch_values": FAIL}),
        ("runs/gateA-m3/replica-gpu1.argv.txt", spec_ok, '"num_speculative_tokens":1', {"CFG.frozen.launch_values": FAIL}),
        ("runs/gateA-m3/replica-gpu0.argv.txt", '"revision":"' + fb.DRAFT_REV, '"revision":"main', {"CFG.frozen.launch_values": FAIL}),
        ("runs/gateA-m3/replica-gpu0.argv.txt", "--max-model-len\n8192", "--max-model-len\n16384", {"CFG.frozen.launch_values": FAIL}),
        ("runs/gateA-m3/replica-gpu1.argv.txt", "--max-num-seqs\n256", "--max-num-seqs\n128", {"CFG.frozen.launch_values": FAIL}),
        ("runs/gateA-m3/replica-gpu1.argv.txt", "--dtype\nbfloat16", "--dtype\nfloat16", {"CFG.frozen.launch_values": FAIL}),
        # P0-3: Model Runner V1 by configuration, by environment or by a missing V2 line
        ("runs/gateA-m3/replica-gpu1.cmd.sh", "VLLM_USE_V2_MODEL_RUNNER=1", "VLLM_USE_V2_MODEL_RUNNER=0",
         {"CFG.frozen.model_runner_v2": FAIL}),
        ("runs/gateA-m1/replica-gpu0.readback.txt", V2_SEEN, V2_NOT_SEEN, {"CFG.frozen.model_runner_v2": FAIL}),
        ("manifest.txt", "target_revision_configured=" + fb.TARGET_REV, "target_revision_configured=TODO_GATE_A_FREEZE_TARGET_REVISION",
         {"A.frozen.target_revision_frozen": NE, "A.frozen.chat_template_hash_recorded": NE}),
        ("commands.tsv", "\tgpu_topo_matrix\t0\t", "\tgpu_topo_matrix\t127\t", {"A.frozen.topology_recorded": NE}),
        ("runs/gateA-m3/replica-gpu0.readback.txt", "SEEN      [vllm/platforms/cuda.py:446", "NOT SEEN  [vllm/platforms/cuda.py:446",
         {"A.frozen.attention_backend_recorded": NE}),
        # P2-c: the installed commit
        ("vllm_pin_check.txt", "installed_commit=g5df63a720", "installed_commit=g0123456789", {"A.frozen.vllm_commit": FAIL}),
        ("vllm_pin_check.txt", "installed_commit=g5df63a720", "installed_commit=NOT RECORDED", {"A.frozen.vllm_commit": NE}),
        # P2-d: two smokes answered, but both replicas were launched on one GPU
        ("runs/gateA-m3/replica-gpu1.cmd.sh", "CUDA_VISIBLE_DEVICES=1", "CUDA_VISIBLE_DEVICES=0", {"A.frozen.both_gpus_operate": FAIL}),
        # P2-e: the draft snapshot directory exists but holds no weights
        ("hf_cache_draft.txt", '"size": 2000000000', '"size": 0', {"A.frozen.draft_revision": FAIL}),
        # P1-5: a launch record of another configuration in the Gate A manifest
        ("runs/gateA-m1/deployment.txt", "config=M1", "config=M2",
         {"CFG.frozen.launch_values": FAIL, "CFG.frozen.records_provenance": FAIL}),
    ]
    for rel, old, new, expected in cases:
        md = copy_tree(scratch, fx("gate_a_pass", "manifest"))
        edit_file(md, rel, old, new)
        code, v = check("a", dict(base_args("a"), **{"--manifest": md}))
        assert not_passing(v) == expected, (rel, new)
        assert code == (1 if FAIL in expected.values() else 2), rel

    env_cases = [
        ('RUNNER_GENERATION="v2"', 'RUNNER_GENERATION="v1"', {"CFG.frozen.model_runner_v2": FAIL}),
        ('RUNNER_GENERATION="v2"', 'RUNNER_GENERATION="TODO_GATE_A_DECIDE_RUNNER"', {"CFG.frozen.model_runner_v2": NE}),
        ('DTYPE="bfloat16"', 'DTYPE="float16"', {"CFG.frozen.launch_values": FAIL}),
    ]
    for old, new, expected in env_cases:
        md = copy_tree(scratch, fx("gate_a_pass", "manifest"))
        edit_common_env(md, old, new)
        code, v = check("a", dict(base_args("a"), **{"--manifest": md}))
        assert not_passing(v) == expected, new
        assert code == (1 if FAIL in expected.values() else 2), new

    # E8 of the review: RUNNER_GENERATION=default and no worker logged the V2 line (V1 is running)
    md = copy_tree(scratch, fx("gate_a_pass", "manifest"))
    edit_common_env(md, 'RUNNER_GENERATION="v2"', 'RUNNER_GENERATION="default"')
    for dirpath, _d, files in os.walk(os.path.join(md, "runs")):
        for f in files:
            if f.endswith(".readback.txt"):
                edit_file(dirpath, f, V2_SEEN, V2_NOT_SEEN)
            if f.endswith(".cmd.sh"):
                edit_file(dirpath, f, "  VLLM_USE_V2_MODEL_RUNNER=1 \\\n", "")
    code, v = check("a", dict(base_args("a"), **{"--manifest": md}))
    assert code == 1 and not_passing(v) == {"CFG.frozen.model_runner_v2": FAIL}

    # a run directory launched with another common.env than the manifest's
    md = copy_tree(scratch, fx("gate_a_pass", "manifest"))
    edit_file(md, "runs/gateA-m3/common.env.snapshot", 'MAX_NUM_SEQS="256"', 'MAX_NUM_SEQS="128"')
    code, v = check("a", dict(base_args("a"), **{"--manifest": md}))
    assert code == 1 and not_passing(v) == {"CFG.frozen.common_env_frozen": FAIL}


def test_budget_cap_and_price_ceiling(scratch):
    for gate in "abcd":
        code, v = check(gate, dict(base_args(gate), **{"--budget-log": fx("common", "budget_log_over_cap.json"),
                                                       "--as-of": "2026-11-20T22:05:00Z"}))
        assert code == 1 and not_passing(v) == {"BUDGET.frozen.gpu_hours_cap": FAIL}, gate
        assert by_id(v)["BUDGET.frozen.gpu_hours_cap"]["measured"] == 14.0

    def pricey(log):
        log["price_per_gpu_hour_usd"] = 0.61

    def still_open(log):
        del log["entries"][-1]["end_utc"]

    def template_price(log):
        log["price_per_gpu_hour_usd"] = 0.0  # the RUNBOOK template value: not filled in

    src = fx("common", "budget_log.json")
    code, v = check("a", dict(base_args("a"), **{"--budget-log": mutated(scratch, src, pricey)}))
    assert code == 1 and not_passing(v) == {"BUDGET.frozen.price_ceiling": FAIL}
    code, v = check("a", dict(base_args("a"), **{"--budget-log": mutated(scratch, src, template_price)}))
    assert code == 2 and not_passing(v) == {"BUDGET.frozen.price_ceiling": NE, "BUDGET.frozen.quote_recorded": NE}
    opened = mutated(scratch, src, still_open)
    no_as_of = {k: x for k, x in base_args("a").items() if k != "--as-of"}
    code, v = check("a", dict(no_as_of, **{"--budget-log": opened}))
    assert code == 2 and not_passing(v) == {"BUDGET.frozen.gpu_hours_cap": NE, "BUDGET.frozen.log_current": NE}
    code, v = check("a", dict(base_args("a"), **{"--budget-log": opened, "--as-of": "2026-11-20T19:30:00Z"}))
    assert code == 0 and by_id(v)["BUDGET.frozen.gpu_hours_cap"]["measured"] == 9.0
    # P1-10: spend in dollars and the time the cap is reached while an entry is open
    detail = by_id(v)["BUDGET.frozen.gpu_hours_cap"]["detail"]
    assert "$4.95" in detail and "cap is reached at 2026-11-20T21:00:00Z" in detail, detail
    code, v = check("a", dict(base_args("a"), **{"--budget-log": opened, "--as-of": "2026-11-20T23:00:00Z"}))
    assert code == 1 and by_id(v)["BUDGET.frozen.gpu_hours_cap"]["measured"] == 16.0


def test_budget_log_must_be_current_and_cover_the_runs(scratch):
    """E7 of the review: one closed one-hour entry, checked three days later, passed."""
    one = {"note": "synthetic", "price_per_gpu_hour_usd": 0.55, "quote_source": "synthetic console", "gpus_billed": 2,
           "entries": [{"label": "setup and Gate A", "start_utc": "2026-11-20T15:00:00Z", "end_utc": "2026-11-20T16:00:00Z"}]}
    path = os.path.join(scratch, "one_entry.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(one, fh)
    code, v = check("d", dict(base_args("d"), **{"--budget-log": path, "--as-of": "2026-11-23T15:00:00Z"}))
    assert code == 1 and not_passing(v) == {"BUDGET.frozen.log_current": FAIL}
    detail = by_id(v)["BUDGET.frozen.log_current"]["detail"]
    assert "every entry is closed" in detail and "outside every budget-log entry" in detail
    # current log, but the Gate D runs (18:30) fall outside its only entry
    code, v = check("d", dict(base_args("d"), **{"--budget-log": path, "--as-of": "2026-11-20T16:05:00Z"}))
    assert code == 1 and not_passing(v) == {"BUDGET.frozen.log_current": FAIL}
    # the shipped log, checked an hour after its last entry closed
    code, v = check("a", dict(base_args("a"), **{"--as-of": "2026-11-20T20:00:00Z"}))
    assert code == 1 and not_passing(v) == {"BUDGET.frozen.log_current": FAIL}
    # a run manifest without a start time cannot be placed in the log
    def no_start(man):
        del man["start_wall_time"]
    shutil.copy(fx("gate_a_pass", "m1_smoke.jsonl"), os.path.join(scratch, "m1_smoke.jsonl"))
    mutated(scratch, fx("gate_a_pass", "m1_smoke.manifest.json"), no_start)
    code, v = check("a", dict(base_args("a"), **{"--m1-smoke": os.path.join(scratch, "m1_smoke.jsonl")}))
    assert code == 2 and not_passing(v) == {"BUDGET.frozen.log_current": NE}


# ------------------------------------------------------------------ review findings: provenance and chaining
def test_reference_records_cannot_be_swapped():
    """E3 of the review: reference roles filled with another cell's records."""
    m4, m2, m3 = fx("gate_d_pass", "m4.jsonl"), fx("gate_c_pass", "m2.jsonl"), fx("gate_b_pass", "m3_c1.jsonl")
    code, v = check("d", dict(base_args("d"), **{"--m3-records": m4, "--m2-records": m4}))
    bad = not_passing(v)
    assert code == 1 and bad["CFG.frozen.prior_gates_and_references"] == FAIL and bad["CFG.frozen.records_provenance"] == FAIL
    code, v = check("c", dict(base_args("c"), **{"--m1-records": m2}))
    bad = not_passing(v)
    assert code == 1 and bad["CFG.frozen.prior_gates_and_references"] == FAIL and bad["CFG.frozen.records_provenance"] == FAIL
    code, v = check("b", dict(base_args("b"), **{"--m1-records": m3}))
    bad = not_passing(v)
    assert code == 1 and bad["CFG.frozen.records_provenance"] == FAIL  # M1 carries speculative metrics


def test_earlier_verdicts_must_be_passing_canonical_and_of_the_right_gate(scratch):
    def failed(v):
        v["frozen"]["verdict"] = FAIL

    def other_thresholds(v):
        v["thresholds_sha256"] = "0" * 64

    for change in (failed, other_thresholds):
        bv = mutated(scratch, prior("B"), change, name=f"b_{change.__name__}.json")
        code, v = check("c", dict(base_args("c"), **{"--gate-b-verdict": bv}))
        assert code == 1 and not_passing(v) == {"CFG.frozen.prior_gates_and_references": FAIL}, change.__name__
    # the Gate C verdict given in Gate B's place
    code, v = check("d", dict(base_args("d"), **{"--gate-b-verdict": prior("C")}))
    assert code == 1 and not_passing(v)["CFG.frozen.prior_gates_and_references"] == FAIL
    # no earlier verdict: not evaluable
    opts = {k: x for k, x in base_args("b").items() if k != "--gate-a-verdict"}
    code, v = check("b", opts)
    assert code == 2 and not_passing(v) == {"CFG.frozen.prior_gates_and_references": NE, "CFG.frozen.common_env_frozen": NE}


def test_launch_records_are_frozen_across_gates(scratch):
    """P1-5/P1-6: common.env and the budget flags may not change after Gate B; Gate C's
    manifest must hold the M2 launch."""
    md = copy_tree(scratch, fx("gate_c_pass", "manifest"))
    edit_common_env(md, 'GPU_MEMORY_UTILIZATION="0.92"', 'GPU_MEMORY_UTILIZATION="0.90"')
    code, v = check("c", dict(base_args("c"), **{"--manifest": md}))
    assert code == 1 and not_passing(v) == {"CFG.frozen.common_env_frozen": FAIL}
    md = copy_tree(scratch, fx("gate_c_pass", "manifest"))
    for w in ("prefill", "decode"):
        edit_file(md, f"runs/gateC-m2/{w}.argv.txt", "--max-num-batched-tokens\n2048", "--max-num-batched-tokens\n4096")
    code, v = check("c", dict(base_args("c"), **{"--manifest": md}))
    assert code == 1 and not_passing(v) == {"CFG.frozen.launch_values": FAIL}
    assert "differ from Gate B" in by_id(v)["CFG.frozen.launch_values"]["detail"]
    md = copy_tree(scratch, fx("gate_c_pass", "manifest"))
    edit_file(md, "runs/gateC-m2/decode.argv.txt", '"kv_load_failure_policy":"fail"', '"kv_load_failure_policy":"recompute"')
    code, v = check("c", dict(base_args("c"), **{"--manifest": md}))
    assert code == 1 and not_passing(v) == {"CFG.frozen.launch_values": FAIL}
    # the Gate B manifest given to Gate C: wrong configurations, and the M2 run went to no launched proxy
    code, v = check("c", dict(base_args("c"), **{"--manifest": fx("gate_b_pass", "manifest")}))
    bad = not_passing(v)
    assert code == 1 and bad["CFG.frozen.launch_values"] == FAIL and bad["CFG.frozen.records_provenance"] == FAIL
    # M4: P and D must run the same drafter and K
    md = copy_tree(scratch, fx("gate_d_pass", "manifest"))
    edit_file(md, "runs/gateD-m4/prefill.argv.txt", '"num_speculative_tokens":3', '"num_speculative_tokens":1')
    code, v = check("d", dict(base_args("d"), **{"--manifest": md}))
    assert code == 1 and not_passing(v) == {"CFG.frozen.launch_values": FAIL}


def test_non_canonical_thresholds_never_pass(scratch):
    """E4 of the review: a loosened copy of the thresholds turned a failing Gate B into a pass."""
    def loosen(doc):
        for c in doc["criteria"]:
            if c["id"] in ("B.frozen.drafts_accepted", "B.frozen.accepted_counter"):
                c["comparator"], c["value"] = ">=", 0

    th = mutated(scratch, cg.DEFAULT_THRESHOLDS, loosen)
    opts = dict(base_args("b"), **{
        "--m3-records": fx("gate_b_no_accept", "m3_c1.jsonl"), "--m3-records-c4": fx("gate_b_no_accept", "m3_c4.jsonl"),
        "--m3-prom": fx("gate_b_no_accept", "m3_prom.json"), "--thresholds": th})
    code, v = check("b", opts)
    assert code == 3 and v["frozen"]["verdict"] == cg.NON_CANONICAL
    assert v["thresholds_canonical"] is False and any("non_canonical" in a for a in v["attention"])
    # even a byte-for-byte reformatted copy of the shipped file is not canonical
    same = mutated(scratch, cg.DEFAULT_THRESHOLDS, lambda d: None, name="same.json")
    code, v = check("a", dict(base_args("a"), **{"--thresholds": same}))
    assert code == 3 and v["frozen"]["verdict_if_canonical"] == PASS


def test_acceptance_collapse_is_put_before_the_user(scratch):
    """E5 of the review: M4 accepts 1 of 360 drafts; the frozen documents set no tolerance,
    so the rates and their difference must be in front of the user."""
    def collapse(rows):
        for i, r in enumerate(rows):
            r["server_metrics"]["speculative_decoding"]["num_accepted_draft_tokens"] = 1 if i == 0 else 0

    opts = dict(base_args("d"), **{
        "--m4-records": mutated(scratch, fx("gate_d_pass", "m4.jsonl"), collapse),
        "--m4-concurrent-records": mutated(scratch, fx("gate_d_pass", "m4_conc.jsonl"), collapse)})
    _code, v = check("d", opts)
    att = [a for a in v["attention"] if "acceptance_compared_with_m3" in a]
    assert len(att) == 1 and "M4 0.0" in att[0] and "relative difference 0.99" in att[0]
    assert results(v, "provisional")["D.prov.acceptance_rel_err_overall"] == FAIL


def test_rejected_drafts_must_occur(scratch):
    """E6 of the review: every draft accepted, so the rejected-prefix path never ran."""
    def allacc(rows):
        for r in rows:
            sd = (r.get("server_metrics") or {}).get("speculative_decoding")
            if sd:
                sd["num_accepted_draft_tokens"] = sd["num_draft_tokens"]

    opts = dict(base_args("d"), **{"--m4-records": mutated(scratch, fx("gate_d_pass", "m4.jsonl"), allacc),
                                   "--m4-concurrent-records": mutated(scratch, fx("gate_d_pass", "m4_conc.jsonl"), allacc)})
    code, v = check("d", opts)
    assert code == 1 and not_passing(v) == {"D.frozen.drafts_rejected": FAIL}
    opts = dict(base_args("b"), **{k: mutated(scratch, fx("gate_b_pass", f), allacc, name="b_" + f) for k, f in (
        ("--m3-records", "m3_c1.jsonl"), ("--m3-records-c4", "m3_c4.jsonl"), ("--m3-sampled-records", "m3_sampled.jsonl"))})
    code, v = check("b", opts)
    assert code == 1 and not_passing(v) == {"B.frozen.drafts_rejected": FAIL}


def test_degenerate_output_fails_every_gate(scratch):
    """P1-8: one token repeated, or a non-finite number, in a successful record."""
    def repeated(rows):
        rows[0]["output_token_ids"] = [7] * len(rows[0]["output_token_ids"])

    def nan(rows):
        rows[0]["server_metrics"]["speculative_decoding"]["mean_acceptance_length"] = float("nan")

    code, v = check("a", dict(base_args("a"), **{"--m1-smoke": mutated(scratch, fx("gate_a_pass", "m1_smoke.jsonl"), repeated)}))
    assert code == 1 and not_passing(v) == {"OUT.frozen.no_degenerate_output": FAIL}
    code, v = check("a", dict(base_args("a"), **{"--m3-smoke": [
        mutated(scratch, fx("gate_a_pass", "m3_smoke_gpu0.jsonl"), nan), fx("gate_a_pass", "m3_smoke_gpu1.jsonl")]}))
    assert code == 1 and not_passing(v) == {"OUT.frozen.no_degenerate_output": FAIL}
    code, v = check("d", dict(base_args("d"), **{"--m4-concurrent-records": mutated(scratch, fx("gate_d_pass", "m4_conc.jsonl"), repeated)}))
    assert code == 1 and not_passing(v)["OUT.frozen.no_degenerate_output"] == FAIL


def test_cancel_resend_must_match_the_sequential_output(scratch):
    """E10 of the review: the re-sent requests return garbage token ids."""
    def stale(rows):
        for r in rows:
            if r.get("phase") == "after_cancel":
                r["output_token_ids"] = [9000 + i for i in range(len(r["output_token_ids"]))]

    code, v = check("d", dict(base_args("d"), **{"--m4-cancel-records": mutated(scratch, fx("gate_d_pass", "m4_cancel.jsonl"), stale)}))
    assert code == 1 and not_passing(v) == {"D.frozen.cancel_resend_matches_sequential": FAIL}


def test_failure_control_must_release_blocks_and_fail_at_the_client(scratch):
    """E9 of the review and P1-11."""
    def never_freed(rows):
        next(r for r in rows if r.get("transfer_id") == fb.CONTROL_ID)["decode"]["free"] = None

    code, v = check("d", dict(base_args("d"), **{"--trace": mutated(scratch, fx("gate_d_pass", "trace.jsonl"), never_freed)}))
    assert code == 1 and not_passing(v) == {"D.frozen.failure_control_identified": FAIL}

    def succeeded(rows):
        rows[0]["status"] = "success"

    ctl = mutated(scratch, fx("gate_d_pass", "m4_control.jsonl"), succeeded)
    code, v = check("d", dict(base_args("d"), **{"--failure-control-records": ctl}))
    assert code == 1 and not_passing(v)["D.frozen.failure_control_identified"] == FAIL
    opts = {k: x for k, x in base_args("d").items() if k != "--failure-control-records"}
    code, v = check("d", opts)
    assert code == 2 and not_passing(v)["D.frozen.failure_control_identified"] == NE


def test_d_first_draft_passes_are_bounded_by_one_plus_k(scratch):
    """E2 of the review: a 6999-token draft pass on a 7000-token prompt is not a 'draft update'."""
    def near_full(rows):
        r = next(x for x in requests_of(rows) if x["prompt_tokens"]["d"] == 7000)
        r["decode"]["draft_pass_tokens_first_two_steps"][0] = 6999

    code, v = check("d", dict(base_args("d"), **{"--trace": mutated(scratch, fx("gate_d_pass", "trace.jsonl"), near_full)}))
    assert code == 1 and not_passing(v) == {"D.frozen.d_first_draft_passes_bounded": FAIL}
    assert by_id(v)["D.frozen.d_first_draft_passes_bounded"]["measured"] == 6999


def test_replay_and_extra_target_tokens_fail_boundary_resume(scratch):
    """P0-2 on the checker side: replay_tokens != 0, or more than one new target token in
    either of the first two D steps, is not a boundary resume even if labelled so."""
    def replay(rows):
        requests_of(rows)[2]["decode"]["import"]["replay_tokens"] = 16

    def second_step(rows):
        requests_of(rows)[2]["decode"]["new_target_tokens_first_two_steps"][1] = 17

    for change in (replay, second_step):
        code, v = check("d", dict(base_args("d"), **{"--trace": mutated(scratch, fx("gate_d_pass", "trace.jsonl"), change)}))
        assert code == 1 and not_passing(v) == {"PD.frozen.boundary_resume": FAIL}, change.__name__


def test_request_timeouts_above_the_reading_are_noted(scratch):
    def long_timeout(man):
        man["config"]["request_timeout_s"] = 600.0

    shutil.copy(fx("gate_a_pass", "m1_smoke.jsonl"), os.path.join(scratch, "m1_smoke.jsonl"))
    mutated(scratch, fx("gate_a_pass", "m1_smoke.manifest.json"), long_timeout)
    code, v = check("a", dict(base_args("a"), **{"--m1-smoke": os.path.join(scratch, "m1_smoke.jsonl")}))
    assert code == 0 and any("request timeout 600.0" in a for a in v["attention"])


# ------------------------------------------------------------------ no evidence, no pass
@pytest.mark.parametrize("gate", ["a", "b", "c", "d"])
def test_without_evidence_everything_is_not_evaluable(gate):
    code, v = check(gate, {})
    assert code == 2 and v["frozen"]["verdict"] == NE
    assert set(results(v).values()) == {NE}
    assert all(c["measured"] is None and c["evidence"] == [] for c in v["frozen"]["criteria"])
    assert set(results(v, "provisional").values()) <= {NE}


@pytest.mark.parametrize("gate", ["a", "b", "c", "d"])
def test_removing_any_one_evidence_input_never_leaves_a_pass(gate):
    full = base_args(gate)
    for key in full:
        opts = {k: v for k, v in full.items() if k != key}
        code, v = check(gate, opts)
        bad = not_passing(v)
        assert code != 0 and v["frozen"]["verdict"] != PASS, f"gate {gate} still passes without {key}"
        assert bad, key
        # what is missing is reported as not evaluable, never as passed
        assert NE in bad.values(), (key, bad)


@pytest.mark.parametrize("gate", ["a", "b", "c", "d"])
def test_an_unreadable_evidence_file_never_leaves_a_pass(gate):
    full = base_args(gate)
    for key, value in full.items():
        opts = dict(full)
        opts[key] = [fx("does", "not", "exist")] if isinstance(value, list) else fx("does", "not", "exist")
        if key == "--failure-control-id":
            continue
        code, v = check(gate, opts)
        assert code != 0 and v["frozen"]["verdict"] != PASS, f"gate {gate} passes with an unreadable {key}"


def test_a_diff_made_without_all_is_not_read_as_zero(scratch):
    """'scrape' without --all drops zero deltas and gauges. A missing counter must not be
    read as 0, and a missing gauge must not be read as 'returned to baseline'."""
    def as_nonzero(diff):
        slim = promscrape.nonzero(diff)
        diff.clear()
        diff.update(slim)

    opts = base_args("d")
    opts["--prom-decode"] = mutated(scratch, fx("gate_d_no_accept", "prom_decode.json"), as_nonzero)
    code, v = check("d", opts)
    bad = not_passing(v)
    assert bad["D.frozen.accepted_counter"] == NE  # the zero-delta counter is absent, not zero
    assert bad["PD.frozen.kv_usage_returns_to_baseline"] == NE
    assert code == 2

    def reset(diff):
        key = next(k for k in diff["counters"] if k.startswith("vllm:spec_decode_num_accepted_tokens_total"))
        diff["counters"][key] = {"before": 5.0, "after": 1.0, "delta": None, "reset": True}

    opts = dict(base_args("d"), **{"--prom-decode": mutated(scratch, fx("gate_d_pass", "prom_decode.json"), reset)})
    code, v = check("d", opts)
    assert code == 2 and not_passing(v) == {"D.frozen.accepted_counter": NE}


def test_nothing_passes_without_an_evidence_file():
    rep = cg.Report("D", cg.Thresholds(cg.DEFAULT_THRESHOLDS))
    rep.cmp("D.frozen.drafts_accepted", 5, [])
    assert rep.results["D.frozen.drafts_accepted"]["result"] == NE
    with pytest.raises(cg.InputError):
        rep.cmp("B.frozen.drafts_accepted", 5, ["x"])  # not a Gate D criterion
    with pytest.raises(cg.InputError):
        rep.cmp("D.manual.draft_kv_content", True, ["x"])  # manual items cannot be auto-passed


def test_compare_fails_closed():
    assert cg.compare(0, "==", 0) and not cg.compare(False, "==", 0) and not cg.compare(0, "==", False)
    assert cg.compare(False, "==", False) and not cg.compare(None, "==", False)
    assert not cg.compare(None, "<=", 1) and not cg.compare(float("nan"), "<=", 1) and not cg.compare("0", "<=", 1)
    assert not cg.compare(True, ">", 0)
    assert cg.compare([3], "==", [3]) and not cg.compare([1, 3], "==", [3])
    assert cg.compare([512, 2048, 7000, 100], "superset_of", [512, 2048, 7000])
    assert not cg.compare([512, 7000], "superset_of", [512, 2048, 7000])
    assert cg.compare(["NVIDIA A40", "NVIDIA A40"], "name_contains_any", ["A40", "RTX A6000"])
    assert not cg.compare([], "name_contains_any", ["A40"])
    assert not cg.compare("yes", "evidence_present", True)


# ------------------------------------------------------------------ provisional criteria are separate
def test_provisional_results_are_separate_and_do_not_change_the_verdict():
    code, v = check("d", base_args("d"))
    frozen_ids, prov_ids = set(results(v)), set(results(v, "provisional"))
    assert code == 0 and v["frozen"]["verdict"] == PASS
    assert not frozen_ids & prov_ids
    assert all(i.startswith("D.prov.") for i in prov_ids) and not any(".prov." in i for i in frozen_ids)
    assert v["provisional"]["label"] == cg.PROVISIONAL
    assert all(c["status"] == cg.PROVISIONAL for c in v["provisional"]["criteria"])
    prov = results(v, "provisional")
    # the six-prompt fixture does not meet the unadopted probe sizes; that is reported, not enforced
    assert v["provisional"]["verdict"] == FAIL
    assert prov["D.prov.probes_prompts"] == FAIL and prov["D.prov.probes_cancellations"] == FAIL
    assert prov["D.prov.target_reuse_fraction"] == PASS and prov["D.prov.draft_reuse_max_tokens"] == PASS
    assert prov["D.prov.bytes_within_one_block_fraction"] == PASS and prov["D.prov.reclamation_cycles"] == PASS
    assert prov["D.prov.acceptance_rel_err_overall"] == PASS
    # criteria with no tooling are never passed
    for cid in ("D.prov.residual_median", "D.prov.residual_p95", "D.prov.tier1_tv_margin_cap", "D.prov.tier2_tests_holm"):
        assert prov[cid] == NE


def test_acceptance_drift_fails_only_the_provisional_tolerance():
    opts = d_with("gate_d_acceptance_drift", "m4", "conc", "prom_decode")
    code, v = check("d", opts)
    assert code == 0 and v["frozen"]["verdict"] == PASS
    m = by_id(v)["D.frozen.acceptance_compared_with_m3"]["measured"]
    assert m["rel_err"] == pytest.approx(1 - (14 + 16 + 17) / (18 + 20 + 21))
    prov = by_id(v, "provisional")
    assert prov["D.prov.acceptance_rel_err_overall"]["result"] == FAIL
    assert prov["D.prov.acceptance_rel_err_worst_group"]["measured"] == pytest.approx(4 / 18, abs=1e-6)


def test_manual_items_are_listed_and_never_evaluated():
    for gate, expected in (("a", "A.manual.drafter_attention_backend"), ("b", "B.manual.no_unaccounted_work"),
                           ("c", "C.manual.target_prefill_kernels"), ("d", "D.manual.draft_prep_and_verification_time")):
        _code, v = check(gate, base_args(gate))
        manual = {m["id"]: m for m in v["manual_evidence_required"]}
        assert expected in manual and manual[expected]["result"] == NE
        assert "BUDGET.frozen.engineering_days" in manual
        assert not set(manual) & set(results(v)) and "passed only when the user" in v["gate_decision_rule"]
        assert "'not collected' is not passed unless the user waives it in writing" in v["gate_decision_rule"]
    _code, v = check("c", base_args("c"))
    assert "PD.manual.effective_transport" in {m["id"] for m in v["manual_evidence_required"]}
    _code, v = check("d", base_args("d"))
    assert "BUDGET.frozen.joint_path_debug_days" in {m["id"] for m in v["manual_evidence_required"]}


def test_out_file_is_written_once(scratch):
    out = os.path.join(scratch, "verdict.json")
    code, v = check("c", dict(base_args("c"), **{"--out": out}))
    assert code == 0 and json.load(open(out, encoding="utf-8"))["frozen"]["verdict"] == PASS
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        assert cg.main(to_argv("c", dict(base_args("c"), **{"--out": out}))) == 64  # nothing is overwritten


# ------------------------------------------------------------------ contracts with the tools that write the evidence
CLIENT_FIELDS = ["request_id", "status", "n_out", "max_tokens_requested", "token_count_mismatch", "server_metrics",
                 "class", "prompt_id", "prompt_tokens_expected", "prompt_tokens", "prompt_tokens_match",
                 "output_token_ids", "output_text", "server_id", "phase"]


def test_client_fields_the_checker_reads_exist_in_real_loadgen_records(scratch):
    """Run the real client against the local mock and feed its files to the checker."""
    prompts = make_prompts(3)
    rows = [{"index": i, "request_id": f"s{i:06d}", "class": "p", "prompt_id": pid, "max_tokens": 4}
            for i, pid in enumerate(prompts)]

    async def go():
        async with mock_server.running(mock_server.MockConfig()) as (base, _app):
            cfg = loadgen.RunConfig(base_url=base, run_id="contract", payload_template={"temperature": 0},
                                    return_token_ids=True, start_delay_s=0.01)
            recs, man = await loadgen.run_closed_loop(cfg, rows, prompts, concurrency=2)
            before = await promscrape.snapshot(base + "/metrics")
            await loadgen.run_closed_loop(cfg, rows[:1], prompts, concurrency=1)
            after = await promscrape.snapshot(base + "/metrics")
            return recs, man, promscrape.diff(before, after)

    recs, man, diff = run_async(go())
    for field in CLIENT_FIELDS:
        assert all(field in r for r in recs), field
    fixture_rec = cg.load_jsonl(fx("gate_d_pass", "m4.jsonl"))[0]
    assert set(fixture_rec) <= set(recs[0]), sorted(set(fixture_rec) - set(recs[0]))

    paths = loadgen.write_run(os.path.join(scratch, "real"), recs, man)
    run = cg.Run(paths["records"])
    assert run.manifest_path == paths["manifest"]
    assert run.temperature() == 0 and run.concurrency() == 2 and run.endpoint().endswith("/v1/completions")
    # fields read by BUDGET.frozen.log_current, the timeout note and CFG.frozen.records_provenance
    assert _num_ok(run.start_wall_time()) and run.port() is not None
    assert "request_timeout_s" in run.manifest["config"]
    assert all(cg.valid_output(r) for r in run.records)
    assert all(cg.spec_block(r) is None for r in run.records)  # the mock sends no speculative metrics

    # the mock is a target-only server: its records satisfy the target check and nothing speculative
    code, v = check("a", {"--m1-smoke": paths["records"], "--m3-smoke": [paths["records"]]})
    res = results(v)
    assert res["A.frozen.target_loads"] == PASS and res["A.frozen.draft_loads"] == FAIL and code == 1

    dpath = os.path.join(scratch, "diff.json")
    with open(dpath, "w", encoding="utf-8") as fh:
        json.dump(diff, fh)
    d = cg.load_prom(dpath)
    assert sum(cg.counter_series(d, "vllm:generation_tokens").values()) == 4
    with pytest.raises(cg.Missing):
        cg.counter_series(d, cg.M_ACCEPTED)  # absent metric: missing, not zero
    assert set(cg.gauge_series(d, "vllm:num_requests_running")) and "elapsed_wall_s" in d


def _num_ok(x) -> bool:
    return isinstance(x, float) and x > 0


def test_transfer_id_join_rule():
    u = "0b2d4c1e-1111-2222-3333-444455556666"
    assert cg.transfer_id_for({"server_id": "cmpl-" + u}) == "xfer-" + u
    assert cg.transfer_id_for({"server_id": "chatcmpl-" + u}) == "xfer-" + u
    assert cg.transfer_id_for({"server_id": None}) is None and cg.transfer_id_for({"server_id": u}) is None


def test_trace_fixture_is_real_parser_output_with_the_fields_the_checker_reads():
    rows = cg.load_jsonl(fx("gate_d_pass", "trace.jsonl"))
    reg, req = rows[0], requests_of(rows)[0]
    assert reg["record"] == "registration" and reg["flags"] == []
    assert reg["sides"]["p"]["n_draft"] == 1 and reg["sides"]["d"]["layers"][0]["page_bytes"] == fb.PAGE[fb.T0]
    assert reg["trace"]["p"]["native"]["protocol"] == "tcp"
    assert req["state_reuse_ok"] is True and req["decode"]["resume"] == "boundary_only"
    for key in ("bytes", "bytes_target", "bytes_draft", "src_ready_mono", "recv_done_mono", "recv_marked_failed",
                "src_blocks_by_group_kernel", "dst_blocks_by_group_kernel", "src_blocks_by_group_logical",
                "dst_blocks_by_group_logical"):
        assert key in req["transfer"], key
    assert req["decode"]["target_tokens_first_two_steps"] == [1 + fb.K, 1 + fb.K]
    assert req["decode"]["new_target_tokens_first_two_steps"] == [1, 1]  # padded first step, one new target token
    blocks = req["transfer"]["dst_blocks_by_group_logical"][0]
    assert req["transfer"]["bytes_draft"] == blocks * fb.PAGE[fb.D0]
    local = cg.Trace(fx("gate_b_pass", "m3_trace.jsonl"))
    assert all(t["transfer_id"] is None and t["local"]["free"] for t in local.requests)


# ------------------------------------------------------------------ RUNBOOK.md
RUNBOOK = os.path.join(ROOT, "gates", "RUNBOOK.md")


def _runbook() -> str:
    with open(RUNBOOK, encoding="utf-8") as fh:
        return fh.read()


def _commands() -> list[str]:
    """Shell commands from the fenced bash blocks, with continuation lines joined."""
    out = []
    for block in re.findall(r"```bash\n(.*?)```", _runbook(), re.S):
        joined = re.sub(r"\\\n\s*", " ", block)
        for line in joined.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                out.append(line)
    return out


def test_runbook_quotes_are_verbatim():
    """Lines of the form  > "quote" -- file, section  must match the cited document."""
    n, missing, texts = 0, [], {}
    files = {"pilot-plan.md": "Execution-2026-10-30/pilot-plan.md",
             "m4-source-audit.md": "Execution-2026-10-30/m4-source-audit.md",
             "final.md": "Final Project/proposal-review/runs/20261030-111818/final.md"}
    for line in _runbook().splitlines():
        m = re.match(r'^\s*> "(.*)" -- (pilot-plan\.md|m4-source-audit\.md|final\.md), ', line)
        if not m:
            assert not (line.lstrip().startswith('> "')), f"quote line without a recognised source: {line[:80]}"
            continue
        rel = files[m.group(2)]
        if rel not in texts:
            texts[rel] = _source_text(rel)
        if texts[rel] is None:
            pytest.skip(f"{rel} is not next to this folder")
        n += 1
        if _norm(m.group(1)) not in texts[rel]:
            missing.append(line[:100])
    assert n >= 25 and not missing, missing


def test_runbook_order_and_required_sections():
    text = _runbook()
    heads = [m.group(1) for m in re.finditer(r"^## (.+)$", text, re.M)]
    order = [next(i for i, h in enumerate(heads) if h.startswith(f"Gate {g}")) for g in "ABCD"]
    assert order == sorted(order), heads
    assert text.index("serve_pd.sh M2") < text.index("serve_pd.sh M4"), "ordinary P/D must come before speculative P/D"
    for needle in ("Budget log", "Frozen items", "Stop and ask", "Copy results off the machine", "Decision record",
                   "<HOST>", "<PORT>", "12 aggregate GPU-hours", "untested until GPU"):
        assert needle in text, needle
    for g in "ABCD":
        assert re.search(rf"check_gate\.py {g.lower()} ", text), g
        assert f"Decision record: Gate {g}" in text and f"Copy results off the machine (after Gate {g})" in text


def test_runbook_commands_parse_with_the_real_parsers():
    """A wrong flag in the runbook costs paid GPU time; parse every command here."""
    cg_parser, pc_parser = cg.build_parser(), pc_cli.build_parser()
    parse_trace_src = open(os.path.join(ROOT, "instrumentation", "parse_trace.py"), encoding="utf-8").read()
    seen = {"check_gate": 0, "pilot_client": 0, "parse_trace": 0, "launch": 0}
    usage = {"serve_colocated.sh": (4, 5), "serve_pd.sh": (3, 3), "wait_ready.sh": (1, 2), "stop_all.sh": (1, 2)}
    numbers = {"$N_TOTAL": "30", "$D_CONC_N": "24", "$D_CONCURRENCY": "8", "$D_CANCEL_N": "20"}
    for cmd in _commands():
        cmd = re.sub(r"\s+(\|\||&&|>|2>|\|)\s.*$", "", cmd)  # drop redirections and chained tails
        for var, value in numbers.items():  # shell variables that argparse reads as numbers
            cmd = cmd.replace(f'"{var}"', value)
        toks = shlex.split(cmd)
        while toks and re.fullmatch(r"[A-Z_][A-Z0-9_]*=.*", toks[0]):
            toks = toks[1:]  # leading VAR=value
        if not toks:
            continue
        if toks[0] == "$PC" or toks[:3] == ["python3", "-m", "pilot_client"]:
            args = toks[1:] if toks[0] == "$PC" else toks[3:]
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    pc_parser.parse_args(args)
                except SystemExit as e:
                    raise AssertionError(f"pilot_client rejects: {cmd}") from e
            seen["pilot_client"] += 1
        elif toks[:2] == ["python3", "gates/check_gate.py"]:
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    cg_parser.parse_args(toks[2:])
                except SystemExit as e:
                    raise AssertionError(f"check_gate.py rejects: {cmd}") from e
            seen["check_gate"] += 1
        elif toks[:2] == ["python3", "instrumentation/parse_trace.py"]:
            for t in toks[2:]:
                if t.startswith("--"):
                    assert f'"{t}"' in parse_trace_src, f"parse_trace.py has no option {t}: {cmd}"
            seen["parse_trace"] += 1
        elif toks[0].startswith(("launch/", "env/", "instrumentation/")) or toks[:1] == ["python3"] and len(toks) > 1 and toks[1].startswith("instrumentation/"):
            script = toks[1] if toks[0] == "python3" else toks[0]
            assert os.path.isfile(os.path.join(ROOT, script)), f"no such script: {script}"
            name = os.path.basename(script)
            if name in usage:
                lo, hi = usage[name]
                assert lo <= len(toks) - 1 <= hi, f"wrong argument count: {cmd}"
                if name == "serve_colocated.sh":
                    assert toks[1] in ("B0", "M1", "M3"), cmd
                if name == "serve_pd.sh":
                    assert toks[1] in ("M2", "M4"), cmd
                seen["launch"] += 1
    assert seen["check_gate"] >= 4 and seen["pilot_client"] >= 20 and seen["parse_trace"] >= 3 and seen["launch"] >= 12, seen


def test_runbook_commands_chain_verdicts_and_bound_every_request():
    """P0-1, P0-4, P1-11: the commands an operator copies must carry the provenance inputs,
    a bounded client timeout and fail-fast, the per-class probes, and the control before the
    final scrapes."""
    cmds = _commands()
    checks = {g: [c for c in cmds if c.startswith(f"python3 gates/check_gate.py {g} ")] for g in "abcd"}
    for g, needs in {"a": ["--manifest", "--as-of"],
                     "b": ["--manifest", "--gate-a-verdict", "--as-of"],
                     "c": ["--manifest", "--gate-b-verdict", "--as-of"],
                     "d": ["--manifest", "--gate-b-verdict", "--gate-c-verdict", "--failure-control-records", "--as-of"]}.items():
        assert checks[g], g
        for c in checks[g]:
            for flag in needs:
                assert flag in shlex.split(c), (g, flag)
    requests = [c for c in cmds if re.match(r"\$PC (smoke|cancel-test|run) ", c)]
    assert len(requests) >= 20
    for c in requests:
        toks = shlex.split(c)
        assert "--request-timeout-s" in toks and float(toks[toks.index("--request-timeout-s") + 1]) <= 120, c
        if toks[1] == "smoke" and "gateD-control" not in toks:
            assert "--fail-fast" in toks, c
    for gate in ("gateB-m1", "gateB-m3", "gateC-m2", "gateD-m4"):
        for cls in ("p512", "p2k", "p7k"):
            assert any(f"--prompt-class {cls}" in c and f"--run-id {gate}-" in c for c in requests), (gate, cls)
    text = _runbook()
    for g in "BCD":
        assert f"env/collect_manifest.sh --out \"$EV/gate{g}/manifest\"" in text, g
    control = text.index("--run-id gateD-control")
    assert control < text.index('"$EV/gateD/prefill_post.json"'), "the control must run before the final scrapes"
    for needle in ("pass candidate", "waives it in writing", "unset VLLM_PILOT_TRACE", "apply_patch.py revert",
                   "STILL BILLING", "Prepaid balance", "Cap reached at", "S20", "OUT.frozen.no_degenerate_output",
                   "BUDGET.frozen.joint_path_debug_days", "CFG.frozen.model_runner_v2", "BUDGET.frozen.log_current"):
        assert needle in text, needle
    stop = text[text.index("## Stop and ask"):text.index("## Budget log")]
    assert "apply_patch.py revert" in stop and "unset VLLM_PILOT_TRACE" in stop
    assert "`default` or `v2`" in re.search(r"^\| 3 \|.*$", text, re.M).group(0) and "`default`, `v1` or `v2`" not in text
    assert "--target-layers N" not in text
    for g, n in zip("ABCD", (28, 34, 35, 53)):
        assert re.search(rf"check_gate\.py {g.lower()}` frozen verdict `pass` \({n} criteria", text), g
        assert len([c for c in cg.Thresholds(cg.DEFAULT_THRESHOLDS).for_gate(g) if c.get("evaluated_by") == "check_gate.py" and c["status"] in cg.DECIDING]) == n, g


def test_runbook_names_every_frozen_number_from_the_thresholds_file():
    text = _runbook()
    assert "gates/thresholds.json" in text
    for needle in ("K=3", "128", "8K", "512", "$0.60", "08610ffa01dd9f16731fe8f627b85905b6aa51c4",
                   "5df63a7203cdb9328d824a27b682e77c7b9928be", "provisional - needs user decision"):
        assert needle in text, needle


CITE = re.compile(r"((?:vllm|examples|docs|tests|requirements|docker)/[A-Za-z0-9_./-]+\.(?:py|md|txt|sh)):(\d+)(?:-(\d+))?")


def test_gates_citations_point_inside_the_pinned_checkout():
    """Range check only: the cited file exists at the pin and has the cited lines. That
    the lines say what is claimed was checked by reading them."""
    src = os.environ.get("PILOT_VLLM_SRC")
    if not src or not os.path.isfile(os.path.join(src, "vllm", "envs.py")):
        pytest.skip("PILOT_VLLM_SRC does not point at the pinned vLLM checkout")
    bad, total, lengths = [], 0, {}
    for rel in ("gates/RUNBOOK.md", "gates/check_gate.py", "README.md"):
        text = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        for m in CITE.finditer(text):
            path, lo, hi = m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))
            if path not in lengths:
                full = os.path.join(src, path)
                lengths[path] = len(open(full, encoding="utf-8", errors="replace").read().splitlines()) if os.path.isfile(full) else -1
            total += 1
            if lengths[path] < 0 or not (1 <= lo <= hi <= lengths[path]):
                bad.append(f"{rel}: {m.group(0)} (file has {lengths[path]} lines)")
    assert total >= 20 and not bad, bad
