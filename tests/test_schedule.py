"""Arrival schedules: determinism, window, distribution shape, integrity."""

import math

import pytest
from pilot_test_helpers import make_prompts

from pilot_client import schedule
from pilot_client.util import sha256_bytes

CLASSES = {
    "prefill_heavy": {"weight": 1.0, "prompt_class": "long", "max_tokens": 32},
    "decode_heavy": {"weight": 3.0, "prompt_class": "short", "max_tokens": 128},
}


def _pools(n=400):
    return {
        "long": list(make_prompts(n, "long")),
        "short": list(make_prompts(n, "short")),
    }


def _build(seed=11, rate=5.0, window_s=20.0, process="poisson", cv2=1.0, **kw):
    return schedule.build_schedule(
        rate=rate, window_s=window_s, seed=seed, classes=CLASSES,
        prompts_by_class=_pools(), process=process, cv2=cv2, **kw,
    )


def test_same_seed_and_inputs_give_byte_identical_output(tmp_path):
    rows1, meta1 = _build()
    rows2, meta2 = _build()
    b1, b2 = schedule.schedule_bytes(rows1), schedule.schedule_bytes(rows2)
    assert b1 == b2
    p1, p2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    d1 = schedule.write_schedule(str(p1), rows1, meta1)
    d2 = schedule.write_schedule(str(p2), rows2, meta2)
    assert d1 == d2 == sha256_bytes(b1)
    assert p1.read_bytes() == p2.read_bytes()
    assert (tmp_path / "a.jsonl.sha256").read_text().strip() == d1


def test_different_seed_or_input_changes_output():
    base = schedule.schedule_bytes(_build()[0])
    assert schedule.schedule_bytes(_build(seed=12)[0]) != base
    assert schedule.schedule_bytes(_build(rate=5.5)[0]) != base
    assert schedule.schedule_bytes(_build(process="gamma", cv2=4.0)[0]) != base


def test_class_mix_does_not_perturb_arrival_times():
    """Arrivals and class draws use separate named streams."""
    a = [r["arrival_s"] for r in _build()[0]]
    other = dict(CLASSES, decode_heavy=dict(CLASSES["decode_heavy"], weight=9.0))
    rows, _ = schedule.build_schedule(
        rate=5.0, window_s=20.0, seed=11, classes=other, prompts_by_class=_pools()
    )
    assert [r["arrival_s"] for r in rows] == a


def test_arrivals_sorted_inside_fixed_window_and_ids_unique():
    rows, meta = _build(window_s=20.0)
    arr = [r["arrival_s"] for r in rows]
    assert arr == sorted(arr)
    assert all(0.0 <= a < 20.0 for a in arr)
    assert len({r["request_id"] for r in rows}) == len(rows)
    assert [r["index"] for r in rows] == list(range(len(rows)))
    assert meta["n_requests"] == len(rows)
    assert meta["realized_rate"] == pytest.approx(len(rows) / 20.0)
    # no rescaling to N/rate: the last arrival is simply the last one before T
    assert arr[-1] < 20.0


def test_golden_first_arrivals_for_seed_11():
    """Pins the generator. If this fails after an edit, old schedules can no
    longer be regenerated from their seed. Tolerance covers a last-ulp libm
    difference across platforms flipping the 1e-6 rounding."""
    rows, _ = _build(seed=11, rate=5.0, window_s=20.0)
    got = [r["arrival_s"] for r in rows[:4]]
    assert got == pytest.approx(GOLDEN_SEED_11, abs=2e-6)


def _interarrival_stats(arr):
    gaps = [b - a for a, b in zip(arr, arr[1:])]
    mean = sum(gaps) / len(gaps)
    var = sum((g - mean) ** 2 for g in gaps) / (len(gaps) - 1)
    return mean, var / (mean * mean)


@pytest.mark.parametrize("process,cv2", [("poisson", 1.0), ("gamma", 0.25), ("gamma", 4.0)])
def test_interarrival_mean_and_cv2(process, cv2):
    rate, window = 50.0, 400.0  # ~20000 arrivals; deterministic given the seed
    arr = schedule.generate_arrivals(rate, window, process, cv2, seed=3)
    mean, got_cv2 = _interarrival_stats(arr)
    assert len(arr) == pytest.approx(rate * window, rel=0.05)
    assert mean == pytest.approx(1.0 / rate, rel=0.05)
    assert got_cv2 == pytest.approx(cv2, rel=0.10)


def test_gamma_parameterisation_matches_native_burstiness():
    """shape = 1/CV^2 and scale = CV^2/rate, i.e. native burstiness = 1/CV^2
    (vllm/benchmarks/serve.py:475-479): mean stays 1/rate for any CV^2."""
    for cv2 in (0.5, 2.0):
        arr = schedule.generate_arrivals(20.0, 500.0, "gamma", cv2, seed=5)
        mean, _ = _interarrival_stats(arr)
        assert mean == pytest.approx(0.05, rel=0.05)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        schedule.generate_arrivals(5.0, 10.0, "poisson", 2.0, 1)  # poisson has CV^2 = 1
    with pytest.raises(ValueError):
        schedule.generate_arrivals(0.0, 10.0, "poisson", 1.0, 1)
    with pytest.raises(ValueError):
        schedule.generate_arrivals(5.0, 10.0, "weibull", 1.0, 1)
    with pytest.raises(ValueError):
        schedule.generate_arrivals(5.0, math.inf, "poisson", 1.0, 1)
    with pytest.raises(ValueError):
        schedule.build_schedule(rate=1.0, window_s=5.0, seed=1, classes={"c": {"weight": 1}},
                                prompts_by_class={"c": ["p"]})  # max_tokens missing


def test_each_request_gets_its_own_prompt_or_fails():
    rows, _ = _build()
    for pc in ("long", "short"):
        used = [r["prompt_id"] for r in rows if r["prompt_id"].startswith(pc)]
        assert len(used) == len(set(used))
    assert {r["class"] for r in rows} == set(CLASSES)
    small = {"long": list(make_prompts(2, "long")), "short": list(make_prompts(2, "short"))}
    with pytest.raises(ValueError, match="needs more"):
        schedule.build_schedule(rate=5.0, window_s=20.0, seed=11, classes=CLASSES,
                                prompts_by_class=small)
    rows2, meta2 = schedule.build_schedule(
        rate=5.0, window_s=20.0, seed=11, classes=CLASSES, prompts_by_class=small,
        allow_prompt_reuse=True,
    )
    assert meta2["n_prompt_reused"] > 0
    assert sum(1 for r in rows2 if r.get("prompt_reused")) == meta2["n_prompt_reused"]


def test_class_weights_roughly_respected():
    rows, meta = _build(rate=20.0, window_s=20.0)
    frac = meta["n_per_class"]["decode_heavy"] / len(rows)
    assert frac == pytest.approx(0.75, abs=0.08)  # weight 3 of 4


def test_tampered_schedule_is_detected(tmp_path):
    rows, meta = _build()
    path = str(tmp_path / "s.jsonl")
    digest = schedule.write_schedule(path, rows, meta)
    loaded, d = schedule.load_schedule(path, digest)
    assert loaded == rows and d == digest
    # change one arrival time by a microsecond
    data = (tmp_path / "s.jsonl").read_text().splitlines()
    data[0] = data[0].replace(f'"arrival_s":{rows[0]["arrival_s"]}', '"arrival_s":0.000001')
    (tmp_path / "s.jsonl").write_text("\n".join(data) + "\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        schedule.load_schedule(path, digest)


def test_load_schedule_rejects_unsorted_and_duplicate(tmp_path):
    p = tmp_path / "bad.jsonl"
    row = '{"arrival_s":%s,"class":"c","max_tokens":4,"prompt_id":"p","request_id":"%s"}\n'
    p.write_text(row % (1.0, "a") + row % (0.5, "b"))
    with pytest.raises(ValueError, match="not sorted"):
        schedule.load_schedule(str(p))
    p.write_text(row % (0.5, "a") + row % (1.0, "a"))
    with pytest.raises(ValueError, match="duplicate"):
        schedule.load_schedule(str(p))


# Recorded from the first local run of this generator (seed 11, rate 5, T 20;
# macOS arm64, CPython 3.12). Not derived independently: this pins behaviour,
# it does not prove the sampler correct (the distribution tests do that).
GOLDEN_SEED_11 = [0.126058, 0.129447, 0.179227, 0.522496]


def test_arrival_exactly_at_window_end_is_excluded():
    """[0, T) is half-open: an arrival equal to T is not in the window."""
    full = schedule.generate_arrivals(5.0, 30.0, "poisson", 1.0, 11)
    edge = full[3]
    cut = schedule.generate_arrivals(5.0, edge, "poisson", 1.0, 11)
    assert cut == full[:3] and edge not in cut
