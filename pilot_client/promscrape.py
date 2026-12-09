"""Snapshot a Prometheus text endpoint and diff two snapshots.

Generic over metric names: nothing here knows a vLLM metric. The text format
is parsed line by line (``name{labels} value [timestamp]``, ``# TYPE``).

Diff rules:
  counter    after - before; a decrease is reported as reset=true, never as a
             negative delta
  histogram  _sum and _count (and _bucket) deltas, same reset rule
  gauge / untyped / unknown   before and after, no delta claimed

A sample is treated as a counter if its family is typed counter, or, when no
TYPE line covers it, if its name ends in _total. Histogram members are
recognised by the family TYPE or by the _bucket/_sum/_count suffix under a
histogram-typed family.

Status: tested locally against the mock's /metrics. The real server's
exposition is produced by its prometheus_client dependency and is untested
until GPU.
"""

from __future__ import annotations

import re
import time
from typing import Any

import aiohttp

_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+(\S+)(?:\s+(-?\d+))?\s*$")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')
HIST_SUFFIXES = ("_bucket", "_sum", "_count")


def _value(s: str) -> float:
    low = s.lower()
    if low in ("+inf", "inf"):
        return float("inf")
    if low == "-inf":
        return float("-inf")
    if low == "nan":
        return float("nan")
    return float(s)


def sample_key(name: str, labels: dict[str, str]) -> str:
    if not labels:
        return name
    inner = ",".join(f'{k}="{labels[k]}"' for k in sorted(labels))
    return f"{name}{{{inner}}}"


def parse_text(text: str) -> dict:
    """Return {"samples": {key: value}, "types": {family: type}, "names": {key: name}}."""
    samples: dict[str, float] = {}
    names: dict[str, str] = {}
    types: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line.split(None, 3)
            if len(parts) >= 4 and parts[1] == "TYPE":
                types[parts[2]] = parts[3].strip()
            continue
        m = _SAMPLE.match(line)
        if not m:
            raise ValueError(f"unparseable metrics line: {line!r}")
        name, lab, val = m.group(1), m.group(2), m.group(3)
        labels = {k: v for k, v in _LABEL.findall(lab)} if lab else {}
        key = sample_key(name, labels)
        samples[key] = _value(val)
        names[key] = name
    return {"samples": samples, "types": types, "names": names}


def family_type(name: str, types: dict[str, str]) -> tuple[str, str]:
    """(kind, family) for a sample name. kind in counter|histogram|gauge|
    summary|untyped|unknown."""
    if name in types:
        return types[name], name
    if name.endswith("_total") and name[: -len("_total")] in types:
        fam = name[: -len("_total")]
        return types[fam], fam
    for suf in HIST_SUFFIXES:
        if name.endswith(suf):
            fam = name[: -len(suf)]
            if types.get(fam) in ("histogram", "summary"):
                return types[fam], fam
    if name.endswith("_created"):
        return "created", name[: -len("_created")]
    if name.endswith("_total"):
        return "counter", name
    return "unknown", name


async def snapshot(url: str, timeout_s: float = 10.0) -> dict:
    """GET a /metrics URL; return a snapshot with wall and monotonic times."""
    t = aiohttp.ClientTimeout(total=timeout_s)
    async with aiohttp.ClientSession(timeout=t) as session:
        async with session.get(url) as resp:
            text = await resp.text()
            if resp.status != 200:
                raise RuntimeError(f"GET {url} -> HTTP {resp.status}: {text[:300]}")
    snap = parse_text(text)
    snap.update({"url": url, "wall_time": time.time(), "monotonic": time.monotonic()})
    return snap


def diff(before: dict, after: dict) -> dict:
    """Diff two snapshots (see module docstring for the rules)."""
    types = dict(before.get("types", {}))
    types.update(after.get("types", {}))
    names = dict(before.get("names", {}))
    names.update(after.get("names", {}))
    sb, sa = before["samples"], after["samples"]
    counters: dict[str, Any] = {}
    histograms: dict[str, Any] = {}
    other: dict[str, Any] = {}
    for key in sorted(set(sb) | set(sa)):
        name = names.get(key, key.split("{", 1)[0])
        kind, fam = family_type(name, types)
        b, a = sb.get(key), sa.get(key)
        if kind in ("counter", "histogram"):
            entry: dict[str, Any] = {"before": b, "after": a}
            if a is None:
                entry.update({"delta": None, "missing_after": True})
            else:
                base = 0.0 if b is None else b
                if a < base:
                    entry.update({"delta": None, "reset": True})
                else:
                    entry["delta"] = a - base
                if b is None:
                    entry["new_series"] = True
            (counters if kind == "counter" else histograms)[key] = entry
        elif kind == "created":
            continue
        else:
            other[key] = {"kind": kind, "before": b, "after": a}
    out = {
        "counters": counters,
        "histograms": histograms,
        "other": other,
        "any_reset": any(e.get("reset") for e in list(counters.values()) + list(histograms.values())),
    }
    if "wall_time" in before and "wall_time" in after:
        out["elapsed_wall_s"] = after["wall_time"] - before["wall_time"]
    return out


def nonzero(d: dict) -> dict:
    """Only the counter/histogram entries whose delta is non-zero or reset."""
    keep = lambda e: e.get("reset") or (e.get("delta") not in (None, 0, 0.0))  # noqa: E731
    return {
        "counters": {k: v for k, v in d["counters"].items() if keep(v)},
        "histograms": {k: v for k, v in d["histograms"].items() if keep(v)},
        "any_reset": d["any_reset"],
    }
