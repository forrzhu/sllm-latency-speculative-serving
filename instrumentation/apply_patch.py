#!/usr/bin/env python3
"""Apply or revert instrumentation/gate_trace.patch on an installed vLLM wheel.

Why this exists: a GPU image may have neither `patch` nor `git`, and the two
`patch` dialects differ on an already-applied patch. This script needs only the
Python that runs vLLM. It never imports vLLM.

    python3 apply_patch.py status
    python3 apply_patch.py apply
    python3 apply_patch.py revert

By default the target is the `vllm` package visible to this interpreter
(located with importlib.util.find_spec, which does not import it). Use
--site-packages DIR to point at a directory that contains `vllm/`.

Safety rules:
  * add-only patches only: a patch that removes or changes a line is refused;
  * every hunk's context must match the installed file at the hunk's line
    numbers, for every file, before anything is written;
  * each original must have the sha256 of the pinned source file
    (v0.32.0, commit 5df63a7203cdb9328d824a27b682e77c7b9928be) unless --force;
  * originals are copied to vllm/_pilot_trace_backup/ with a manifest, and
    `revert` restores those bytes and checks their sha256.

Status: the apply/revert mechanics are tested locally (synthetic trees in
tests/test_apply_patch.py, and scratch copies of the three pinned files). It has
not been run against an installed wheel or on Linux. The patched vLLM has never
run anywhere.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys

PIN = "v0.32.0 @ 5df63a7203cdb9328d824a27b682e77c7b9928be"
# sha256 of the files in the pinned git checkout (read 2026-11-17). A wheel built
# from the same commit is expected to carry identical files; that expectation is
# untested until the wheel is inspected on the machine.
PIN_SHA256 = {
    "vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py":
        "925d5fbe591ef6ca770ea7f56ad42395cdff5c9441dd2acca2d7cd8f573c1f07",
    "vllm/v1/core/sched/scheduler.py":
        "d9a39870286c424cef2fc0730e24092ee3df67e848608e2278944846bab804ae",
    "vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py":
        "2133fa15bae57b85a5d0fb1a32124b25d32987117fdce58d032c67331cfe8d48",
}
BACKUP_DIR = os.path.join("vllm", "_pilot_trace_backup")
MANIFEST = "manifest.json"
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(Exception):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_patch(text: str) -> dict[str, dict]:
    """{path: {"new_file": bool, "hunks": [(old_start, [(tag, line), ...]), ...]}}"""
    files: dict[str, dict] = {}
    current = None
    old_path = None
    old_left = new_left = 0  # lines still owed to the current hunk
    for raw in text.splitlines():
        if old_left > 0 or new_left > 0:
            tag, body = (raw[0], raw[1:]) if raw else (" ", "")  # "" = stripped blank context
            if tag == "\\":
                continue  # "\ No newline at end of file"
            if tag == "-":
                raise PatchError("patch removes or changes a line; only add-only patches are applied")
            if tag not in (" ", "+"):
                raise PatchError(f"unexpected line inside a hunk: {raw!r}")
            old_left -= tag == " "
            new_left -= 1
            current["hunks"][-1][1].append((tag, body))
        elif raw.startswith("--- "):
            old_path = raw[4:].split("\t")[0]
        elif raw.startswith("+++ "):
            path = raw[4:].split("\t")[0]
            path = path[2:] if path.startswith("b/") else path
            current = {"new_file": old_path == "/dev/null", "hunks": []}
            files[path] = current
        elif raw.startswith("@@"):
            m = _HUNK.match(raw)
            if not m or current is None:
                raise PatchError(f"cannot parse hunk header: {raw!r}")
            old_left = int(m.group(2)) if m.group(2) is not None else 1
            new_left = int(m.group(4)) if m.group(4) is not None else 1
            current["hunks"].append((int(m.group(1)), []))
    if old_left or new_left:
        raise PatchError("patch is truncated: the last hunk is incomplete")
    if not files:
        raise PatchError("no files found in patch")
    return files


def patched_text(path: str, original: str | None, spec: dict) -> str:
    """Return the patched content, or raise PatchError when the context differs."""
    if spec["new_file"]:
        return "".join(line + "\n" for _, hunk in spec["hunks"] for tag, line in hunk if tag == "+")
    if original is None:
        raise PatchError(f"{path}: file not found")
    lines = original.split("\n")
    out: list[str] = []
    pos = 0  # 0-based index into lines
    for old_start, hunk in spec["hunks"]:
        start = old_start - 1
        if start < pos:
            raise PatchError(f"{path}: overlapping hunks")
        out.extend(lines[pos:start])
        pos = start
        for tag, line in hunk:
            if tag == "+":
                out.append(line)
                continue
            if pos >= len(lines) or lines[pos] != line:
                found = lines[pos] if pos < len(lines) else "<end of file>"
                raise PatchError(
                    f"{path}:{pos + 1}: context mismatch (installed file differs from the pin)\n"
                    f"  expected: {line!r}\n  found:    {found!r}"
                )
            out.append(lines[pos])
            pos += 1
    out.extend(lines[pos:])
    return "\n".join(out)


def find_site_packages(explicit: str | None) -> str:
    if explicit:
        root = os.path.abspath(explicit)
    else:
        spec = importlib.util.find_spec("vllm")  # locates the package without importing it
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed for this interpreter; pass --site-packages DIR")
        root = os.path.dirname(os.path.abspath(list(spec.submodule_search_locations)[0]))
    if not os.path.isdir(os.path.join(root, "vllm")):
        raise PatchError(f"{root} does not contain a vllm/ directory")
    return root


def _read(path: str) -> bytes | None:
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def _load_manifest(root: str) -> dict | None:
    data = _read(os.path.join(root, BACKUP_DIR, MANIFEST))
    return json.loads(data) if data is not None else None


def status(root: str, files: dict[str, dict]) -> dict[str, str]:
    """Per file: original-pin, original-other, patched, missing, or modified."""
    manifest = _load_manifest(root) or {"files": {}}
    result = {}
    for path, spec in files.items():
        data = _read(os.path.join(root, path))
        recorded = manifest["files"].get(path)
        if data is None:
            result[path] = "missing"
        elif recorded and sha256(data) == recorded["sha256_after"]:
            result[path] = "patched"
        elif spec["new_file"]:
            result[path] = "modified"
        elif sha256(data) == PIN_SHA256.get(path):
            result[path] = "original-pin"
        elif recorded and sha256(data) == recorded["sha256_before"]:
            result[path] = "original-other"
        else:
            result[path] = "modified" if recorded else "original-other"
    return result


def apply(root: str, files: dict[str, dict], force: bool = False, check_syntax: bool = True) -> dict:
    if _load_manifest(root) is not None:
        raise PatchError(f"already applied: {os.path.join(root, BACKUP_DIR)} exists; run `revert` first")
    plan = []
    for path, spec in files.items():  # validate everything before writing anything
        target = os.path.join(root, path)
        before = _read(target)
        if spec["new_file"]:
            if before is not None:
                raise PatchError(f"{path}: already exists; refusing to overwrite")
            after = patched_text(path, None, spec)
        else:
            if before is None:
                raise PatchError(f"{path}: not found under {root}")
            if sha256(before) != PIN_SHA256.get(path) and not force:
                raise PatchError(
                    f"{path}: sha256 {sha256(before)} is not the pinned file's "
                    f"({PIN_SHA256.get(path)}, {PIN}). The hunks were reviewed against the pinned "
                    "file only. Use --force to rely on the context check alone."
                )
            after = patched_text(path, before.decode("utf-8"), spec)
        if check_syntax:
            compile(after, path, "exec")  # syntax check in memory; nothing is executed
        plan.append((path, target, before, after.encode("utf-8")))

    backup_root = os.path.join(root, BACKUP_DIR)
    manifest = {"pin": PIN, "files": {}}
    os.makedirs(backup_root)
    for path, target, before, after in plan:
        if before is not None:
            backup = os.path.join(backup_root, path)
            os.makedirs(os.path.dirname(backup), exist_ok=True)
            shutil.copy2(target, backup)
        manifest["files"][path] = {
            "new_file": before is None,
            "sha256_before": sha256(before) if before is not None else None,
            "sha256_after": sha256(after),
            "matches_pin": before is not None and sha256(before) == PIN_SHA256.get(path),
        }
    with open(os.path.join(backup_root, MANIFEST), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    for path, target, before, after in plan:
        tmp = target + ".pilot_tmp"
        with open(tmp, "wb") as fh:
            fh.write(after)
        if before is not None:
            shutil.copymode(target, tmp)
        os.replace(tmp, target)
    return manifest


def revert(root: str, force: bool = False) -> list[str]:
    manifest = _load_manifest(root)
    if manifest is None:
        raise PatchError(f"nothing to revert: no {os.path.join(root, BACKUP_DIR, MANIFEST)}")
    backup_root = os.path.join(root, BACKUP_DIR)
    for path, info in manifest["files"].items():  # validate before writing
        current = _read(os.path.join(root, path))
        if current is not None and sha256(current) != info["sha256_after"] and not force:
            raise PatchError(f"{path}: changed since `apply`; use --force to restore the backup anyway")
        if not info["new_file"]:
            saved = _read(os.path.join(backup_root, path))
            if saved is None or sha256(saved) != info["sha256_before"]:
                raise PatchError(f"{path}: backup is missing or damaged; reinstall the wheel instead")
    restored = []
    for path, info in manifest["files"].items():
        target = os.path.join(root, path)
        if info["new_file"]:
            if os.path.exists(target):
                os.remove(target)
        else:
            shutil.copy2(os.path.join(backup_root, path), target)
            if sha256(_read(target) or b"") != info["sha256_before"]:
                raise PatchError(f"{path}: restore verification failed")
        restored.append(path)
    shutil.rmtree(backup_root)
    return restored


def main(argv: list[str] | None = None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "apply", "revert"])
    ap.add_argument("--site-packages", default=None, help="directory that contains vllm/")
    ap.add_argument("--patch", default=os.path.join(here, "gate_trace.patch"))
    ap.add_argument("--force", action="store_true",
                    help="apply: accept originals whose sha256 is not the pinned file's; "
                         "revert: restore backups over files changed since apply")
    args = ap.parse_args(argv)
    try:
        root = find_site_packages(args.site_packages)
        with open(args.patch, encoding="utf-8") as fh:
            files = parse_patch(fh.read())
        if args.action == "apply":
            manifest = apply(root, files, args.force)
            print(f"applied to {root}")
            for path, info in manifest["files"].items():
                kind = "new file" if info["new_file"] else ("pin match" if info["matches_pin"] else "NOT the pinned file")
                print(f"  {path}: {kind}")
            print(f"backups: {os.path.join(root, BACKUP_DIR)}")
            print("The trace stays inactive unless the worker starts with VLLM_PILOT_TRACE=1.")
        elif args.action == "revert":
            for path in revert(root, args.force):
                print(f"  restored {path}")
            print(f"reverted in {root}")
        print(f"status ({root}):")
        for path, state in status(root, files).items():
            print(f"  {state:15s} {path}")
    except (PatchError, SyntaxError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
