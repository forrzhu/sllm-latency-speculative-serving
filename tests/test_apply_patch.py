"""Tests for instrumentation/apply_patch.py.

The trees used here are synthetic: each "installed" file is filler plus the
context lines of gate_trace.patch placed at the line numbers the hunks name.
They are not vLLM files and are not valid Python, so the applier's in-memory
syntax check is switched off except where a test says otherwise. These tests
cover the apply/revert mechanics only. The applier has not been run against an
installed wheel.
"""

from __future__ import annotations

import hashlib
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTR = os.path.join(ROOT, "instrumentation")
if INSTR not in sys.path:
    sys.path.insert(0, INSTR)

import apply_patch as ap  # noqa: E402

NEW_FILE = "vllm/pilot_trace.py"


def patch_files():
    with open(os.path.join(INSTR, "gate_trace.patch"), encoding="utf-8") as fh:
        return ap.parse_patch(fh.read())


def make_tree(tmp_path, files):
    """Write a synthetic original for every existing file the patch touches."""
    originals = {}
    for path, spec in files.items():
        if spec["new_file"]:
            continue
        context = {}
        for old_start, hunk in spec["hunks"]:
            number = old_start
            for tag, text in hunk:
                if tag == " ":
                    context[number] = text
                    number += 1
        last = max(context) + 5
        lines = [context.get(n, f"# filler line {n}") for n in range(1, last + 1)]
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        originals[path] = target.read_bytes()
    return originals


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_patch_parses_as_add_only_with_four_files():
    files = patch_files()
    assert sorted(files) == sorted(list(ap.PIN_SHA256) + [NEW_FILE])
    assert files[NEW_FILE]["new_file"] is True
    assert all(not spec["new_file"] for path, spec in files.items() if path != NEW_FILE)
    added = sum(1 for spec in files.values() for _, hunk in spec["hunks"] for tag, _ in hunk if tag == "+")
    assert added < 150


def test_apply_inserts_exactly_the_added_lines_and_revert_restores_bytes(tmp_path):
    files = patch_files()
    originals = make_tree(tmp_path, files)
    root = str(tmp_path)

    manifest = ap.apply(root, files, force=True, check_syntax=False)
    assert set(manifest["files"]) == set(files)
    assert all(state == "patched" for state in ap.status(root, files).values())
    for path, spec in files.items():
        text = (tmp_path / path).read_text(encoding="utf-8")
        added = [line for _, hunk in spec["hunks"] for tag, line in hunk if tag == "+"]
        if spec["new_file"]:
            assert text == "\n".join(added) + "\n"
            continue
        before = originals[path].decode().split("\n")
        after = text.split("\n")
        assert len(after) == len(before) + len(added)
        # removing the added lines, in order, gives back the original
        remaining, it = [], iter(added)
        pending = next(it, None)
        for row in after:
            if pending is not None and row == pending:
                pending = next(it, None)
            else:
                remaining.append(row)
        assert pending is None and remaining == before
        # backups are byte copies
        assert (tmp_path / ap.BACKUP_DIR / path).read_bytes() == originals[path]

    restored = ap.revert(root)
    assert set(restored) == set(files)
    for path, data in originals.items():
        assert (tmp_path / path).read_bytes() == data
    assert not (tmp_path / NEW_FILE).exists()
    assert not (tmp_path / ap.BACKUP_DIR).exists()


def test_second_apply_is_refused_and_changes_nothing(tmp_path):
    files = patch_files()
    make_tree(tmp_path, files)
    ap.apply(str(tmp_path), files, force=True, check_syntax=False)
    snapshot = {path: digest(tmp_path / path) for path in files}
    with pytest.raises(ap.PatchError, match="already applied"):
        ap.apply(str(tmp_path), files, force=True, check_syntax=False)
    assert {path: digest(tmp_path / path) for path in files} == snapshot


def test_originals_that_are_not_the_pinned_files_need_force(tmp_path):
    files = patch_files()
    originals = make_tree(tmp_path, files)
    with pytest.raises(ap.PatchError, match="not the pinned file"):
        ap.apply(str(tmp_path), files, check_syntax=False)
    for path, data in originals.items():  # nothing written, no backup directory
        assert (tmp_path / path).read_bytes() == data
    assert not (tmp_path / NEW_FILE).exists() and not (tmp_path / ap.BACKUP_DIR).exists()


def test_context_mismatch_in_one_file_writes_nothing_anywhere(tmp_path):
    files = patch_files()
    originals = make_tree(tmp_path, files)
    victim = "vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py"
    old_start, hunk = files[victim]["hunks"][-1]
    lines = originals[victim].decode().split("\n")
    lines[old_start - 1] = lines[old_start - 1] + "  # changed upstream"
    (tmp_path / victim).write_text("\n".join(lines), encoding="utf-8")
    changed = (tmp_path / victim).read_bytes()

    with pytest.raises(ap.PatchError, match="context mismatch"):
        ap.apply(str(tmp_path), files, force=True, check_syntax=False)
    for path, data in originals.items():
        assert (tmp_path / path).read_bytes() == (changed if path == victim else data)
    assert not (tmp_path / NEW_FILE).exists() and not (tmp_path / ap.BACKUP_DIR).exists()


def test_existing_new_file_is_not_overwritten(tmp_path):
    files = patch_files()
    make_tree(tmp_path, files)
    (tmp_path / NEW_FILE).write_text("# someone else's file\n")
    with pytest.raises(ap.PatchError, match="already exists"):
        ap.apply(str(tmp_path), files, force=True, check_syntax=False)
    assert (tmp_path / NEW_FILE).read_text() == "# someone else's file\n"


def test_revert_refuses_files_changed_after_apply_unless_forced(tmp_path):
    files = patch_files()
    originals = make_tree(tmp_path, files)
    ap.apply(str(tmp_path), files, force=True, check_syntax=False)
    victim = "vllm/v1/core/sched/scheduler.py"
    with open(tmp_path / victim, "a", encoding="utf-8") as fh:
        fh.write("# edited by hand after apply\n")
    with pytest.raises(ap.PatchError, match="changed since"):
        ap.revert(str(tmp_path))
    assert (tmp_path / ap.BACKUP_DIR).exists()
    ap.revert(str(tmp_path), force=True)
    assert (tmp_path / victim).read_bytes() == originals[victim]


def test_revert_without_apply_and_missing_package_are_errors(tmp_path):
    with pytest.raises(ap.PatchError, match="nothing to revert"):
        ap.revert(str(tmp_path))
    with pytest.raises(ap.PatchError, match="does not contain a vllm/ directory"):
        ap.find_site_packages(str(tmp_path))


def test_patches_that_remove_lines_or_are_truncated_are_refused():
    removing = "--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,1 @@\n keep\n-drop\n"
    with pytest.raises(ap.PatchError, match="add-only"):
        ap.parse_patch(removing)
    truncated = "--- a/x.py\n+++ b/x.py\n@@ -1,1 +1,3 @@\n keep\n+one\n"
    with pytest.raises(ap.PatchError, match="truncated"):
        ap.parse_patch(truncated)


def test_syntax_check_runs_on_the_patched_text_before_any_write(tmp_path):
    """With the check on, the synthetic (non-Python) tree is rejected and left alone."""
    files = patch_files()
    originals = make_tree(tmp_path, files)
    with pytest.raises(SyntaxError):
        ap.apply(str(tmp_path), files, force=True, check_syntax=True)
    for path, data in originals.items():
        assert (tmp_path / path).read_bytes() == data
    assert not (tmp_path / ap.BACKUP_DIR).exists()


def test_cli_status_apply_revert_round_trip(tmp_path, capsys):
    files = patch_files()
    make_tree(tmp_path, files)
    assert ap.main(["status", "--site-packages", str(tmp_path)]) == 0
    assert "original-other" in capsys.readouterr().out
    assert ap.main(["apply", "--site-packages", str(tmp_path)]) == 2  # not the pinned files
    assert "not the pinned file" in capsys.readouterr().err
    assert ap.main(["revert", "--site-packages", str(tmp_path)]) == 2
    assert "nothing to revert" in capsys.readouterr().err
