"""Command line: python -m pilot_client <subcommand> ...

  workload     build prompts of target token lengths with the server's /tokenize
  schedule     build a deterministic arrival schedule (JSONL + sha256)
  run          open-loop replay of a schedule (fixed window T, fixed drain D)
  smoke        closed-loop run, concurrency C, N requests (integration gates)
  cancel-test  abort chosen requests after k content events, then resend
  summarize    metrics per the frozen measurement contract
  compare      compare two runs by request id (diagnostic)
  scrape       snapshot a Prometheus /metrics endpoint, or diff two snapshots

Status: exercised locally against tools/mock_server.py; untested until GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import secrets
import sys
import time
from typing import Any

from . import compare as compare_mod
from . import loadgen, metrics, promscrape, schedule, workload
from .util import read_json, read_jsonl, write_json


def _json_arg(value: str | None) -> Any:
    """Inline JSON, or @path / path to a JSON file."""
    if value is None:
        return None
    if value.startswith("@"):
        return read_json(value[1:])
    if os.path.isfile(value):
        return read_json(value)
    return json.loads(value)


def _emit(obj: Any, out: str | None = None) -> None:
    if out:
        write_json(out, obj)
    json.dump(obj, sys.stdout, sort_keys=True, indent=2)
    sys.stdout.write("\n")


def _default_run_id() -> str:
    return time.strftime("%Y%m%dT%H%M%S") + "-" + secrets.token_hex(2)


def _add_endpoint_args(p: argparse.ArgumentParser, *, return_ids_default: bool) -> None:
    p.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000")
    p.add_argument("--api", choices=("completions", "chat"), default="completions")
    p.add_argument("--model", default=None, help="served model name (sent as 'model')")
    p.add_argument("--prompts", required=True, help="prompts JSONL from 'workload'")
    p.add_argument("--out", required=True, help="output prefix; writes .jsonl and .manifest.json")
    p.add_argument("--run-id", default=None)
    p.add_argument(
        "--params",
        default=None,
        help="JSON object (inline or file) merged into every request body, e.g. sampling fields",
    )
    p.add_argument(
        "--greedy",
        action="store_true",
        help="send temperature=0 (greedy at the pin: vllm/sampling_params.py:612-617)",
    )
    p.add_argument(
        "--allow-server-default-sampling",
        action="store_true",
        help="permit sending no temperature; the server then uses the model's generation config",
    )
    p.add_argument("--prompt-as", choices=("token_ids", "text"), default="token_ids")
    p.add_argument("--chat-template-kwargs", default=None, help="JSON; chat api only")
    if return_ids_default:
        p.add_argument("--no-return-token-ids", action="store_true")
    else:
        p.add_argument(
            "--return-token-ids",
            action="store_true",
            help="ask for token ids per chunk (adds the prompt ids to the first chunk)",
        )
    p.add_argument("--no-continuous-usage", action="store_true")
    p.add_argument("--no-request-id", action="store_true")
    p.add_argument("--no-raw-events", action="store_true")
    p.add_argument("--request-timeout-s", type=float, default=None)
    p.add_argument("--connect-timeout-s", type=float, default=10.0)
    p.add_argument("--header", action="append", default=[], metavar="K=V")


def _config(args: argparse.Namespace, *, return_ids_default: bool) -> loadgen.RunConfig:
    params = _json_arg(args.params) or {}
    if not isinstance(params, dict):
        raise SystemExit("--params must be a JSON object")
    if args.greedy:
        if "temperature" in params and params["temperature"] != 0:
            raise SystemExit("--greedy conflicts with temperature in --params")
        params["temperature"] = 0
    if "temperature" not in params and not args.allow_server_default_sampling:
        raise SystemExit(
            "no temperature given. Pass --greedy, or --params with an explicit temperature, "
            "or --allow-server-default-sampling (the server default comes from the model's "
            "generation config, not from the client)."
        )
    for reserved in ("stream", "stream_options", "prompt", "messages", "max_tokens",
                     "max_completion_tokens", "request_id"):
        if reserved in params:
            raise SystemExit(f"--params must not set {reserved!r}; the client controls it")
    headers = {}
    for h in args.header:
        if "=" not in h:
            raise SystemExit(f"--header expects K=V, got {h!r}")
        k, v = h.split("=", 1)
        headers[k] = v
    if return_ids_default:
        return_ids = not args.no_return_token_ids
    else:
        return_ids = args.return_token_ids
    return loadgen.RunConfig(
        base_url=args.base_url,
        api=args.api,
        model=args.model,
        run_id=args.run_id or _default_run_id(),
        payload_template=params,
        prompt_as=args.prompt_as,
        chat_template_kwargs=_json_arg(args.chat_template_kwargs),
        return_token_ids=return_ids,
        continuous_usage=not args.no_continuous_usage,
        send_request_id=not args.no_request_id,
        save_raw_events=not args.no_raw_events,
        request_timeout_s=args.request_timeout_s,
        connect_timeout_s=args.connect_timeout_s,
        extra_headers=headers,
    )


def _run_with_sink(out_prefix: str, cfg: loadgen.RunConfig, mode: str, make_coro) -> tuple:
    """Run make_coro(on_record) with records appended to <out>.partial.jsonl
    as they complete. On normal return the partial file is removed (the
    caller writes <out>.jsonl and the manifest). On Ctrl-C the partial file
    is kept, a <out>.partial.manifest.json says the run was interrupted, and
    the command exits 130 without writing <out>.jsonl."""
    sink = loadgen.RecordSink(out_prefix)
    try:
        result = asyncio.run(make_coro(sink))
    except KeyboardInterrupt:
        sink.close()
        write_json(out_prefix + ".partial.manifest.json", {
            "mode": mode,
            "interrupted": True,
            "complete": False,
            "records_file": sink.path,
            "n_records_kept": sink.n,
            "note": "run interrupted; NOT a measurement. Records are in completion order; "
                    "in-flight requests are connection_error/client_interrupted.",
            "config": dataclasses.asdict(cfg),
            "argv": list(sys.argv),
            "wall_time": time.time(),
        })
        sys.stderr.write(f"interrupted: {sink.n} records kept in {sink.path}\n")
        raise SystemExit(130) from None
    except BaseException:
        sink.close()
        raise
    sink.discard()
    return result


# ------------------------------------------------------------------ commands


def cmd_workload(args: argparse.Namespace) -> int:
    specs = []
    for s in args.spec:
        try:
            cls, target, count = s.split(":")
            specs.append({"class": cls, "target_tokens": int(target), "count": int(count)})
        except ValueError:
            raise SystemExit(f"--spec expects CLASS:TARGET_TOKENS:COUNT, got {s!r}") from None
    res = asyncio.run(
        workload.build_from_cli(
            tokenize_url=args.tokenize_url,
            sources=args.source,
            specs=specs,
            out=args.out,
            model=args.model,
            render=args.render,
            chat_template_kwargs=_json_arg(args.chat_template_kwargs),
            tolerance=args.tolerance,
            max_extra_shared_tokens=args.max_extra_shared_tokens,
        )
    )
    res.pop("template_prefix_ids", None)
    _emit(res)
    return 0


def cmd_schedule(args: argparse.Namespace) -> int:
    classes = _json_arg(args.classes)
    if isinstance(classes, dict) and "classes" in classes:
        classes = classes["classes"]
    prompt_rows = read_jsonl(args.prompts)
    rows, meta = schedule.build_schedule(
        rate=args.rate,
        window_s=args.window_s,
        seed=args.seed,
        classes=classes,
        prompts_by_class=schedule.prompts_by_class_from_rows(prompt_rows),
        process=args.process,
        cv2=args.cv2,
        allow_prompt_reuse=args.allow_prompt_reuse,
        id_prefix=args.id_prefix,
    )
    meta["prompts_file"] = args.prompts
    digest = schedule.write_schedule(args.out, rows, meta)
    _emit(dict(meta, sha256=digest, out=args.out))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _config(args, return_ids_default=False)
    rows, digest = schedule.load_schedule(args.schedule, args.schedule_sha256)
    meta = schedule.load_schedule_meta(args.schedule)
    window_s = args.window_s
    if meta is not None:
        if meta.get("sha256") != digest:
            raise SystemExit("schedule file does not match its .meta.json sha256")
        if window_s is None:
            window_s = meta["window_s"]
        elif window_s != meta["window_s"]:
            raise SystemExit(
                f"--window-s {window_s} differs from the schedule's window_s {meta['window_s']}"
            )
    if window_s is None:
        raise SystemExit("--window-s is required (no schedule .meta.json found)")
    prompts = workload.load_prompts(args.prompts)
    records, manifest = _run_with_sink(
        args.out, cfg, "open_loop",
        lambda sink: loadgen.run_open_loop(
            cfg,
            rows,
            prompts,
            window_s=window_s,
            drain_s=args.drain_s,
            schedule_sha256=digest,
            on_record=sink,
        ),
    )
    manifest["schedule_file"] = args.schedule
    manifest["prompts_file"] = args.prompts
    paths = loadgen.write_run(args.out, records, manifest)
    _emit(
        {
            "written": paths,
            "status_counts": manifest["status_counts"],
            "max_lag_s": manifest["max_lag_s"],
            "window_s": window_s,
            "drain_s": args.drain_s,
            "schedule_sha256": digest,
        }
    )
    return 0


def _smoke_rows(args: argparse.Namespace, prompts: dict[str, dict]) -> list[dict]:
    pool = [
        p for p in prompts.values() if args.prompt_class is None or p["class"] == args.prompt_class
    ]
    if args.n > len(pool):
        raise SystemExit(f"--n {args.n} exceeds the {len(pool)} available prompts")
    return [
        {
            "index": i,
            "request_id": f"s{i:06d}",
            "class": p["class"],
            "prompt_id": p["prompt_id"],
            "max_tokens": args.max_tokens,
        }
        for i, p in enumerate(pool[: args.n])
    ]


def cmd_smoke(args: argparse.Namespace) -> int:
    cfg = _config(args, return_ids_default=True)
    if cfg.request_timeout_s is None:
        cfg.request_timeout_s = 600.0
    prompts = workload.load_prompts(args.prompts)
    rows = _smoke_rows(args, prompts)
    records, manifest = _run_with_sink(
        args.out, cfg, "closed_loop",
        lambda sink: loadgen.run_closed_loop(
            cfg, rows, prompts, concurrency=args.concurrency, fail_fast=args.fail_fast,
            on_record=sink,
        ),
    )
    manifest["prompts_file"] = args.prompts
    paths = loadgen.write_run(args.out, records, manifest)
    out = {"written": paths, "status_counts": manifest["status_counts"]}
    if args.fail_fast:
        out.update({k: manifest[k] for k in ("stopped_early", "first_failure", "n_not_dispatched")})
    _emit(out)
    return 0 if manifest["status_counts"]["success"] == len(rows) else 1


def cmd_cancel_test(args: argparse.Namespace) -> int:
    cfg = _config(args, return_ids_default=True)
    if cfg.request_timeout_s is None:
        cfg.request_timeout_s = 600.0
    prompts = workload.load_prompts(args.prompts)
    rows = _smoke_rows(args, prompts)
    ids = args.cancel_ids.split(",") if args.cancel_ids else None
    records, manifest = _run_with_sink(
        args.out, cfg, "cancel_test",
        lambda sink: loadgen.run_cancel_test(
            cfg,
            rows,
            prompts,
            cancel_after_events=args.cancel_after_events,
            cancel_request_ids=ids,
            settle_s=args.settle_s,
            concurrency=args.concurrency,
            on_record=sink,
        ),
    )
    manifest["prompts_file"] = args.prompts
    paths = loadgen.write_run(args.out, records, manifest)
    n_cancel = len(manifest["cancel_request_ids"])
    ok = (
        manifest["phase_cancel_status_counts"]["cancelled_by_client"] == n_cancel
        and manifest["phase_after_cancel_status_counts"]["success"] == len(rows)
    )
    _emit(
        {
            "written": paths,
            "phase_cancel": manifest["phase_cancel_status_counts"],
            "phase_after_cancel": manifest["phase_after_cancel_status_counts"],
            "client_side_ok": ok,
            "note": "client-side only; block reclamation needs server counters",
        }
    )
    return 0 if ok else 1


def cmd_summarize(args: argparse.Namespace) -> int:
    records = read_jsonl(args.records)
    slo = metrics.load_slo(read_json(args.slo))
    window_s, drain_s = args.window_s, args.drain_s
    man_path = args.records[: -len(".jsonl")] + ".manifest.json" if args.records.endswith(".jsonl") else None
    man = read_json(man_path) if man_path and os.path.isfile(man_path) else None
    modes = sorted({str(r.get("mode")) for r in records if r.get("mode") is not None})
    if modes and modes != ["open_loop"]:
        raise SystemExit(f"refusing to summarize: records have mode {modes}; G needs an open_loop run")
    if man is not None:
        # the run manifest is authoritative; an argument may repeat it, never override it
        if man.get("mode") != "open_loop":
            raise SystemExit(
                f"refusing to summarize: manifest mode is {man.get('mode')!r}, not 'open_loop'"
            )
        for flag, given, key in (("--window-s", window_s, "window_s"), ("--drain-s", drain_s, "drain_s")):
            mv = man.get(key)
            if given is not None and mv is not None and float(given) != float(mv):
                raise SystemExit(
                    f"refusing to summarize: {flag} {given} differs from the run manifest's {key} {mv}"
                )
        window_s = man.get("window_s") if window_s is None else window_s
        drain_s = man.get("drain_s") if drain_s is None else drain_s
    if window_s is None or drain_s is None:
        raise SystemExit("--window-s and --drain-s are required (not found in a run manifest)")
    sched = None
    if args.schedule:
        sched, digest = schedule.load_schedule(args.schedule)
        expected = man.get("schedule_sha256") if man is not None else None
        if expected is not None and digest != expected:
            raise SystemExit(
                f"refusing to summarize: --schedule sha256 {digest} differs from the run "
                f"manifest's schedule_sha256 {expected}"
            )
    summ = metrics.summarize(
        records,
        slo,
        window_s=window_s,
        drain_s=drain_s,
        n_gpu=args.n_gpu,
        rule=args.content_rule,
        schedule_rows=sched,
    )
    summ["records_file"] = args.records
    summ["slo_file"] = args.slo
    summ["manifest_file"] = man_path if man is not None else None
    _emit(summ, args.out)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    res = compare_mod.compare_runs(read_jsonl(args.a), read_jsonl(args.b))
    res["a"], res["b"] = args.a, args.b
    if not args.pairs:
        full = res
        res = {k: v for k, v in full.items() if k != "pairs"}
        if args.out:
            write_json(args.out, full)
        json.dump(res, sys.stdout, sort_keys=True, indent=2)
        sys.stdout.write("\n")
    else:
        _emit(res, args.out)
    return 0


def cmd_scrape(args: argparse.Namespace) -> int:
    if args.url:
        snap = asyncio.run(promscrape.snapshot(args.url))
        if not args.out:
            raise SystemExit("--out is required with --url")
        write_json(args.out, snap)
        _emit({"written": args.out, "n_samples": len(snap["samples"]), "url": args.url})
        return 0
    if args.before and args.after:
        d = promscrape.diff(read_json(args.before), read_json(args.after))
        _emit(d if args.all else promscrape.nonzero(d), args.out)
        return 0
    raise SystemExit("scrape needs --url URL --out FILE, or --before A --after B")


# -------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pilot_client", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("workload", help="build prompts with the server's /tokenize")
    p.add_argument("--tokenize-url", required=True,
                   help="full URL of a vLLM worker's /tokenize (not the P/D proxy)")
    p.add_argument("--source", action="append", required=True, help="UTF-8 text file; repeatable")
    p.add_argument("--spec", action="append", required=True, metavar="CLASS:TARGET_TOKENS:COUNT")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--render", choices=("chat", "raw"), default="chat")
    p.add_argument("--chat-template-kwargs", default=None, help='JSON, e.g. {"enable_thinking": false}')
    p.add_argument("--tolerance", type=int, default=2, help="max tokens below target")
    p.add_argument("--max-extra-shared-tokens", type=int, default=0)
    p.set_defaults(func=cmd_workload)

    p = sub.add_parser("schedule", help="deterministic arrival schedule")
    p.add_argument("--prompts", required=True)
    p.add_argument("--classes", required=True,
                   help='JSON: {"<class>": {"weight": w, "prompt_class": pc, "max_tokens": n}}')
    p.add_argument("--rate", type=float, required=True, help="requests per second")
    p.add_argument("--window-s", type=float, required=True, help="arrival window T")
    p.add_argument("--process", choices=schedule.PROCESSES, default="poisson")
    p.add_argument("--cv2", type=float, default=1.0, help="squared CV of inter-arrivals (gamma)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--allow-prompt-reuse", action="store_true")
    p.add_argument("--id-prefix", default="r")
    p.set_defaults(func=cmd_schedule)

    p = sub.add_parser("run", help="open-loop replay")
    _add_endpoint_args(p, return_ids_default=False)
    p.add_argument("--schedule", required=True)
    p.add_argument("--schedule-sha256", default=None, help="expected hash; mismatch aborts")
    p.add_argument("--window-s", type=float, default=None, help="arrival window T")
    p.add_argument("--drain-s", type=float, required=True, help="fixed drain D")
    p.set_defaults(func=cmd_run)

    for name, fn, helptext in (
        ("smoke", cmd_smoke, "closed-loop smoke"),
        ("cancel-test", cmd_cancel_test, "cancellation then resend"),
    ):
        p = sub.add_parser(name, help=helptext)
        _add_endpoint_args(p, return_ids_default=True)
        p.add_argument("--n", type=int, required=True)
        p.add_argument("--concurrency", type=int, default=1)
        p.add_argument("--prompt-class", default=None)
        p.add_argument("--max-tokens", type=int, required=True)
        if name == "smoke":
            p.add_argument(
                "--fail-fast",
                action="store_true",
                help="stop dispatching at the first request whose terminal status is not "
                "success; requests already in flight finish; the records collected so far "
                "are written and the exit code is nonzero",
            )
        if name == "cancel-test":
            p.add_argument("--cancel-after-events", type=int, required=True)
            p.add_argument("--cancel-ids", default=None, help="comma list of request ids; default all")
            p.add_argument("--settle-s", type=float, default=1.0)
        p.set_defaults(func=fn)

    p = sub.add_parser("summarize", help="metrics per the measurement contract")
    p.add_argument("--records", required=True)
    p.add_argument("--slo", required=True, help='JSON: {"classes": {"<class>": {"ttft_s": x, "tpot_s": y}}}')
    p.add_argument("--n-gpu", type=int, required=True)
    p.add_argument("--window-s", type=float, default=None)
    p.add_argument("--drain-s", type=float, default=None)
    p.add_argument("--schedule", default=None, help="to account for scheduled-but-unlaunched requests")
    p.add_argument("--content-rule", choices=metrics.CONTENT_RULES,
                   default=metrics.DEFAULT_CONTENT_RULE,
                   help="token (default, pending user confirmation; README decision 13) or text")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("compare", help="compare two runs (diagnostic)")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--pairs", action="store_true", help="print per-request pairs too")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("scrape", help="Prometheus snapshot / diff")
    p.add_argument("--url", default=None, help="full /metrics URL of a worker")
    p.add_argument("--before", default=None)
    p.add_argument("--after", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--all", action="store_true", help="diff: include zero deltas and gauges")
    p.set_defaults(func=cmd_scrape)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, workload.TokenizeError) as e:
        # input/usage problems: one line, no traceback, non-zero exit
        raise SystemExit(f"error: {type(e).__name__}: {e}") from e


if __name__ == "__main__":
    raise SystemExit(main())
