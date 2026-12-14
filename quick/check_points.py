#!/usr/bin/env python3
"""check_points.py ROOT [MINUTES] -- flag finished points whose load client looks broken.

For every point folder under ROOT that has a `done` marker and was modified in the last MINUTES
(default 600), print one line per load-client record file:
  OK|BAD <folder> <file> n=<requests> unfinished=<count> last_token_s=<t> window_s=<w>
BAD means: more than 2% of requests unfinished, or the last streamed token arrived more than
30 s before the end of the arrival window while requests were still unfinished (a frozen client).
"""
import glob, json, os, sys, time
root = sys.argv[1]; mins = float(sys.argv[2]) if len(sys.argv) > 2 else 600
now = time.time()
for done in sorted(glob.glob(os.path.join(root, "**", "done"), recursive=True)):
    d = os.path.dirname(done)
    if now - os.path.getmtime(done) > mins * 60:
        continue
    for f in sorted(glob.glob(os.path.join(d, "rec_*.jsonl"))):
        if f.endswith(".partial.jsonl"):
            continue
        rs = [json.loads(l) for l in open(f)]
        if not rs:
            print(f"BAD {d} {os.path.basename(f)} n=0"); continue
        unf = sum(r.get("status") != "success" for r in rs)
        last = max((r.get("last_content_t") or 0) for r in rs)
        win = 240.0
        try:
            win = json.load(open(f.replace(".jsonl", ".manifest.json"))).get("window_s", win) or win
        except Exception:
            pass
        bad = unf > 0.02 * len(rs) or (unf > 0 and last < win - 30)
        print(f"{'BAD' if bad else 'OK'} {d} {os.path.basename(f)} n={len(rs)} unfinished={unf} last_token_s={last:.1f} window_s={win}")
