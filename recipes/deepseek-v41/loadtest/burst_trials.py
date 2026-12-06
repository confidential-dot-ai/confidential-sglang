#!/usr/bin/env python3
"""Burst trials: open every session at once against an idle deployment, several times.

A deployment that gets more than it can take must answer 429, never fail. Each
trial is one short long_run.py from idle, with no ramp and no alert: all the
sessions start in the same moment. A trial passes when it has no failure (a
5xx, a dropped connection, a timeout, a malformed answer) and no request left
without an answer at its end; 429s are counted and are not failures. The test passes only when every trial passes, because a burst
fails by chance: on 2026-12-06 half of the starts had one.

    python3 burst_trials.py DATASET --url https://... --model ... --trials 6

Arguments this file does not know go to long_run.py (--api-key-env,
--replay-concurrency, ...). Each trial keeps its full log in <out-dir>/t<n>/,
and <out-dir>/burst.json has the summary and every failed request. Run it
while nothing else loads the deployment: it disturbs a run that is going.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NO_ALERT = "BURST_TRIALS_NO_ALERT"   # an environment variable nobody sets: a trial posts no alert


def trial_command(args, rest, index, stamp):
    return [sys.executable, "-u", str(HERE / "long_run.py"), args.dataset, *rest,
            "--name", f"burst-{stamp}-{index}", "--out-dir", str(Path(args.out_dir) / f"t{index}"),
            "--token-target", str(args.token_target), "--hours", str(args.minutes / 60),
            "--needles-every", "0", "--drain-seconds", str(args.drain_seconds), "--alert-webhook-env", NO_ALERT]


def read_trial(directory):
    """What one trial did: its totals, and the rows of its failed requests."""
    result = json.loads((directory / "result.json").read_text())
    total = result["total"]
    failed = []
    with open(directory / "requests.jsonl") as log:
        for line in log:
            if line.rstrip().endswith("}"):
                row = json.loads(line)
                if row["cls"] not in ("ok", "429"):
                    failed.append(row)
    return {"requests": total["requests"], "tokens": total["tokens"], "failures": total["failures"],
            "final_429": total["classes"].get("429", 0), "stopped": result["stopped"],
            "unfinished": result.get("unfinished"), "seconds_to_stop": result.get("seconds_to_stop"),
            "failed": [{"at": r["t"], "src": r["src"], "kind": r["kind"], "cls": r["cls"], "status": r["status"],
                        "retries_429": r.get("retries_429"), "err": str(r.get("err"))[:200]} for r in failed]}


def passed(trial):
    """No failure, requests were sent, every one of them got its answer before the drain ended, and
    the trial ended on its token target inside its time limit."""
    return (trial["failures"] == 0 and trial["requests"] > 0 and trial["unfinished"] == 0
            and trial["stopped"] == "token target reached" and trial["seconds_to_stop"] <= trial["limit_seconds"])


def main(argv=None, run=subprocess.run, sleep=time.sleep, now=time.time):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("dataset", help="a realmix dataset, as long_run.py takes it")
    p.add_argument("--trials", type=int, default=6)
    p.add_argument("--token-target", type=float, default=20e6, help="tokens of one trial (about a minute at 340K tokens/s)")
    p.add_argument("--minutes", type=float, default=10, help="time limit of one trial; a trial that meets it has not passed")
    p.add_argument("--pause", type=float, default=30, help="seconds of idle before each trial")
    p.add_argument("--drain-seconds", type=float, default=300,
                   help="wait this long for requests in flight at the end; one still unanswered fails the trial")
    p.add_argument("--out-dir", default="burst")
    args, rest = p.parse_known_args(argv)
    if args.trials < 1 or not all(math.isfinite(v) and v > 0 for v in (args.token_target, args.minutes)):
        p.error("--trials, --token-target and --minutes must be finite and above 0: a test that sends nothing, or never ends, proves nothing")
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: a trial must start from no log (long_run.py resumes one)")
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%H%M%S", time.gmtime(now()))
    trials = []
    for index in range(1, args.trials + 1):
        sleep(args.pause)
        with open(out / f"t{index}.log", "w") as log:
            code = run(trial_command(args, rest, index, stamp), stdout=log, stderr=subprocess.STDOUT).returncode
        if not (out / f"t{index}" / "result.json").exists():
            raise SystemExit(f"trial {index} wrote no result (long_run.py exit {code}): see {out / f't{index}.log'}")
        # long_run.py looks at its own time limit once a minute, so the limit is checked here too,
        # against the time it took to reach the target (the drain after it is not part of it).
        trial = {"trial": index, **read_trial(out / f"t{index}"), "limit_seconds": 60 * args.minutes}
        trials.append(trial)
        print(f"trial {index}: {'pass' if passed(trial) else 'FAIL'}  requests {trial['requests']}  failures {trial['failures']}  "
              f"final 429s {trial['final_429']}  unanswered {trial['unfinished']}  {trial['seconds_to_stop']:.0f} s  ({trial['stopped']})", flush=True)
        for row in trial["failed"]:
            print(f"    {row['src']} {row['kind']} {row['cls']} {row['status']} after {row['retries_429']} retried 429s: {row['err'].strip()[:80]}")
    failed = [t["trial"] for t in trials if not passed(t)]
    (out / "burst.json").write_text(json.dumps({"passed": not failed, "failed_trials": failed, "trials": trials}, indent=1))
    print(f"{'PASS' if not failed else 'FAIL'}: {len(trials) - len(failed)} of {len(trials)} trials had no failure -> {out / 'burst.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
