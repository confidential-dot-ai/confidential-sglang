"""Long run: real agent traffic until a token target, for days, restart-safe.

Three loads run together until --token-target tokens were served or --hours passed:

  replay   a realmix dataset (oracle-realmix-*) replayed in a loop at
           --replay-concurrency sessions; each pass salts the session's first
           message, so a pass reuses its own prefix but not the last pass's
  mix      the soak mix of traffic.py (streams, cancelled streams, tool calls,
           thinking, sampling parameters, long prompts) at --mix-concurrency
  needles  a round of one needle prompt of each --needle-sizes (needles.py's
           prompts), the next round --needles-every minutes after the last
           one ended, the answer checked; streamed, so
           the time to the first token is logged. A stream does not keep the
           connection busy during the prefill: keep the largest needle's
           prefill under --request-timeout and the path's idle timeouts

A 429 is not a failure: the replay and the needles wait (Retry-After, else
backoff) and retry, up to --max-429-retries; the mix counts its 429s and does
not retry them (as soak.py). Every 429 is counted. A failure is any other
non-200, a dropped connection, a timeout, an error inside a 200 stream, a
malformed answer or a failed needle check.

Everything is written as it happens, in --out-dir:

  requests.jsonl  one line per finished request, failures included
  minutes.jsonl   one line per minute: that minute and the running totals
  result.json     at the end: totals and whether the run passed

Rerun with the same --out-dir to resume: the totals and the replay position
continue from requests.jsonl, and --hours counts from the run's first request.
With $LONG_RUN_WEBHOOK set (a Slack incoming webhook), the run posts when it
starts, on its first failure, every --alert-every minutes while failures keep
coming, when no request succeeded for --stall-minutes, and when it ends. The
webhook URL and the API key are read from the environment and never written.

The exit status is 0 whenever the run reached its end (target, --hours or a
signal), passed or not: result.json and the last alert say which. Only a crash
exits otherwise, so a restart policy of on-failure resumes a crashed run and
leaves a finished one alone.

  STRESS_API_KEY=... python long_run.py DATASET --url https://GATEWAY \\
      --replay-concurrency 128 --token-target 100e9 --out-dir run1
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

import endpoint
import needles
import traffic


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q / 100 * len(xs)))], 3)


class Totals:
    """Running counts over every request of the run; percentiles only per window."""

    def __init__(self):
        self.requests, self.classes, self.by_src = 0, {c: 0 for c in traffic.CLASSES}, {}
        self.prompt_tokens = self.cached_tokens = self.completion_tokens = self.retries_429 = 0
        self.ok_without_usage = 0  # replay and needle answers that ended well but reported no usage: uncounted tokens
        self.first_t, self.max_session = None, -1

    @property
    def tokens(self):
        return self.prompt_tokens + self.completion_tokens

    @property
    def failures(self):
        return sum(self.classes[c] for c in traffic.FAILURES)

    def add(self, row):
        self.requests += 1
        self.classes[row["cls"]] += 1
        self.by_src[row["src"]] = self.by_src.get(row["src"], 0) + 1
        self.retries_429 += row.get("retries_429") or 0
        if row["cls"] == "ok":
            if row.get("prompt_tokens") is None and row["src"] != "mix":  # the mix cancels streams on purpose
                self.ok_without_usage += 1
            self.prompt_tokens += row.get("prompt_tokens") or 0
            self.cached_tokens += row.get("cached_tokens") or 0
            self.completion_tokens += row.get("completion_tokens") or 0
        if self.first_t is None:
            self.first_t = row["t"]
        if row["src"] == "replay":
            self.max_session = max(self.max_session, row["session"])

    def snapshot(self):
        return {
            "requests": self.requests,
            "classes": dict(self.classes),
            "failures": self.failures,
            "by_src": dict(self.by_src),
            "tokens": self.tokens,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "retries_429": self.retries_429,
            "ok_without_usage": self.ok_without_usage,
        }

    @classmethod
    def from_log(cls, path):
        t = cls()
        if path.exists():
            with open(path) as f:
                for line in f:
                    try:
                        t.add(json.loads(line))
                    except (ValueError, KeyError):
                        pass  # a line cut off by a crash
        return t


class Window:
    """One minute's requests, for the per-minute line."""

    def __init__(self):
        self.rows = []

    def summary(self):
        ok = [r for r in self.rows if r["cls"] == "ok"]
        replay_ok = [r for r in ok if r["src"] == "replay"]
        ttft = [r["ttft"] for r in replay_ok if r["ttft"] is not None]
        return {
            "requests": len(self.rows),
            "ok": len(ok),
            "classes": traffic._count(r["cls"] for r in self.rows),
            "tokens": sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in ok),
            "retries_429": sum(r.get("retries_429") or 0 for r in self.rows),
            "replay_ttft_s": {"p50": pct(ttft, 50), "p99": pct(ttft, 99)},
            "replay_latency_s": {"p50": pct([r["latency"] for r in replay_ok], 50)},
        }


class Run:
    """Shared state of the three loads: the log, the totals, the stop flag, alerts."""

    def __init__(self, args):
        self.args = args
        self.dir = Path(args.out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.totals = Totals.from_log(self.dir / "requests.jsonl")
        self.resumed = self.totals.requests > 0
        self.next_session = self.totals.max_session + 1
        self.window = Window()
        for name in ("requests.jsonl", "minutes.jsonl"):  # a crash can cut the last line: the next starts a new one
            f = self.dir / name
            if f.exists() and f.stat().st_size:
                with open(f, "rb+") as cut:  # only the last byte: the log of a long run is large
                    cut.seek(-1, os.SEEK_END)
                    if cut.read(1) != b"\n":
                        cut.write(b"\n")
        self.log = open(self.dir / "requests.jsonl", "a", buffering=1)
        self.minutes = open(self.dir / "minutes.jsonl", "a", buffering=1)
        for d in (self.dir, self.dir.parent):  # the new files' and the directory's own entries, to the disk
            fd = os.open(d, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self.stop_reason = None
        self.unfinished = 0  # requests sent and still without an answer when the drain ended; they have no line
        self.began, self.stopped_t = time.time(), None
        self.last_ok = time.time()
        self.alerted_failures, self.last_alert, self.stall_alerted = self.totals.failures, 0.0, False

    @property
    def stopping(self):
        return self.stop_reason is not None

    def stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason, self.stopped_t = reason, time.time()

    def record(self, row):
        row["t"] = round(time.time(), 3)
        self.log.write(json.dumps(row) + "\n")
        self.totals.add(row)
        self.window.rows.append(row)
        if row["cls"] == "ok":
            self.last_ok = time.time()
        if row["cls"] in traffic.FAILURES and not self.last_alert:
            self.alert_failure(row)
        if self.totals.tokens >= self.args.token_target:
            self.stop("token target reached")

    def take_session(self):
        i = self.next_session
        self.next_session += 1
        return i

    def alert(self, text, wait=False):
        """Print the alert and post it to the webhook, off the event loop unless wait."""
        url = os.environ.get(self.args.alert_webhook_env, "")
        print("ALERT " + text, flush=True)
        if url:
            th = threading.Thread(target=post_webhook, args=(url, text), daemon=True)
            th.start()
            if wait:
                th.join(15)

    def alert_failure(self, row):
        self.last_alert, self.alerted_failures = time.time(), self.totals.failures
        when = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(row["t"]))
        rid = f", request id {row['request_id']}" if row.get("request_id") else ""
        self.alert(f"{self.args.name}: first failure at {when}: {row['src']} {row['kind']} "
                   f"{row['cls']} {row.get('status')}{rid}: {str(row.get('err'))[:200]}")

    def periodic_alerts(self):
        now, t = time.time(), self.totals
        new = t.failures - self.alerted_failures
        if new and self.last_alert and now - self.last_alert >= 60 * self.args.alert_every:
            self.last_alert, self.alerted_failures = now, t.failures
            self.alert(f"{self.args.name}: {new} more failures, {t.failures} in all: "
                       f"{ {c: n for c, n in t.classes.items() if c in traffic.FAILURES and n} }")
        stalled = now - self.last_ok >= 60 * self.args.stall_minutes
        if stalled and not self.stall_alerted:
            self.stall_alerted = True
            self.alert(f"{self.args.name}: no request succeeded in {self.args.stall_minutes} min")
        elif not stalled:
            self.stall_alerted = False

    def write_minute(self, started):
        w, t = self.window.summary(), self.totals
        self.window = Window()
        el = max(1.0, time.time() - started)
        rate = w["tokens"] / self.args.report_every
        left = max(0, self.args.token_target - t.tokens)
        line = {
            "t": round(time.time(), 1),
            "minute": w,
            "total": t.snapshot(),
            "tokens_per_s_minute": round(rate),
            "eta_hours": round(left / rate / 3600, 1) if rate else None,
            "elapsed_hours": round(el / 3600, 2),
            "next_session": self.next_session,
        }
        self.minutes.write(json.dumps(line) + "\n")
        try:  # to the disk each minute: a host that dies loses at most that minute
            for f in (self.log, self.minutes):
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:  # the reports, the alerts and --hours go on; the lines are still written
            print(f"long_run: the logs were not synced to the disk: {e}", file=sys.stderr, flush=True)
        print(f"[{time.strftime('%H:%M:%S')}] tokens {t.tokens / 1e9:.3f}B ({rate / 1e3:.0f}K/s)  "
              f"requests {t.requests}  failures {t.failures}  429 {t.classes['429']} retries {t.retries_429}  "
              f"ttft p50 {w['replay_ttft_s']['p50']} s  eta {line['eta_hours']} h", flush=True)

    def close(self):
        self.log.close()
        self.minutes.close()


def post_webhook(url, text):
    req = urllib.request.Request(url, data=json.dumps({"text": text}).encode(),
                                 headers={"content-type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except OSError as e:
        print(f"alert not sent: {type(e).__name__}", flush=True)  # never the URL: it is the secret


def retry_delay(resp, attempt):
    """Seconds to wait after a 429: its Retry-After when given, else backoff with jitter."""
    try:
        return min(60.0, max(0.5, float(resp.headers.get("retry-after", ""))))
    except ValueError:
        return min(10.0, 0.5 * 2 ** min(attempt, 5)) * random.uniform(0.5, 1.5)


async def read_stream(resp, row, t0):
    """SSE into row (ttft, usage); returns an error string, or None for a complete stream."""
    usage = None
    async for raw in resp.content:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            take_usage(row, usage)
            return None
        chunk = json.loads(data)
        if chunk.get("error"):
            err = chunk["error"] if isinstance(chunk["error"], dict) else {"message": chunk["error"]}
            code = err.get("code")
            row["cls"] = traffic._status_class(code) if isinstance(code, int) else "5xx"
            return f"in-stream {code}: {str(err.get('message'))[:180]}"
        usage = chunk.get("usage") or usage
        if row["ttft"] is None and any((c.get("delta") or {}).get(k) for c in chunk.get("choices", [])
                                       for k in ("content", "reasoning_content", "tool_calls")):  # not a role-only delta
            row["ttft"] = round(time.time() - t0, 3)
        if "text" in row and len(row["text"]) < 4000:  # only the caller that checks the answer keeps it
            row["text"] += "".join((c.get("delta") or {}).get("content") or "" for c in chunk.get("choices", []))
    row["cls"] = "conn"
    return "stream closed before [DONE]"


def new_row(src, kind, **extra):
    return {"src": src, "kind": kind, **extra, "cls": "ok", "status": None, "ttft": None, "retries_429": 0,
            "err": None}


def take_usage(row, usage):
    u = usage or {}
    row["prompt_tokens"], row["completion_tokens"] = u.get("prompt_tokens"), u.get("completion_tokens")
    row["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")


IN_FLIGHT = [0]  # requests sent and not yet answered; result.json has its value when the drain ends


@contextlib.contextmanager
def in_flight(change=1):
    IN_FLIGHT[0] += change
    try:
        yield
    finally:
        IN_FLIGHT[0] -= change


async def post(session, args, body, row):
    """Send one chat request, retrying 429s; fills row in place and returns the
    parsed answer of a non-stream request (None otherwise, or when it failed)."""
    import aiohttp

    t0, answer, payload = time.time(), None, json.dumps(endpoint.with_thinking(args, body))
    for attempt in range(args.max_429_retries + 1):
        sent = time.time()  # ttft is of the attempt that was accepted, without the waits after a 429
        IN_FLIGHT[0] += 1
        try:
            async with session.post(args.url + "/v1/chat/completions", data=payload) as resp:
                row["status"], row["request_id"] = resp.status, resp.headers.get("x-request-id")
                if resp.status == 429 and attempt < args.max_429_retries:
                    row["retries_429"] += 1
                    await resp.read()
                    with in_flight(-1):  # a refused request has its answer; the wait is not a request
                        await asyncio.sleep(retry_delay(resp, attempt))
                    continue
                if resp.status != 200:
                    row["cls"], row["err"] = traffic._status_class(resp.status), (await resp.text())[:200]
                elif body.get("stream"):
                    row["err"] = await read_stream(resp, row, sent)
                else:
                    answer = json.loads(await resp.text())
                    take_usage(row, answer["usage"])
        except asyncio.TimeoutError:
            row["cls"], row["err"] = "timeout", f"no answer in {args.request_timeout} s"
        except aiohttp.ClientError as e:
            row["cls"], row["err"] = "conn", f"{type(e).__name__}: {e}"[:200]
        except (ValueError, KeyError, TypeError) as e:
            row["cls"], row["err"] = "bad", f"malformed answer: {type(e).__name__}: {e}"[:200]
        finally:
            IN_FLIGHT[0] -= 1
        break
    row["latency"] = round(time.time() - t0, 3)
    return answer if row["cls"] == "ok" else None


def salted(messages, tag):
    """The session's messages with a run tag in front of the first one's text."""
    first = dict(messages[0])
    if isinstance(first.get("content"), str):
        first["content"] = f"[{tag}] " + first["content"]
    return [first] + messages[1:]


async def replay_session(run, session, conv, sid):
    args, history = run.args, []
    for idx, step in enumerate(conv):
        if run.stopping:
            return
        new = [{"role": m["role"], "content": m["content"]} for m in step["messages"]]
        history = history + (salted(new, f"{args.name} s{sid}") if idx == 0 else new)
        body = {"model": args.model, "messages": history, "temperature": 0.0, "ignore_eos": True,
                "max_tokens": len(step["forced_token_ids"]) or step["max_new_tokens"],
                "stream": True, "stream_options": {"include_usage": True}}
        row = new_row("replay", "realmix", session=sid, step=idx)
        await post(session, args, body, row)
        run.record(row)
        # Realmix replays the trace's own history, so a failed step does not change the next one.
        if row["cls"] in traffic.FAILURES:
            await asyncio.sleep(1.0)  # arbitrary; keeps an outage from turning into a request flood


async def replay_worker(run, session, convs):
    while not run.stopping:
        sid = run.take_session()
        await replay_session(run, session, convs[sid % len(convs)], sid)


async def mix_worker(run, session, rnd):
    args = run.args
    samplers = traffic.samplers_without(args.unsupported_params)
    url = args.url + "/v1/chat/completions"
    while not run.stopping:
        kind, stream, body = traffic.mixed(rnd, args.max_prompt_tokens, samplers)
        body = endpoint.with_thinking(args, body)
        with in_flight():
            r = await traffic.send(session, url, args.model, kind, stream, body, rnd, time.time(), args.request_timeout)
        run.record({"src": "mix", "kind": kind, "cls": r["cls"], "status": r["status"], "ttft": r["ttft"],
                    "latency": r["lat"], "prompt_tokens": r.get("ptoks"), "completion_tokens": r["ctoks"],
                    "retries_429": 0, "err": r["err"]})
        if r["cls"] in ("conn", "client"):
            await asyncio.sleep(0.5)


async def needle_check(run, session, target, seed):
    """One needle prompt; a 429 is retried, a wrong answer is a failure."""
    args = run.args
    prompt, code = needles.case(target, 0.5, seed, args.needle_tokens_per_sentence)
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    row = new_row("needles", f"needle_{target // 1000}k", seed=seed, text="")
    await post(session, args, body, row)
    text = row.pop("text")  # a right answer is not logged; a wrong one's start is, in err
    if row["cls"] == "ok" and code not in text:
        row["cls"], row["err"] = "bad", f"needle missed: expected {code}, answered {text[:40]!r}"
    run.record(row)


async def needles_worker(run, session):
    args, n = run.args, 0
    if run.stopping:  # a finished run that is started again sends nothing, no calibration either
        return
    if not args.needle_tokens_per_sentence:  # 0: measured on the served tokenizer, as needles.py
        args.needle_tokens_per_sentence = await needles.calibrate(session, args)
    while not run.stopping:
        for target in args.needle_sizes:
            if run.stopping:
                return
            n += 1
            await needle_check(run, session, target, 1000 + run.totals.requests + n)
        await sleep_unless_stopping(run, 60 * args.needles_every)


async def sleep_unless_stopping(run, seconds):
    end = time.time() + seconds
    while not run.stopping and time.time() < end:
        await asyncio.sleep(min(1.0, end - time.time()))


async def ticker(run, started):
    while not run.stopping:
        await sleep_unless_stopping(run, run.args.report_every)
        run.write_minute(started)
        run.periodic_alerts()
        if time.time() - (run.totals.first_t or started) >= 3600 * run.args.hours:
            run.stop(f"{run.args.hours} h passed")


def crashed(tasks):
    """Raise the error of a load or of the ticker that ended with one: the run then exits non-zero, so a
    restart policy of on-failure resumes it, and a run with a dead load cannot pass."""
    for task in tasks:
        if task.done() and not task.cancelled() and task.exception():
            raise task.exception()


def load_convs(path):
    with open(path) as f:
        convs = json.load(f)["conversations"]
    if any("workload" in step for conv in convs for step in conv):
        raise SystemExit(f"{path}: long_run replays realmix datasets only (their history does not depend on the reply)")
    return convs


async def main_async(args):
    convs = load_convs(args.dataset)
    run = Run(args)
    started = time.time()
    if run.totals.tokens >= args.token_target:
        run.stop("token target reached")
    elif run.totals.first_t and started - run.totals.first_t >= 3600 * args.hours:
        run.stop(f"{args.hours} h passed")
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, run.stop, f"signal {sig.name}")
    t = run.totals
    run.alert(f"{args.name}: {'resumed at ' + format(t.tokens / 1e9, '.3f') + 'B tokens' if run.resumed else 'started'}, "
              f"target {args.token_target / 1e9:g}B, replay {args.replay_concurrency} + mix {args.mix_concurrency} sessions")
    async with endpoint.client_session(args, limit=0, total_timeout=args.request_timeout) as session:
        rnd = random.Random(args.seed + run.next_session)
        workers = [replay_worker(run, session, convs) for _ in range(args.replay_concurrency)]
        workers += [mix_worker(run, session, random.Random(rnd.random())) for _ in range(args.mix_concurrency)]
        if args.needles_every:
            workers.append(needles_worker(run, session))
        if not workers:
            raise SystemExit("no load: every concurrency and --needles-every is 0")
        tasks = [asyncio.create_task(w) for w in workers]
        tick = asyncio.create_task(ticker(run, started))
        try:
            while not run.stopping:
                await asyncio.sleep(1)
                crashed(tasks + [tick])
            _, pending = await asyncio.wait(tasks, timeout=args.drain_seconds)
            run.unfinished = IN_FLIGHT[0]  # read before the cancel below ends them
            crashed(tasks)
            await tick
        finally:  # a crash of one load ends the others too
            for p in tasks + [tick]:
                p.cancel()
            await asyncio.gather(*tasks, tick, return_exceptions=True)
    if run.window.rows:
        run.write_minute(started)  # the requests that ended while draining
    return finish(run)


def finish(run):
    t = run.totals
    passed = t.failures == 0 and t.tokens >= run.args.token_target
    result = {"endpoint": endpoint.describe(run.args), "name": run.args.name, "stopped": run.stop_reason,
              "token_target": run.args.token_target, "total": t.snapshot(), "unfinished": run.unfinished,
              "seconds_to_stop": round((run.stopped_t or time.time()) - run.began, 1),
              "passed": passed}
    (run.dir / "result.json").write_text(json.dumps(result, indent=1))
    run.alert(f"{run.args.name}: {'PASS' if passed else 'FAIL'}, stopped ({run.stop_reason}) at "
              f"{t.tokens / 1e9:.3f}B tokens, {t.requests} requests, {t.failures} failures, "
              f"{t.classes['429']} final 429s, {t.retries_429} retried 429s, "
              f"{t.ok_without_usage} answers without usage", wait=True)
    run.close()
    print(f"{'PASS' if passed else 'FAIL'} -> {run.dir / 'result.json'}", flush=True)
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("dataset", help="a realmix dataset (oracle-realmix-*.json)")
    endpoint.add_endpoint_args(p)
    p.add_argument("--name", default="long-run", help="names the run in alerts and in the replay's salt")
    p.add_argument("--out-dir", default="long-run")
    p.add_argument("--token-target", type=float, default=100e9, help="stop after this many prompt + output tokens")
    p.add_argument("--hours", type=float, default=168, help="stop this long after the first request; short of the target = not passed")
    p.add_argument("--replay-concurrency", type=int, default=128)
    p.add_argument("--mix-concurrency", type=int, default=8)
    p.add_argument("--max-prompt-tokens", type=int, default=80000, help="largest long prompt in the mix")
    p.add_argument(
        "--unsupported-params",
        type=lambda t: [x for x in t.split(",") if x],
        default=["min_p"],
        help="sampling parameters the deployment rejects, left out of the mix (min_p with DSpark)",
    )
    p.add_argument("--needles-every", type=float, default=60, help="minutes from the end of a needle round to the next (0 = none)")
    p.add_argument("--needle-sizes", type=lambda t: [int(x) for x in t.split(",") if x],
                   default=[32000, 256000, 1000000], help="prompt tokens of each needle check (inside the context)")
    p.add_argument("--needle-tokens-per-sentence", type=float, default=needles.DSV41_TOKENS_PER_SENTENCE,
                   help="default: DeepSeek-V4.1's; 0 measures it on the served tokenizer (other models)")
    p.add_argument("--max-429-retries", type=int, default=30)
    p.add_argument("--request-timeout", type=float, default=1800)
    p.add_argument("--drain-seconds", type=float, default=120, help="wait for requests in flight when stopping")
    p.add_argument("--alert-webhook-env", default="LONG_RUN_WEBHOOK")
    p.add_argument("--alert-every", type=float, default=15, help="minutes between repeated failure alerts")
    p.add_argument("--stall-minutes", type=float, default=5)
    p.add_argument("--report-every", type=float, default=60, help="seconds per line of minutes.jsonl")
    p.add_argument("--seed", type=int, default=7)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.url = args.url.rstrip("/")
    endpoint.raise_nofile(args.replay_concurrency + args.mix_concurrency + 64)
    endpoint.resolve_model(args)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
