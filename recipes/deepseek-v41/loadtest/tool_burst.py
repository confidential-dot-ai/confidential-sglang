"""Tool-schema bursts: long uncached prompts, each with a tool schema the server has not seen, from idle at once.

Every tool-call request with a schema the server has not compiled makes it build
a grammar for that schema, and a prompt that no cache holds makes it prefill all
of it. A deployment that has only seen a few tool sets (their grammars cached)
and cached prompts never does this work under load. On 2026-12-24 bursts of such
requests made a warm worker answer its health check late while its decode
scheduler compiled a tool-call grammar, and the pair supervisor of that time
stopped the worker for one late answer (fixed in #117); the load moved to the
other replica, which stopped the same way. A load test with 32 reused tool sets
and mostly cached prompts passed on the same build.

Each of --bursts bursts starts after --gap-s of idle and opens --burst-size
requests within --ramp-s. Each request has:

  - --tools tool schemas of its own (default 40; each a new function name and
    a random set of typed parameters), marked "strict", with tool_choice
    "required" (9 in 10) or the first function by name, so that the server
    compiles a new grammar for the set and the answer must follow it (a strict
    schema takes about 20 ms per KB to compile, so a set of 40 takes the better
    part of a second; a named tool_choice may compile only the named function,
    so it stays a small share);
  - a prompt of --min-prompt-tokens to --max-prompt-tokens words (about one
    token each) that starts with a random nonce, so no prefix cache holds it.

Passes when:

  - no request fails: no 5xx, no connection error, no other 4xx, no timeout,
    and every tool call of a 200 names one of the request's functions (the
    requested one under a named tool_choice), with arguments that are a JSON
    object holding its required keys and, for a strict function, following
    its schema (types, enums, maxLength, maxItems, no undeclared keys, at
    every level);
  - every 429 has one of --shed-codes (default prefill_busy, rate_limited,
    inference_capacity: the router's prefill admission, the gateway's mapping
    of an upstream 429, and a full gateway queue or concurrency slot). Those
    are counted as refusals, not failures; another 429 (a key's own rate
    limit, a per-address cap) fails. --shed-codes '' accepts any 429;
  - every burst completes at least --min-ok-per-burst requests (default a
    tenth of --burst-size, at least 2: a burst refused almost whole did not
    load the server; one 4-GPU DeepSeek-V4.1 pair completed 8 to 12 of 50);
  - a tool-call request succeeds within --recover-s after the last burst;
  - the workers stayed healthy, and the run says how that was observed. A
    clean run through the gateway does not show it: another replica can carry
    the load while one restarts. So the tool needs one of:
      --health-url: polled every --health-every-s while the bursts run; every
        poll must answer 200 within --health-max-s and at least one poll must
        run. Point it at what the pair supervisor probes, for example a decode
        worker's /v1/models through a port-forward. The default 0.5 s is the
        supervisor's timeout for a warm worker on loopback, so poll from close
        to the worker (a remote port-forward adds its round trip). The poll
        runs in its own thread and the key is never sent to it.
      --health-checked-by TEXT: the caller checks worker restarts and
        readiness over the run itself (for example the cluster's restart
        counts); TEXT is recorded in the result. The tool cannot check it.

Two signals, with different conditions:

  - The --health-url poll sees a late answer directly, at any worker uptime.
  - A pair stop (a worker restart, a gateway error, a supervisor event) shows
    a late answer only on pairs older than the pair supervisor's
    startupTimeoutSeconds (or with that value lowered on a staging
    deployment): before #117 one late answer stopped a pair only after that
    much uptime. A check of restarts alone on a fresh deployment passes with
    the bug present.

The names and nonces come from --seed, new for each run by default (the result
records it): a rerun with the same seed meets compiled grammars and cached
prefixes.

  python tool_burst.py --url https://GATEWAY --context-length 131072 --bursts 3 --burst-size 50 \
      --health-url http://127.0.0.1:30000/v1/models
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request

import endpoint
import overload
import traffic

TYPES = ("string", "integer", "number", "boolean")
# 429 codes of a capacity shed: the router's prefill admission, the gateway's mapping of an upstream 429, and a
# full gateway queue or concurrency slot. Not a key's own rate limit (rate_limit_exceeded) or a per-address cap.
SHED_CODES = ["prefill_busy", "rate_limited", "inference_capacity"]


def leaf(rnd):
    """A scalar type. Strings and arrays are bounded: without a bound a model can repeat a value until
    max_tokens and the arguments end cut off (seen on DeepSeek-V4.1), which is not what this test is about."""
    kind = rnd.choice(TYPES)
    return {"type": kind, "maxLength": 64} if kind == "string" else {"type": kind}


def schema(rnd, index):
    """(name, tool) of a function the server has not seen: its name and its parameters are new."""
    name = f"fn_{index}_{rnd.getrandbits(40):010x}"
    props = {}
    for k in range(rnd.randint(3, 8)):
        pname = f"{rnd.choice(traffic.WORDS)}_{k}"
        kind = rnd.random()
        if kind < 0.15:
            props[pname] = {"type": "string", "enum": rnd.sample(traffic.WORDS, rnd.randint(2, 5))}
        elif kind < 0.30:
            props[pname] = {"type": "array", "items": leaf(rnd), "maxItems": 4}
        elif kind < 0.40:
            inner = {f"{rnd.choice(traffic.WORDS)}_{j}": leaf(rnd) for j in range(rnd.randint(1, 3))}
            props[pname] = {"type": "object", "properties": inner, "required": sorted(inner),
                            "additionalProperties": False}
        else:
            props[pname] = leaf(rnd)
    # Strict mode requires every property in `required` (a server refuses an optional one with 400).
    tool = {"type": "function", "function": {
        "name": name, "description": f"Record the {rnd.choice(traffic.WORDS)} of the document", "strict": True,
        "parameters": {"type": "object", "properties": props, "required": list(props),
                       "additionalProperties": False}}}
    return name, tool


def request(rnd, index, min_tokens, max_tokens, tools=1, context_length=None):
    """The body of one request: `tools` new schemas and a prompt that no cache holds. With context_length,
    the prompt leaves room for the schemas (at most one token per two characters of their JSON), the answer
    and the chat template."""
    defined = [schema(rnd, index * 1000 + k) for k in range(tools)]
    name = defined[0][0]
    n = rnd.randint(min_tokens, max_tokens)  # words, about one token each
    if context_length:
        n = min(n, context_length - 8192 - len(json.dumps([t for _, t in defined])) // 2)
    nonce = f"{rnd.getrandbits(64):016x}"
    content = (f"Document {nonce}.\n" + traffic._text(n, rnd)
               + f"\nCall {name} with values taken from the document.")
    choice = "required" if rnd.random() < 0.9 else {"type": "function", "function": {"name": name}}
    return {"messages": [{"role": "user", "content": content}], "tools": [t for _, t in defined], "tool_choice": choice,
            "max_tokens": 2048, "temperature": 0.0}


async def burst(session, url, args, rnd, first, t0):
    # The bodies are built first, so that building them does not delay the sends of the burst.
    bodies = [endpoint.with_thinking(args, request(rnd, first + i, args.min_prompt_tokens, args.max_prompt_tokens,
                                                   args.tools, args.context_length))
              for i in range(args.burst_size)]
    delays = [rnd.random() * args.ramp_s for _ in bodies]

    async def one(body, delay):
        await asyncio.sleep(delay)
        return await traffic.send(session, url, args.model, "tool_call", False, body, rnd, t0, args.request_timeout)
    return await asyncio.gather(*(one(body, delay) for body, delay in zip(bodies, delays)))


def watch(url, every, limit, stop, t0, context, rows):
    """Poll url until stop is set, in its own thread so that the load's work does not count as a late answer;
    one row per poll: when, seconds, HTTP status or the error. No key is sent: the health URL is not the gateway."""
    while not stop.is_set():
        start = time.time()
        row = {"t": round(start - t0, 1), "status": None, "err": None}
        try:
            with urllib.request.urlopen(url, timeout=max(5.0, 4 * limit), context=context) as r:
                r.read()
                row["status"] = r.status
        except urllib.error.HTTPError as e:
            row["status"] = e.code
        except Exception as e:  # a malformed URL or answer is a failed poll, not a dead poller
            row["err"] = f"{type(e).__name__}: {e}"[:120]
        row["s"] = round(time.time() - start, 3)
        rows.append(row)
        stop.wait(max(0.0, every - row["s"]))


async def recover(session, url, args, rnd, t0):
    """Seconds until one short tool-call request with a new schema succeeds within --recover-s, or None."""
    start = time.time()
    while (left := args.recover_s - (time.time() - start)) > 0:
        body = endpoint.with_thinking(args, request(rnd, 10**6, 200, 400, args.tools))
        if (await traffic.send(session, url, args.model, "tool_call", False, body, rnd, t0, min(120, left)))["cls"] == "ok":
            took = round(time.time() - start, 1)
            return took if took <= args.recover_s else None
        await asyncio.sleep(2)
    return None


async def run(args):
    t0, rnd = time.time(), random.Random(args.seed)
    url = args.url.rstrip("/") + "/v1/chat/completions"
    stop, polls, watcher = threading.Event(), [], None
    if args.health_url:
        context = endpoint.ssl_context(argparse.Namespace(url=args.health_url, ca_cert=args.ca_cert))
        watcher = threading.Thread(target=watch, daemon=True,
                                   args=(args.health_url, args.health_every_s, args.health_max_s, stop, t0, context, polls))
        watcher.start()
    bursts = []
    async with endpoint.client_session(args, limit=0) as session:
        for b in range(args.bursts):
            await asyncio.sleep(args.gap_s)
            rows = await burst(session, url, args, rnd, b * args.burst_size, t0)
            span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
            bursts.append({"burst": b + 1, "seconds": round(span, 1), **traffic.tally(rows),
                           "prompt_tokens": sum(r["ptoks"] or 0 for r in rows)})
            print(_line(bursts[-1]), flush=True)
        recovered = await recover(session, url, args, rnd, t0)
    stop.set()
    if watcher:
        watcher.join()
    return bursts, recovered, polls if watcher else None


def health_summary(polls, limit):
    if polls is None:
        return None
    late = [p for p in polls if p["status"] != 200 or p["s"] > limit]
    return {"polls": len(polls), "max_s": max((p["s"] for p in polls), default=None),
            "late_or_failed": len(late), "first_late": late[:5]}


def _line(b):
    c = b["classes"]
    return (f"burst {b['burst']}: {b['requests']} requests in {b['seconds']} s: ok {c['ok']}  429 {c['429']}  "
            f"5xx {c['5xx']}  conn {c['conn']}  timeout {c['timeout']}  bad {c['bad']}  4xx {c['4xx']}  "
            f"p50 {b['latency_s'][50]} s")


def gates(bursts, recovered, health, args):
    out = []
    for b in bursts:
        failed = {k: b["classes"][k] for k in traffic.FAILURES if b["classes"][k]}
        if failed:
            out.append(f"burst {b['burst']}: {failed}; {b['first_errors'][:2]}")
        if b["classes"]["ok"] < args.min_ok_per_burst:
            out.append(f"burst {b['burst']}: {b['classes']['ok']} requests completed, fewer than "
                       f"--min-ok-per-burst {args.min_ok_per_burst}: the burst did not load the server")
        other = {code: n for code, n in b["codes_429"].items() if args.shed_codes and code not in args.shed_codes}
        if other:
            out.append(f"burst {b['burst']}: 429 with codes {other}, not a shed of --shed-codes {args.shed_codes}")
    if recovered is None:
        out.append(f"no tool-call request succeeded within {args.recover_s} s after the last burst")
    if "polls" not in health and not health.get("checked_by"):
        out.append("health: neither polled nor checked by the caller")
    if health.get("polls") == 0:
        out.append(f"health: no poll of {args.health_url} was recorded")
    if health.get("late_or_failed"):
        out.append(f"health: {health['late_or_failed']} of {health['polls']} polls of {args.health_url} were not "
                   f"200 within {args.health_max_s} s (max {health['max_s']} s): {health['first_late'][:3]}")
    return out


def default_min_ok(burst_size):
    """A tenth of the burst, at least 2 (or the whole burst when it is smaller)."""
    return min(burst_size, max(2, -(-burst_size // 10)))


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    endpoint.add_endpoint_args(p)
    p.add_argument("--context-length", type=int, default=131072, help="prompts stay 8192 tokens below it")
    p.add_argument("--bursts", type=int, default=3)
    p.add_argument("--burst-size", type=int, default=50, help="requests of one burst, each with its own schemas")
    p.add_argument("--tools", type=int, default=40,
                   help="new strict tools in each request (a strict schema compiles in about 20 ms per KB)")
    p.add_argument("--ramp-s", type=float, default=5, help="the requests of a burst start within this many seconds")
    p.add_argument("--gap-s", type=float, default=30, help="idle before each burst")
    p.add_argument("--min-prompt-tokens", type=int, default=32000)
    p.add_argument("--max-prompt-tokens", type=int, default=120000, help="capped at --context-length - 8192")
    p.add_argument("--request-timeout", type=float, default=900)
    p.add_argument("--recover-s", type=float, default=300)
    health = p.add_mutually_exclusive_group(required=True)
    health.add_argument("--health-url", default="",
                        help="a worker URL to poll during the bursts, what the pair supervisor probes (no key is sent)")
    health.add_argument("--health-checked-by", default="",
                        help="the caller checks worker restarts and readiness over the run itself; this says how")
    p.add_argument("--health-every-s", type=float, default=1)
    p.add_argument("--health-max-s", type=float, default=0.5, help="a poll slower than this fails")
    p.add_argument("--min-ok-per-burst", type=int, default=None,
                   help="requests of each burst that must complete (default a tenth of --burst-size, at least 2)")
    p.add_argument("--shed-codes", type=overload.codes, default=SHED_CODES,
                   help=f"429 error codes that count as a shed (default {','.join(SHED_CODES)}; '' accepts any 429)")
    p.add_argument("--seed", type=int, default=None,
                   help="names, prompts and timing (default: new each run, so a rerun meets cold caches)")
    p.add_argument("--out", default="toolburst.json")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    args.health_url, args.health_checked_by = args.health_url.strip(), args.health_checked_by.strip()
    if not (args.health_url or args.health_checked_by):
        p.error("--health-url or --health-checked-by must not be empty")
    if args.seed is None:
        args.seed = random.SystemRandom().getrandbits(32)
    args.max_prompt_tokens = min(args.max_prompt_tokens, args.context_length - 8192)
    if not 0 < args.min_prompt_tokens <= args.max_prompt_tokens or min(args.bursts, args.burst_size, args.tools) < 1:
        p.error("need 0 < --min-prompt-tokens <= --max-prompt-tokens (capped at --context-length - 8192), "
                "and --bursts, --burst-size and --tools of at least 1")
    if args.min_ok_per_burst is None:
        args.min_ok_per_burst = default_min_ok(args.burst_size)
    endpoint.raise_nofile(args.burst_size)
    endpoint.resolve_model(args)
    bursts, recovered, polls = asyncio.run(run(args))
    health = health_summary(polls, args.health_max_s) or {"checked_by": args.health_checked_by}
    failures = gates(bursts, recovered, health, args)
    result = {"endpoint": endpoint.describe(args), "seed": args.seed, "bursts": bursts, "recovered_after_s": recovered,
              "prompt_tokens": [args.min_prompt_tokens, args.max_prompt_tokens], "health": health,
              "requests": sum(b["requests"] for b in bursts),
              "refused_429": sum(b["classes"]["429"] for b in bursts),
              "gate_failures": failures, "passed": not failures}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"{'PASS' if result['passed'] else 'FAIL'}  toolburst: {result['requests']} requests with new schemas, "
          f"{result['refused_429']} x 429, recovered after {recovered} s -> {args.out}")
    for g in failures:
        print("  gate: " + g)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
