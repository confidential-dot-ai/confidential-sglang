"""The cluster stress tools against a fake gateway (no GPU).

The fake requires a Bearer key, refuses past its capacity with 429, can be taken
down for a few seconds (503), answers needle prompts right or wrong on demand,
and serves a Prometheus query API.
"""

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

try:
    from aiohttp import web
except ImportError:  # host python without aiohttp
    web = None

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = "sk-test-not-a-real-key-7f3a"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sample(schema):
    """A value that follows schema: every required key, the first enum value, short strings, empty arrays."""
    kind = schema.get("type", "string")
    if kind == "object":
        props = schema.get("properties") or {}
        return {k: sample(props.get(k, {})) for k in schema.get("required") or []}
    if "enum" in schema:
        return schema["enum"][0]
    return {"string": "Oslo", "integer": 1, "number": 1.5, "boolean": True, "array": []}[kind]


class FakeGateway:
    def __init__(self):
        self.capacity, self.inflight = 1000, 0
        self.down_until, self.wrong_needles, self.over_capacity_status = 0.0, False, 429
        self.no_usage = False  # a stream then ends without its usage chunk
        self.needle_preamble = ""  # said before a needle's code
        self.refused, self.refuse_status, self.query_times = {"min_p"}, 400, []
        self.prom_methods = []
        self.busy_code = "inference_capacity"
        self.unauthorized = 0
        self.tool_names, self.prompt_heads, self.wrong_tool, self.health_delay = [], [], False, 0.0
        self.health_auth = []
        self.port = free_port()
        self.counters = {"prompt": 0.0, "cached": 0.0, "generated": 0.0}
        # Served logprobs: "ok", "short" (one fewer than completion_tokens) or
        # "not_top" (a token's logprob below its best alternative).
        self.logprobs_mode = "ok"

    def app(self):
        app = web.Application()
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/_down", self.down)
        app.router.add_get("/health", self.health)
        app.router.add_get("/api/v1/query", self.prom_query)
        app.router.add_post("/api/v1/query", self.prom_query)
        return app

    async def models(self, request):
        if not self._authorized(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        return web.json_response({"data": [{"id": "fake-model"}]})

    async def health(self, request):
        self.health_auth.append("authorization" in request.headers)
        await asyncio.sleep(self.health_delay)
        return web.json_response({"ok": True})

    async def down(self, request):
        self.down_until = time.time() + float(request.query["s"])
        return web.json_response({"ok": True})

    def _authorized(self, request):
        ok = request.headers.get("authorization") == f"Bearer {KEY}"
        self.unauthorized += not ok
        return ok

    async def chat(self, request):
        if not self._authorized(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        if time.time() < self.down_until:
            return web.json_response({"error": "no upstream"}, status=503)
        if self.inflight >= self.capacity:
            return web.json_response({"error": {"code": self.busy_code, "message": "busy"}},
                                     status=self.over_capacity_status)
        self.inflight += 1
        try:
            body = await request.json()
            await asyncio.sleep(0.02)
            return await self._answer(request, body)
        finally:
            self.inflight -= 1

    async def _answer(self, request, body):
        refused = sorted(set(body) & self.refused)
        if refused:  # as DSpark does: a 400, or for a stream a 200 with an error event
            err = {"object": "error", "message": f"{refused[0]} is not supported with DSPARK",
                   "code": self.refuse_status}
            if not body.get("stream"):
                return web.json_response({"error": err}, status=self.refuse_status)
            resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(f"data: {json.dumps({'error': err})}\n\ndata: [DONE]\n\n".encode())
            return resp
        content = body["messages"][-1]["content"]
        m = re.search(r"access code is (\d{6})", content)
        text = (self.needle_preamble + ("000000" if self.wrong_needles else m.group(1))) if m else "fine, thanks"
        prompt_tokens = max(1, len(content) // 4)
        self.counters["prompt"] += prompt_tokens
        self.counters["cached"] += prompt_tokens // 2
        self.counters["generated"] += 5
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": 5, "total_tokens": prompt_tokens + 5}
        if body.get("stream"):
            resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]})}\n\n".encode())
            if m:  # a needle's first token comes late: the role-only delta before it is not the first token
                await asyncio.sleep(0.2)
            for word in ((text[:3], text[3:]) if m else ("one", "two", "three")):  # a needle's answer, in two chunks
                chunk = {"choices": [{"index": 0, "delta": {"content": word}}]}
                if body.get("logprobs"):
                    chunk["choices"][0]["logprobs"] = {"content": self._logprobs(body, 1, whole=False)}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
            last = "" if self.no_usage else f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
            await resp.write(f"{last}data: [DONE]\n\n".encode())
            return resp
        msg = {"role": "assistant", "content": text}
        choice = {"index": 0, "message": msg, "finish_reason": "stop"}
        if body.get("logprobs"):
            choice["logprobs"] = {"content": self._logprobs(body, usage["completion_tokens"])}
        if body.get("tools") and body.get("tool_choice") != "none":
            self.tool_names += [t["function"]["name"] for t in body["tools"]]
            self.prompt_heads.append(content[:40])
            choice_ = body.get("tool_choice")
            name = choice_["function"]["name"] if isinstance(choice_, dict) else body["tools"][0]["function"]["name"]
            function = next(t["function"] for t in body["tools"] if t["function"]["name"] == name)
            arguments = sample({"type": "object", **(function.get("parameters") or {})})
            if self.wrong_tool:
                name = "get_wether"
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}
        choice["message"] = msg
        return web.json_response({"choices": [choice], "usage": usage})

    def _logprobs(self, body, n, whole=True):
        k = body.get("top_logprobs") or 0
        top = [{"token": "fine", "logprob": -0.1}] + [{"token": f"t{i}", "logprob": -1.0 - i} for i in range(k - 1)]
        chosen = -0.5 if self.logprobs_mode == "not_top" else -0.1
        n -= whole and self.logprobs_mode == "short"
        return [{"token": "fine", "logprob": chosen, "bytes": [102], "top_logprobs": top}] * n

    async def prom_query(self, request):
        params = dict(request.query) if request.method == "GET" else dict(await request.post())
        if request.method == "GET" and len(str(request.rel_url)) > 4096:
            raise web.HTTPRequestURITooLong()
        self.prom_methods.append(request.method)
        q = params["query"]
        self.query_times.append(float(params.get("time") or 0))
        role = "prefill" if 'role="prefill"' in q else "decode" if 'role="decode"' in q else "router"
        series = []
        if role == "prefill":
            for rank in ("0", "1"):
                series += [
                    ("sglang:prompt_tokens_total", {"tp_rank": rank}, self.counters["prompt"] / 2),
                    ("sglang:cached_tokens_total", {"tp_rank": rank}, self.counters["cached"] / 2),
                    ("sglang:token_usage", {"tp_rank": rank}, 0.5),
                ]
        elif role == "decode":
            series += [("sglang:generation_tokens_total", {"tp_rank": "0"}, self.counters["generated"]),
                       ("sglang:token_usage", {"tp_rank": "0"}, 0.3)]
        result = [{"metric": {"__name__": n, "role": role, **lab}, "value": [time.time(), str(v)]}
                  for n, lab, v in series]
        return web.json_response({"status": "success", "data": {"resultType": "vector", "result": result}})


def start(fake):
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    async def serve():
        runner = web.AppRunner(fake.app())
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", fake.port).start()
        ready.set()

    def run():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(serve())
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    ready.wait(10)
    return fake


def tool(script, *argv, env_key=True, timeout=120, nofile=None):
    env = dict(os.environ)
    if env_key:
        env["STRESS_API_KEY"] = KEY
    else:
        env.pop("STRESS_API_KEY", None)
    def limit():
        import resource

        resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, nofile))

    return subprocess.run([sys.executable, os.path.join(HERE, script), *argv], capture_output=True, text=True,
                          env=env, timeout=timeout, cwd=HERE, preexec_fn=limit if nofile else None)


class ProfileTest(unittest.TestCase):
    """--profile picks per-deployment defaults; explicit options still win (no server)."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, HERE)
        import cluster_stress

        cls.cs = cluster_stress

    def argv(self, *extra):
        return ["--url", "http://127.0.0.1:1", "--model", "m", *extra]

    def test_no_profile_keeps_the_tools_defaults(self):
        args = self.cs.parse_args(self.argv())
        self.assertIsNone(args.profile)
        self.assertEqual(args.phases, ",".join(self.cs.PHASES))
        self.assertEqual((args.context_length, args.sessions, args.soak_minutes), (131072, 32, 60))
        self.assertEqual((args.known_failures, args.needles_args), ("", ""))

    def test_qwen_short_fits_the_qwen_context_and_is_short(self):
        args = self.cs.parse_args(self.argv("--profile", "qwen-short"))
        self.assertEqual(args.phases.split(","), ["func", "needles", "overload", "toolburst", "soak"])
        self.assertEqual(args.context_length, 262144)
        self.assertLessEqual(args.soak_minutes, 10)
        needles = self.cs.phase_argv("needles", args, "/tmp/n.json")
        sizes = [int(x) for x in needles[needles.index("--sizes") + 1].split(",")]
        self.assertLessEqual(max(sizes), args.context_length - 16384)
        self.assertEqual(needles[needles.index("--tokens-per-sentence") + 1], "0")
        func = self.cs.phase_argv("func", args, "/tmp/f.json")
        self.assertEqual(func[func.index("--context-length") + 1], "262144")
        self.assertNotIn("--known-failures", func)  # Qwen serves logprobs and min_p: t_logprobs passes
        overload = self.cs.phase_argv("overload", args, "/tmp/o.json")
        levels = overload[overload.index("--levels") + 1]
        self.assertEqual(max(int(x) for x in levels.split(",")), 128)
        soak = self.cs.phase_argv("soak", args, "/tmp/s.json")
        self.assertEqual(soak[soak.index("--minutes") + 1], "5")
        args = self.cs.parse_args(self.argv("--profile", "qwen-short", "--health-url", "http://w/v1/models"))
        toolburst = self.cs.phase_argv("toolburst", args, "/tmp/t.json")
        self.assertEqual(toolburst[toolburst.index("--health-url") + 1], "http://w/v1/models")
        sys.path.insert(0, HERE)
        import tool_burst

        tb = tool_burst.parser().parse_args(toolburst[1:])
        self.assertLessEqual(tb.max_prompt_tokens, 48000)   # the soak's prompt cap on one GPU
        self.assertLessEqual(tb.burst_size, 16)

    def test_dsv41_full_is_the_pd_operating_point(self):
        args = self.cs.parse_args(self.argv("--profile", "dsv41-full"))
        self.assertEqual(args.phases, ",".join(self.cs.PHASES))
        self.assertEqual((args.context_length, args.sessions), (131072, 32))
        self.assertEqual((args.known_failures, args.unsupported_params), ("", ""))
        self.assertEqual(args.soak_minutes, 240)

    def test_overload_forwards_unsupported_params(self):
        args = self.cs.parse_args(self.argv("--unsupported-params", "min_p"))
        overload = self.cs.phase_argv("overload", args, "/tmp/o.json")
        self.assertEqual(overload[overload.index("--unsupported-params") + 1], "min_p")
        self.assertNotIn("--unsupported-params", self.cs.phase_argv("overload", self.cs.parse_args(self.argv()), "/tmp/o.json"))

    def test_explicit_options_override_the_profile(self):
        args = self.cs.parse_args(self.argv("--profile", "qwen-short", "--soak-minutes", "1",
                                            "--phases", "func", "--needles-args", "--sizes 2000"))
        self.assertEqual((args.soak_minutes, args.phases, args.needles_args), (1.0, "func", "--sizes 2000"))
        self.assertEqual(args.context_length, 262144)

    def test_unknown_profile_is_refused(self):
        with self.assertRaises(SystemExit):
            self.cs.parse_args(self.argv("--profile", "nope"))


class LongOutputTest(unittest.TestCase):
    """t_long_output: the model may end by itself, but not early (no server)."""

    @unittest.skipIf(web is None, "needs aiohttp")  # func_tests imports aiohttp
    def test_only_a_truncated_answer_fails(self):
        sys.path.insert(0, HERE)
        import func_tests

        for finish, tokens, passes in (("length", 8192, True), ("stop", 5000, True), ("stop", 2048, True),
                                       ("stop", 2047, False), ("length", 5000, False), ("abort", 5000, False)):
            with self.subTest(finish=finish, tokens=tokens):
                answer = {"usage": {"completion_tokens": tokens}, "choices": [{"finish_reason": finish}]}
                with mock.patch.object(func_tests, "chat", mock.AsyncMock(return_value=(answer, 1.0))) as chat:
                    if passes:
                        self.assertEqual(asyncio.run(func_tests.t_long_output(None, {})), 1.0)
                    else:
                        with self.assertRaises(AssertionError):
                            asyncio.run(func_tests.t_long_output(None, {}))
                self.assertNotIn("ignore_eos", chat.call_args.args[1])


@unittest.skipIf(web is None, "needs aiohttp")
class ClusterStressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fake = start(FakeGateway())
        cls.url = f"http://127.0.0.1:{cls.fake.port}"

    def setUp(self):
        self.fake.capacity, self.fake.wrong_needles, self.fake.over_capacity_status = 1000, False, 429
        self.fake.down_until = 0.0
        self.fake.refused, self.fake.refuse_status, self.fake.query_times = {"min_p"}, 400, []
        self.fake.busy_code = "inference_capacity"
        self.fake.logprobs_mode = "ok"
        self.fake.tool_names, self.fake.prompt_heads, self.fake.wrong_tool, self.fake.health_delay = [], [], False, 0.0
        self.fake.health_auth = []
        self.tmp = tempfile.mkdtemp()

    def out(self, name):
        return os.path.join(self.tmp, name)

    def load(self, name):
        with open(self.out(name)) as f:
            return json.load(f)

    def test_the_key_comes_from_the_environment_and_is_never_written(self):
        r = tool("needles.py", "--url", self.url, "--sizes", "2000", "--seeds", "1", "--out", self.out("n.json"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(self.out("n.json")) as f:
            text = f.read()
        self.assertNotIn(KEY, text)
        self.assertTrue(json.loads(text)["endpoint"]["api_key"])

    def test_without_the_key_the_gateway_refuses(self):
        r = tool("needles.py", "--url", self.url, "--sizes", "2000", "--out", self.out("n.json"), env_key=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("401", r.stderr)

    def test_needles_fail_on_a_wrong_answer(self):
        self.fake.wrong_needles = True
        r = tool("needles.py", "--url", self.url, "--sizes", "2000,4000", "--seeds", "1", "--out", self.out("n.json"))
        self.assertEqual(r.returncode, 1, r.stdout)
        res = self.load("n.json")
        self.assertEqual((res["misses"], res["cases"]), (4, 4))

    def test_overload_passes_when_excess_load_gets_429(self):
        self.fake.capacity = 4
        r = tool("overload.py", "--url", self.url, "--levels", "16", "--step-s", "2", "--burst", "40",
                 "--recover-s", "10", "--unsupported-params", "min_p", "--out", self.out("o.json"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = self.load("o.json")
        self.assertGreater(sum(s["classes"]["429"] for s in res["steps"]), 0)
        self.assertEqual(sum(s["classes"]["5xx"] for s in res["steps"]), 0)
        self.assertIsNotNone(res["recovered_after_s"])
        self.assertTrue(res["shed"])

    def test_overload_can_require_that_the_endpoint_was_saturated(self):
        r = tool("overload.py", "--url", self.url, "--levels", "4", "--step-s", "1", "--burst", "0",
                 "--recover-s", "10", "--require-shed", "--unsupported-params", "min_p", "--out", self.out("o.json"))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertFalse(self.load("o.json")["shed"])

    def test_require_shed_counts_only_the_given_capacity_codes(self):
        self.fake.capacity = 4
        argv = ["--url", self.url, "--levels", "16", "--step-s", "2", "--burst", "40", "--recover-s", "10",
                "--require-shed", "--unsupported-params", "min_p", "--out", self.out("o.json")]
        r = tool("overload.py", *argv, "--shed-codes", "inference_capacity")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = self.load("o.json")
        self.assertGreater(res["shed_requests"], 0)
        self.assertIn("inference_capacity", res["steps"][-1]["codes_429"])
        # A 429 of another limit (a per-address cap, the key's rate limit) does not prove a capacity shed.
        self.fake.busy_code = "address_capacity"
        r = tool("overload.py", *argv, "--shed-codes", "inference_capacity")
        self.assertEqual(r.returncode, 1, r.stdout)
        res = self.load("o.json")
        self.assertFalse(res["shed"])
        self.assertIn("address_capacity", " ".join(res["gate_failures"]))

    def test_a_client_out_of_file_descriptors_is_not_blamed_on_the_server(self):
        r = tool("overload.py", "--url", self.url, "--levels", "200", "--step-s", "2", "--burst", "0",
                 "--recover-s", "10", "--unsupported-params", "min_p", "--out", self.out("o.json"), nofile=100)
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("raise `ulimit -n`", r.stdout)
        res = self.load("o.json")
        self.assertGreater(res["steps"][0]["classes"]["client"], 0)
        self.assertEqual(res["steps"][0]["classes"]["conn"], 0)
        # About 110 clients without a socket, backing off 0.5 s for 2 s: hundreds of attempts, not a spin.
        self.assertLess(res["steps"][0]["classes"]["client"], 2000)

    def test_overload_fails_on_5xx(self):
        self.fake.capacity, self.fake.over_capacity_status = 4, 500
        r = tool("overload.py", "--url", self.url, "--levels", "16", "--step-s", "2", "--burst", "0",
                 "--recover-s", "10", "--unsupported-params", "min_p", "--out", self.out("o.json"))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("5xx", self.load("o.json")["gate_failures"][0])

    def test_overload_leaves_out_parameters_the_deployment_rejects(self):
        self.fake.capacity = 4
        r = tool("overload.py", "--url", self.url, "--levels", "16", "--step-s", "2", "--burst", "40",
                 "--recover-s", "10", "--out", self.out("o.json"))
        self.assertEqual(r.returncode, 1, r.stdout)  # the mix draws min_p, which the gateway refuses
        self.assertGreater(sum(s["classes"]["4xx"] for s in self.load("o.json")["steps"]), 0)
        r = tool("overload.py", "--url", self.url, "--levels", "16", "--step-s", "2", "--burst", "40",
                 "--recover-s", "10", "--unsupported-params", "min_p", "--out", self.out("o.json"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def toolburst(self, *extra):
        health = [] if "--health-url" in extra else ["--health-checked-by", "the test"]
        return tool("tool_burst.py", "--url", self.url, *health, "--bursts", "2", "--burst-size", "12", "--gap-s", "0.2",
                    "--ramp-s", "0", "--min-prompt-tokens", "200", "--max-prompt-tokens", "800", "--recover-s", "10",
                    "--out", self.out("t.json"), *extra)

    def test_toolburst_sends_a_new_schema_and_an_uncached_prompt_each_time_and_counts_429(self):
        self.fake.capacity = 4
        r = self.toolburst("--health-url", f"{self.url}/health", "--health-every-s", "0.2", "--health-max-s", "0.5")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = self.load("t.json")
        self.assertEqual(res["requests"], 24)
        self.assertEqual(len(self.fake.tool_names), 40 * len(self.fake.prompt_heads))
        self.assertGreater(res["refused_429"], 0)
        self.assertGreater(res["health"]["polls"], 0)
        self.assertEqual(res["health"]["late_or_failed"], 0)
        # Every request the fake answered had a function it had not seen, and a prompt start it had not seen.
        self.assertEqual(len(set(self.fake.tool_names)), len(self.fake.tool_names))
        self.assertEqual(len(set(self.fake.prompt_heads)), len(self.fake.prompt_heads))

    def test_toolburst_fails_on_5xx(self):
        self.fake.capacity, self.fake.over_capacity_status = 4, 503
        r = self.toolburst()
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("5xx", " ".join(self.load("t.json")["gate_failures"]))

    def test_toolburst_fails_on_a_call_of_another_function(self):
        self.fake.wrong_tool = True
        r = self.toolburst()
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("bad", " ".join(self.load("t.json")["gate_failures"]))

    def test_toolburst_reruns_send_new_names_and_record_the_seed(self):
        r = self.toolburst()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        first, seed = set(self.fake.tool_names), self.load("t.json")["seed"]
        self.assertIsInstance(seed, int)
        self.toolburst()
        self.assertFalse(first & set(self.fake.tool_names[len(first):]))

    def test_toolburst_can_require_completed_requests_and_shed_codes(self):
        self.fake.capacity = 4
        r = self.toolburst("--min-ok-per-burst", "6")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("--min-ok-per-burst", " ".join(self.load("t.json")["gate_failures"]))
        self.fake.busy_code = "address_capacity"
        r = self.toolburst("--shed-codes", "inference_capacity")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("address_capacity", " ".join(self.load("t.json")["gate_failures"]))

    def test_toolburst_refuses_to_run_without_a_health_check(self):
        for health in ([], ["--health-url", ""], ["--health-checked-by", " "]):
            with self.subTest(health=health):
                r = tool("tool_burst.py", "--url", self.url, *health, "--out", self.out("t.json"))
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertIn("--health-url", r.stderr)
                self.assertFalse(os.path.exists(self.out("t.json")))
                self.assertFalse(self.fake.tool_names)
                r = tool("cluster_stress.py", "--url", self.url, "--phases", "toolburst", *health,
                         "--out-dir", self.out("suite"))
                self.assertNotEqual(r.returncode, 0, r.stdout)
                self.assertIn("--health-checked-by", r.stderr)
                self.assertFalse(os.path.exists(self.out("suite")))

    def test_toolburst_by_default_sheds_only_capacity_codes(self):
        self.fake.capacity, self.fake.busy_code = 4, "rate_limit_exceeded"
        r = self.toolburst()
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("rate_limit_exceeded", " ".join(self.load("t.json")["gate_failures"]))
        r = self.toolburst("--shed-codes", "")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.fake.busy_code = "prefill_busy"
        r = self.toolburst()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertGreater(self.load("t.json")["refused_429"], 0)

    def test_a_late_recovery_fails(self):
        self.fake.down_until = time.time() + 30   # every request 503 until well after --recover-s
        r = self.toolburst("--bursts", "1", "--recover-s", "3")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIsNone(self.load("t.json")["recovered_after_s"])

    def test_toolburst_fails_when_the_health_url_answers_late(self):
        self.fake.health_delay = 0.8
        r = self.toolburst("--health-url", f"{self.url}/health", "--health-every-s", "0.2", "--health-max-s", "0.5")
        self.assertEqual(r.returncode, 1, r.stdout)
        res = self.load("t.json")
        self.assertGreater(res["health"]["late_or_failed"], 0)
        self.assertNotIn(KEY, json.dumps(res))
        self.assertTrue(self.fake.health_auth)
        self.assertFalse(any(self.fake.health_auth))   # the key never goes to the health URL

    def test_toolburst_fails_when_the_health_url_is_malformed_or_answers_garbage(self):
        garbage = socket.socket()
        garbage.bind(("127.0.0.1", 0))
        garbage.listen()

        def serve():
            while True:
                try:
                    conn, _ = garbage.accept()
                except OSError:
                    return
                with conn:
                    conn.recv(4096)
                    conn.sendall(b"not http\r\n\r\n")
        threading.Thread(target=serve, daemon=True).start()
        try:
            for url in ("http://[bad", f"http://127.0.0.1:{garbage.getsockname()[1]}/health"):
                r = self.toolburst("--bursts", "1", "--health-url", url, "--health-every-s", "0.2")
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                res = self.load("t.json")
                self.assertGreater(res["health"]["polls"], 0)
                self.assertEqual(res["health"]["late_or_failed"], res["health"]["polls"])
        finally:
            garbage.close()

    def test_soak_reports_per_minute_and_passes_clean_traffic(self):
        r = tool("soak.py", "--url", self.url, "--minutes", "0.05", "--concurrency", "4",
                 "--max-prompt-tokens", "6000", "--unsupported-params", "min_p", "--out", self.out("s.json"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = self.load("s.json")
        self.assertGreater(res["total"]["requests"], 10)
        self.assertEqual(res["total"]["failures"], 0)
        self.assertTrue(res["by_minute"])

    def test_soak_counts_errors_inside_a_200_stream(self):
        sys.path.insert(0, HERE)
        import traffic

        os.environ["STRESS_API_KEY"] = KEY
        from types import SimpleNamespace

        import endpoint

        async def go():
            args = SimpleNamespace(url=self.url, api_key_env="STRESS_API_KEY", ca_cert="")
            async with endpoint.client_session(args) as session:
                body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "min_p": 0.05}
                return await traffic.send(session, self.url + "/v1/chat/completions", "fake-model", "stream_full",
                                          True, body, __import__("random").Random(0), time.time(), 30)

        row = asyncio.run(go())
        self.assertEqual(row["cls"], "4xx", row)
        self.assertIn("in-stream 400", row["err"])

    def test_soak_leaves_out_parameters_the_deployment_rejects(self):
        r = tool("soak.py", "--url", self.url, "--minutes", "0.05", "--concurrency", "4",
                 "--max-prompt-tokens", "6000", "--out", self.out("s.json"))
        self.assertEqual(r.returncode, 1, r.stdout)  # the default mix sends min_p
        self.assertGreater(self.load("s.json")["total"]["classes"]["4xx"], 0)
        r = tool("soak.py", "--url", self.url, "--minutes", "0.05", "--concurrency", "4", "--max-prompt-tokens",
                 "6000", "--unsupported-params", "min_p", "--out", self.out("s.json"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_replay_counts_an_in_stream_error_as_a_failed_step(self):
        sys.path.insert(0, HERE)
        import oracle_replay
        from types import SimpleNamespace

        os.environ["STRESS_API_KEY"] = KEY
        import endpoint

        args = SimpleNamespace(url=self.url, api_key_env="STRESS_API_KEY", ca_cert="", model="fake-model",
                               thinking_kwarg="thinking", thinking_default="")
        stats = oracle_replay.Stats()
        stats.active_sessions, stats.skipped_context = 0, 0

        async def go():
            async with endpoint.client_session(args) as session:
                with open(self.out("r.jsonl"), "w") as out:
                    hist = [{"role": "user", "content": "hi"}]
                    # min_p rides along in the body through a wrapper session.post
                    orig = session.post

                    def post(url, data=None, **kw):
                        body = json.loads(data)
                        body["min_p"] = 0.05
                        return orig(url, data=json.dumps(body), **kw)

                    session.post = post
                    return await oracle_replay.run_step(session, args, 0, 0, hist, 8, stats, out)

        self.assertIsNone(asyncio.run(go()))
        self.assertEqual(list(stats.errors), ["400: min_p is not supported with DSPARK"])
        self.assertEqual(stats.rows, [])

    def test_fault_measures_the_outage_and_the_recovery(self):
        cmd = f"{sys.executable} -c \"import urllib.request; urllib.request.urlopen('{self.url}/_down?s=3')\""
        r = tool("fault.py", "--url", self.url, "--fault-cmd", cmd, "--concurrency", "4", "--baseline-s", "2",
                 "--window-s", "2", "--settle-s", "4", "--recover-timeout-s", "40", "--after-s", "1",
                 "--max-prompt-tokens", "6000", "--unsupported-params", "min_p", "--check-cmd", "true",
                 "--out", self.out("f.json"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = self.load("f.json")
        self.assertGreater(res["outage"]["failed_requests"], 0)
        self.assertEqual(res["outage"]["classes"]["5xx"], res["outage"]["failed_requests"])
        self.assertGreaterEqual(res["recovered_after_s"], 4)
        self.assertEqual(res["fault_command"]["exit_code"], 0)

    def test_fault_fails_when_the_lost_requests_exceed_the_cap(self):
        cmd = f"{sys.executable} -c \"import urllib.request; urllib.request.urlopen('{self.url}/_down?s=2')\""
        r = tool("fault.py", "--url", self.url, "--fault-cmd", cmd, "--concurrency", "4", "--baseline-s", "1",
                 "--window-s", "1", "--settle-s", "3", "--recover-timeout-s", "30", "--after-s", "0",
                 "--max-prompt-tokens", "6000", "--unsupported-params", "min_p", "--max-failed-requests", "0",
                 "--out", self.out("f.json"))
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("requests failed (max 0)", " ".join(self.load("f.json")["gate_failures"]))

    def test_prometheus_snapshot_sums_ranks_like_a_direct_scrape(self):
        sys.path.insert(0, HERE)
        import prom_metrics

        self.fake.counters = {"prompt": 1000.0, "cached": 400.0, "generated": 50.0}
        s = prom_metrics.PromScraper(self.url, prefill='role="prefill"', decode='role="decode"', lag_s=0)
        snap = s.snapshot()
        self.assertEqual(snap.prefill.values["sglang:prompt_tokens_total"], 1000.0)
        self.assertEqual(snap.prefill.values["sglang:cached_tokens_total"], 400.0)
        self.assertEqual(snap.decode.values["sglang:generation_tokens_total"], 50.0)

    def test_a_long_prometheus_query_is_a_form_post(self):
        # The union with a deployment's matchers is longer than a GET may be (414 on Azure Monitor).
        sys.path.insert(0, HERE)
        import prom_metrics

        long = 'role="prefill",deployment_name="' + "x" * 200 + '"'
        self.assertGreater(len(prom_metrics.union(long)), 4096)
        self.fake.counters = {"prompt": 1000.0, "cached": 400.0, "generated": 50.0}
        s = prom_metrics.PromScraper(self.url, prefill=long, decode='role="decode"', lag_s=0)
        snap = s.snapshot()
        self.assertEqual(self.fake.prom_methods[-2:], ["POST", "POST"])
        self.assertEqual(snap.prefill.values["sglang:prompt_tokens_total"], 1000.0)

    def test_the_prometheus_query_names_each_series_and_keeps_them_apart(self):
        # Azure Monitor managed Prometheus refuses a regex on __name__, and `or` matches label sets without
        # the name: each series is named exactly and tagged (seen on ci-admin-next-amw, 2026-11-23).
        sys.path.insert(0, HERE)
        import prom_metrics

        q = prom_metrics.union('environment="staging"')
        self.assertNotIn("__name__", q)
        for name in ("sglang:prompt_tokens_total", "sglang:generation_tokens_total",
                     "sglang:time_to_first_token_seconds_bucket"):
            self.assertIn(f'label_replace({name}{{environment="staging"}}, "series_name", "{name}", "", "")', q)
        text = prom_metrics.exposition([{"metric": {"__name__": "sglang:token_usage", "series_name": "x"},
                                         "value": [0, "0.5"]}])
        self.assertNotIn("series_name", text)

    def test_exposition_escapes_label_values(self):
        sys.path.insert(0, HERE)
        import live_metrics
        import prom_metrics

        text = prom_metrics.exposition(
            [{"metric": {"__name__": "smg_http_responses_total", "status_code": '5"0\\0'}, "value": [0, "3"]}]
        )
        self.assertEqual(live_metrics.parse(text).values["smg_http_responses_total"], 3.0)

    # The declared-behavior cases of func_tests (t_logprobs, t_logprobs_stream, t_min_p).

    def func(self, *extra):
        r = tool("func_tests.py", "--url", self.url, "--only", "api", "--trials", "1", "--concurrency", "4",
                 "--out", self.out("f.json"), "--out-jsonl", self.out("f.jsonl"), *extra)
        tests = {t["test"]: t for t in self.load("f.json")["tests"]}
        return r, tests

    def test_a_declared_unsupported_parameter_must_get_a_clean_4xx(self):
        self.fake.refused = {"logprobs", "min_p"}
        _, tests = self.func("--unsupported-params", "logprobs,min_p")
        for name in ("t_logprobs", "t_logprobs_stream", "t_min_p"):
            self.assertEqual(tests[name]["passed"], tests[name]["runs"], tests[name])
        self.assertEqual(self.load("f.json")["unsupported_params"], ["logprobs", "min_p"])

    def test_a_5xx_for_an_unsupported_parameter_fails(self):
        self.fake.refused, self.fake.refuse_status = {"logprobs", "min_p"}, 500
        _, tests = self.func("--unsupported-params", "logprobs,min_p")
        for name in ("t_logprobs", "t_logprobs_stream", "t_min_p"):
            self.assertEqual(tests[name]["passed"], 0, tests[name])
            self.assertIn("500", tests[name]["first_error"])

    def test_a_429_is_not_a_refusal_of_the_parameter(self):
        self.fake.refused, self.fake.refuse_status = {"logprobs"}, 429
        _, tests = self.func("--unsupported-params", "logprobs")
        self.assertEqual(tests["t_logprobs"]["passed"], 0, tests["t_logprobs"])

    def test_a_served_parameter_must_work(self):
        self.fake.refused = set()
        _, tests = self.func()
        for name in ("t_logprobs", "t_logprobs_stream", "t_min_p"):
            self.assertEqual(tests[name]["passed"], tests[name]["runs"], tests[name])

    def test_served_logprobs_must_be_well_formed(self):
        self.fake.refused = set()
        for mode, failing in (("short", {"t_logprobs"}), ("not_top", {"t_logprobs", "t_logprobs_stream"})):
            self.fake.logprobs_mode = mode
            _, tests = self.func()
            for name in ("t_logprobs", "t_logprobs_stream"):
                runs, passed = tests[name]["runs"], tests[name]["passed"]
                if name not in failing:
                    self.assertEqual(passed, runs, (mode, tests[name]))
                elif mode == "not_top":
                    # Only the greedy runs require the token to be the best one.
                    self.assertEqual(passed, runs // 2, (mode, tests[name]))
                else:
                    self.assertEqual(passed, 0, (mode, tests[name]))

    def test_a_parameter_refused_without_the_declaration_fails(self):
        self.fake.refused = {"logprobs"}
        _, tests = self.func()
        self.assertEqual(tests["t_logprobs"]["passed"], 0)

    def test_the_report_holds_the_suite_commit_and_per_phase_metrics(self):
        out = self.out("metrics")
        r = tool("cluster_stress.py", "--url", self.url, "--phases", "needles,soak", "--out-dir", out,
                 "--soak-minutes", "0.05", "--sessions", "2", "--needles-args", "--sizes 2000 --seeds 1",
                 "--unsupported-params", "min_p", "--prom-url", self.url, "--prom-prefill", 'role="prefill"', "--prom-decode", 'role="decode"',
                 "--prom-lag-s", "0", "--require-metrics", timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr)
        with open(os.path.join(out, "report.json")) as f:
            rep = json.load(f)
        head = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        self.assertEqual(rep["suite"]["commit"], head or None)
        self.assertEqual(rep["metrics"], {"source": "prometheus", "errors": []})
        for res in rep["results"]:
            self.assertGreaterEqual(res["ended_at"], res["started_at"])
            # The fake serves its counters of now at any time, so the rate is 0, but it was read.
            self.assertIsNotNone(res["metrics"]["traffic"]["input_tok_s"])
        # The windows are read at the phase boundaries, not at the time of the query.
        starts = {round(x["started_at"], 3) for x in rep["results"]}
        self.assertTrue(starts <= {round(t, 3) for t in self.fake.query_times})

    def test_require_metrics_fails_when_prometheus_does_not_answer(self):
        out = self.out("nometrics")
        r = tool("cluster_stress.py", "--url", self.url, "--phases", "needles", "--out-dir", out,
                 "--needles-args", "--sizes 2000 --seeds 1", "--prom-url", "http://127.0.0.1:1",
                 "--prom-worker", 'job="x"', "--prom-lag-s", "0", "--require-metrics", timeout=120)
        self.assertEqual(r.returncode, 1, r.stdout[-2000:])
        with open(os.path.join(out, "report.json")) as f:
            rep = json.load(f)
        self.assertFalse(rep["passed"])
        self.assertTrue(rep["metrics"]["errors"])

    def test_suite_writes_one_report_and_passes(self):
        out = self.out("suite")
        r = tool("cluster_stress.py", "--url", self.url, "--phases", "needles,overload,toolburst,soak,fault",
                 "--out-dir", out, "--soak-minutes", "0.05", "--sessions", "4", "--unsupported-params", "min_p",
                 "--needles-args", "--sizes 2000 --seeds 1", "--overload-args", "--levels 8 --step-s 1 --burst 10",
                 "--toolburst-args", "--bursts 1 --burst-size 8 --gap-s 0 --min-prompt-tokens 200 --max-prompt-tokens 400",
                 "--health-url", f"{self.url}/health",
                 timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr)
        with open(os.path.join(out, "report.json")) as f:
            rep = json.load(f)
        self.assertEqual([x["status"] for x in rep["results"]], ["pass", "pass", "pass", "pass", "skipped"])
        with open(os.path.join(out, "report.md")) as f:
            md = f.read()
        self.assertIn("| needles | PASS |", md)
        for name in os.listdir(out):
            with open(os.path.join(out, name)) as f:
                self.assertNotIn(KEY, f.read(), name)

    def test_qwen_short_profile_runs_against_the_gateway(self):
        out = self.out("qwen")
        r = tool("cluster_stress.py", "--profile", "qwen-short", "--url", self.url, "--out-dir", out,
                 "--phases", "needles,overload,toolburst,soak", "--soak-minutes", "0.05", "--sessions", "4",
                 "--unsupported-params", "min_p",  # the fake gateway refuses min_p
                 "--needles-args", "--sizes 2000 --seeds 1 --tokens-per-sentence 0",
                 "--overload-args", "--levels 8 --step-s 1 --burst 10",
                 "--toolburst-args", "--bursts 1 --burst-size 8 --gap-s 0 --min-prompt-tokens 200 --max-prompt-tokens 400",
                 "--health-url", f"{self.url}/health", timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr)
        with open(os.path.join(out, "report.json")) as f:
            rep = json.load(f)
        self.assertEqual(rep["profile"], "qwen-short")
        self.assertEqual([x["status"] for x in rep["results"]], ["pass", "pass", "pass", "pass"])


class ToolCallCheckTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, HERE)
        import traffic

        self.traffic = traffic
        tool = {"type": "function", "function": {"name": "fn_a", "parameters": {
            "type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}}}
        self.body = {"tools": [tool], "tool_choice": "required"}

    def call(self, name, arguments):
        return {"function": {"name": name, "arguments": arguments}}

    def test_a_call_of_an_offered_tool_with_its_required_keys_fits(self):
        self.assertIsNone(self.traffic.wrong_call(self.body, [self.call("fn_a", '{"x": "y"}')]))

    def test_a_call_outside_the_tools_or_without_required_keys_does_not_fit(self):
        self.assertIn("not one of", self.traffic.wrong_call(self.body, [self.call("get_weather", '{"x": "y"}')]))
        self.assertIn("required", self.traffic.wrong_call(self.body, [self.call("fn_a", "{}")]))

    def test_every_call_is_checked(self):
        with self.assertRaises(ValueError):
            self.traffic.wrong_call(self.body, [self.call("fn_a", '{"x": "y"}'), self.call("fn_a", '{"x": ')])

    def test_arguments_that_are_not_a_json_object_do_not_fit(self):
        for arguments in ('["x"]', '"x"', "1", "null"):
            with self.subTest(arguments=arguments):
                self.assertIn("not a JSON object", self.traffic.wrong_call(self.body, [self.call("fn_a", arguments)]))

    def test_a_strict_tool_checks_types_enums_bounds_and_nested_keys(self):
        params = {"type": "object", "additionalProperties": False, "required": ["city", "n", "kind", "tags", "loc"],
                  "properties": {"city": {"type": "string", "maxLength": 5}, "n": {"type": "integer"},
                                 "kind": {"type": "string", "enum": ["a", "b"]},
                                 "tags": {"type": "array", "items": {"type": "boolean"}, "maxItems": 2},
                                 "loc": {"type": "object", "properties": {"lat": {"type": "number"}},
                                         "required": ["lat"], "additionalProperties": False}}}
        good = {"city": "Oslo", "n": 3, "kind": "a", "tags": [True], "loc": {"lat": 1}}
        body = {"tools": [{"type": "function", "function": {"name": "fn_s", "strict": True, "parameters": params}}],
                "tool_choice": "required"}

        def check(arguments):
            return self.traffic.wrong_call(body, [self.call("fn_s", json.dumps(arguments))])
        self.assertIsNone(check(good))
        for change, why in ((("n", "3"), "not a integer"), (("n", True), "not a integer"), (("city", 4), "not a string"),
                            (("kind", "c"), "enum"), (("city", "Reykjavik"), "maxLength"),
                            (("tags", [True, False, True]), "maxItems"), (("tags", [1]), "not a boolean"),
                            (("loc", {}), "arguments.loc without its required"), (("loc", [1]), "not a JSON object"),
                            (("extra", 1), "undeclared"), (("loc", {"lat": 1, "lon": 2}), "undeclared")):
            with self.subTest(change=change):
                self.assertIn(why, check({**good, change[0]: change[1]}))
        # Without strict only the object and its required keys are checked.
        body["tools"][0]["function"]["strict"] = False
        self.assertIsNone(check({**good, "n": "3", "extra": 1}))
        self.assertIn("required", check({**good, "loc": {}}))

    def test_a_named_tool_choice_allows_only_that_tool(self):
        tool_b = {"type": "function", "function": {"name": "fn_b", "parameters": {
            "type": "object", "properties": {"y": {"type": "integer"}}, "required": ["y"]}}}
        body = {"tools": [self.body["tools"][0], tool_b], "tool_choice": {"type": "function", "function": {"name": "fn_b"}}}
        self.assertIn("not one of", self.traffic.wrong_call(body, [self.call("fn_a", '{"x": "y"}')]))
        self.assertIsNone(self.traffic.wrong_call(body, [self.call("fn_b", '{"y": 1}')]))
        body["tool_choice"] = "required"
        self.assertIsNone(self.traffic.wrong_call(body, [self.call("fn_a", '{"x": "y"}')]))


class ToolBurstSchemaTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, HERE)
        import tool_burst

        self.tb = tool_burst

    def objects(self, node):
        if node.get("type") == "object":
            yield node
            for p in node["properties"].values():
                yield from self.objects(p)
        elif node.get("type") == "array":
            yield from self.objects(node["items"])

    def leaves(self, node):
        if node.get("type") == "object":
            for p in node["properties"].values():
                yield from self.leaves(p)
        elif node.get("type") == "array":
            yield node
            yield from self.leaves(node["items"])
        else:
            yield node

    def test_schemas_are_strict_and_bounded_and_prompts_fit_the_context(self):
        import random
        for seed in range(20):
            body = self.tb.request(random.Random(seed), seed, 1000, 200000, tools=40, context_length=131072)
            self.assertLessEqual(len(body["messages"][0]["content"].split()),
                                 131072 - 8192 - len(json.dumps(body["tools"])) // 2 + 10)
            for tool in body["tools"]:
                self.assertIs(tool["function"]["strict"], True)
                for obj in self.objects(tool["function"]["parameters"]):
                    self.assertEqual(sorted(obj["required"]), sorted(obj["properties"]))
                    self.assertIs(obj["additionalProperties"], False)
                for leaf in self.leaves(tool["function"]["parameters"]):
                    if leaf["type"] == "string" and "enum" not in leaf:
                        self.assertIn("maxLength", leaf)
                    if leaf["type"] == "array":
                        self.assertIn("maxItems", leaf)

    def test_the_default_min_ok_is_a_tenth_of_the_burst_and_at_least_2(self):
        self.assertEqual([self.tb.default_min_ok(n) for n in (1, 8, 20, 50, 64)], [1, 2, 2, 5, 7])

    def test_a_run_with_neither_polls_nor_a_caller_check_fails(self):
        args = self.tb.parser().parse_args(["--url", "http://x", "--health-checked-by", "x"])
        self.assertIn("neither", " ".join(self.tb.gates([], 1.0, {"checked_by": ""}, args)))
        self.assertEqual(self.tb.gates([], 1.0, {"checked_by": "restart counts"}, args), [])

    def test_a_run_without_a_recorded_poll_fails(self):
        args = self.tb.parser().parse_args(["--url", "http://x", "--health-url", "http://h"])
        health = self.tb.health_summary([], args.health_max_s)
        self.assertIn("no poll", " ".join(self.tb.gates([], 1.0, health, args)))


class ThinkingKwargTests(unittest.TestCase):
    """A Qwen3.5 deployment (staging-d0d1b05e01e8) thinks by default under the
    key enable_thinking: without these options every case got empty content."""

    def args(self, *argv):
        import argparse
        import endpoint
        p = argparse.ArgumentParser()
        endpoint.add_endpoint_args(p)
        return p.parse_args(list(argv))

    def test_the_default_leaves_the_body_alone(self):
        import endpoint
        body = {"messages": [], "chat_template_kwargs": {"thinking": True}}
        self.assertEqual(endpoint.with_thinking(self.args(), body), body)
        self.assertEqual(endpoint.with_thinking(self.args(), {"messages": []}), {"messages": []})

    def test_qwen_renames_the_key_and_turns_reasoning_off_by_default(self):
        import endpoint
        a = self.args("--thinking-kwarg", "enable_thinking", "--thinking-default", "off")
        self.assertEqual(endpoint.with_thinking(a, {"messages": []}),
                         {"messages": [], "chat_template_kwargs": {"enable_thinking": False}})
        asked = {"messages": [], "chat_template_kwargs": {"thinking": True, "other": 1}}
        self.assertEqual(endpoint.with_thinking(a, asked)["chat_template_kwargs"], {"enable_thinking": True, "other": 1})
        self.assertEqual(asked["chat_template_kwargs"], {"thinking": True, "other": 1})

    def test_cluster_stress_passes_the_options_to_every_phase(self):
        import cluster_stress
        args = cluster_stress.parser().parse_args(["--thinking-kwarg", "enable_thinking", "--thinking-default", "off"])
        argv = cluster_stress.endpoint_argv(args)
        self.assertEqual(argv[argv.index("--thinking-kwarg") + 1], "enable_thinking")
        self.assertEqual(argv[argv.index("--thinking-default") + 1], "off")

    @unittest.skipIf(web is None, "needs aiohttp")  # oracle_replay imports aiohttp
    def test_the_load_phase_command_line_parses_with_the_scorecard_and_applies_the_switch(self):
        import cluster_stress
        import oracle_replay
        import oracle_scorecard
        args = cluster_stress.parse_args(
            ["--url", "http://127.0.0.1:1", "--model", "m", "--profile", "dsv41-full",
             "--dataset", "realmix.jsonl", "--source-tokenizer", "tok", "--gpus", "4", "--gpu-model", "B200",
             "--topology", "t", "--metrics-router", "http://127.0.0.1:2",
             "--thinking-kwarg", "enable_thinking", "--thinking-default", "off"])
        argv = cluster_stress.phase_argv("load", args, "/tmp/load.json")
        self.assertEqual(argv[0], "oracle_scorecard.py")
        sc = oracle_scorecard.parser().parse_args(argv[1:])
        self.assertEqual((sc.thinking_kwarg, sc.thinking_default), ("enable_thinking", "off"))
        self.assertEqual(oracle_replay.parser().parse_args(["d.jsonl"]).model, "dsv41")


if __name__ == "__main__":
    unittest.main()
