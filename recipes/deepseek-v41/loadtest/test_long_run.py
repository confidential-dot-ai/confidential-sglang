"""long_run.py against the fake gateway of test_cluster_stress (no GPU)."""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from test_cluster_stress import KEY, FakeGateway, start, tool, web


def realmix(n_convs=4, n_steps=3):
    convs = [
        [{"messages": [{"role": "user", "content": f"session {c} step {s} " + "word " * 200}],
          "forced_token_ids": [1, 2, 3], "max_new_tokens": 3} for s in range(n_steps)]
        for c in range(n_convs)
    ]
    return {"conversations": convs}


class Webhook:
    """A Slack incoming-webhook stand-in that keeps what it was sent."""

    def __init__(self):
        self.texts = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["content-length"]))
                outer.texts.append(json.loads(body)["text"])
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/hook"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@unittest.skipIf(web is None, "aiohttp is not installed")
class LongRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fake = start(FakeGateway())
        cls.url = f"http://127.0.0.1:{cls.fake.port}"

    def setUp(self):
        self.fake.capacity, self.fake.wrong_needles, self.fake.down_until = 1000, False, 0.0
        self.fake.no_usage, self.fake.needle_preamble = False, ""
        self.fake.over_capacity_status = 429
        self.tmp = tempfile.mkdtemp()
        self.dataset = os.path.join(self.tmp, "realmix.json")
        with open(self.dataset, "w") as f:
            json.dump(realmix(), f)
        self.out = os.path.join(self.tmp, "run")

    def run_tool(self, *extra, target=3000, webhook=None):
        os.environ.pop("LONG_RUN_WEBHOOK", None)
        if webhook:
            os.environ["LONG_RUN_WEBHOOK"] = webhook.url
        try:
            return tool("long_run.py", self.dataset, "--url", self.url, "--out-dir", self.out,
                        "--token-target", str(target), "--replay-concurrency", "2", "--mix-concurrency", "1",
                        "--max-prompt-tokens", "6000", "--needle-sizes", "2000", "--needles-every", "0.05",
                        "--report-every", "1", "--drain-seconds", "10", *extra, timeout=120)
        finally:
            os.environ.pop("LONG_RUN_WEBHOOK", None)

    def rows(self):
        with open(os.path.join(self.out, "requests.jsonl")) as f:
            return [json.loads(line) for line in f]

    def result(self):
        with open(os.path.join(self.out, "result.json")) as f:
            return json.load(f)

    def test_clean_run_reaches_the_target_and_passes(self):
        r = self.run_tool()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = self.result()
        self.assertTrue(res["passed"])
        self.assertEqual(res["unfinished"], 0)   # every request sent had its answer when the drain ended
        self.assertGreater(res["seconds_to_stop"], 0)
        self.assertEqual(res["stopped"], "token target reached")
        self.assertGreaterEqual(res["total"]["tokens"], 3000)
        srcs = {row["src"] for row in self.rows()}
        self.assertEqual(srcs, {"replay", "mix", "needles"})
        replay = [row for row in self.rows() if row["src"] == "replay"]
        self.assertTrue(all(row["prompt_tokens"] for row in replay))
        needle_rows = [row for row in self.rows() if row["src"] == "needles"]
        self.assertTrue(all(row["cls"] == "ok" and row["ttft"] is not None and row["prompt_tokens"]
                            for row in needle_rows), "a needle is streamed, its answer checked and its usage read")
        self.assertTrue(all(row["ttft"] >= 0.2 for row in needle_rows), "a role-only delta is not the first token")
        self.assertTrue(all("text" not in row for row in needle_rows), "a right answer is not logged")
        self.assertEqual(res["total"]["ok_without_usage"], 0)
        self.assertTrue(os.path.getsize(os.path.join(self.out, "minutes.jsonl")) > 0)
        for name in os.listdir(self.out):
            with open(os.path.join(self.out, name)) as f:
                self.assertNotIn(KEY, f.read())

    def test_a_rerun_resumes_the_totals_and_the_session_numbers(self):
        self.assertEqual(self.run_tool(target=2000).returncode, 0)
        first = self.rows()
        r = self.run_tool(target=40000)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rows = self.rows()
        self.assertGreater(len(rows), len(first))
        self.assertEqual(self.result()["total"]["requests"], len(rows))
        old = {row["session"] for row in first if row["src"] == "replay"}
        new = {row["session"] for row in rows[len(first):] if row["src"] == "replay"}
        self.assertFalse(old & new, "a resumed run reuses no session number")
        self.assertIn("resumed at", r.stdout)

    def test_429s_are_retried_and_counted_not_failed(self):
        self.fake.capacity = 1
        r = self.run_tool("--mix-concurrency", "0", "--needles-every", "0", target=1500)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        total = self.result()["total"]
        self.assertGreater(total["retries_429"], 0)
        self.assertEqual(total["failures"], 0)

    def test_a_5xx_fails_the_run_and_alerts_once_with_the_details(self):
        hook = Webhook()
        self.fake.down_until = 1e12  # every chat request gets 503
        r = self.run_tool("--hours", str(4 / 3600), target=10**9, webhook=hook)
        self.assertEqual(r.returncode, 0, "a finished run exits 0; result.json says it failed")
        res = self.result()
        self.assertFalse(res["passed"])
        self.assertGreater(res["total"]["classes"]["5xx"], 0)
        firsts = [t for t in hook.texts if "first failure" in t]
        self.assertEqual(len(firsts), 1, hook.texts)
        self.assertIn("5xx 503", firsts[0])
        self.assertTrue(any("FAIL" in t for t in hook.texts))
        for name in os.listdir(self.out):
            with open(os.path.join(self.out, name)) as f:
                self.assertNotIn(hook.url, f.read())

    def test_a_wrong_needle_answer_is_a_failure(self):
        self.fake.wrong_needles = True
        r = self.run_tool("--mix-concurrency", "0")
        self.assertEqual(r.returncode, 0)
        self.assertFalse(self.result()["passed"])
        bad = [row for row in self.rows() if row["src"] == "needles" and row["cls"] == "bad"]
        self.assertTrue(bad)
        self.assertIn("needle missed", bad[0]["err"])

    def test_answers_without_usage_are_counted_not_passed_over(self):
        self.fake.no_usage = True
        r = self.run_tool("--mix-concurrency", "0", "--hours", str(3 / 3600), target=10**9)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        total = self.result()["total"]
        ok = [row["src"] for row in self.rows() if row["cls"] == "ok"]
        self.assertEqual(set(ok), {"replay", "needles"})
        self.assertEqual(total["ok_without_usage"], len(ok))
        self.assertEqual((total["tokens"], total["failures"]), (0, 0))
        self.assertIn("answers without usage", r.stdout)

    def test_a_needle_answer_with_a_long_preamble_passes(self):
        self.fake.needle_preamble = "The secret vault access code mentioned in the text above is, I believe, "
        r = self.run_tool("--mix-concurrency", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        needle_rows = [row for row in self.rows() if row["src"] == "needles"]
        self.assertTrue(needle_rows and all(row["cls"] == "ok" for row in needle_rows), needle_rows[:2])

    def test_a_load_that_crashes_ends_the_run_with_an_error(self):
        with open(self.dataset) as f:
            data = json.load(f)
        data["conversations"] = [[{"not": "a step"}]]
        with open(self.dataset, "w") as f:
            json.dump(data, f)
        r = self.run_tool("--mix-concurrency", "0", "--needles-every", "0", "--hours", str(20 / 3600), target=10**9)
        self.assertNotEqual(r.returncode, 0, "a crashed load must not end as a finished run")
        self.assertFalse(os.path.exists(os.path.join(self.out, "result.json")))

    def test_no_load_at_all_is_refused(self):
        r = self.run_tool("--replay-concurrency", "0", "--mix-concurrency", "0", "--needles-every", "0")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no load", r.stderr)

    def test_a_line_cut_by_a_crash_does_not_spoil_the_next(self):
        self.assertEqual(self.run_tool(target=1500).returncode, 0)
        path = os.path.join(self.out, "requests.jsonl")
        n = len(self.rows())
        with open(path, "a") as f:
            f.write('{"t": 1, "src": "repl')
        self.assertEqual(self.run_tool(target=40000).returncode, 0)
        with open(path) as f:
            lines = f.read().splitlines()
        good = [line for line in lines if line.endswith("}")]
        self.assertGreater(len(good), n)
        self.assertEqual(len(lines) - len(good), 1, "only the cut line is lost")
        for line in good:
            json.loads(line)

    def test_a_restart_after_the_end_sends_nothing(self):
        self.assertEqual(self.run_tool(target=1500).returncode, 0)
        n = len(self.rows())
        r = self.run_tool(target=1500)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.rows()), n)
        self.assertTrue(self.result()["passed"])

    def test_a_tracelab_dataset_is_refused(self):
        with open(self.dataset, "w") as f:
            json.dump({"conversations": [[{"messages": [], "workload": {}, "reset_history": True}]]}, f)
        r = self.run_tool()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("realmix datasets only", r.stderr)



class FinishedRunTest(unittest.TestCase):
    def test_a_finished_run_that_is_started_again_does_not_calibrate_the_needles(self):
        import asyncio
        import types
        from unittest import mock

        import long_run

        run = types.SimpleNamespace(args=types.SimpleNamespace(needle_tokens_per_sentence=0), stopping=True)
        with mock.patch.object(long_run.needles, "calibrate", side_effect=AssertionError("a request was sent")):
            asyncio.run(long_run.needles_worker(run, None))
        self.assertEqual(run.args.needle_tokens_per_sentence, 0)


if __name__ == "__main__":
    unittest.main()
