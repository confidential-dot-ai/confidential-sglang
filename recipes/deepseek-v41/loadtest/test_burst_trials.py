import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import burst_trials
from test_cluster_stress import FakeGateway, start, tool, web
from test_long_run import realmix


def fake_run(failures_by_trial, stopped="token target reached", write=True, unfinished=0, requests=3, seconds=58.0):
    """Stands in for long_run.py: writes the result and the request log of each trial."""
    calls = []

    def run(command, stdout=None, stderr=None):
        calls.append(command)
        out = Path(command[command.index("--out-dir") + 1])
        index = int(out.name[1:])
        failures = failures_by_trial.get(index, 0)
        if write:
            out.mkdir(parents=True)
            rows = [{"t": 100.0 + i, "src": "replay", "kind": "realmix", "cls": "ok", "status": 200, "latency": 1.0} for i in range(requests)]
            rows += [{"t": 110.0, "src": "mix", "kind": "chat", "cls": "429", "status": 429, "latency": 0.1}]
            rows += [{"t": 107.0, "src": "replay", "kind": "realmix", "cls": "5xx", "status": 502, "latency": 6.6,
                      "retries_429": 2, "err": "backend unavailable\n"} for _ in range(failures)]
            (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"t": 111.0, "src": "repl')
            (out / "result.json").write_text(json.dumps({"stopped": stopped, "passed": False, "unfinished": unfinished, "seconds_to_stop": seconds, "total": {
                "requests": len(rows) if requests else 0, "tokens": 20_000_000, "failures": failures, "classes": {"ok": 3, "429": 1, "5xx": failures}}}))
        return SimpleNamespace(returncode=1 if failures else 0)
    run.calls = calls
    return run


class BurstTrialsTest(unittest.TestCase):
    def go(self, run, *extra):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "burst"
            text = io.StringIO()
            with redirect_stdout(text):
                code = burst_trials.main(["data.json", "--url", "https://x", "--trials", "3", "--out-dir", str(out), *extra],
                                         run=run, sleep=lambda s: None, now=lambda: 0)
            return code, json.loads((out / "burst.json").read_text()), text.getvalue()

    def test_every_trial_clean_passes(self):
        run = fake_run({})
        code, summary, text = self.go(run)
        self.assertEqual((code, summary["passed"], summary["failed_trials"]), (0, True, []))
        self.assertIn("PASS: 3 of 3 trials had no failure", text)
        self.assertEqual([t["final_429"] for t in summary["trials"]], [1, 1, 1])   # a 429 is counted, not a failure

    def test_one_failed_trial_fails_the_test_and_names_its_requests(self):
        code, summary, text = self.go(fake_run({2: 1}))
        self.assertEqual((code, summary["passed"], summary["failed_trials"]), (1, False, [2]))
        self.assertEqual(summary["trials"][1]["failed"][0]["status"], 502)
        self.assertIn("after 2 retried 429s: backend unavailable", text)

    def test_a_trial_that_met_its_time_limit_has_not_passed(self):
        code, summary, _ = self.go(fake_run({}, stopped="0.16666666666666666 h passed"))
        self.assertEqual((code, summary["failed_trials"]), (1, [1, 2, 3]))

    def test_a_request_left_without_an_answer_fails_the_trial(self):
        code, summary, text = self.go(fake_run({}, unfinished=1))
        self.assertEqual((code, summary["failed_trials"]), (1, [1, 2, 3]))
        self.assertIn("unanswered 1", text)

    def test_a_trial_that_sent_nothing_has_not_passed(self):
        code, summary, _ = self.go(fake_run({}, requests=0))
        self.assertEqual(code, 1)

    def test_a_trial_that_reached_its_target_after_its_limit_has_not_passed(self):
        self.assertEqual(self.go(fake_run({}, seconds=600.0), "--minutes", "10")[0], 0)
        code, summary, _ = self.go(fake_run({}, seconds=610.0), "--minutes", "10")   # inside the limit plus the drain
        self.assertEqual((code, summary["failed_trials"]), (1, [1, 2, 3]))

    def test_no_trials_or_no_tokens_is_an_error(self):
        for extra in (["--trials", "0"], ["--token-target", "0"], ["--minutes", "inf"], ["--minutes", "nan"]):
            with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                with __import__("contextlib").redirect_stderr(io.StringIO()):
                    burst_trials.main(["data.json", "--out-dir", str(Path(d) / "b"), *extra], run=fake_run({}), sleep=lambda s: None)

    def test_each_trial_starts_from_no_log_with_no_alert_and_no_needles(self):
        run = fake_run({})
        self.go(run, "--api-key-env", "MY_KEY", "--replay-concurrency", "116")
        first = run.calls[0]
        self.assertEqual(first[first.index("--alert-webhook-env") + 1], burst_trials.NO_ALERT)
        self.assertEqual(first[first.index("--needles-every") + 1], "0")
        self.assertEqual(first[first.index("--api-key-env") + 1], "MY_KEY")   # unknown arguments go to long_run.py
        names = [c[c.index("--name") + 1] for c in run.calls]
        self.assertEqual(len(set(names)), 3)   # a new name is a new salt: no trial repeats another's prompts

    def test_a_trial_without_a_result_stops_the_test(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as stop:
                burst_trials.main(["data.json", "--out-dir", str(Path(d) / "b")], run=fake_run({}, write=False), sleep=lambda s: None)
        self.assertIn("wrote no result", str(stop.exception))

    def test_a_used_out_dir_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "old").write_text("x")
            with self.assertRaises(SystemExit):
                burst_trials.main(["data.json", "--out-dir", d], run=fake_run({}), sleep=lambda s: None)


@unittest.skipIf(web is None, "aiohttp is not installed")
class BurstTrialsEndToEndTest(unittest.TestCase):
    """The real long_run.py under burst_trials.py, against the fake gateway."""

    @classmethod
    def setUpClass(cls):
        cls.fake = start(FakeGateway())
        cls.url = f"http://127.0.0.1:{cls.fake.port}"

    def setUp(self):
        self.fake.capacity, self.fake.wrong_needles, self.fake.down_until = 1000, False, 0.0
        self.fake.over_capacity_status = 429
        self.tmp = tempfile.mkdtemp()
        self.dataset = os.path.join(self.tmp, "realmix.json")
        with open(self.dataset, "w") as f:
            json.dump(realmix(), f)
        self.out = os.path.join(self.tmp, "burst")

    def trials(self, *extra):
        r = tool("burst_trials.py", self.dataset, "--url", self.url, "--out-dir", self.out, "--trials", "2",
                 "--pause", "0", "--token-target", "3000", "--drain-seconds", "10", "--replay-concurrency", "2",
                 "--mix-concurrency", "1", "--max-prompt-tokens", "6000", "--report-every", "1", *extra, timeout=120)
        with open(os.path.join(self.out, "burst.json")) as f:
            return r, json.load(f)

    def test_two_clean_trials_pass(self):
        r, summary = self.trials()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(summary["passed"])
        for trial in summary["trials"]:
            self.assertGreater(trial["requests"], 0)
            self.assertEqual((trial["failures"], trial["unfinished"], trial["stopped"]), (0, 0, "token target reached"))
            self.assertGreater(trial["seconds_to_stop"], 0)
        self.assertTrue(os.path.exists(os.path.join(self.out, "t2", "requests.jsonl")))

    def test_a_deployment_that_answers_503_fails_every_trial(self):
        self.fake.down_until = 1e12
        r, summary = self.trials("--minutes", str(3 / 60))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(summary["failed_trials"], [1, 2])
        self.assertEqual(summary["trials"][0]["failed"][0]["status"], 503)
        self.assertIn("FAIL: 0 of 2 trials had no failure", r.stdout)


if __name__ == "__main__":
    unittest.main()
