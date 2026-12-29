"""PD prompt ids shared between a pair's prefill and decode (pd_shared_prompt_ids)."""

import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.entrypoints.openai import pd_shared_prompt_ids as shared
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ROOM = 12345


def _request(content="hi", **fields):
    return ChatCompletionRequest(
        messages=[{"role": "user", "content": content}],
        bootstrap_room=ROOM,
        bootstrap_host="127.0.0.1",
        bootstrap_port=8998,
        **fields,
    )


class _SharedDirTestCase(CustomTestCase):
    def setUp(self):
        base = tempfile.mkdtemp()
        self.addCleanup(lambda: os.system(f"rm -rf {base}"))
        self.dir = os.path.join(base, "ids")
        for env, value in (
            (envs.SGLANG_OPT_PD_SHARED_PROMPT_IDS, True),
            (envs.SGLANG_PD_SHARED_PROMPT_IDS_DIR, self.dir),
        ):
            ctx = env.override(value)
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)
        shared._dir_checked = None
        self.addCleanup(setattr, shared, "_dir_checked", None)
        self.counts = []
        counter = patch.object(
            shared, "_count", lambda role, result: self.counts.append((role, result))
        )
        counter.start()
        self.addCleanup(counter.stop)


class TestRequestKey(CustomTestCase):
    def test_routing_fields_do_not_change_the_key(self):
        prefill = _request()
        decode = _request(disagg_prefill_dp_rank=1, routed_dp_rank=0)
        self.assertEqual(shared.request_key(prefill), shared.request_key(decode))

    def test_encode_inputs_change_the_key(self):
        self.assertNotEqual(
            shared.request_key(_request("hi")), shared.request_key(_request("ho"))
        )
        self.assertNotEqual(
            shared.request_key(_request()),
            shared.request_key(_request(reasoning_effort="high")),
        )

    def test_text_only(self):
        self.assertTrue(shared.is_text_only([{"role": "user", "content": "x"}]))
        self.assertTrue(
            shared.is_text_only(
                [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
            )
        )
        image = {"type": "image_url", "image_url": {"url": "https://a/b.png"}}
        self.assertFalse(
            shared.is_text_only([{"role": "user", "content": [image]}])
        )


class TestPublishAndRace(_SharedDirTestCase):
    def test_decode_takes_prefill_ids_and_deletes_the_file(self):
        key = shared.request_key(_request())
        shared.publish(ROOM, key, [7, 8, 9])
        self.assertEqual(oct(os.stat(self.dir).st_mode & 0o777), "0o700")
        path = shared._path(self.dir, ROOM)
        self.assertEqual(oct(os.stat(path).st_mode & 0o777), "0o600")
        release = threading.Event()

        def slow_encode():
            release.wait(5)
            return [1]

        self.assertEqual(shared.race(ROOM, key, slow_encode), [7, 8, 9])
        release.set()
        self.assertFalse(os.path.exists(path))
        self.assertEqual(
            self.counts, [("prefill", "published"), ("decode", "hit")]
        )

    def test_ids_that_arrive_during_the_encode_win(self):
        key = shared.request_key(_request())
        release = threading.Event()

        def slow_encode():
            release.wait(5)
            return [1]

        timer = threading.Timer(0.05, shared.publish, (ROOM, key, list(range(70000))))
        timer.start()
        try:
            self.assertEqual(shared.race(ROOM, key, slow_encode), list(range(70000)))
        finally:
            release.set()
            timer.join()

    def test_decode_own_encode_wins_without_a_file(self):
        self.assertEqual(shared.race(ROOM, b"k" * 32, lambda: [4, 5]), [4, 5])
        self.assertEqual(self.counts, [("decode", "own")])

    def test_another_requests_ids_are_not_taken(self):
        shared.publish(ROOM, b"a" * 32, [7])
        release = threading.Event()

        def encode():
            release.wait(0.2)
            return [1, 2]

        self.assertEqual(shared.race(ROOM, b"b" * 32, encode), [1, 2])
        self.assertFalse(os.path.exists(shared._path(self.dir, ROOM)))
        self.assertIn(("decode", "mismatch"), self.counts)

    def test_encode_errors_reach_the_caller(self):
        def encode():
            raise ValueError("bad request")

        with self.assertRaisesRegex(ValueError, "bad request"):
            shared.race(ROOM, b"k" * 32, encode)

    def test_unread_files_are_swept_after_the_ttl(self):
        shared.publish(ROOM, b"a" * 32, [1])
        path = shared._path(self.dir, ROOM)
        old = time.time() - 3600
        os.utime(path, (old, old))
        shared._last_sweep = 0.0
        shared._sweep(self.dir)
        self.assertFalse(os.path.exists(path))

    def test_a_directory_others_can_read_turns_it_off(self):
        os.makedirs(self.dir, mode=0o755)
        os.chmod(self.dir, 0o755)
        shared.publish(ROOM, b"a" * 32, [1])
        self.assertEqual(os.listdir(self.dir), [])
        self.assertEqual(shared.race(ROOM, b"a" * 32, lambda: [3]), [3])
        self.assertEqual(self.counts, [("decode", "skipped")])


class TestAdapterSharing(_SharedDirTestCase):
    """encode_messages through the real adapter class, with a stub encoder."""

    def _adapter(self, ids):
        from sglang.srt.entrypoints.openai.serving_deepseek_recipe import (
            DeepSeekRecipeChatEncodingAdapter,
        )

        adapter = DeepSeekRecipeChatEncodingAdapter.__new__(
            DeepSeekRecipeChatEncodingAdapter
        )
        adapter.calls = 0

        def encode(body, **kwargs):
            adapter.calls += 1
            return list(ids)

        adapter._encode = encode
        return adapter

    def _encode(self, adapter, mode, request):
        from sglang.srt.entrypoints.openai import serving_deepseek_recipe

        with patch.object(
            serving_deepseek_recipe,
            "get_disagg",
            lambda: SimpleNamespace(disaggregation_mode=mode),
        ):
            return adapter.encode_messages(
                messages=[], request=request, tools=None, thinking=False, image_data=[]
            )

    def test_prefill_publishes_and_decode_takes(self):
        prefill = self._adapter([10, 11, 12])
        self.assertEqual(self._encode(prefill, "prefill", _request()), [10, 11, 12])
        decode = self._adapter([99])
        decode_request = _request(disagg_prefill_dp_rank=0)
        self.assertEqual(self._encode(decode, "decode", decode_request), [10, 11, 12])
        self.assertIn(("decode", "hit"), self.counts)

    def test_off_by_default_and_without_a_room(self):
        with envs.SGLANG_OPT_PD_SHARED_PROMPT_IDS.override(False):
            self.assertEqual(
                self._encode(self._adapter([1]), "prefill", _request()), [1]
            )
        self.assertEqual(os.path.exists(self.dir) and os.listdir(self.dir), False)
        request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
        self.assertEqual(self._encode(self._adapter([2]), "prefill", request), [2])
        self.assertEqual(self.counts, [])

    def test_image_requests_are_not_shared(self):
        image = {"type": "image_url", "image_url": {"url": "https://a/b.png"}}
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": [image]}], bootstrap_room=ROOM
        )
        self.assertEqual(self._encode(self._adapter([5]), "prefill", request), [5])
        self.assertEqual(self.counts, [])


if __name__ == "__main__":
    unittest.main()
