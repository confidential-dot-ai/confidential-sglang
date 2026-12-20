"""Unit tests for client-error classification in Inkling's multimodal fetch/decode path."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import base64
import errno
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests
import soundfile as sf
from PIL import Image

from sglang.srt.multimodal.inkling.feature_extraction import (
    _decode_audio,
    _load_audio_bytes,
)
from sglang.srt.multimodal.inkling.image_processing import (
    _encode_image_bytes,
    _load_image_bytes,
)
from sglang.srt.multimodal.inkling.image_processing_rust import _pil_decode
from sglang.srt.multimodal.inkling2.image_processing import (
    _load_image_bytes as _load_inkling2_image_bytes,
)
from sglang.srt.multimodal.inkling2.processor import build_encoder_inputs
from sglang.srt.multimodal.media_io import configure_media_url_security
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.inkling import _resolve_media_item
from sglang.test.test_utils import CustomTestCase


def _session_raising(exc):
    session = MagicMock()
    session.get.side_effect = exc
    return session


class TestResolveMediaItemIsClientError(CustomTestCase):
    """_resolve_media_item() -- empty/unreachable media URL (image or audio)."""

    def test_empty_url_string_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "empty media URL"):
            _resolve_media_item("")

    def test_local_path_follows_local_media_policy(self):
        configure_media_url_security([], allow_local_files=False)
        self.addCleanup(configure_media_url_security, [], max_file_size_mb=64)
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            for load in (_load_image_bytes, _load_audio_bytes):
                with (
                    self.subTest(load=load.__name__),
                    self.assertRaisesRegex(ValueError, "not allowed"),
                ):
                    load(_resolve_media_item(f.name))

    def test_unfetchable_url_every_request_exception(self):
        # download_remote_media() fetches through get_mm_http_session(); HTTPError,
        # ConnectionError and Timeout all subclass RequestException.
        # A literal public IP keeps the URL past host validation (no DNS
        # lookup) so the mocked fetch failure is what gets reclassified.
        for exc in (
            requests.exceptions.HTTPError("404 from media host"),
            requests.exceptions.ConnectionError("dns failure"),
            requests.exceptions.Timeout("read timed out"),
        ):
            with self.subTest(exc=type(exc).__name__):
                with patch(
                    "sglang.srt.multimodal.media_io.get_mm_http_session",
                    return_value=_session_raising(exc),
                ):
                    with self.assertRaises(ValueError) as ctx:
                        _resolve_media_item({"url": "https://93.184.216.34/clip.png"})
                    # the raw RequestException must not leak past the boundary
                    self.assertNotIsInstance(
                        ctx.exception, requests.exceptions.RequestException
                    )
                    self.assertIsInstance(ctx.exception.__cause__, type(exc))

    def test_long_url_error_message_is_truncated(self):
        # A "data:" URL's base64 payload (or a pathologically long http(s) URL)
        # can be megabytes; the error message (logged, and echoed in the 400
        # response) must stay bounded. Route through http(s) + a mocked fetch
        # failure so this doesn't depend on the payload happening to be valid
        # base64 (a long run of "A"s decodes cleanly and wouldn't raise).
        huge_url = "https://media.host/" + ("a" * 1_000_000)
        with patch(
            "sglang.srt.multimodal.media_io.get_mm_http_session",
            return_value=_session_raising(requests.exceptions.ConnectionError("x")),
        ):
            with self.assertRaises(ValueError) as ctx:
                _resolve_media_item({"url": huge_url})
        self.assertLess(len(str(ctx.exception)), 200)


class TestEncodeImageBytesIsClientError(CustomTestCase):
    """_encode_image_bytes() (image_processing.py) -- plain-Python image decode path."""

    def _encode(self, image_bytes: bytes):
        return _encode_image_bytes(
            image_bytes,
            patch_size=14,
            rescale_image_frac=None,
            rescale_image_max_upscaled_long_edge=None,
        )

    def test_undecodable_image_bytes_raises_value_error(self):
        # PIL raises UnidentifiedImageError, an OSError -- not a ValueError --
        # for bytes it cannot identify as any supported image format.
        with self.assertRaises(ValueError) as ctx:
            self._encode(b"definitely not an image")
        self.assertIn("Could not decode image", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, OSError)


class TestPilDecodeIsClientError(CustomTestCase):
    """_pil_decode() (image_processing_rust.py) -- the default image decode path."""

    def test_undecodable_image_bytes_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            _pil_decode(b"definitely not an image")
        self.assertIn("Could not decode image", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, OSError)


class TestLoadImageBytesIsClientError(CustomTestCase):
    """_load_image_bytes() (image_processing.py) -- shared by both image decode paths."""

    def test_missing_local_path_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            _load_image_bytes("/nonexistent/path/that/does/not/exist.png")
        self.assertIn("Could not read media from path", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, OSError)

    def test_server_os_error_is_not_reclassified_as_client_error(self):
        with (
            patch(
                "builtins.open",
                side_effect=OSError(errno.EMFILE, "too many open files"),
            ),
            self.assertRaises(OSError) as ctx,
        ):
            _load_image_bytes("/any/image.png")
        self.assertEqual(ctx.exception.errno, errno.EMFILE)


class TestLoadAudioBytesIsClientError(CustomTestCase):
    """_load_audio_bytes() (feature_extraction.py) -- same gap as the image loader
    above, for the audio modality."""

    def test_missing_local_path_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            _load_audio_bytes("/nonexistent/path/that/does/not/exist.wav")
        self.assertIn("Could not read media from path", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, OSError)

    def test_server_os_error_is_not_reclassified_as_client_error(self):
        with (
            patch(
                "builtins.open",
                side_effect=OSError(errno.EMFILE, "too many open files"),
            ),
            self.assertRaises(OSError) as ctx,
        ):
            _load_audio_bytes("/any/audio.wav")
        self.assertEqual(ctx.exception.errno, errno.EMFILE)


class TestDecodeAudioIsClientError(CustomTestCase):
    """_decode_audio() (feature_extraction.py) -- undecodable audio bytes.
    soundfile raises LibsndfileError, a RuntimeError subclass, so it must be
    explicitly caught and reclassified."""

    def test_undecodable_audio_bytes_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            _decode_audio(b"definitely not audio", sample_rate=16000)
        self.assertIn("Could not decode audio", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, sf.LibsndfileError)


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (41, 39), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def _data_uri() -> str:
    return "data:image/png;base64," + base64.b64encode(_png()).decode()


class TestInkling2MediaPolicy(CustomTestCase):
    """Inkling2 request images obey the server media URL and local-file policy."""

    def setUp(self):
        self.addCleanup(configure_media_url_security, [], max_file_size_mb=64)
        self.image = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        self.image.write(_png())
        self.image.close()
        self.addCleanup(os.unlink, self.image.name)

    def _local_forms(self):
        path = self.image.name
        return {"path": path, "file URI": "file://" + path, "PathLike": Path(path)}

    def test_local_files_are_refused_when_the_server_disallows_them(self):
        configure_media_url_security([], allow_local_files=False)
        for name, image in self._local_forms().items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "not allowed"):
                _load_inkling2_image_bytes(image)

    def test_local_files_outside_the_allowlist_are_refused(self):
        with tempfile.TemporaryDirectory() as allowed:
            configure_media_url_security([], allowed_local_media_paths=[allowed])
            for name, image in self._local_forms().items():
                with (
                    self.subTest(name),
                    self.assertRaisesRegex(ValueError, "not within allowed paths"),
                ):
                    _load_inkling2_image_bytes(image)

    def test_allowlisted_local_files_still_load(self):
        configure_media_url_security(
            [], allowed_local_media_paths=[os.path.dirname(self.image.name)]
        )
        for name, image in self._local_forms().items():
            with self.subTest(name):
                self.assertEqual(_load_inkling2_image_bytes(image), _png())

    def test_private_and_loopback_urls_are_refused_before_any_fetch(self):
        configure_media_url_security([])
        # Every remote media fetch goes through this session's get().
        session = MagicMock()
        with patch(
            "sglang.srt.multimodal.media_io.get_mm_http_session",
            return_value=session,
        ):
            for url in (
                "http://127.0.0.1/a.png",
                "http://169.254.169.254/latest/meta-data/",
                "https://[::1]/a.png",
                "http://10.0.0.1/a.png",
            ):
                with (
                    self.subTest(url),
                    self.assertRaisesRegex(ValueError, "non-public"),
                ):
                    _load_inkling2_image_bytes(url)
        session.get.assert_not_called()

    def test_inline_images_are_unchanged(self):
        configure_media_url_security([], allow_local_files=False)
        self.assertEqual(_load_inkling2_image_bytes(_data_uri()), _png())
        self.assertEqual(_load_inkling2_image_bytes(_png()), _png())
        with self.assertRaisesRegex(ValueError, "base64 data URI"):
            _load_inkling2_image_bytes("data:image/png,abc")
        with self.assertRaisesRegex(ValueError, "Unsupported image URL scheme"):
            _load_inkling2_image_bytes("ftp://example.com/a.png")

    def test_encoder_inputs_follow_the_same_policy(self):
        configure_media_url_security([], allow_local_files=False)
        with self.assertRaisesRegex(ValueError, "non-public"):
            build_encoder_inputs(["http://127.0.0.1/a.png"], Modality.IMAGE)
        with self.assertRaisesRegex(ValueError, "not allowed"):
            build_encoder_inputs([{"url": self.image.name}], Modality.IMAGE)
        encoded = build_encoder_inputs([{"url": _data_uri()}], Modality.IMAGE)
        self.assertEqual(len(encoded.mm_items), 1)


if __name__ == "__main__":
    unittest.main()
