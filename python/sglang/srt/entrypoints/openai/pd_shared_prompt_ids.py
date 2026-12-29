"""confidential-sglang: tokenize a PD request once per pair.

The router sends the same chat request to a pair's prefill and decode servers,
and before this both rendered and encoded the whole prompt. With
SGLANG_OPT_PD_SHARED_PROMPT_IDS on both roles, the prefill server publishes the
prompt ids it encoded under the request's bootstrap room, in a directory of the
pair's own tmpfs (prefill and decode run in one container). The decode server
starts its own encode and also watches for that file; whichever is first wins,
so decode is never slower than encoding alone, and while its tokenizer is busy
streaming it takes the ids prefill already has.

A file holds the SHA-256 of the request's encode inputs (the request without
its PD routing fields), so ids are only taken for an identical request. The
reader deletes the file; files nobody read (decode won, or never came) are
swept after SGLANG_PD_SHARED_PROMPT_IDS_TTL_S. Text-only requests only: an
image's data comes from the encode itself.
"""

from __future__ import annotations

import hashlib
import logging
import os
import stat
import tempfile
import threading
import time
from array import array
from typing import Callable, List, Optional

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_MAGIC = b"PDIDS1"
_KEY_BYTES = 32
_POLL_S = 0.002
_SWEEP_EVERY_S = 10.0

_lock = threading.Lock()
_last_sweep = 0.0
_dir_checked: Optional[str] = None
_counter = None


def enabled() -> bool:
    return envs.SGLANG_OPT_PD_SHARED_PROMPT_IDS.get()


def request_key(request) -> bytes:
    """SHA-256 of what the encode reads: the request without the PD routing
    fields the router adds per leg."""
    from sglang.srt.entrypoints.openai.protocol import PDRoutingFields

    payload = request.model_dump_json(exclude=set(PDRoutingFields.model_fields))
    return hashlib.sha256(payload.encode()).digest()


def is_text_only(messages) -> bool:
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            not isinstance(part, dict) or part.get("type") != "text"
            for part in content
        ):
            return False
    return True


def _count(role: str, result: str) -> None:
    global _counter
    try:
        if _counter is None:
            from prometheus_client import Counter

            _counter = Counter(
                name="sglang:pd_shared_prompt_ids_total",
                documentation="PD prompt ids shared between a pair's prefill and "
                "decode: published (prefill), hit (decode took prefill's ids), own "
                "(decode's encode finished first), mismatch, skipped",
                labelnames=["role", "result"],
            )
        _counter.labels(role=role, result=result).inc()
    except Exception:  # metrics never fail a request
        logger.debug("pd shared prompt ids metric failed", exc_info=True)


def _directory() -> Optional[str]:
    """The private directory, created 0700; None (feature off) when it exists
    but is not this user's own private directory."""
    global _dir_checked
    path = envs.SGLANG_PD_SHARED_PROMPT_IDS_DIR.get()
    if _dir_checked == path:
        return path
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
        st = os.lstat(path)
    except OSError:
        logger.warning("PD shared prompt ids: cannot create %s", path, exc_info=True)
        return None
    if (
        not stat.S_ISDIR(st.st_mode)
        or st.st_uid != os.geteuid()
        or st.st_mode & 0o077
    ):
        logger.warning(
            "PD shared prompt ids: %s is not a private directory of this user; off",
            path,
        )
        return None
    _dir_checked = path
    return path


def _path(directory: str, room: int) -> str:
    return os.path.join(directory, f"{int(room)}.ids")


def _sweep(directory: str) -> None:
    global _last_sweep
    now = time.time()
    with _lock:
        if now - _last_sweep < _SWEEP_EVERY_S:
            return
        _last_sweep = now
    ttl = envs.SGLANG_PD_SHARED_PROMPT_IDS_TTL_S.get()
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                try:
                    if now - entry.stat(follow_symlinks=False).st_mtime > ttl:
                        os.unlink(entry.path)
                except FileNotFoundError:
                    pass
    except OSError:
        logger.debug("pd shared prompt ids sweep failed", exc_info=True)


def publish(room, key: bytes, ids: List[int]) -> None:
    """Prefill: make ``ids`` available to this request's decode."""
    directory = _directory()
    if directory is None or not isinstance(room, int):
        return
    data = array("i", ids)
    try:
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(_MAGIC + key)
                data.tofile(f)
            os.replace(tmp, _path(directory, room))
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
    except OSError:
        logger.warning("PD shared prompt ids: publish failed", exc_info=True)
        return
    _count("prefill", "published")
    _sweep(directory)


def _take(path: str, key: bytes) -> Optional[List[int]]:
    """The ids in ``path`` for ``key``, deleting the file; None when absent.
    Raises ValueError when the file is for another request."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        return None
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    head = len(_MAGIC) + _KEY_BYTES
    if raw[: len(_MAGIC)] != _MAGIC or raw[len(_MAGIC) : head] != key:
        raise ValueError("shared prompt ids are for another request")
    if (len(raw) - head) % 4:
        raise ValueError("truncated shared prompt ids")
    ids = array("i")
    ids.frombytes(raw[head:])
    return ids.tolist()


def race(room, key: bytes, encode: Callable[[], List[int]]) -> List[int]:
    """Decode: run ``encode`` and return its ids, or prefill's ids for the same
    request if they come first."""
    directory = _directory()
    if directory is None or not isinstance(room, int):
        _count("decode", "skipped")
        return encode()
    path = _path(directory, room)
    done = threading.Event()
    box = {}

    def run():
        try:
            box["ids"] = encode()
        except BaseException as e:  # re-raised in the caller
            box["error"] = e
        finally:
            done.set()

    threading.Thread(target=run, name="pd-own-encode", daemon=True).start()
    try:
        while True:
            try:
                ids = _take(path, key)
            except ValueError:
                _count("decode", "mismatch")
                logger.warning("PD shared prompt ids: room %s mismatch; own encode", room)
                break
            if ids is not None:
                _count("decode", "hit")
                return ids
            if done.wait(_POLL_S):
                _count("decode", "own")
                break
    finally:
        _sweep(directory)
    done.wait()
    if "error" in box:
        raise box["error"]
    return box["ids"]
