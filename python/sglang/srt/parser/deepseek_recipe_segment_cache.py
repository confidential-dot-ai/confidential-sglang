"""Memoized prompt encoding for deepseek-recipe conversations.

A rendered prompt is plain text separated by explicit special tokens
(`RenderedPrompt.special_ranges`), and prompt encoding encodes each plain span on
its own. Multi-turn chat re-renders the whole history every turn, so all spans
but the newest repeat the previous turn's: their ids come from a cache keyed by
the span's text, and only new spans are encoded.

`Tokenizer.encode` uses the added vocabulary while prompt encoding does not, so
a span holding an added-token spelling is not cached: the caller encodes that
prompt the reference way. Each process keeps its own cache, bounded by bytes.
"""

from __future__ import annotations

import hashlib
import re
import threading
from array import array
from collections import OrderedDict
from typing import Any, Optional

# Spans shorter than this are cheap to encode and not worth an entry.
_MIN_CHARS = 512


class SegmentEncodeCache:
    def __init__(self, tokenizer: Any, added_tokens: list[str], max_bytes: int):
        self._tokenizer = tokenizer
        self._max_bytes = max_bytes
        self._bytes = 0
        self._lru: OrderedDict[bytes, array] = OrderedDict()
        self._lock = threading.Lock()
        self._added = frozenset(added_tokens)
        # One pass finds every place an added token could start; each hit is
        # then checked against the tokens of that length.
        starts = sorted({t[:2] for t in added_tokens if t}, key=len, reverse=True)
        self._start = re.compile("|".join(re.escape(s) for s in starts))
        self._lengths = sorted({len(t) for t in added_tokens})

    def _has_added_token(self, text: str) -> bool:
        for m in self._start.finditer(text):
            p = m.start()
            if any(text[p : p + n] in self._added for n in self._lengths):
                return True
        return False

    def _span(self, text: str, ids: list[int]) -> bool:
        if len(text) < _MIN_CHARS:
            if self._has_added_token(text):
                return False
            ids.extend(self._tokenizer.encode(text))
            return True
        key = hashlib.blake2b(text.encode(), digest_size=16).digest()
        with self._lock:
            cached = self._lru.get(key)
            if cached is not None:
                self._lru.move_to_end(key)
        if cached is None:
            if self._has_added_token(text):
                return False
            cached = array("i", self._tokenizer.encode(text))
            self._insert(key, cached)
        ids.extend(cached)
        return True

    def _insert(self, key: bytes, value: array) -> None:
        size = value.itemsize * len(value) + 64
        if size > self._max_bytes:
            return
        with self._lock:
            if key in self._lru:
                return
            self._lru[key] = value
            self._bytes += size
            while self._bytes > self._max_bytes:
                _, old = self._lru.popitem(last=False)
                self._bytes -= old.itemsize * len(old) + 64

    def encode(self, rendered: Any) -> Optional[list[int]]:
        """The prompt ids of `rendered`, or None when the reference encoder must
        handle it (an added-token spelling in plain text, or images)."""
        if rendered.image_sources:
            return None
        prompt, ids, cursor = rendered.prompt, [], 0
        for start, end in rendered.special_ranges:
            if start > cursor and not self._span(prompt[cursor:start], ids):
                return None
            ids.extend(self._tokenizer.encode(prompt[start:end]))
            cursor = end
        if cursor < len(prompt) and not self._span(prompt[cursor:], ids):
            return None
        return ids
