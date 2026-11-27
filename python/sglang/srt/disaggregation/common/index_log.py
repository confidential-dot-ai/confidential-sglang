"""Recent KV index exchange events per bootstrap room.

Decode records each index message it sends, prefill each one it receives. A
room that fails in bootstrap logs its lines, so a lost message shows whether
decode sent it, to which endpoint, and whether prefill got it.
"""

import logging
import threading
from collections import OrderedDict
from datetime import datetime
from typing import List

logger = logging.getLogger(__name__)

# Rooms kept: at ~100 bytes a line, a few hundred KB per manager.
DEFAULT_ROOMS = 4096
# Lines kept per room: one per prefill or decode rank the room talks to.
LINES_PER_ROOM = 16


class IndexExchangeLog:
    """Bounded per-room event lines. With ``verbose`` every line is also logged
    at INFO (SGLANG_DISAGGREGATION_LOG_KV_INDICES=1)."""

    def __init__(self, *, rooms: int = DEFAULT_ROOMS, verbose: bool = False):
        self._lock = threading.Lock()
        self._rooms: "OrderedDict[int, List[str]]" = OrderedDict()
        self._max_rooms = rooms
        self._verbose = verbose

    def note(self, room: int, event: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S.%f')[:-3]} {event}"
        with self._lock:
            lines = self._rooms.get(room)
            if lines is None:
                lines = self._rooms[room] = []
                if len(self._rooms) > self._max_rooms:
                    self._rooms.popitem(last=False)
            if len(lines) < LINES_PER_ROOM:
                lines.append(line)
        if self._verbose:
            logger.info("KV indices, room %s: %s", room, event)

    def describe(self, room: int) -> str:
        with self._lock:
            lines = list(self._rooms.get(room, ()))
        return "; ".join(lines) if lines else "no index message recorded"
