"""Highest response ratio next."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Optional, Set

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_policies.rankers.base import (
    BaseRanker,
    QueueMatch,
    prefill_work,
)
from sglang.srt.utils.common import ceil_div

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class HrrnRanker(BaseRanker):
    match_plan = QueueMatch()
    falls_back_to_fcfs = True
    shares_chunk_in_queue_order = True

    @staticmethod
    def _uncached_len(r: Req) -> int:
        """Number of tokens that must actually be prefilled for this req
        (all cache levels, device and host via hicache, counted as cached)."""
        return max(0, len(r.origin_input_ids) - r.num_matched_prefix_tokens)

    def chunk_share_rule(
        self,
        tree_cache: BasePrefixCache,
        chunked_req: Req,
        remaining: int,
        budget: int,
        min_tokens: int,
        page_size: int,
        *,
        processed_tokens: int = 0,
        now: Optional[float] = None,
    ) -> Optional[tuple[int, Callable[[Req], bool]]]:
        """Waiters with less prefill work than the chunk's rest share its pass.
        The chunk keeps ``min_tokens``, or SGLANG_HRRN_CHUNK_MIN_SHARE of the
        budget, so a long prompt still progresses under a stream of short ones."""
        floor = min_tokens
        if not floor:
            share = envs.SGLANG_HRRN_CHUNK_MIN_SHARE.get()
            floor = budget if share >= 1 else int(budget * share)
        keep = max(page_size, ceil_div(floor, page_size) * page_size)
        return keep, lambda req: prefill_work(tree_cache, req) < remaining

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        """Token-based aging: ratio = 1 + (processed_tokens - arrival_processed_tokens)
        / uncached, which equals classic HRRN's 1 + wait_sec / est_prefill_time
        when throughput is constant.

        ``processed_tokens`` is the scheduler's running count of prefilled tokens,
        snapshotted into ``arrival_processed_tokens`` when a request enters the
        waiting queue. A queue without prefill work omits it and gets rid order.

        ``SGLANG_HRRN_SIZE_EXPONENT`` raises ``uncached`` to a power: 1.0 is the
        ratio above, larger values favor short prefills more strongly.
        """
        exponent = envs.SGLANG_HRRN_SIZE_EXPONENT.get()

        def _key(r: Req):
            rid = r.rid
            if rid in temporary_deprioritized:
                return (float("inf"), rid)
            uncached = HrrnRanker._uncached_len(r)
            if uncached <= 0:
                # No prefill work; drain immediately.
                return (-float("inf"), rid)
            waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
            ratio_delta = waited_tokens / uncached**exponent
            return (-ratio_delta, rid)

        waiting_queue.sort(key=_key)
