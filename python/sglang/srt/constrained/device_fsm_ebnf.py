# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""xgrammar EBNF -> minimal byte DFA, for the grammars that are regular.

xgrammar normalizes every grammar kind it accepts (EBNF, JSON schema, structural
tags such as strict tool calls) to one EBNF dialect; ``str(xgrammar.Grammar)``
prints it. This module parses that text and builds a byte-level NFA from the
root rule, expanding each rule reference against its continuation:

  - a reference in tail position whose (rule, continuation) is already being
    built links back to it, so right recursion (``s ::= "" | x s``) and
    repetition become loops;
  - a reference to a rule that is still being built under a *different*
    continuation is self-embedding (``a ::= "(" a ")"``) and raises
    ``NotRegularGrammar``: the caller keeps such grammars on the host.

``TagDispatch`` (free text that dispatches on trigger strings, forbids exclude
strings, and is how triggered tags and xml string values are expressed) becomes
an Aho-Corasick automaton over the trigger and exclude bytes. Lookahead
assertions ``(= ...)`` are dropped: the pinned xgrammar's matcher does not
narrow acceptance with them either (pinned by a unit test against xgrammar).

The NFA is determinized over byte classes and minimized (Moore refinement).
Character classes and strings are Unicode code points encoded as UTF-8, like
xgrammar; free text under TagDispatch admits any byte.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import msgspec
import numpy as np


class NotRegularGrammar(ValueError):
    """The grammar has unbounded nesting (not a finite automaton)."""


class GrammarTooLarge(ValueError):
    """The automaton exceeds the configured state bound."""


class UnsupportedGrammar(ValueError):
    """An xgrammar construct this compiler does not translate."""


class ByteDFA(msgspec.Struct, frozen=True):
    """``delta[s, byte_class[b]]`` is the next state after byte b, -1 if none."""

    byte_class: np.ndarray  # [256] int32
    delta: np.ndarray  # [S, C] int32
    start: int
    finals: np.ndarray  # [S] bool

    @property
    def num_states(self) -> int:
        return int(self.delta.shape[0])

    def accepts(self, data: bytes) -> bool:
        s = self.start
        for b in data:
            s = int(self.delta[s, self.byte_class[b]])
            if s < 0:
                return False
        return bool(self.finals[s])


# ---- parse ----------------------------------------------------------------------

_MAX_CODEPOINT = 0x10FFFF
_PUNCT = "()|*+?{},="


def _decode_escape(text: str, i: int) -> Tuple[int, int]:
    """Code point of the escape at ``text[i] == '\\'`` and the index after it."""
    c = text[i + 1]
    simple = {"n": 10, "r": 13, "t": 9, "0": 0, "b": 8, "f": 12, "v": 11, "a": 7}
    if c in simple:
        return simple[c], i + 2
    width = {"x": 2, "u": 4, "U": 8}.get(c)
    if width is not None:
        return int(text[i + 2 : i + 2 + width], 16), i + 2 + width
    return ord(c), i + 2


def _read_string(text: str, i: int) -> Tuple[str, int]:
    out: List[str] = []
    i += 1
    while text[i] != '"':
        if text[i] == "\\":
            cp, i = _decode_escape(text, i)
            out.append(chr(cp))
        else:
            out.append(text[i])
            i += 1
    return "".join(out), i + 1


def _read_class(text: str, i: int) -> Tuple[Tuple, int]:
    i += 1
    negated = text[i] == "^"
    if negated:
        i += 1
    points: List[int] = []
    while text[i] != "]":
        if text[i] == "\\":
            cp, i = _decode_escape(text, i)
        else:
            cp, i = ord(text[i]), i + 1
        points.append(cp)
        if text[i] == "-" and text[i + 1] != "]":
            if text[i + 1] == "\\":
                hi, i = _decode_escape(text, i + 1)
            else:
                hi, i = ord(text[i + 1]), i + 2
            points[-1] = (cp, hi)
    ranges = sorted(p if isinstance(p, tuple) else (p, p) for p in points)
    return ("cls", negated, tuple(ranges)), i + 1


def _tokenize(text: str) -> List[Tuple]:
    toks: List[Tuple] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif text.startswith("::=", i):
            toks.append(("defn",))
            i += 3
        elif text.startswith("(=", i):
            toks.append(("lookahead",))
            i += 2
        elif c == '"':
            s, i = _read_string(text, i)
            toks.append(("str", s))
        elif c == "[":
            cls, i = _read_class(text, i)
            toks.append(cls)
        elif c.isalpha() or c == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            toks.append(("ident", text[i:j]))
            i = j
        elif c.isdigit() or (c == "-" and i + 1 < n and text[i + 1].isdigit()):
            j = i + 1
            while j < n and text[j].isdigit():
                j += 1
            toks.append(("int", int(text[i:j])))
            i = j
        elif c in _PUNCT:
            toks.append((c,))
            i += 1
        else:
            raise UnsupportedGrammar(f"unexpected character {c!r} in EBNF")
    return toks


class _Parser:
    """Recursive descent over xgrammar's printed EBNF. AST nodes are tuples:
    ("str", bytes) ("cls", negated, ranges) ("ref", name) ("seq", items)
    ("alt", items) ("rep", item, lo, hi) with hi -1 unbounded; a rule body is an
    AST, ("dispatch", triggers, loop, excludes) or ("regex", pattern, json)."""

    def __init__(self, text: str):
        self.toks = _tokenize(text)
        self.i = 0

    def _peek(self, k: int = 0) -> Tuple:
        j = self.i + k
        return self.toks[j] if j < len(self.toks) else ("eof",)

    def _take(self, kind: str) -> Tuple:
        tok = self._peek()
        if tok[0] != kind:
            raise UnsupportedGrammar(f"expected {kind}, got {tok} in EBNF")
        self.i += 1
        return tok

    def parse(self) -> Dict[str, Tuple]:
        rules: Dict[str, Tuple] = {}
        while self._peek()[0] != "eof":
            name = self._take("ident")[1]
            self._take("defn")
            rules[name] = self._rule_body()
        return rules

    def _rule_body(self) -> Tuple:
        head, nxt = self._peek(), self._peek(1)
        if head == ("ident", "TagDispatch") and nxt == ("(",):
            return self._dispatch()
        if head == ("ident", "Regex") and nxt == ("(",):
            return self._regex()
        body = self._alt()
        if self._peek()[0] == "lookahead":
            self.i += 1
            self._alt()
            self._take(")")
        return body

    def _starts_atom(self) -> bool:
        tok = self._peek()
        if tok[0] == "ident":
            return self._peek(1)[0] != "defn"
        return tok[0] in ("str", "cls", "(")

    def _alt(self) -> Tuple:
        items = [self._seq()]
        while self._peek()[0] == "|":
            self.i += 1
            items.append(self._seq())
        return items[0] if len(items) == 1 else ("alt", tuple(items))

    def _seq(self) -> Tuple:
        items = []
        while self._starts_atom():
            items.append(self._item())
        if not items:
            raise UnsupportedGrammar(f"empty sequence before {self._peek()}")
        return items[0] if len(items) == 1 else ("seq", tuple(items))

    def _item(self) -> Tuple:
        node = self._atom()
        while True:
            kind = self._peek()[0]
            if kind in ("*", "+", "?"):
                self.i += 1
                lo, hi = {"*": (0, -1), "+": (1, -1), "?": (0, 1)}[kind]
                node = ("rep", node, lo, hi)
            elif kind == "{":
                self.i += 1
                lo = self._take("int")[1]
                self._take(",")
                hi = self._take("int")[1]
                self._take("}")
                node = ("rep", node, lo, hi)
            else:
                return node

    def _atom(self) -> Tuple:
        tok = self._peek()
        self.i += 1
        if tok[0] == "str":
            return ("str", tok[1].encode("utf-8"))
        if tok[0] == "cls":
            return tok
        if tok[0] == "ident":
            return ("ref", tok[1])
        node = self._alt()
        self._take(")")
        return node

    def _value(self):
        tok = self._peek()
        if tok[0] == "(":
            self.i += 1
            items = []
            while self._peek()[0] != ")":
                items.append(self._value())
                if self._peek()[0] == ",":
                    self.i += 1
            self.i += 1
            return tuple(items)
        self.i += 1
        if tok[0] == "ident" and tok[1] in ("true", "false"):
            return tok[1] == "true"
        if tok[0] in ("str", "int", "ident"):
            return tok[1]
        raise UnsupportedGrammar(f"unexpected {tok} in a TagDispatch argument")

    def _call_args(self) -> Tuple[List, Dict]:
        self.i += 2  # name and "("
        positional, kwargs = [], {}
        while self._peek()[0] != ")":
            if self._peek()[0] == "ident" and self._peek(1)[0] == "=":
                key = self._take("ident")[1]
                self.i += 1
                kwargs[key] = self._value()
            else:
                positional.append(self._value())
            if self._peek()[0] == ",":
                self.i += 1
        self.i += 1
        return positional, kwargs

    def _dispatch(self) -> Tuple:
        positional, kwargs = self._call_args()
        unknown = set(kwargs) - {"loop_after_dispatch", "excludes"}
        if unknown:
            raise UnsupportedGrammar(f"TagDispatch options {sorted(unknown)}")
        triggers = []
        for item in positional:
            if not (isinstance(item, tuple) and len(item) == 2):
                raise UnsupportedGrammar(f"TagDispatch trigger {item!r}")
            triggers.append((item[0].encode("utf-8"), item[1]))
        excludes = kwargs.get("excludes", ())
        if isinstance(excludes, str):
            excludes = (excludes,)
        return (
            "dispatch",
            tuple(triggers),
            bool(kwargs.get("loop_after_dispatch", True)),
            tuple(e.encode("utf-8") for e in excludes),
        )

    def _regex(self) -> Tuple:
        positional, kwargs = self._call_args()
        return ("regex", positional[0], bool(kwargs.get("json_string", False)))


def parse_ebnf(text: str) -> Dict[str, Tuple]:
    return _Parser(text).parse()


# ---- code points -> UTF-8 byte ranges ----------------------------------------------


def _complement(ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out, lo = [], 0
    for a, b in sorted(ranges):
        if a > lo:
            out.append((lo, a - 1))
        lo = max(lo, b + 1)
    if lo <= _MAX_CODEPOINT:
        out.append((lo, _MAX_CODEPOINT))
    return out


def _without_surrogates(ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out = []
    for a, b in ranges:
        for lo, hi in ((a, min(b, 0xD7FF)), (max(a, 0xE000), b)):
            if lo <= hi:
                out.append((lo, hi))
    return out


def _utf8_sequences(lo: int, hi: int, out: List[List[Tuple[int, int]]]) -> None:
    """Split [lo, hi] into runs whose UTF-8 encodings are byte-range products
    (RE2's construction)."""
    if lo > hi:
        return
    for m in (0x7F, 0x7FF, 0xFFFF):
        if lo <= m < hi:
            _utf8_sequences(lo, m, out)
            _utf8_sequences(m + 1, hi, out)
            return
    if hi <= 0x7F:
        out.append([(lo, hi)])
        return
    for i in (1, 2, 3):
        m = (1 << (6 * i)) - 1
        if (lo & ~m) != (hi & ~m):
            if lo & m:
                _utf8_sequences(lo, lo | m, out)
                _utf8_sequences((lo | m) + 1, hi, out)
                return
            if (hi & m) != m:
                _utf8_sequences(lo, (hi & ~m) - 1, out)
                _utf8_sequences(hi & ~m, hi, out)
                return
    out.append(list(zip(chr(lo).encode("utf-8"), chr(hi).encode("utf-8"))))


def class_byte_sequences(
    negated: bool, ranges: Sequence[Tuple[int, int]]
) -> List[List[Tuple[int, int]]]:
    ranges = _complement(ranges) if negated else list(ranges)
    out: List[List[Tuple[int, int]]] = []
    for lo, hi in _without_surrogates(ranges):
        _utf8_sequences(lo, min(hi, _MAX_CODEPOINT), out)
    return out


# ---- NFA ------------------------------------------------------------------------------


class _Nfa:
    def __init__(self, max_states: int):
        self.eps: List[List[int]] = []
        self.edges: List[List[Tuple[int, int, int]]] = []
        self.max_states = max_states

    def new(self) -> int:
        if len(self.eps) >= self.max_states:
            raise GrammarTooLarge(f"NFA exceeds {self.max_states} states")
        self.eps.append([])
        self.edges.append([])
        return len(self.eps) - 1

    def chain(self, byte_ranges: Sequence[Tuple[int, int]], cont: int) -> int:
        s = cont
        for lo, hi in reversed(byte_ranges):
            n = self.new()
            self.edges[n].append((lo, hi, s))
            s = n
        return s


class _AhoCorasick:
    """Dense goto over bytes for a word set; ``hits[node]`` = words ending there
    (including through suffix links)."""

    def __init__(self, words: Sequence[bytes]):
        self.children: List[Dict[int, int]] = [{}]
        self.hits: List[List[bytes]] = [[]]
        for w in words:
            node = 0
            for b in w:
                nxt = self.children[node].get(b)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][b] = nxt
                    self.children.append({})
                    self.hits.append([])
                node = nxt
            self.hits[node].append(w)
        n = len(self.children)
        self.goto = [[0] * 256 for _ in range(n)]
        fail = [0] * n
        queue = deque()
        for b in range(256):
            child = self.children[0].get(b)
            if child is not None:
                self.goto[0][b] = child
                queue.append(child)
        while queue:
            node = queue.popleft()
            self.hits[node] = self.hits[node] + self.hits[fail[node]]
            for b in range(256):
                child = self.children[node].get(b)
                if child is None:
                    self.goto[node][b] = self.goto[fail[node]][b]
                else:
                    fail[child] = self.goto[fail[node]][b]
                    self.goto[node][b] = child
                    queue.append(child)


def _byte_runs(targets: Sequence[Optional[int]]) -> List[Tuple[int, int, int]]:
    runs, b = [], 0
    while b < 256:
        t = targets[b]
        e = b
        while e + 1 < 256 and targets[e + 1] == t:
            e += 1
        if t is not None:
            runs.append((b, e, t))
        b = e + 1
    return runs


class _NfaBuilder:
    def __init__(self, rules: Dict[str, Tuple], max_states: int):
        self.rules = rules
        self.nfa = _Nfa(max_states)
        self._memo: Dict[Tuple[str, int], int] = {}
        self._active: Dict[str, int] = {}

    def build_rule(self, name: str, cont: int) -> int:
        key = (name, cont)
        entry = self._memo.get(key)
        if entry is not None:
            return entry
        if self._active.get(name):
            raise NotRegularGrammar(f"rule {name!r} recurses in a non-tail position")
        body = self.rules.get(name)
        if body is None:
            raise UnsupportedGrammar(f"undefined rule {name!r}")
        entry = self.nfa.new()
        self._memo[key] = entry
        self._active[name] = self._active.get(name, 0) + 1
        self.nfa.eps[entry].append(self._body(body, cont))
        self._active[name] -= 1
        return entry

    def _body(self, body: Tuple, cont: int) -> int:
        if body[0] == "dispatch":
            return self._dispatch(body, cont)
        if body[0] == "regex":
            return self._regex(body, cont)
        return self.compile(body, cont)

    def compile(self, node: Tuple, cont: int) -> int:
        kind = node[0]
        if kind == "str":
            return self.nfa.chain([(b, b) for b in node[1]], cont)
        if kind == "cls":
            entry = self.nfa.new()
            for seq in class_byte_sequences(node[1], node[2]):
                self.nfa.eps[entry].append(self.nfa.chain(seq, cont))
            return entry
        if kind == "ref":
            return self.build_rule(node[1], cont)
        if kind == "seq":
            s = cont
            for item in reversed(node[1]):
                s = self.compile(item, s)
            return s
        if kind == "alt":
            entry = self.nfa.new()
            for item in node[1]:
                self.nfa.eps[entry].append(self.compile(item, cont))
            return entry
        if kind == "rep":
            return self._repeat(node[1], node[2], node[3], cont)
        raise UnsupportedGrammar(f"AST node {kind!r}")

    def _repeat(self, item: Tuple, lo: int, hi: int, cont: int) -> int:
        if hi < 0:
            loop = self.nfa.new()
            self.nfa.eps[loop].append(cont)
            self.nfa.eps[loop].append(self.compile(item, loop))
            s = loop
        else:
            if hi < lo:
                raise UnsupportedGrammar(f"repetition {{{lo}, {hi}}}")
            s = cont
            for _ in range(hi - lo):
                opt = self.nfa.new()
                self.nfa.eps[opt].append(cont)
                self.nfa.eps[opt].append(self.compile(item, s))
                s = opt
        for _ in range(lo):
            s = self.compile(item, s)
        return s

    def _dispatch(self, body: Tuple, cont: int) -> int:
        _, triggers, loop, excludes = body
        rule_of = dict(triggers)
        ac = _AhoCorasick(list(rule_of) + list(excludes))
        excluded = set(excludes)
        states = [self.nfa.new() for _ in ac.children]
        entry = states[0]
        after = entry if loop else cont
        # Entering an AC node: forbidden (an exclude ends there), dispatch to the
        # longest trigger ending there, or stay in free text.
        enter: List[Optional[int]] = []
        for node, hits in enumerate(ac.hits):
            if any(w in excluded for w in hits):
                enter.append(None)
            elif hits:
                enter.append(self.build_rule(rule_of[max(hits, key=len)], after))
            else:
                enter.append(states[node])
        for node, state in enumerate(states):
            self.nfa.eps[state].append(cont)
            targets = [enter[nxt] for nxt in ac.goto[node]]
            self.nfa.edges[state].extend(_byte_runs(targets))
        return entry

    def _regex(self, body: Tuple, cont: int) -> int:
        _, pattern, json_string = body
        if json_string:
            raise UnsupportedGrammar("Regex(json_string=true)")
        import interegular

        from sglang.srt.constrained.device_token_fsm import byte_dfa_from_char_fsm

        pattern = pattern[1:] if pattern.startswith("^") else pattern
        if pattern.endswith("$") and not pattern.endswith("\\$"):
            pattern = pattern[:-1]
        char_fsm = interegular.parse_pattern(pattern).to_fsm().reduce()
        byte_map = byte_dfa_from_char_fsm(char_fsm)
        ids = {s: self.nfa.new() for s in byte_map}
        for s, row in byte_map.items():
            targets: List[Optional[int]] = [None] * 256
            for b, t in row.items():
                targets[b] = ids[t]
            self.nfa.edges[ids[s]].extend(_byte_runs(targets))
        for f in char_fsm.finals:
            self.nfa.eps[ids[int(f)]].append(cont)
        return ids[int(char_fsm.initial)]


# ---- determinize + minimize ---------------------------------------------------------


def _byte_classes(nfa: _Nfa) -> np.ndarray:
    cuts = {0, 256}
    for edges in nfa.edges:
        for lo, hi, _ in edges:
            cuts.add(lo)
            cuts.add(hi + 1)
    byte_class = np.zeros(256, dtype=np.int32)
    bounds = sorted(cuts)
    for cls, (a, b) in enumerate(zip(bounds, bounds[1:])):
        byte_class[a:b] = cls
    return byte_class


def _determinize(
    nfa: _Nfa, start: int, final: int, byte_class: np.ndarray, max_states: int
) -> Tuple[np.ndarray, np.ndarray]:
    closures: Dict[int, FrozenSet[int]] = {}

    def closure_of(s: int) -> FrozenSet[int]:
        got = closures.get(s)
        if got is None:
            seen, stack = {s}, [s]
            while stack:
                for n in nfa.eps[stack.pop()]:
                    if n not in seen:
                        seen.add(n)
                        stack.append(n)
            got = closures[s] = frozenset(seen)
        return got

    num_classes = int(byte_class.max()) + 1
    ids: Dict[FrozenSet[int], int] = {}
    rows: List[List[int]] = []
    order: List[FrozenSet[int]] = []

    def state_id(subset: FrozenSet[int]) -> int:
        sid = ids.get(subset)
        if sid is None:
            if len(ids) >= max_states:
                raise GrammarTooLarge(f"byte DFA exceeds {max_states} states")
            sid = ids[subset] = len(ids)
            order.append(subset)
        return sid

    state_id(closure_of(start))
    i = 0
    while i < len(order):
        moves: Dict[int, set] = {}
        for s in order[i]:
            for lo, hi, dst in nfa.edges[s]:
                for c in range(int(byte_class[lo]), int(byte_class[hi]) + 1):
                    moves.setdefault(c, set()).add(dst)
        row = [-1] * num_classes
        for c, dsts in moves.items():
            row[c] = state_id(frozenset().union(*(closure_of(d) for d in dsts)))
        rows.append(row)
        i += 1
    delta = np.asarray(rows, dtype=np.int32).reshape(len(rows), num_classes)
    finals = np.fromiter((final in s for s in order), dtype=bool, count=len(order))
    return delta, finals


def _coreachable(delta: np.ndarray, finals: np.ndarray) -> np.ndarray:
    num_states, num_classes = delta.shape
    src = np.repeat(np.arange(num_states), num_classes)
    dst = delta.reshape(-1)
    keep = dst >= 0
    src, dst = src[keep], dst[keep]
    order = np.argsort(dst, kind="stable")
    src, dst = src[order], dst[order]
    starts = np.searchsorted(dst, np.arange(num_states + 1))
    alive = finals.copy()
    queue = deque(np.flatnonzero(finals).tolist())
    while queue:
        s = queue.popleft()
        for p in src[starts[s] : starts[s + 1]].tolist():
            if not alive[p]:
                alive[p] = True
                queue.append(p)
    return alive


def _refine(part: np.ndarray, succ: np.ndarray) -> np.ndarray:
    """Ids of the distinct (part[s], succ[s, :]) rows."""
    from sglang.srt.constrained.device_token_fsm import unique_rows

    return unique_rows(np.concatenate([part[:, None], succ], axis=1))[0]


def _minimize(
    delta: np.ndarray, finals: np.ndarray, start: int
) -> Tuple[np.ndarray, np.ndarray, int]:
    alive = _coreachable(delta, finals)
    if not alive[start]:
        raise ValueError("the grammar accepts no string")
    delta = np.where((delta >= 0) & alive[np.maximum(delta, 0)], delta, -1)
    part = finals.astype(np.int64)
    count = len(np.unique(part))
    while True:
        new_part = _refine(part, np.where(delta >= 0, part[np.maximum(delta, 0)], -1))
        new_count = int(new_part.max()) + 1
        part = new_part
        if new_count == count:
            break
        count = new_count
    # Renumber the reachable classes breadth-first from the start state.
    rep = np.zeros(count, dtype=np.int64)
    rep[part] = np.arange(part.size)
    remap = {int(part[start]): 0}
    queue = deque([int(part[start])])
    rows: List[np.ndarray] = []
    while queue:
        p = queue.popleft()
        row = delta[rep[p]]
        out = np.full(row.shape, -1, dtype=np.int32)
        for c in np.flatnonzero(row >= 0).tolist():
            q = int(part[row[c]])
            if q not in remap:
                remap[q] = len(remap)
                queue.append(q)
            out[c] = remap[q]
        rows.append(out)
    min_delta = np.stack(rows)
    min_finals = np.zeros(len(remap), dtype=bool)
    for p, new in remap.items():
        min_finals[new] = finals[rep[p]]
    return min_delta, min_finals, 0


def compile_ebnf_to_byte_dfa(
    text: str, *, root: str = "root", max_states: int = 1 << 16
) -> ByteDFA:
    """Regular xgrammar EBNF -> minimal byte DFA. ``max_states`` bounds both
    the NFA (8x) and the DFA."""
    rules = parse_ebnf(text)
    builder = _NfaBuilder(rules, max_states=8 * max_states)
    final = builder.nfa.new()
    start = builder.build_rule(root, final)
    byte_class = _byte_classes(builder.nfa)
    delta, finals = _determinize(builder.nfa, start, final, byte_class, max_states)
    delta, finals, start = _minimize(delta, finals, 0)
    return ByteDFA(byte_class=byte_class, delta=delta, start=start, finals=finals)
