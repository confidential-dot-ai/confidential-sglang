"""Every load_jit call in the tree names only keywords load_jit takes: a
cherry-picked kernel written against a newer loader fails only when its module
first loads on the GPU (cuda_arch_policy did)."""

import ast
import inspect
import pathlib

import sglang
from sglang.kernels.jit.utils import load_jit
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def test_load_jit_calls_match_its_signature():
    accepted = set(inspect.signature(load_jit).parameters)
    root = pathlib.Path(sglang.__file__).parent
    bad = []
    for path in root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "load_jit(" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if name != "load_jit":
                continue
            for keyword in node.keywords:
                if keyword.arg is not None and keyword.arg not in accepted:
                    bad.append(f"{path.relative_to(root)}:{node.lineno}: {keyword.arg}")
    assert not bad, bad
