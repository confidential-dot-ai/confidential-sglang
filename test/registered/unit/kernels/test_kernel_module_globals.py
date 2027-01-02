"""Every global a kernel module's functions read must exist: a cherry-picked
kernel that calls a helper its file never imports only fails at CUDA graph
capture on the GPU (a NameError in mhc.py did)."""

import ast
import builtins
import dis
import importlib
import inspect
import types

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MODULES = [
    "sglang.kernels.ops.layernorm.mhc",
    "sglang.kernels.ops.layernorm.mhc_mix_sinkhorn_sm103",
    "sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode",
    "sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103",
    "sglang.kernels.ops.layernorm.rmsnorm_mxfp8",
    "sglang.kernels.ops.attention.dsv4.norm_rope",
    "sglang.kernels.ops.gemm.dsv4_wo_a_einsum_sm103",
    "sglang.kernels.ops.speculative.dspark.commit_swa",
    "sglang.srt.models.deepseek_v4_mhc",
]


def _code_objects(module):
    seen = set()
    stack = [
        value
        for value in vars(module).values()
        if isinstance(value, (types.FunctionType, type))
        and getattr(value, "__module__", None) == module.__name__
    ]
    while stack:
        obj = stack.pop()
        if isinstance(obj, type):
            stack.extend(
                v for v in vars(obj).values() if isinstance(v, (types.FunctionType, staticmethod, classmethod, property))
            )
            continue
        if isinstance(obj, (staticmethod, classmethod)):
            obj = obj.__func__
        if isinstance(obj, property):
            stack.extend(f for f in (obj.fget, obj.fset, obj.fdel) if f is not None)
            continue
        code = getattr(obj, "__code__", obj) if not isinstance(obj, types.CodeType) else obj
        # Triton/cute-dsl wrappers keep the Python function in .fn.
        code = getattr(getattr(obj, "fn", None), "__code__", code)
        if not isinstance(code, types.CodeType) or code in seen:
            continue
        seen.add(code)
        yield code
        stack.extend(c for c in code.co_consts if isinstance(c, types.CodeType))


def _bound_in_source(module) -> set:
    """Names a module binds at top level, also in its if/try branches: a name
    imported only for another platform (HIP, XPU) is not a missing import."""
    names = set()
    stack = list(ast.parse(inspect.getsource(module)).body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            for field in ("body", "orelse", "finalbody", "handlers"):
                stack.extend(getattr(node, field, []))
        elif isinstance(node, ast.ExceptHandler):
            stack.extend(node.body)
    return names


@pytest.mark.parametrize("name", MODULES)
def test_every_global_a_function_reads_exists(name):
    try:
        module = importlib.import_module(name)
    except ImportError as exc:
        pytest.skip(f"{name} does not import here: {exc}")
    bound = _bound_in_source(module)
    missing = set()
    for code in _code_objects(module):
        # Generated functions (namedtuple, dataclass) read another module's globals.
        if code.co_filename != module.__file__:
            continue
        for instruction in dis.get_instructions(code):
            if instruction.opname == "LOAD_GLOBAL":
                global_name = instruction.argval
                if not (
                    global_name in vars(module)
                    or global_name in bound
                    or hasattr(builtins, global_name)
                ):
                    missing.add(f"{code.co_name}: {global_name}")
    assert not missing, sorted(missing)
