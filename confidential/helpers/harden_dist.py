#!/usr/bin/env python3
"""Build-time loopback-only distributed runtime for the pinned SGLang worker.

The torch.distributed store, gloo and NCCL bootstrap listen on loopback only,
whatever --host, --dist-init-addr or the environment say. Components that bind
or advertise the local IP get 127.0.0.1. The prefill/decode KV bootstrap
server listens on loopback; prefill registers with it and decode reaches it on
loopback whatever --host or a request names: every chart layout runs prefill
and decode in one pod. The launcher refuses multi-node and other settings that
open further internal listeners.
"""
import argparse
import ast
import hashlib
from pathlib import Path

# The reviewed confidential-sglang source (upstream 314bce7 plus this fork's
# stack); every file of a tree must match.
FORK_HASHES = {
    "bootstrap": "b6b4a0d7ce68aaae117d78a1d7b38b02f921f233d908d143ef0d8ac7c791c985",
    "engine": "e48427d9a303ac9a21140334f7c218a9d07d6742a8bcfb231b3acc703a05779a",
    "network": "da99abe51a3a18a3ee5ccb7ef1b60cd134c7b0f0f18c94927175ec2f8f102db7",
    "disagg_service": "7a68022ee990f4f897e6c6b3a8501938d4f0b1f43e4becf772d9d0d32a5c5978",
    "decode": "cb45d59bc8c6aaed3dbcc671575d8b7ead6632b0e907d96eb0c7bb1c5d798ca0",
    "conn": "191462aee5901aa47a7e7b44073f8cd66723b5f85316e0f742b982fa16491d4f",
}
# dsv41-1m-ced-v1fixes with the decode request-state reset ordering: engine.py,
# decode.py and common/conn.py changed; every edit below still applies to them.
CED_V1_HASHES = {
    **FORK_HASHES,
    "engine": "dc06509ec7ba494f632696ec2d2258b25ad0663e4d2a8b2ea299a504fde634bd",
    "decode": "07e03b4dad371d04ef07160a2b57e55d6d06f33ce6578431f2d83936295555d9",
    "conn": "6ccecc12036c23c2a4b89eb8c118d7ca8696a33ee76a2e5d79adbdbd56e1d101",
}
SOURCE_HASHES = {
    "confidential-sglang": FORK_HASHES,
    "confidential-sglang-ced-v1": CED_V1_HASHES,
}
PATHS = {"bootstrap": "srt/distributed/bootstrap.py", "engine": "srt/entrypoints/engine.py",
         "network": "srt/utils/network.py", "disagg_service": "srt/managers/disagg_service.py",
         "decode": "srt/disaggregation/decode.py", "conn": "srt/disaggregation/common/conn.py"}

RESOLVE = '    return NetworkAddress("127.0.0.1", dist_port).to_tcp()\n'
PIN_CALL = "    _pin_listeners_to_loopback(dist_port)\n"
PIN = '''

_LOOPBACK_STORE = None


def _pin_listeners_to_loopback(dist_port: int) -> None:
    # Assigned, not defaulted: no pod setting moves these listeners off loopback.
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["NCCL_SOCKET_IFNAME"] = "lo"
    os.environ.pop("NCCL_COMM_ID", None)
    os.environ["NCCL_RAS_ENABLE"] = "0"
    parallel = get_parallel()
    if parallel.tp_rank or parallel.pp_rank:
        return
    import socket

    from torch.distributed import TCPStore

    global _LOOPBACK_STORE
    # A torch store master binds every interface. Hand it a loopback socket;
    # this module reference keeps the server cached for the tcp:// rendezvous.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", dist_port))
    sock.listen(socket.SOMAXCONN)
    _LOOPBACK_STORE = TCPStore(
        "127.0.0.1", dist_port, is_master=True, wait_for_workers=False,
        multi_tenant=True, master_listen_fd=sock.detach(),
    )
'''
REFUSE_CALL = "        _refuse_non_local_listeners(resolving_view(server_args))\n"
REFUSE = '''

def _refuse_non_local_listeners(cfg) -> None:
    if (cfg.nnodes != 1 or cfg.node_rank or cfg.dist_init_addr
            or envs.SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE.get()
            or cfg.gated_launch_port or cfg.elastic_ep_backend
            or cfg.moe_a2a_backend == "nixl" or cfg.weight_cache_mode == "daemon"
            or cfg.remote_instance_weight_loader_start_seed_via_transfer_engine
            or cfg.kv_events_config or cfg.forward_pass_metrics_ipc_name):
        raise RuntimeError("This image supports only a single-node worker with loopback internal listeners")
'''

LOCAL_IP = '    return "127.0.0.1"\n'
BIND_PORT = '    return try_bind_socket("127.0.0.1", port, listen=True)\n'
# Exact (old, new) text edits; each old text occurs once in the pinned source.
TEXT_EDITS = {
    "disagg_service": [("            host=get_serving().host,\n", '            host="127.0.0.1",\n')],
    "decode": [("    return NetworkAddress(req.bootstrap_host, req.bootstrap_port).to_host_port_str()\n",
                '    return NetworkAddress("127.0.0.1", req.bootstrap_port).to_host_port_str()\n')],
    "conn": [("        bootstrap_na = NetworkAddress(host, self.bootstrap_port)\n",
              '        bootstrap_na = NetworkAddress("127.0.0.1", self.bootstrap_port)\n')],
}


def function(tree, name):
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1:
        raise ValueError(f"unsupported source: {name}")
    return matches[0]


def statement_line(node, text):
    lines = [s.lineno for s in ast.walk(node) if isinstance(s, ast.stmt) and ast.unparse(s) == text]
    if len(lines) != 1:
        raise ValueError(f"unsupported source: {text}")
    return lines[0]


def body(node):
    """Line span of a function body after its docstring."""
    doc = node.body[0]
    if not (isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant)
            and len(node.body) > 1 and doc.lineno > node.lineno):
        raise ValueError(f"unsupported source: {node.name}")
    return doc.end_lineno + 1, node.end_lineno


def splice(source, start, end, replacement):
    """Replace 1-based lines start..end (end = start - 1 inserts before start)."""
    lines = source.splitlines(keepends=True)
    lines[start - 1:end] = [replacement]
    return "".join(lines)


def harden_bootstrap(source):
    tree = ast.parse(source)
    resolve = function(tree, "_resolve_dist_init_method")
    if resolve.body[0].lineno <= resolve.lineno or not source.splitlines()[resolve.lineno - 1].endswith(":"):
        raise ValueError("unsupported source: _resolve_dist_init_method")
    call = statement_line(function(tree, "init_parallel_runtime"),
                          "dist_init_method = _resolve_dist_init_method(dist_port=dist_port)")
    if call > resolve.lineno:
        raise ValueError("unsupported source: init_parallel_runtime order")
    result = splice(source, resolve.lineno + 1, resolve.end_lineno, RESOLVE)
    result = splice(result, call + 1, call, PIN_CALL) + PIN
    compile(result, "hardened_bootstrap", "exec")
    return result


def harden_engine(source):
    tree = ast.parse(source)
    line = statement_line(function(tree, "_launch_subprocesses"), "server_args.resolve_once()")
    result = splice(source, line + 1, line, REFUSE_CALL) + REFUSE
    compile(result, "hardened_engine", "exec")
    return result


def harden_network(source):
    tree = ast.parse(source)
    spans = sorted(((*body(function(tree, name)), text)
                    for name, text in (("get_local_ip_auto", LOCAL_IP), ("bind_port", BIND_PORT))),
                   reverse=True)
    for start, end, text in spans:
        source = splice(source, start, end, text)
    compile(source, "hardened_network", "exec")
    return source


def harden_text(key, source):
    for old, new in TEXT_EDITS[key]:
        if source.count(old) != 1:
            raise ValueError(f"unsupported source: {key}")
        source = source.replace(old, new)
    compile(source, f"hardened_{key}", "exec")
    return source


def patch(root):
    paths = {key: root / path for key, path in PATHS.items()}
    sources = {key: path.read_text() for key, path in paths.items()}
    digests = {key: hashlib.sha256(source.encode()).hexdigest() for key, source in sources.items()}
    if digests not in SOURCE_HASHES.values():
        raise ValueError("unsupported source; review the listener policy before building")
    results = {"bootstrap": harden_bootstrap(sources["bootstrap"]), "engine": harden_engine(sources["engine"]),
               "network": harden_network(sources["network"]),
               **{key: harden_text(key, sources[key]) for key in TEXT_EDITS}}
    for key, result in results.items():
        paths[key].write_text(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="sglang Python package directory")
    patch(parser.parse_args().root)
