#!/usr/bin/env python3
"""Run the pair of a rendered sglang-pair container spec, as the chart does, with worker logs kept.

    run_pair.py --spec pair-container.json --logs /capture [--no-worker-logs]

Runs in the engine image (capture.sh start). It sets the spec's env and runs the
image's own supervisor with the spec's arguments. The only change is that each
worker's stdout/stderr and the model gate's stderr go to <logs>/<name>.log
instead of /dev/null, so a failed capture can be read; the supervisor is
patched in a copy, and the patch fails closed if the supervisor changed.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

SUPERVISOR = Path("/usr/local/bin/sglang-pair")
WORKER = (
    '            self.children[name] = subprocess.Popen(worker["command"], env=env, stdin=subprocess.DEVNULL,\n'
    '                                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n'
    '                                                 start_new_session=True)'
)
GATE = (
    '        self.children["model"] = subprocess.Popen(gate_command, env=gate_env, stdin=subprocess.DEVNULL,\n'
    '                                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,\n'
    '                                                   start_new_session=True)'
)


def patch(source: str, logs: str) -> str:
    """The supervisor source with worker and gate output sent to files under `logs`."""
    for anchor, what in ((WORKER, "worker"), (GATE, "model gate")):
        if source.count(anchor) != 1:
            raise RuntimeError(f"the supervisor's {what} start changed; run with --no-worker-logs")
    worker = (f'            _log = open({logs!r} + "/" + name + ".log", "ab", buffering=0)\n'
              + WORKER.replace("stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL",
                               "stdout=_log, stderr=_log"))
    gate = (f'        _log = open({logs!r} + "/model-gate.stderr.log", "ab", buffering=0)\n'
            + GATE.replace("stderr=subprocess.DEVNULL", "stderr=_log"))
    return source.replace(WORKER, worker).replace(GATE, gate)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--no-worker-logs", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    command = spec["command"]
    if str(SUPERVISOR) not in command:
        raise SystemExit(f"run_pair: the spec does not run {SUPERVISOR}")
    for item in spec.get("env", []):
        os.environ[item["name"]] = item["value"]
    supervisor = SUPERVISOR
    if not args.no_worker_logs:
        supervisor = args.logs / "pair_supervisor_capture.py"
        supervisor.write_text(patch(SUPERVISOR.read_text(), str(args.logs.resolve())))
    # The supervisor imports its helpers from its own directory.
    sys.path.insert(0, str(SUPERVISOR.parent))
    sys.argv = [str(supervisor), *command[command.index(str(SUPERVISOR)) + 1:], *spec.get("args", [])]
    runpy.run_path(str(supervisor), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
