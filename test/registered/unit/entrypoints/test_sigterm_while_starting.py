"""A server stopped while it starts lets its schedulers release the GPU first.

The server has no HTTP server yet, so nothing drains on SIGTERM. The signal
goes to the whole process group, as a process supervisor sends it. A scheduler
gets SIGKILL from the kernel when its parent dies, so the server has to outlive
the scheduler's own exit."""

import os
import signal
import subprocess
import sys

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

# The launch blocks as a real one does while a scheduler loads and compiles.
_STARTING_SERVER = """
import multiprocessing, sys, time
from pathlib import Path

from sglang.srt.disaggregation import ced_pair_stop

directory = Path(sys.argv[1])
ced_pair_stop._marker_dir = lambda: str(directory)


def finish_gpu_work():
    time.sleep(1)
    (directory / "released").touch()


def scheduler():
    from sglang.srt.managers import scheduler
    from sglang.srt.utils import process

    ced_pair_stop.quiesce_gpu = finish_gpu_work
    process.kill_itself_when_parent_died()
    scheduler._install_sigterm_exit()
    print("starting", flush=True)
    time.sleep(60)


def launch(**kwargs):
    from sglang.srt.utils import process

    child = multiprocessing.get_context("spawn").Process(target=scheduler)
    child.start()
    process.holds_gpu = lambda pid: pid == child.pid
    child.join()


if __name__ == "__main__":
    from sglang.srt.entrypoints import http_server

    http_server.Engine._launch_subprocesses = launch
    http_server.launch_server(None)
"""


def test_a_starting_server_outlives_its_schedulers_gpu_work(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(_STARTING_SERVER)
    server = subprocess.Popen(
        [sys.executable, str(script), str(tmp_path)],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert server.stdout.readline().strip() == "starting"
        os.killpg(server.pid, signal.SIGTERM)
        assert server.wait(timeout=30) == -signal.SIGTERM
        assert (tmp_path / "released").exists()
    finally:
        try:
            os.killpg(server.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        server.wait()
