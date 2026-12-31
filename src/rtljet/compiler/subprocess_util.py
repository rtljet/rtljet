"""Process-group-aware deadline subprocess runner for RTLJet compiler pipelines."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import Mapping, Sequence


def run_with_deadline(
    cmd: Sequence[str],
    *,
    deadline: float | None = None,
    cwd: str | None = None,
    input: str | None = None,
    env: Mapping[str, str] | None = None,
    label: str = "subprocess",
) -> subprocess.CompletedProcess[str]:
    """Run `cmd` with an absolute monotonic `deadline`, killing the entire process group on expiry.

    - If `deadline is not None` and already expired (`deadline - time.monotonic() <= 0`),
      raises `TimeoutError("RTLJ_COMPILE_TIMEOUT: ...")` BEFORE launching any subprocess.
    - On POSIX, spawns with `start_new_session=True` so `os.killpg(proc.pid, signal.SIGKILL)`
      cleanly terminates and reaps nested build trees (e.g. `verilator --build` -> `make` -> `g++`).
    """
    if deadline is None:
        return subprocess.run(
            list(cmd),
            input=input,
            capture_output=True,
            text=True,
            cwd=cwd,
            env=dict(env) if env is not None else None,
        )

    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError(f"RTLJ_COMPILE_TIMEOUT: {label} deadline expired before launch")

    use_new_session = os.name == "posix"
    proc = subprocess.Popen(
        list(cmd),
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=dict(env) if env is not None else None,
        start_new_session=use_new_session,
    )
    try:
        stdout, stderr = proc.communicate(input=input, timeout=remaining)
    except subprocess.TimeoutExpired as exc:
        if use_new_session:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=5.0,
                        check=False,
                    )
                except (OSError, subprocess.SubprocessError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
            else:
                try:
                    proc.kill()
                except OSError:
                    pass
        try:
            proc.communicate(timeout=5.0)
        except Exception:
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
        raise TimeoutError(
            f"RTLJ_COMPILE_TIMEOUT: {label} exceeded compile deadline and process group was terminated"
        ) from exc

    return subprocess.CompletedProcess(
        args=list(cmd),
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
    )


__all__ = ["run_with_deadline"]
