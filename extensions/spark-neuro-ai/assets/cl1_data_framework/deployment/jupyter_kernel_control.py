#!/usr/bin/env python3
"""Control the CL1 exporter through the on-device Jupyter service.

This script is intended to run on the CL1 as `labuser`. It talks to the local
Jupyter Notebook server, starts a short-lived kernel under `jupyter.service`,
and uses that kernel to launch or inspect a detached collector process. The
collector inherits the system-managed Jupyter cgroup instead of the SSH/session
cgroup, which is useful on devices where root access and `loginctl linger` are
not available.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import textwrap
import time
import uuid


DEFAULT_BASE_URL = "http://127.0.0.1:8888/_/jupyter"
DEFAULT_WS_BASE_URL = "ws://127.0.0.1:8888/_/jupyter"


def _imports():
    try:
        import requests  # type: ignore
        import websocket  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Jupyter control requires requests and websocket-client on the CL1") from exc
    return requests, websocket


def _session(base_url: str):
    requests, _ = _imports()
    session = requests.Session()
    response = session.get(base_url.rstrip("/") + "/tree", timeout=10)
    response.raise_for_status()
    xsrf = session.cookies.get("_xsrf")
    if not xsrf:
        raise RuntimeError("Jupyter did not provide an _xsrf cookie")
    return session, {"X-XSRFToken": xsrf}


def _execute_in_kernel(code: str, *, base_url: str = DEFAULT_BASE_URL, ws_base_url: str = DEFAULT_WS_BASE_URL) -> dict:
    requests, websocket = _imports()
    base = base_url.rstrip("/")
    ws_base = ws_base_url.rstrip("/")
    session, headers = _session(base)
    response = session.post(base + "/api/kernels", json={"name": "python3"}, headers=headers, timeout=15)
    response.raise_for_status()
    kernel_id = response.json()["id"]
    output: list[dict] = []
    cookie = "; ".join(f"{key}={value}" for key, value in session.cookies.get_dict().items())
    msg_id = uuid.uuid4().hex
    session_id = uuid.uuid4().hex
    ws = None
    try:
        ws = websocket.create_connection(
            f"{ws_base}/api/kernels/{kernel_id}/channels?session_id={session_id}",
            timeout=20,
            header=[f"Cookie: {cookie}"],
            origin="http://127.0.0.1:8888",
        )
        ws.send(json.dumps({
            "header": {
                "msg_id": msg_id,
                "username": "labuser",
                "session": session_id,
                "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "channel": "shell",
        }))
        deadline = time.time() + 90
        while time.time() < deadline:
            message = json.loads(ws.recv())
            msg_type = message.get("msg_type") or message.get("header", {}).get("msg_type")
            content = message.get("content", {})
            parent = message.get("parent_header", {})
            if msg_type in {"stream", "execute_result", "error"}:
                output.append({"msg_type": msg_type, "content": content})
            if (
                msg_type == "status"
                and content.get("execution_state") == "idle"
                and parent.get("msg_id") == msg_id
            ):
                break
        else:
            raise TimeoutError("timed out waiting for Jupyter kernel execution")
    finally:
        if ws is not None:
            ws.close()
        try:
            session.delete(base + "/api/kernels/" + kernel_id, headers=headers, timeout=10)
        except requests.RequestException:
            pass
    return {"kernel_id": kernel_id, "messages": output}


SUPERVISOR_CODE = r"""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

BASE = Path(os.environ.get("CL_EXPORT_BASE", str(Path.home() / "cl-export")))
STATE_DIR = Path(os.environ.get("CL_EXPORT_STATE_DIR", str(Path.home() / ".local/state/cl-export")))
LOG_DIR = BASE / "logs"
PID_FILE = STATE_DIR / "jupyter_runner.pid"
INFO_FILE = STATE_DIR / "jupyter_runner.json"
RUNNER = BASE / "cl1_data_framework/deployment/rootless_runner.sh"
LOG_FILE = LOG_DIR / "jupyter_runner.log"
LOCK_FILE = STATE_DIR / "runner.lock"

def is_alive(pid):
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True
    return True

def read_text(path, limit=2000):
    try:
        return Path(path).read_text(errors="replace")[:limit]
    except Exception:
        return ""

def read_tail(path, limit=12000):
    try:
        with Path(path).open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            return handle.read().decode(errors="replace")
    except Exception:
        return ""

def process_info(pid):
    pid = int(pid)
    return {
        "pid": pid,
        "alive": is_alive(pid),
        "cmdline": read_text(f"/proc/{pid}/cmdline").replace("\x00", " ").strip(),
        "cgroup": read_text(f"/proc/{pid}/cgroup").strip().splitlines(),
    }

def process_group(pid):
    try:
        return os.getpgid(int(pid))
    except Exception:
        return None

def lock_holders():
    holders = []
    lock_path = str(LOCK_FILE)
    proc_root = Path("/proc")
    for proc_dir in proc_root.iterdir():
        if not proc_dir.name.isdigit():
            continue
        pid = int(proc_dir.name)
        fd_dir = proc_dir / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except Exception:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except Exception:
                continue
            if target == lock_path:
                holders.append({
                    "pid": pid,
                    "pgid": process_group(pid),
                    "cmdline": read_text(proc_dir / "cmdline").replace("\x00", " ").strip(),
                })
                break
    return holders

def status():
    pid = None
    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text().strip())
        except Exception:
            pid = None
    return {
        "pid_file": str(PID_FILE),
        "pid": pid,
        "alive": bool(pid and is_alive(pid)),
        "process": process_info(pid) if pid and is_alive(pid) else None,
        "lock_holders": lock_holders(),
        "info": json.loads(INFO_FILE.read_text()) if INFO_FILE.exists() else {},
        "log_tail": "\n".join(read_tail(LOG_FILE, 12000).splitlines()[-25:]) if LOG_FILE.exists() else "",
    }

def start():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    current = status()
    if current["alive"]:
        return {"action": "already_running", **current}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BASE) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with LOG_FILE.open("ab", buffering=0) as log:
        proc = subprocess.Popen(
            ["/bin/bash", str(RUNNER), "loop"],
            cwd=str(BASE),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    PID_FILE.write_text(str(proc.pid) + "\n")
    info = {
        "pid": proc.pid,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "launcher": "jupyter_kernel_control",
        "base": str(BASE),
        "runner": str(RUNNER),
        "log": str(LOG_FILE),
    }
    INFO_FILE.write_text(json.dumps(info, indent=2, sort_keys=True))
    time.sleep(1)
    return {"action": "started", **status()}

def stop():
    current = status()
    pid = current.get("pid")
    if pid and current.get("alive"):
        pgid = process_group(pid)
        if pgid:
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(int(pid), signal.SIGTERM)
        time.sleep(2)
    for holder in current.get("lock_holders", []):
        holder_pid = holder.get("pid")
        if holder_pid and holder_pid != os.getpid() and is_alive(holder_pid):
            try:
                os.kill(int(holder_pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(2)
    return {"action": "stopped", **status()}
"""


def _command_code(command: str) -> str:
    if command not in {"start", "status", "stop"}:
        raise ValueError(command)
    return SUPERVISOR_CODE + f"\nprint(json.dumps({command}(), sort_keys=True))\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch/status CL1 exporter through local Jupyter")
    parser.add_argument("command", choices=("start", "status", "stop"))
    parser.add_argument("--base-url", default=os.environ.get("JUPYTER_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--ws-base-url", default=os.environ.get("JUPYTER_WS_BASE_URL", DEFAULT_WS_BASE_URL))
    args = parser.parse_args()
    result = _execute_in_kernel(_command_code(args.command), base_url=args.base_url, ws_base_url=args.ws_base_url)
    printed = []
    for message in result["messages"]:
        content = message.get("content", {})
        if message.get("msg_type") == "stream":
            text = content.get("text", "")
            if text:
                printed.append(text)
        elif message.get("msg_type") == "error":
            print(json.dumps(content, indent=2, sort_keys=True))
            return 1
    print("".join(printed).strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
