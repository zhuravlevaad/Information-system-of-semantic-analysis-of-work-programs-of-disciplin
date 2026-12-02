from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    env = os.environ.copy()
    python = sys.executable

    mcp = subprocess.Popen([python, str(ROOT / "mcp_server.py")], cwd=ROOT, env=env)
    try:
        time.sleep(1.5)
        web = subprocess.Popen(
            [python, "-m", "uvicorn", "app.main:app", "--host", env.get("HOST", "127.0.0.1"), "--port", env.get("WEB_PORT", "8000")],
            cwd=ROOT,
            env=env,
        )
        try:
            return web.wait()
        finally:
            if web.poll() is None:
                web.terminate()
                try:
                    web.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    web.kill()
    except KeyboardInterrupt:
        return 0
    finally:
        if mcp.poll() is None:
            if os.name == "nt":
                mcp.terminate()
            else:
                mcp.send_signal(signal.SIGTERM)
            try:
                mcp.wait(timeout=5)
            except subprocess.TimeoutExpired:
                mcp.kill()


if __name__ == "__main__":
    raise SystemExit(main())
