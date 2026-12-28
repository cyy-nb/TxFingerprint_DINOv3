from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "apps" / "agent_console" / "start.ps1"
POWERSHELL = shutil.which("powershell.exe")


@unittest.skipUnless(POWERSHELL, "Windows PowerShell is required")
class LauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = {
            "status": "ok",
            "execution_enabled": True,
            "tool_count": 8,
            "runs_root": str(ROOT / "output" / "agent_runs"),
        }
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(owner.payload).encode())

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()

    def launch(self) -> subprocess.CompletedProcess[str]:
        environment = dict(os.environ)
        environment.pop("AGENT_CONSOLE_OUTPUT_ROOT", None)
        return subprocess.run(
            [POWERSHELL, "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", str(SCRIPT), "-NoBrowser", "-Port", str(self.server.server_port),
             "-CondaExe", str(ROOT / "missing-conda.exe")],
            cwd=ROOT.parent,
            env=environment,
            capture_output=True,
            text=True,
            timeout=25,
        )

    def test_ready_server_is_reused_without_conda_or_new_process(self) -> None:
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Web Agent ready:", result.stdout)
        self.assertNotIn("Starting Web Agent", result.stdout)

    def test_other_checkout_is_not_reused_or_stopped(self) -> None:
        self.payload["runs_root"] = str(ROOT.parent / "another-checkout" / "output" / "agent_runs")
        result = self.launch()
        self.assertEqual(result.returncode, 1)
        self.assertIn("occupied by another service or checkout", result.stderr)
        self.assertIn("Nothing was stopped", result.stderr)

    def test_unrelated_service_is_not_reused_or_stopped(self) -> None:
        self.payload = {"status": "ok"}
        result = self.launch()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Nothing was stopped", result.stderr)


if __name__ == "__main__":
    unittest.main()
