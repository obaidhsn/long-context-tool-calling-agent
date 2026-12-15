"""The harness stops waiting as soon as a launched llama-server exits (e.g. a bad flag), instead of
waiting out the 30-minute timeout.  python -m unittest tests/test_server_exit.py"""
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.llm_client import LlamaServer, ServerError  # noqa: E402


class ServerExit(unittest.TestCase):
    def test_exited_server_fails_fast(self):
        proc = subprocess.Popen([sys.executable, "-c", "import sys; print('Error: invalid argument'); sys.exit(1)"])
        t0 = time.monotonic()
        with self.assertRaises(ServerError) as cm:
            LlamaServer("http://127.0.0.1:9").wait_ready(max_wait_s=60, proc=proc)
        self.assertLess(time.monotonic() - t0, 10)
        self.assertIn("exited with code 1", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
