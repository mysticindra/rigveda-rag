"""Utility script to launch Streamlit and capture screenshots of all five sections."""

import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

CHROME_BIN = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUTPUT_DIR = Path("docs/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SECTIONS = [
    ("01_research_assistant", "Research Assistant"),
    ("02_text_explorer", "Rigveda Text Explorer"),
    ("03_translation_comparison", "Translation Comparison"),
    ("04_knowledge_graph", "Knowledge Graph Explorer"),
    ("05_rag_evaluation_lab", "RAG Evaluation Lab"),
]

def main():
    print("Launching Streamlit on port 8503...")
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "vedaquery/ui/app.py",
            "--server.headless=true",
            "--server.port=8503",
            "--server.address=127.0.0.1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    try:
        # Wait for server health
        healthy = False
        for _ in range(30):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8503/_stcore/health", timeout=2) as r:
                    if r.status == 200:
                        healthy = True
                        print("Streamlit server is healthy.")
                        break
            except Exception:
                pass
        if not healthy:
            raise RuntimeError("Streamlit failed to start within 30s.")

        # Give Streamlit a moment to warm up
        time.sleep(2)

        for filename, section_name in SECTIONS:
            target_file = OUTPUT_DIR / f"{filename}.png"
            q_param = urllib.parse.quote(section_name)
            url = f"http://127.0.0.1:8503/?section={q_param}"
            print(f"Capturing screenshot for '{section_name}' -> {target_file}...")

            cmd = [
                CHROME_BIN,
                "--headless=new",
                "--hide-scrollbars",
                "--window-size=1440,960",
                "--virtual-time-budget=8000",
                f"--screenshot={target_file.resolve()}",
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if target_file.exists() and target_file.stat().st_size > 1000:
                print(f"  Captured: {target_file.name} ({target_file.stat().st_size / 1024:.1f} KB)")
            else:
                print(f"  Warning: failed to capture {target_file.name}: {res.stderr}")

    finally:
        print("Terminating Streamlit server...")
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        print("Server stopped.")

if __name__ == "__main__":
    main()

