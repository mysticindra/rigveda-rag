"""Capture high-fidelity screenshots of all 6 Phase 5B VedaQuery views via Chrome CDP."""

import asyncio
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import websockets

CHROME_BIN = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUTPUT_DIR = Path("docs/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    ("01_homepage", "http://127.0.0.1:8503/?section=Home%20%2F%20Research", 25),
    ("02_research_grounded", "http://127.0.0.1:8503/?section=Home%20%2F%20Research&demo=sample", 15),
    ("03_explorer_text_translations", "http://127.0.0.1:8503/?section=Rigveda%20Explorer", 15),
    ("04_full_sukta_reading", "http://127.0.0.1:8503/?section=Rigveda%20Explorer&mode=full_sukta", 15),
    ("05_advanced_knowledge_graph", "http://127.0.0.1:8503/?section=Advanced%20Research", 15),
    ("06_rag_evaluation_lab", "http://127.0.0.1:8503/?section=Advanced%20Research&tab=eval", 15),
]


async def capture_target_cdp(ws_url: str, url: str, out_path: Path, max_wait: int):
    async with websockets.connect(ws_url, max_size=30_000_000) as ws:
        msg_id = 1

        async def send_cmd(method: str, params: dict | None = None):
            nonlocal msg_id
            cmd = {"id": msg_id, "method": method, "params": params or {}}
            msg_id += 1
            await ws.send(json.dumps(cmd))
            while True:
                resp = json.loads(await ws.recv())
                if resp.get("id") == cmd["id"]:
                    return resp.get("result", {})

        await send_cmd("Page.enable")
        await send_cmd("Runtime.enable")

        print(f"Navigating to {url}...")
        await send_cmd("Page.navigate", {"url": url})

        print(f"Waiting for DOM render (up to {max_wait}s)...")
        for i in range(max_wait * 2):
            await asyncio.sleep(0.5)
            res = await send_cmd("Runtime.evaluate", {"expression": "document.querySelectorAll('.vq-masthead').length"})
            count = res.get("result", {}).get("value", 0)
            if count > 0:
                print(f"  Detected masthead after {(i + 1) * 0.5:.1f}s, letting settle...")
                await asyncio.sleep(3.0)
                break
        else:
            print("  Timeout waiting for masthead, continuing anyway...")

        print(f"Capturing screenshot to {out_path}...")
        snap = await send_cmd("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
        data = base64.b64decode(snap["data"])
        out_path.write_bytes(data)
        print(f"  Saved {out_path.name} ({len(data) / 1024:.1f} KB)")


def main():
    print("Starting Streamlit on port 8503...")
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
        stdout=None,
        stderr=None,
        env=env,
    )

    chrome_proc = None
    try:
        for _ in range(30):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8503/_stcore/health", timeout=2) as r:
                    if r.status == 200:
                        print("Streamlit server is ready.")
                        break
            except Exception:
                pass
        else:
            raise RuntimeError("Streamlit failed to start within 30s.")

        print("Starting headless Chrome on remote debugging port 9222...")
        chrome_proc = subprocess.Popen(
            [
                CHROME_BIN,
                "--headless=new",
                "--remote-debugging-port=9222",
                "--window-size=1440,2200",
                "--hide-scrollbars",
                "--disable-gpu",
                "--no-sandbox",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        time.sleep(2)
        tabs_resp = urllib.request.urlopen("http://127.0.0.1:9222/json", timeout=5)
        tabs = json.loads(tabs_resp.read().decode())
        ws_url = tabs[0]["webSocketDebuggerUrl"]
        print(f"Connected to Chrome CDP: {ws_url}")

        for filename, url, max_wait in TARGETS:
            target_path = OUTPUT_DIR / f"{filename}.png"
            asyncio.run(capture_target_cdp(ws_url, url, target_path, max_wait))

    finally:
        print("Cleaning up processes...")
        if chrome_proc:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=3)
            except Exception:
                chrome_proc.kill()
        server_proc.terminate()
        try:
            server_proc.wait(timeout=3)
        except Exception:
            server_proc.kill()
        print("Clean exit.")


if __name__ == "__main__":
    main()
