"""
Zero-framework HTTP server for Lolo Mini-LLM.
Exposes `POST /api/chat` using the EXACT same JSON shape as E:\\portfolio\\script.js,
AND serves the local Obsidian/Chrome/Amber web preview in `web/`.

Usage:
    python scripts/serve.py --checkpoint artifacts/lolo_sft_ckpt.pt --tokenizer artifacts/tokenizer.json --port 8000
"""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
KB_PATH = ROOT / "data" / "knowledge_base.jsonl"
TRIPLETS_PATH = ROOT / "data" / "triplets.jsonl"
sys.path.insert(0, str(ROOT))

from lolo.inference import LoloEngine


class LoloBackend:
    """Thin adapter around LoloEngine for the HTTP API server."""

    def __init__(
        self,
        checkpoint_path: str | None,
        tokenizer_path: str | None,
        kb_path: Path = KB_PATH,
        triplets_path: Path = TRIPLETS_PATH,
    ) -> None:
        self.engine = LoloEngine(
            kb_path=kb_path,
            triplets_path=triplets_path if triplets_path.exists() else None,
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
        )
        self.mode = self.engine.mode
        print(
            f"[SillyRAG] Indexed {len(self.engine.rag.docs)} docs | "
            f"{len(self.engine.rag.chunks)} hierarchical chunks | "
            f"{len(self.engine.rag.graph.triplets)} triplets | mode={self.mode}"
        )

    def reply(self, messages: List[Dict[str, str]]) -> tuple[str, List[Dict]]:
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", "")).strip()
                break
        res = self.engine.ask(last_user, history=messages[-6:])
        return res.answer, res.sources


def make_handler(backend: LoloBackend):
    class LoloHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_DIR), **kwargs)

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def do_OPTIONS(self) -> None:
            self.send_response(200)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok", "mode": backend.mode}).encode("utf-8")
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def do_POST(self) -> None:
            if self.path != "/api/chat":
                self.send_error(404, "Not Found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                messages = payload.get("messages", [])
                answer, sources = backend.reply(messages)
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": answer}}],
                    "sources": sources,
                    "mode": backend.mode,
                }
                body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self._send_cors()
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(err)

    return LoloHandler


def main() -> None:
    import os

    ap = argparse.ArgumentParser(description="Serve Lolo Mini-LLM API + web UI")
    ap.add_argument("--checkpoint", default="artifacts/lolo_sft_ckpt.pt")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = ap.parse_args()

    backend = LoloBackend(args.checkpoint, args.tokenizer)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(backend))
    print(f"[Server] Lolo running at http://localhost:{args.port} (POST /api/chat)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Shutting down.")


if __name__ == "__main__":
    main()
