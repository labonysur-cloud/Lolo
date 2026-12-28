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

from lolo.sillyrag import SillyRAG

try:
    import torch
    from lolo.config import LoloConfig
    from lolo.generate import DEFAULT_SYSTEM_PROMPT, generate_reply
    from lolo.model import LoloTransformer
    from lolo.tokenizer import LoloTokenizer

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    DEFAULT_SYSTEM_PROMPT = "You are Lolo, Labony Sur's playful, loyal mini AI assistant built from scratch."


class LoloBackend:
    """Hybrid Lolo backend: SillyRAG v1.0 (UMG+RRF+Graph+Triplets) + Mini-LLM Transformer."""

    def __init__(
        self,
        checkpoint_path: str | None,
        tokenizer_path: str | None,
        kb_path: Path = KB_PATH,
        triplets_path: Path = TRIPLETS_PATH,
    ) -> None:
        self.model = None
        self.tokenizer = None
        self.device = None
        self.rag = SillyRAG()
        if kb_path.exists():
            self.rag.load(kb_path, triplets_path if triplets_path.exists() else None)
            print(
                f"[SillyRAG] Indexed {len(self.rag.docs)} docs | "
                f"{len(self.rag.chunks)} hierarchical chunks | "
                f"{len(self.rag.graph.triplets)} triplets"
            )
        self.mode = "sillyrag_preview"

        if not TORCH_AVAILABLE:
            print("[Server] PyTorch not installed in this Python env — running in SillyRAG v1.0 mode.")
            return
        if not checkpoint_path or not Path(checkpoint_path).exists():
            print(f"[Server] Checkpoint not found ({checkpoint_path}) — running in SillyRAG v1.0 mode.")
            return
        if not tokenizer_path or not Path(tokenizer_path).exists():
            print(f"[Server] Tokenizer not found ({tokenizer_path}) — running in SillyRAG v1.0 mode.")
            return

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = LoloTokenizer.load(tokenizer_path)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = LoloConfig.from_dict(ckpt["config"])
        self.model = LoloTransformer(cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.mode = "hybrid_sillyrag_transformer"
        print(f"[Server] Loaded Lolo ({self.model.count_parameters():,} params) + SillyRAG v1.0 on {self.device}")

    def reply(self, messages: List[Dict[str, str]]) -> tuple[str, List[Dict]]:
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", "")).strip()
                break

        res = self.rag.query(last_user, top_k=3)

        if res.route in ("sensitive", "greeting"):
            return res.extractive_answer, []

        # If mini-Transformer weights aren't trained/loaded yet, return extractive RAG fallback
        if self.model is None or self.tokenizer is None:
            if res.extractive_answer:
                return res.extractive_answer, res.sources
            return (
                "I'm running in SillyRAG v1.0 mode right now and couldn't find that exact fact. "
                "Ask me about Labony's research, projects, education, or favorite food/colors!",
                [],
            )

        # Inject retrieved context + triplets into the Mini-LLM prompt (RAG grounding!)
        sys_prompt = DEFAULT_SYSTEM_PROMPT
        if res.context:
            sys_prompt += f"\nUse these verified facts to answer accurately:\n{res.context}"

        convo = [{"role": "system", "content": sys_prompt}]
        for m in messages[-6:]:
            role = m.get("role", "user")
            content = str(m.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                convo.append({"role": role, "content": content})

        text = generate_reply(
            self.model,
            self.tokenizer,
            convo,
            max_new_tokens=160,
            temperature=0.6,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.12,
            device=self.device,
        )
        return (text or res.extractive_answer or "Hmm, I blanked out for a second! Try asking me again."), res.sources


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
