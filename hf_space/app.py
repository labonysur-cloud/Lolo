"""
Lolo Backend API for Hugging Face Spaces (Gradio 6 + ZeroGPU compatible).

- Downloads trained weights & tokenizer automatically from Hugging Face Model Hub (`Labony/Lolo`).
- Registers a `@spaces.GPU` function as required by ZeroGPU Spaces.
- Runs SillyLM (11M params) reliably on CPU with KV-cache so inference works
  both inside `/api/chat` HTTP threads and Gradio without ZeroGPU fork errors.
"""

from __future__ import annotations

import os
from pathlib import Path
import traceback
from typing import Any, Dict, List

from fastapi.responses import JSONResponse, Response
import gradio as gr
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
import spaces
import torch

from lolo.inference import LoloEngine

ROOT = Path(__file__).resolve().parent
MODEL_REPO = os.environ.get("LOLO_MODEL_REPO", "Labony/Lolo")

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
}


def _download_model_artifacts() -> tuple[str | None, str | None]:
    try:
        ckpt_path = hf_hub_download(repo_id=MODEL_REPO, filename="lolo_sft_ckpt.pt")
        tok_path = hf_hub_download(repo_id=MODEL_REPO, filename="tokenizer.json")
        print(f"[Lolo Space] Downloaded artifacts from {MODEL_REPO}")
        return ckpt_path, tok_path
    except Exception as exc:
        print(f"[Lolo Space] Warning: could not download weights ({exc}); falling back to SillyRAG mode.")
        return None, None


ckpt_path, tok_path = _download_model_artifacts()
engine = LoloEngine(
    kb_path=ROOT / "data" / "knowledge_base.jsonl",
    triplets_path=ROOT / "data" / "triplets.jsonl",
    checkpoint_path=ckpt_path,
    tokenizer_path=tok_path,
)

# Force the 11M model onto CPU to avoid ZeroGPU main-process CUDA errors in HTTP threads
if engine.model is not None:
    engine.device = torch.device("cpu")
    engine.model = engine.model.to(engine.device)
    engine.model.eval()
print(f"[Lolo Space] Engine ready | mode={engine.mode} | device={engine.device}")


@spaces.GPU(duration=30)
def _zero_gpu_ping() -> str:
    """ZeroGPU-compatible entrypoint required by HF ZeroGPU Spaces."""
    return "ok"


def _gradio_respond(message: str, history: List[Any]) -> str:
    return engine.ask(message).answer


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = []


demo = gr.ChatInterface(
    fn=_gradio_respond,
    title="Lolo API",
    description=(
        "Backend API for Lolo (SillyLM + SillyRAG v1.0). "
        "POST /api/chat and GET /health are active for the standalone Lolo web app."
    ),
)


def _register_api_routes(fastapi_app: Any) -> None:
    @fastapi_app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "mode": engine.mode, "device": str(engine.device)},
            headers=CORS_HEADERS,
        )

    @fastapi_app.options("/api/chat")
    def chat_options() -> Response:
        return Response(status_code=200, headers=CORS_HEADERS)

    @fastapi_app.post("/api/chat")
    def chat_endpoint(req: ChatRequest) -> JSONResponse:
        try:
            msgs = [{"role": m.role, "content": m.content} for m in req.messages]
            last_user = ""
            for m in reversed(msgs):
                if m["role"] == "user":
                    last_user = m["content"].strip()
                    break
            reply = engine.ask(last_user, history=msgs[-6:])
            payload: Dict[str, Any] = {
                "choices": [{"message": {"role": "assistant", "content": reply.answer}}],
                "sources": reply.sources,
                "route": reply.route,
                "mode": engine.mode,
            }
            return JSONResponse(payload, headers=CORS_HEADERS)
        except Exception as exc:
            traceback.print_exc()
            return JSONResponse(
                {"error": str(exc)},
                status_code=500,
                headers=CORS_HEADERS,
            )

    print("[Lolo Space] Registered /health and /api/chat with CORS headers.")


if __name__ == "__main__":
    demo.launch(
        prevent_thread_lock=True,
        server_name="0.0.0.0",
        ssr_mode=False,
    )
    fastapi_app = getattr(demo, "app", None)
    if fastapi_app is not None:
        _register_api_routes(fastapi_app)
    demo.block_thread()
