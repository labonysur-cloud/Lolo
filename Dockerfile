# Hugging Face Spaces (Docker) deployment for SillyLM + SillyRAG API
# Exposes POST /api/chat returning {"choices": [{"message": {"role": "assistant", "content": "..."}}]}
FROM python:3.11-slim

WORKDIR /app

# Install CPU PyTorch + minimal deps
RUN pip install --no-cache-dir numpy && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy source code & knowledge base (no secrets, no raw training datasets!)
COPY lolo ./lolo
COPY scripts ./scripts
COPY data/knowledge_base.jsonl ./data/knowledge_base.jsonl
COPY data/triplets.jsonl ./data/triplets.jsonl
COPY web ./web

# Optional: copy trained artifacts if bundled into Space, or download from HF Model Hub at startup
RUN mkdir -p artifacts

ENV PORT=7860
EXPOSE 7860

CMD ["python", "scripts/serve.py", "--checkpoint", "artifacts/lolo_sft_ckpt.pt", "--tokenizer", "artifacts/tokenizer.json", "--port", "7860"]
