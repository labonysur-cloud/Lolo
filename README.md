<p align="center">
  <img src="web/assets/lolo-icon.png" alt="Lolo mascot" width="96" />
</p>

<h1 align="center">Lolo</h1>

<p align="center">
  A lightweight personal AI assistant built from scratch with a custom decoder-only Transformer (SillyLM), a pure-Python Byte-Level BPE tokenizer, and a pretrained-model-free hybrid retrieval engine (SillyRAG v1.0).
</p>

<p align="center">
  <a href="https://lolo.labonysur473.workers.dev/">Live App</a>
  &nbsp;&middot;&nbsp;
  <a href="https://huggingface.co/Labony/Lolo">Model Hub</a>
  &nbsp;&middot;&nbsp;
  <a href="https://huggingface.co/spaces/Labony/lolo">Backend Space</a>
  &nbsp;&middot;&nbsp;
  <a href="https://labony-sur.vercel.app">Portfolio</a>
</p>

---

## Overview

Lolo is built with zero external LLM APIs, zero pretrained model weights, and zero pretrained embedding models. The project separates three components:

| Component | Role | Stack |
| --- | --- | --- |
| **Lolo UI** (`web/`) | Standalone monochrome web chat app (dark/light mode, EN/Bangla toggle) | HTML, CSS, Vanilla JS on Cloudflare Workers |
| **SillyLM** (`lolo/model.py`) | `11,015,040`-parameter decoder-only Transformer trained from random initialization | PyTorch (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, KV cache) |
| **SillyRAG v1.0** (`lolo/sillyrag/`) | Hybrid sparse and graph-augmented retrieval engine | Pure Python (`BM25`, `TF-IDF`, char 3-gram RRF, triplets) |

---

## Architecture Diagram

<p align="center">
  <img src="docs/architecture/Lolo_Architecture_Paper_HD.png" alt="Lolo end-to-end architecture, SillyRAG v1.0, and SillyLM Transformer internals" width="100%" />
</p>

---

## System Architecture

```mermaid
flowchart LR
    User["User Browser"] --> Web["Lolo Web App<br/>(Cloudflare Workers)"]
    Web -- "POST /api/chat" --> API["HF Space Backend<br/>(Gradio + FastAPI)"]
    API --> Engine["LoloEngine<br/>(lolo/inference.py)"]
    Engine -- "greeting / memory / guard" --> Reply["Response"]
    Engine -- "simple / relational / compound" --> RAG["SillyRAG v1.0<br/>(Sparse + Graph + Triplets)"]
    RAG -- "top-1 verified KB" --> Reply
    RAG -- "open-ended context" --> LLM["SillyLM Transformer<br/>(11.02M, CPU)"]
    LLM --> Reply
    Reply --> Web
```

### SillyLM Transformer (`lolo/model.py`)

```mermaid
flowchart TD
    In["Token IDs (B, T)"] --> Emb["Token Embedding + Dropout"]
    Emb --> N1

    subgraph Block["Transformer Block (x6 in mini preset)"]
        N1["RMSNorm"] --> Attn["Grouped-Query Causal Self-Attention<br/>(6 Q heads, 2 KV heads)"]
        RoPE["RoPE Rotation"] --> Attn
        Cache["KV Cache (inference)"] --> Attn
        Attn --> Add1["Residual Add"]
        Add1 --> N2["RMSNorm"]
        N2 --> FFN["SwiGLU FFN (1,024 hidden)"]
        FFN --> Add2["Residual Add"]
    end

    Add2 --> NF["Final RMSNorm"]
    NF --> Head["Weight-Tied LM Head"]
    Head --> Out["Logits (B, T, 4096)"]
```

---

## Model Specifications and Training

Verified against `manifest.json` and `lolo_sft_ckpt.pt` on Hugging Face (`Labony/Lolo`).

### Presets (`lolo/config.py`)

| Preset | `vocab_size` | `block_size` | `n_layer` | `n_head` / `n_kv_head` | `n_embd` | `ffn_hidden_dim` | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `toy` | 1,024 | 128 | 4 | 4 / 2 | 128 | 384 | 918,656 |
| **`mini` (live)** | **4,096** | **512** | **6** | **6 / 2** | **384** | **1,024** | **11,015,040** |
| `small` | 8,192 | 512 | 8 | 8 / 4 | 512 | 1,408 | 27,795,968 |

### Kaggle Training Summary (`Tesla T4`, `PyTorch 2.11.0+cu130`)

| Stage | Details | Result |
| --- | --- | --- |
| **Tokenizer** | Pure-Python Byte-Level BPE (UTF-8, EN + Bangla + emoji) | `4,096` vocab, `3,832` merges, exact round-trip verified |
| **Stage 1 Pretraining** | `21.6M` train tokens, `1.13M` unseen val tokens, `12,000` steps (`~74 min`), `5.68 GB` peak VRAM | Train loss `8.3501 -> 1.4515`, Val loss `2.6136 -> 1.5576` |
| **Stage 2 SFT** | `8,146` train / `200` val samples, `8` epochs, assistant-only masked loss, safe prompt truncation | Best val loss `3.0464` (epoch 5), saved `personal_loss=0.0403` (epoch 8) |
| **Export** | Flat `float16` weights (`56` verified tensors) and PyTorch checkpoint | `lolo_float16.bin` (`21.01 MB`), `lolo_sft_ckpt.pt` (`44.08 MB`) |

Public raw text datasets (`roneneldan/TinyStories`, a GPT-generated synthetic English corpus, and `databricks/databricks-dolly-15k`, CC-BY-SA-3.0) were used strictly as raw text. No pretrained model weights or API endpoints were loaded.

---

## SillyRAG v1.0 Retrieval Ablation

Evaluated locally via `python -B scripts/eval_rag.py` on a custom 40-query portfolio set (`39` retrieval queries across English, paraphrases, Banglish, Bangla, relational, and compound queries, plus `1` secret-guard check) over `22` documents, `73` hierarchical chunks, and `34` triplets.

| Experiment | Recall@3 | Precision@3 | Recall@5 | Precision@5 | MRR@10 | nDCG@10 | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (Fixed/Section) | 0.949 | 0.342 | 0.987 | 0.215 | 0.941 | 0.947 | 0.027 |
| TF-IDF (Fixed/Section) | 0.949 | 0.342 | 0.987 | 0.215 | 0.928 | 0.937 | 0.052 |
| RRF Hybrid (Section) | 0.949 | 0.342 | 0.987 | 0.215 | 0.928 | 0.941 | 0.461 |
| Hierarchical + Entropy RRF | 0.974 | 0.350 | 0.987 | 0.215 | 0.906 | 0.925 | 1.249 |
| Hier + Graph RRF + Triplets | 0.974 | 0.350 | 0.987 | 0.215 | 0.902 | 0.920 | 1.789 |
| **Full Adaptive SillyRAG** | **1.000** | **0.367** | **1.000** | **0.221** | **0.949** | **0.958** | **1.496** |

Metrics follow standard IR definitions inspired by MIRAGE; this is a custom portfolio evaluation set and not a reproduction of the official MIRAGE Wikipedia benchmark.

---

## Key Capabilities

- **Bilingual Understanding**: Handles English, Banglish, and Bangla queries, including alternate spellings (`Labonno`, `Sur`) and domain synonyms (`khabar`, `paniyo`, `rong`, `ful`, `porashona`).
- **Grounded Accuracy**: Project, research, education, CGPA, DOI, and personal queries are grounded directly to verified KB documents to prevent small-model hallucinations.
- **Natural Conversation**: Supports casual greetings, farewells, jokes, compliments, witty banter, and classy clapbacks with per-session anti-repeat variety.
- **Privacy by Design**: Chat history and optional name recall live strictly in each visitor's own browser `localStorage` and request context. The backend is stateless with no shared database.
- **Safety and Abstention**: Refuses credential/secret requests and politely abstains on unrelated world trivia.

---

## Repository Structure

```text
Lolo/
├── lolo/
│   ├── config.py             # Model presets (toy, mini, small) and special tokens
│   ├── tokenizer.py          # Pure-Python Byte-Level BPE tokenizer
│   ├── model.py              # Decoder-only Transformer (RMSNorm, RoPE, GQA, SwiGLU)
│   ├── dataset.py            # PretrainDataset and ChatSFTDataset (safe truncation)
│   ├── generate.py           # KV-cached streaming generation
│   ├── inference.py          # LoloEngine (routing, grounding, memory, banter, LLM)
│   ├── export.py             # float16 binary + manifest exporter
│   └── sillyrag/             # Chunking, sparse RRF, triplet graph, router, eval
├── hf_space/
│   ├── app.py                # Live Hugging Face Space API (Gradio + FastAPI)
│   └── requirements.txt      # Space runtime dependencies
├── web/
│   ├── assets/lolo-icon.png  # Lolo mascot icon
│   ├── index.html            # Standalone monochrome chat interface
│   ├── style.css             # Dark and light monochrome theme
│   ├── config.js             # Backend endpoint configuration
│   ├── lolo3d.js             # Interactive 3D Lolo mascot with expressions and touch physics
│   └── app.js                # Chat client, About Lolo page, EN/Bangla and theme toggles
├── data/                     # Curated KB, SFT JSONL, triplets, and eval queries
├── scripts/                  # Train, finetune, CLI chat, local server, RAG eval
├── tests/test_sanity.py      # Syntax, tokenizer, RAG, bilingual, and edge-case tests
├── kaggle/lolo-ai.ipynb      # Executed Kaggle Tesla T4 training notebook (51 cells)
├── docs/architecture/
│   └── Lolo_Architecture_Paper_HD.png  # Verified research-paper architecture diagram
├── wrangler.jsonc            # Cloudflare Workers static deployment config
├── Dockerfile                # Optional Docker deployment (PORT=7860)
└── requirements.txt          # Minimal runtime dependencies
```

---

## Local Verification

```powershell
# Run full sanity, bilingual (12/12), secret guard, and edge-case tests
python -B tests/test_sanity.py

# Run the SillyRAG v1.0 ablation benchmark
python -B scripts/eval_rag.py

# Start the local web app and API server
python scripts/serve.py --port 8000
```

## API Contract

- **Health**: `GET https://labony-lolo.hf.space/health`
- **Chat**: `POST https://labony-lolo.hf.space/api/chat`

```json
// Request
{ "messages": [{ "role": "user", "content": "What is BanglaVoice DOI?" }] }

// Response
{
  "choices": [{ "message": { "role": "assistant", "content": "..." } }],
  "sources": [{ "id": "paper_banglavoice", "title": "BanglaVoice (Published Elsevier Paper)", "score": 1.0 }],
  "route": "verified_fact",
  "mode": "hybrid_sillyrag_transformer"
}
```

---

## Author

**Labony Sur**  
B.Sc. in Computer Science and Engineering (AI Specialization), Daffodil International University  
[Portfolio](https://labony-sur.vercel.app) &nbsp;&middot;&nbsp; [GitHub](https://github.com/labonysur-cloud) &nbsp;&middot;&nbsp; [Hugging Face](https://huggingface.co/Labony)
