# Lolo: SillyLM and SillyRAG v1.0

<p align="center">
  <img src="web/assets/lolo-icon.png" alt="Lolo mascot" width="112" />
</p>

Lolo is a lightweight conversational AI project built from scratch by Labony Sur without external LLM APIs, pretrained model weights, or pretrained embedding models. The repository separates three distinct components:

- **Lolo**: Visual identity and standalone web chat interface (`web/`), designed to be hosted on Cloudflare Pages or Workers.
- **SillyLM**: Randomly initialized decoder-only Transformer (`lolo/model.py`) with a custom pure-Python Byte-Level BPE tokenizer (`lolo/tokenizer.py`).
- **SillyRAG v1.0**: Pretrained-model-free hybrid sparse and graph-augmented retrieval pipeline (`lolo/sillyrag/`).

> **Project Status**: Live and verified end-to-end. SillyLM (`11,015,040` parameters trained on Kaggle `Tesla T4`), custom Byte-Level BPE tokenizer, SillyRAG v1.0, standalone bilingual inference engine (`lolo/inference.py`), `12/12` bilingual regression tests, Hugging Face Model Hub (`Labony/Lolo`), Hugging Face Space API (`labony-lolo.hf.space`), and Cloudflare Workers web application (`lolo.labonysur473.workers.dev`) are all deployed and operational.

## Live Links

- **Live Web App (Cloudflare Workers)**: [lolo.labonysur473.workers.dev](https://lolo.labonysur473.workers.dev/)
- **Hugging Face Model Hub**: [huggingface.co/Labony/Lolo](https://huggingface.co/Labony/Lolo)
- **Hugging Face Space API**: [huggingface.co/spaces/Labony/lolo](https://huggingface.co/spaces/Labony/lolo) (`https://labony-lolo.hf.space/health`)
- **GitHub Repository**: [github.com/labonysur-cloud/Lolo](https://github.com/labonysur-cloud/Lolo)

---

## Interface Preview

Standalone monochrome web chat interface (`web/`) with dark and light modes, English and Bangla language switching, casual greetings, source chips, and floating Lolo mascot icon.

<p align="center">
  <img src="docs/lolo-interface.png" alt="Lolo standalone web chat interface in light mode showing bilingual chat and retrieved source chips" width="820" />
</p>

---

## System Architecture

```mermaid
flowchart LR
    User["User Browser"] --> Web["Lolo Web App<br/>(Cloudflare Pages / Workers)"]
    Web -- "POST /api/chat" --> API["Inference Backend<br/>(Hugging Face Spaces, Docker)"]
    API --> Guard["Secret Guard &<br/>Query Router"]
    Guard -- "greeting / sensitive" --> Reply["Direct Response"]
    Guard -- "simple / relational / compound" --> RAG["SillyRAG v1.0<br/>(BM25 + TF-IDF + Char3 + Graph)"]
    RAG -- "grounded context + triplets" --> LLM["SillyLM Transformer<br/>(From-Scratch Weights)"]
    RAG -. "extractive fallback<br/>(if weights absent)" .-> Reply
    LLM --> Reply
    Reply --> Web
```

---

## SillyLM Transformer Architecture

SillyLM is a modern decoder-only causal language model implemented in pure PyTorch (`lolo/model.py`) with zero Hugging Face model dependencies. All weights are randomly initialized with GPT-2/LLaMA-style scaled residual initialization on `w_o` and `w_down`.

```mermaid
flowchart TD
    In["Token IDs (B, T)"] --> Emb["Token Embedding + Dropout<br/>(vocab_size x n_embd)"]
    Emb --> BlockStart

    subgraph Block["Transformer Block (repeated n_layer times)"]
        BlockStart["Residual Stream x"] --> N1["RMSNorm"]
        N1 --> Attn["Grouped-Query Causal Self-Attention<br/>(Q: n_head, K/V: n_kv_head)"]
        RoPE["RoPE cos/sin rotation<br/>(relative positions)"] --> Attn
        Cache["Optional KV Cache<br/>(incremental decoding)"] --> Attn
        Attn --> Add1["x = x + AttnOut"]
        Add1 --> N2["RMSNorm"]
        N2 --> Gate["SwiGLU FFN<br/>down(silu(gate(x)) * up(x))"]
        Gate --> Add2["x = x + FFNOut"]
    end

    Add2 --> NF["Final RMSNorm"]
    NF --> Head["Linear LM Head<br/>(weight-tied to Token Embedding)"]
    Head --> Out["Logits (B, T, vocab_size)"]
```

### Model Presets (`lolo/config.py`)

Parameter counts below are computed by `LoloConfig.estimate_params()` and match `LoloTransformer.count_parameters()`.

| Preset | `vocab_size` | `block_size` | `n_layer` | `n_head` | `n_kv_head` | `n_embd` | `ffn_hidden_dim` | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `toy` | 1024 | 128 | 4 | 4 | 2 | 128 | 384 | 918,656 |
| `mini` | 4096 | 512 | 6 | 6 | 2 | 384 | 1024 | 11,015,040 |
| `small` | 8192 | 512 | 8 | 8 | 4 | 512 | 1408 | 27,795,968 |

### Key Implementation Details

- **Tokenizer (`lolo/tokenizer.py`)**: Pure-Python Byte-Level BPE over UTF-8 bytes with regex pre-tokenization and 8 reserved special tokens (`<|pad|>`, `<|unk|>`, `<|bos|>`, `<|eos|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`). Encodes English, Bangla, punctuation, and emojis with exact round-trip decoding and zero unknown-token loss.
- **Normalization & Position**: Custom `RMSNorm` and precomputed Rotary Positional Embeddings (`RoPE`) applied to Query and Key heads.
- **Attention**: Grouped-Query Attention (GQA) using `F.scaled_dot_product_attention` during training and an explicit causal path with KV-caching during token-by-token generation.
- **Training Pipeline (`scripts/pretrain.py`, `scripts/finetune.py`)**:
  - Stage 1 pretraining uses AdamW, cosine learning-rate decay with linear warmup, gradient accumulation, gradient clipping, compute-capability-aware AMP (`bfloat16` on Ampere+, `float16` on T4), and resumable checkpoints containing model, optimizer, and scaler states.
  - Stage 2 supervised fine-tuning (`lolo/dataset.py`) applies cross-entropy loss masking (`-100`) so gradients are computed only on `<|assistant|> ... <|end|>` tokens. If a sample exceeds `block_size`, the system/RAG context is trimmed first so the user question and assistant reply are preserved.
- **Dataset Provenance**: Public raw text datasets used during Kaggle training (`roneneldan/TinyStories`, a GPT-generated synthetic text corpus, and `databricks/databricks-dolly-15k`, CC-BY-SA-3.0) are used solely as raw text data. No pretrained model weights or API endpoints are loaded.
- **Inference (`lolo/generate.py`)**: Supports KV-cached streaming decoding with temperature, top-k, top-p nucleus sampling, and repetition penalty.
- **Export (`lolo/export.py`)**: Exports trained checkpoints to a flat `float16` binary (`lolo_float16.bin`) with a tensor `manifest.json` while omitting the duplicated weight-tied LM head tensor.

---

## SillyRAG v1.0 Pipeline

SillyRAG v1.0 (`lolo/sillyrag/`) is a zero-API, zero-embedding-model retrieval engine written in pure Python. It improves factual grounding for a small language model without relying on neural encoders.

```mermaid
flowchart TD
    Q["User Query"] --> Router["Adaptive Query Router<br/>(query.py)"]
    Router -- "sensitive" --> Block["Refusal Guard"]
    Router -- "greeting" --> Greet["Direct Greeting"]
    Router -- "compound" --> Decomp["Rule-Based Decomposition<br/>+ Query Expansion"]
    Router -- "simple / relational" --> Expand["Deterministic Query Expansion"]

    Decomp --> Sparse["Hierarchical Sparse Index<br/>(Section -> Paragraph -> Sentence)"]
    Expand --> Sparse

    Sparse --> Fusion["Weighted Reciprocal Rank Fusion<br/>BM25 + TF-IDF + Char 3-gram<br/>(entropy-based confidence weights)"]
    Fusion --> Promote["Parent Document Promotion"]

    Promote -- "relational / compound" --> Graph["GeAR-Style Graph Expansion<br/>+ RRF Re-ranking (graph.py)"]
    Promote -- "simple" --> Pack["Context Builder + Citations"]
    Graph --> Pack
    Triplets["Triplet Matching<br/>(34 S-R-O facts)"] --> Pack
    Pack --> Gen["SillyLM Generation<br/>(or extractive fallback)"]
```

### Research Inspirations (Sparse / Rule-Based Adaptations)

This implementation adapts selected concepts without reproducing the pretrained neural components of the original papers:

- **UMG-RAG (2026 sparse adaptation)**: Multi-granularity chunking (`section`, `paragraph`, `sentence`), entropy-inspired ranking confidence, and parent promotion.
- **Reciprocal Rank Fusion (RRF)**: Combines BM25, TF-IDF cosine, and character 3-gram cosine rankings via `sum_r weight_r / (k + rank_r(d))`.
- **GeAR (ACL 2025 Findings adaptation)**: BM25/RRF-seeded 1-hop entity graph expansion fused back via RRF.
- **T2RAG (ACL 2026 Findings adaptation)**: Structured `(subject, relation, object)` atomic triplets in `data/triplets.jsonl`.
- **UniRAG / EA-GraphRAG (2025-2026 adaptation)**: Deterministic query router that invokes graph expansion only for relational or compound queries.
- **Question Decomposition (ACL SRW 2025 adaptation)**: Rule-based splitting of multi-part queries with per-sub-query promotion and round-robin evidence interleaving.

### Measured Retrieval Ablation (`python -B scripts/eval_rag.py`)

Evaluated locally on a custom 40-query portfolio test set (`data/eval_queries.jsonl`: 39 retrieval queries spanning direct English, paraphrases, Banglish, Bangla, relational, and compound queries, plus 1 sensitive-query guard check). Metrics follow standard IR definitions inspired by MIRAGE, but this is a custom portfolio benchmark and **not** a reproduction of the official MIRAGE Wikipedia benchmark.

Knowledge base size: `22` documents, `73` hierarchical chunks, `34` triplets.

| Experiment | Recall@3 | Precision@3 | Recall@5 | Precision@5 | MRR@10 | nDCG@10 | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (Fixed/Section) | 0.949 | 0.342 | 0.987 | 0.215 | 0.941 | 0.947 | 0.027 |
| TF-IDF (Fixed/Section) | 0.949 | 0.342 | 0.987 | 0.215 | 0.928 | 0.937 | 0.052 |
| RRF Hybrid (Section) | 0.949 | 0.342 | 0.987 | 0.215 | 0.928 | 0.941 | 0.461 |
| Hierarchical + Entropy RRF | 0.974 | 0.350 | 0.987 | 0.215 | 0.906 | 0.925 | 1.249 |
| Hier + Graph RRF + Triplets | 0.974 | 0.350 | 0.987 | 0.215 | 0.902 | 0.920 | 1.789 |
| **Full Adaptive SillyRAG** | **1.000** | **0.367** | **1.000** | **0.221** | **0.949** | **0.958** | **1.496** |

**Interpretation**: Full Adaptive SillyRAG achieves the highest score across every retrieval metric (`Recall@3=1.000`, `Precision@3=0.367`, `Recall@5=1.000`, `Precision@5=0.221`, `MRR@10=0.949`, `nDCG@10=0.958`) at `1.496 ms/query` on CPU, outperforming plain BM25 (`MRR@10=0.941`, `nDCG@10=0.947`) after adding Banglish synonym expansion (`khabar`, `paniyo`, `rong`, `ful`, `porashona`). Expanding the evaluation set with larger hard-negative pools and independently authored held-out queries is planned as future work.

---

## Repository Structure

```text
Lolo/
├── lolo/
│   ├── config.py             # Model presets (toy, mini, small) and special tokens
│   ├── tokenizer.py          # From-scratch Byte-Level BPE tokenizer
│   ├── model.py              # Decoder-only Transformer (RMSNorm, RoPE, GQA, SwiGLU)
│   ├── dataset.py            # PretrainDataset and ChatSFTDataset (safe truncation)
│   ├── generate.py           # KV-cached streaming text generation
│   ├── inference.py          # Standalone LoloEngine (bilingual KB + SillyRAG + SillyLM)
│   ├── export.py             # float16 binary + manifest exporter
│   └── sillyrag/
│       ├── chunking.py       # Hierarchical Section -> Paragraph -> Sentence chunker
│       ├── sparse.py         # BM25, TF-IDF, Char 3-gram, entropy weights, RRF
│       ├── graph.py          # Triplet store and GeAR-style graph expansion
│       ├── query.py          # Query classifier, expansion, decomposition, secret guard
│       ├── pipeline.py       # End-to-end SillyRAG v1.0 pipeline
│       └── eval.py           # Retrieval metrics and RAG-1..RAG-6 ablation runner
├── data/
│   ├── build_dataset.py      # SFT JSONL validator
│   ├── labony_sft.jsonl      # 64 curated conversational examples
│   ├── knowledge_base.jsonl  # 22 structured portfolio knowledge documents
│   ├── triplets.jsonl        # 34 curated (subject, relation, object) triplets
│   └── eval_queries.jsonl    # 40 custom evaluation queries
├── scripts/
│   ├── train_tokenizer.py    # Train scratch BPE tokenizer
│   ├── pretrain.py           # Stage 1 pretraining (resumable, T4-safe AMP)
│   ├── finetune.py           # Stage 2 SFT fine-tuning
│   ├── chat_cli.py           # Interactive terminal chat
│   ├── serve.py              # Zero-framework HTTP server (POST /api/chat + web UI)
│   └── eval_rag.py           # Run RAG-1..RAG-6 ablation benchmark
├── hf_space/
│   ├── app.py                # Live Hugging Face Space backend (Gradio + FastAPI /api/chat)
│   └── requirements.txt      # Space runtime dependencies
├── docs/
│   └── lolo-interface.png    # Verified screenshot of the standalone web interface
├── web/
│   ├── assets/lolo-icon.png  # Lolo mascot icon
│   ├── index.html            # Standalone full-page chat interface
│   ├── style.css             # Monochrome black-and-white theme (dark and light modes)
│   ├── config.js             # Single-line backend endpoint configuration
│   └── app.js                # Chat client, EN/Bangla toggle, theme toggle, source chips
├── tests/
│   └── test_sanity.py        # Syntax, config, tokenizer, SillyRAG, and optional torch tests
├── Dockerfile                # Hugging Face Spaces deployment (PORT=7860)
├── requirements.txt          # Minimal runtime dependencies (numpy, torch)
└── .gitignore                # Excludes checkpoints, raw corpora, caches, and secrets
```

---

## Local Verification and Preview

```powershell
# 1. Run sanity checks (no GPU required)
python -B tests/test_sanity.py

# 2. Reproduce the SillyRAG v1.0 ablation benchmark
python -B scripts/eval_rag.py

# 3. Launch the standalone Lolo web interface locally
python scripts/serve.py --port 8000
```

Open `http://localhost:8000` in a browser. When trained checkpoints are not yet present in `artifacts/`, `scripts/serve.py` runs in `sillyrag_preview` mode using grounded extractive answers. After placing `lolo_sft_ckpt.pt` and `tokenizer.json` in `artifacts/`, it automatically switches to `hybrid_sillyrag_transformer` mode.

---

## Verified Kaggle Training Results (`mini` preset)

Trained from random initialization on a single Kaggle `Tesla T4` GPU (`PyTorch 2.11.0+cu130`) with zero pretrained weights or APIs:

| Metric | Verified Value |
| --- | --- |
| Trained config (`manifest.json`) | `vocab_size=4096`, `block_size=512`, `n_layer=6`, `n_head=6`, `n_kv_head=2`, `n_embd=384`, `ffn_hidden_dim=1024`, `tie_weights=true` |
| Parameters | `11,015,040` |
| Tokenizer | Byte-Level BPE (`4,096` vocab, `3,832` merges, EN + Bangla + emoji round-trip verified) |
| Stage 1 Pretraining | `21,605,353` train tokens, `1,127,299` unseen val tokens, `12,000` steps (`~74 min`), `0.350 s/step`, peak VRAM `5.68 GB` |
| Stage 1 Loss | Train `8.3501 -> 1.4515`, Unseen Val `2.6136 -> 1.5576` (best saved at step 12,000) |
| Stage 2 SFT | `8,146` train / `200` val samples, `8` epochs (`val_loss` best `3.0464` at epoch 5; saved checkpoint `personal_loss=0.0403` at epoch 8) |
| Export | `lolo_float16.bin` (`21.01 MB`, `56` verified tensors), `lolo_sft_ckpt.pt` (`44.08 MB`), `lolo_final_bundle.zip` (`102.23 MB`) |
| Bilingual Regression Tests | `12/12` passed across English, Banglish, and Bangla (favorite drink, education, CGPA, and 14 documented projects) |

## Live Free Hosting Architecture

All three components are deployed on free tiers with zero paid APIs:

1. **Model Weights (Hugging Face Model Hub)**: [huggingface.co/Labony/Lolo](https://huggingface.co/Labony/Lolo) hosts `lolo_sft_ckpt.pt`, `lolo_float16.bin`, `manifest.json`, `tokenizer.json`, `lolo_test_results.json`, and the Model Card (`README.md`).
2. **Inference Backend (Hugging Face Spaces, Gradio + FastAPI)**: [huggingface.co/spaces/Labony/lolo](https://huggingface.co/spaces/Labony/lolo) downloads weights automatically from `Labony/Lolo` and serves:
   - `GET https://labony-lolo.hf.space/health` returning `{"status": "ok", "mode": "hybrid_sillyrag_transformer"}`
   - `POST https://labony-lolo.hf.space/api/chat` accepting `{"messages": [{"role": "user", "content": "..."}]}` and returning `{"choices": [{"message": {"role": "assistant", "content": "..."}}], "sources": [...], "route": "...", "mode": "..."}`
3. **Standalone Web App (Cloudflare Workers)**: [lolo.labonysur473.workers.dev](https://lolo.labonysur473.workers.dev/) serves `web/` as static assets via `wrangler.jsonc`, wired to `https://labony-lolo.hf.space` in `web/config.js`.

---

## Security and Hygiene

- No API keys, passwords, tokens, or `.env` files are stored in this repository.
- Large model checkpoints (`*.pt`, `*.bin`, `*.safetensors`, `*.zip`) and downloaded training corpora are excluded by `.gitignore`.
- The backend includes a keyword-based guard refusing requests for credentials, API keys, and `.env` contents, and sensitive data is never placed in the knowledge base.

---

## Author

**Labony Sur**  
B.Sc. in Computer Science and Engineering (AI Specialization), Daffodil International University  
Portfolio: [labony-sur.vercel.app](https://labony-sur.vercel.app) | GitHub: [github.com/labonysur-cloud](https://github.com/labonysur-cloud)
