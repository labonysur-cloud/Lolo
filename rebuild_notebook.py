import json

NL = "\n"

def make_source(text):
    lines = text.split(NL)
    if len(lines) == 1:
        return [lines[0]]
    return [l + NL for l in lines[:-1]] + [lines[-1]]

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": make_source(text)}

def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": make_source(text)}

cells = []

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 1
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 1: Install and Import Libraries"))

cells.append(code_cell(NL.join([
    "!pip install -q torch requests beautifulsoup4 matplotlib seaborn scikit-learn huggingface_hub duckduckgo-search",
    "",
    "import torch",
    "import torch.nn as nn",
    "from torch.nn import functional as F",
    "import math, os, json, uuid, requests",
    "import matplotlib.pyplot as plt",
    "import seaborn as sns",
    "import numpy as np",
    "from bs4 import BeautifulSoup",
    "from duckduckgo_search import DDGS",
    "",
    'print("PyTorch version:", torch.__version__)',
    'print("CUDA available:", torch.cuda.is_available())',
])))

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 2
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 2: Load Dataset from Kaggle"))

cells.append(code_cell(NL.join([
    'KAGGLE_DATA_PATH = "/kaggle/input/lolo-dataset/"',
    "",
    "if not os.path.exists(KAGGLE_DATA_PATH):",
    '    KAGGLE_DATA_PATH = "./"',
    '    print("Local mode: using current directory")',
    "else:",
    '    print("Kaggle mode: dataset found at", KAGGLE_DATA_PATH)',
    "",
    'with open(os.path.join(KAGGLE_DATA_PATH, "train.txt"), "r", encoding="utf-8") as f:',
    "    train_text = f.read()",
    "",
    'with open(os.path.join(KAGGLE_DATA_PATH, "val.txt"), "r", encoding="utf-8") as f:',
    "    val_text = f.read()",
    "",
    "dataset_text = train_text + val_text",
    'print(f"Train characters : {len(train_text):,}")',
    'print(f"Val characters   : {len(val_text):,}")',
    'print(f"Total characters : {len(dataset_text):,}")',
])))

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 3
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 3: Tokenizer (Character-Level)"))

cells.append(code_cell(NL.join([
    "chars = sorted(list(set(dataset_text)))",
    "vocab_size = len(chars)",
    'print(f"Vocabulary size: {vocab_size} unique characters")',
    "",
    "stoi = {ch: i for i, ch in enumerate(chars)}",
    "itos = {i: ch for i, ch in enumerate(chars)}",
    "",
    "def encode(s):",
    "    return [stoi.get(c, 0) for c in s]",
    "",
    "def decode(l):",
    '    return "".join([itos.get(i, "?") for i in l])',
    "",
    "train_data = torch.tensor(encode(train_text), dtype=torch.long)",
    "val_data   = torch.tensor(encode(val_text),   dtype=torch.long)",
    'print("Tokenization complete.")',
    'print("Train tensor shape:", train_data.shape)',
])))

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 4
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 4: Hyperparameter Configuration"))

cells.append(code_cell(NL.join([
    "# Model architecture",
    "n_embd    = 128",
    "n_head    = 4",
    "n_layer   = 4",
    "block_size = 128",
    "dropout   = 0.1",
    "",
    "# Training schedule",
    "batch_size    = 32",
    "max_iters     = 12000",
    "eval_interval = 500",
    "eval_iters    = 200",
    "learning_rate = 5e-4",
    "",
    "# Device",
    'device = "cuda" if torch.cuda.is_available() else "cpu"',
    'print(f"Training on: {device.upper()}")',
    "",
    "# Batch sampler",
    "def get_batch(split):",
    '    data = train_data if split == "train" else val_data',
    "    ix   = torch.randint(len(data) - block_size, (batch_size,))",
    "    x    = torch.stack([data[i : i + block_size]         for i in ix])",
    "    y    = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])",
    "    return x.to(device), y.to(device)",
    "",
    "# Replay buffer for sleep consolidation",
    "replay_buffer = []",
    'print("Configuration complete. All variables defined.")',
])))

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 5
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 5: Save Path and Hugging Face Token Setup"))

cells.append(code_cell(NL.join([
    'save_path = "/kaggle/working/lolo_tiny_llm.pt"',
    "HF_TOKEN  = None",
    'HF_REPO   = "labony-sur/lolo-portfolio-ai"',
    'SPACE_ID  = "labony-sur/lolo-portfolio-chat"',
    "",
    "try:",
    "    from kaggle_secrets import UserSecretsClient",
    '    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")',
    '    print("HF token loaded from Kaggle Secrets.")',
    "except Exception:",
    '    print("No HF_TOKEN found. Model will be saved to /kaggle/working/ only.")',
    '    print("Add Kaggle Secret named HF_TOKEN to enable auto-push.")',
    "",
    'print(f"Save path : {save_path}")',
    'print(f"HF repo   : {HF_REPO}")',
])))

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 6
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 6: Transformer Architecture"))

cells.append(code_cell(NL.join([
    "class Head(nn.Module):",
    "    def __init__(self, head_size):",
    "        super().__init__()",
    "        self.key   = nn.Linear(n_embd, head_size, bias=False)",
    "        self.query = nn.Linear(n_embd, head_size, bias=False)",
    "        self.value = nn.Linear(n_embd, head_size, bias=False)",
    '        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))',
    "        self.dropout = nn.Dropout(dropout)",
    "    def forward(self, x):",
    "        B, T, C = x.shape",
    "        wei = (self.query(x) @ self.key(x).transpose(-2,-1)) * C**-0.5",
    '        wei = wei.masked_fill(self.tril[:T,:T]==0, float("-inf"))',
    "        wei = F.softmax(wei, dim=-1)",
    "        return self.dropout(wei) @ self.value(x)",
    "",
    "class MultiHeadAttention(nn.Module):",
    "    def __init__(self, num_heads, head_size):",
    "        super().__init__()",
    "        self.heads   = nn.ModuleList([Head(head_size) for _ in range(num_heads)])",
    "        self.proj    = nn.Linear(n_embd, n_embd)",
    "        self.dropout = nn.Dropout(dropout)",
    "    def forward(self, x):",
    "        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))",
    "",
    "class FeedForward(nn.Module):",
    "    def __init__(self, n_embd):",
    "        super().__init__()",
    "        self.net = nn.Sequential(",
    "            nn.Linear(n_embd, 4*n_embd), nn.ReLU(),",
    "            nn.Linear(4*n_embd, n_embd), nn.Dropout(dropout))",
    "    def forward(self, x):",
    "        return self.net(x)",
    "",
    "class Block(nn.Module):",
    "    def __init__(self, n_embd, n_head):",
    "        super().__init__()",
    "        h = n_embd // n_head",
    "        self.sa   = MultiHeadAttention(n_head, h)",
    "        self.ffwd = FeedForward(n_embd)",
    "        self.ln1  = nn.LayerNorm(n_embd)",
    "        self.ln2  = nn.LayerNorm(n_embd)",
    "    def forward(self, x):",
    "        x = x + self.sa(self.ln1(x))",
    "        return x + self.ffwd(self.ln2(x))",
    "",
    "class LoloLanguageModel(nn.Module):",
    "    def __init__(self):",
    "        super().__init__()",
    "        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)",
    "        self.position_embedding_table = nn.Embedding(block_size, n_embd)",
    "        self.blocks  = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])",
    "        self.ln_f    = nn.LayerNorm(n_embd)",
    "        self.lm_head = nn.Linear(n_embd, vocab_size)",
    "    def forward(self, idx, targets=None):",
    "        B, T = idx.shape",
    "        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=device))",
    "        x = self.ln_f(self.blocks(x))",
    "        logits = self.lm_head(x)",
    "        loss = None",
    "        if targets is not None:",
    "            B, T, C = logits.shape",
    "            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))",
    "        return logits, loss",
    "    @torch.no_grad()",
    "    def generate(self, idx, max_new_tokens, temperature=0.8):",
    "        for _ in range(max_new_tokens):",
    "            idx_cond = idx[:, -block_size:]",
    "            logits, _ = self(idx_cond)",
    "            probs = F.softmax(logits[:,-1,:] / temperature, dim=-1)",
    "            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)",
    "        return idx",
    "",
    "model = LoloLanguageModel().to(device)",
    "total_params = sum(p.numel() for p in model.parameters())",
    'print(f"Model created. Parameters: {total_params/1e6:.2f}M")',
])))

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 7
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 7: Training Loop with Telemetry and Sleep Consolidation Replay"))

cells.append(code_cell(NL.join([
    "optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)",
    "",
    "iters_history      = []",
    "train_loss_history = []",
    "val_loss_history   = []",
    "",
    "if os.path.exists(save_path):",
    "    model.load_state_dict(torch.load(save_path, map_location=device))",
    '    print("Resumed from checkpoint:", save_path)',
    "else:",
    '    print("Starting fresh training.")',
    "",
    'print(f"Training for {max_iters} steps on {device.upper()}...")',
    "",
    "for step in range(max_iters):",
    "    model.train()",
    '    xb, yb = get_batch("train")',
    "    logits, loss = model(xb, yb)",
    "",
    "    if loss.item() > 2.5 and len(replay_buffer) < 200:",
    "        replay_buffer.append((xb.detach(), yb.detach()))",
    "",
    "    if step > 0 and step % 300 == 0 and len(replay_buffer) > 0:",
    "        rx, ry = replay_buffer[step % len(replay_buffer)]",
    "        _, replay_loss = model(rx, ry)",
    "        replay_loss.backward()",
    "",
    "    optimizer.zero_grad(set_to_none=True)",
    "    loss.backward()",
    "    optimizer.step()",
    "",
    "    if step % eval_interval == 0 or step == max_iters - 1:",
    "        model.eval()",
    "        tl = torch.zeros(eval_iters)",
    "        vl = torch.zeros(eval_iters)",
    "        with torch.no_grad():",
    "            for k in range(eval_iters):",
    '                x, y = get_batch("train"); _, l = model(x, y); tl[k] = l.item()',
    '                x, y = get_batch("val");   _, l = model(x, y); vl[k] = l.item()',
    "        t_loss = tl.mean().item()",
    "        v_loss = vl.mean().item()",
    '        print(f"Step {step:>6}  |  train: {t_loss:.4f}  |  val: {v_loss:.4f}")',
    "        iters_history.append(step)",
    "        train_loss_history.append(t_loss)",
    "        val_loss_history.append(v_loss)",
    "        torch.save(model.state_dict(), save_path)",
    "",
    'print("Training complete. Checkpoint:", save_path)',
    "",
    "if HF_TOKEN:",
    "    try:",
    "        from huggingface_hub import HfApi",
    "        api = HfApi()",
    "        api.create_repo(repo_id=HF_REPO, token=HF_TOKEN, exist_ok=True, private=False)",
    '        api.upload_file(path_or_fileobj=save_path, path_in_repo="lolo_tiny_llm.pt", repo_id=HF_REPO, token=HF_TOKEN)',
    '        print("Weights pushed to HF:", HF_REPO)',
    "    except Exception as e:",
    '        print("HF push failed:", e)',
])))

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 8
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 8: Training Analytics Dashboard"))

cells.append(code_cell(NL.join([
    "from sklearn.decomposition import PCA",
    'sns.set_theme(style="darkgrid")',
    "fig, axes = plt.subplots(1, 3, figsize=(20, 5))",
    'fig.suptitle("Lolo LLM Training Analytics", fontsize=15, fontweight="bold")',
    "",
    'axes[0].plot(iters_history, train_loss_history, label="Train Loss",      color="teal",  linewidth=2)',
    'axes[0].plot(iters_history, val_loss_history,   label="Validation Loss", color="coral", linewidth=2)',
    'axes[0].set_title("Convergence: Cross-Entropy Loss")',
    'axes[0].set_xlabel("Training Steps")',
    'axes[0].set_ylabel("Loss")',
    "axes[0].legend()",
    "",
    "train_ppl = [math.exp(min(l,20)) for l in train_loss_history]",
    "val_ppl   = [math.exp(min(l,20)) for l in val_loss_history]",
    'axes[1].plot(iters_history, train_ppl, label="Train Perplexity", color="teal",  linewidth=2)',
    'axes[1].plot(iters_history, val_ppl,   label="Val Perplexity",   color="coral", linewidth=2)',
    'axes[1].set_title("Language Fluency: Perplexity")',
    'axes[1].set_xlabel("Training Steps")',
    'axes[1].set_ylabel("Perplexity")',
    "axes[1].legend()",
    "",
    "emb = model.token_embedding_table.weight.detach().cpu().numpy()",
    "emb2d = PCA(n_components=2).fit_transform(emb)",
    'axes[2].scatter(emb2d[:,0], emb2d[:,1], s=30, color="indigo", alpha=0.4, edgecolors="w")',
    "for i in range(vocab_size):",
    "    ch = itos[i]",
    "    if ch.strip() and ch.isprintable() and len(ch)==1:",
    "        axes[2].annotate(ch, (emb2d[i,0], emb2d[i,1]), fontsize=8, alpha=0.85)",
    'axes[2].set_title("Token Embedding Space (PCA 2D)")',
    'axes[2].set_xlabel("PC 1")',
    'axes[2].set_ylabel("PC 2")',
    "",
    "plt.tight_layout()",
    "plt.show()",
    'print("Final val loss:", round(val_loss_history[-1], 4))',
    'print("Final val perplexity:", round(val_ppl[-1], 2))',
])))

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 9
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 9: Inference with RAG, Session-Isolated Memory, and Web Search Fallback"))

# The KB write string uses escaped newlines so json.dump serialises them correctly
kb_content = (
    "Labony Sur is a BSc CSE student at Daffodil International University and an AI/Bioinformatics researcher."
    "\n\n"
    "Kotha is a Banglish compiler built with C99, Flex, and Bison. It has a 265+ opcode stack VM with Mark-and-Sweep GC."
    "\n\n"
    "AstroLongevity analyzes NASA GeneLab data on spaceflight-induced muscle atrophy."
    "\n\n"
    "BanglaVoice was published in Data in Brief (Elsevier Q1). DOI: 10.1016/j.dib.2026.113078."
    "\n\n"
    "Linkieee uses PEFT LoRA on TinyLlama and mGPT for LinkedIn content generation."
    "\n\n"
    "Wiki AI is an offline desktop voice assistant using Faster-Whisper STT and keyword-overlap similarity."
)

cells.append(code_cell(NL.join([
    'KB_DIR = "knowledge_base"',
    "os.makedirs(KB_DIR, exist_ok=True)",
    "",
    'kb_file = os.path.join(KB_DIR, "labony_projects.md")',
    "if not os.path.exists(kb_file):",
    '    with open(kb_file, "w", encoding="utf-8") as f:',
    "        f.write(" + repr(kb_content) + ")",
    "",
    "def rag_retrieve(query):",
    '    best, best_score = "", 0',
    "    qw = set(w.lower() for w in query.split() if len(w) > 3)",
    "    for fname in os.listdir(KB_DIR):",
    '        if not fname.endswith(".md"):',
    "            continue",
    '        with open(os.path.join(KB_DIR, fname), encoding="utf-8") as f:',
    '            for para in f.read().split("\\n\\n"):',
    "                score = len(qw & set(para.lower().split()))",
    "                if score > best_score:",
    "                    best_score, best = score, para",
    '    return best.strip() if best_score >= 2 else ""',
    "",
    "_sessions = {}",
    "",
    "def recall_memory(session_id, query):",
    "    qw = [w for w in query.lower().split() if len(w) > 3]",
    '    for turn in reversed(_sessions.get(session_id, [])):',
    '        if any(w in turn["user"].lower() for w in qw):',
    '            return "Earlier you said: " + repr(turn["user"]) + ". "',
    '    return ""',
    "",
    "def update_memory(session_id, user_msg, lolo_msg):",
    '    _sessions.setdefault(session_id, []).append({"user": user_msg, "lolo": lolo_msg})',
    "    _sessions[session_id] = _sessions[session_id][-20:]",
    "",
    'PORTFOLIO_KEYWORDS = {"labony","lolo","kotha","astro","linkieee","wiki","tingo",',
    '    "bioinformatics","compiler","project","research","skill","university","diu",',
    '    "publication","banglavoice","resume","education","who","your","you"}',
    "",
    "def web_search_fallback(query):",
    "    try:",
    "        with DDGS() as ddgs:",
    "            results = list(ddgs.text(query, max_results=1))",
    "        if results:",
    '            return "[Web]: " + results[0].get("body", "")[:280]',
    "    except Exception as e:",
    '        return f"[Web search unavailable: {e}]"',
    '    return "[Web]: No result found."',
    "",
    'def ask_lolo(prompt, session_id="default"):',
    "    model.eval()",
    "    tokens = set(prompt.lower().split())",
    "    if not (tokens & PORTFOLIO_KEYWORDS):",
    "        answer = web_search_fallback(prompt)",
    "        update_memory(session_id, prompt, answer)",
    "        return answer",
    "    rag_ctx = rag_retrieve(prompt)",
    "    mem_ctx = recall_memory(session_id, prompt)",
    '    ctx = (rag_ctx + "\\n" if rag_ctx else "") + (mem_ctx if mem_ctx else "") + prompt',
    "    ctx_t = torch.tensor(encode(ctx[-block_size:]), dtype=torch.long, device=device).unsqueeze(0)",
    "    out   = model.generate(ctx_t, max_new_tokens=200, temperature=0.8)[0].tolist()",
    "    answer = decode(out[len(encode(ctx)):])",
    "    update_memory(session_id, prompt, answer)",
    "    return answer",
    "",
    "session_a = str(uuid.uuid4())",
    "session_b = str(uuid.uuid4())",
    'print("-"*60)',
    'print("[Session A] Who is Labony Sur?")',
    'print(ask_lolo("Who is Labony Sur?", session_a))',
    'print("-"*60)',
    'print("[Session B] My favorite color is neon blue.")',
    'print(ask_lolo("My favorite color is neon blue.", session_b))',
    'print("-"*60)',
    'print("[Session A] Do you remember my favorite color? (should NOT recall Session B)")',
    'print(ask_lolo("Do you remember my favorite color?", session_a))',
    'print("-"*60)',
    'print("[Session A] What is the capital of France? (web search)")',
    'print(ask_lolo("What is the capital of France?", session_a))',
])))

# ─────────────────────────────────────────────────────────────────────────────
# CELL PAIR 10
# Build app.py content as a list of plain strings, repr()-encoded, so
# there are ZERO nested quotes or special escaping issues.
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md_cell("### Step 10: Generate Self-Contained app.py and Deploy to Hugging Face Spaces"))

APP_LINES = [
    "import torch",
    "import torch.nn as nn",
    "from torch.nn import functional as F",
    "import gradio as gr",
    "import os, json, uuid",
    "from huggingface_hub import hf_hub_download",
    "from duckduckgo_search import DDGS",
    "",
    "# -- Hyperparameters (must match training exactly) -------------------------",
    "n_embd     = 128",
    "n_head     = 4",
    "n_layer    = 4",
    "block_size = 128",
    "dropout    = 0.1",
    'device     = "cpu"',
    "",
    "# -- Load vocabulary from Hub ----------------------------------------------",
    'REPO = "labony-sur/lolo-portfolio-ai"',
    "",
    'vocab_path = hf_hub_download(repo_id=REPO, filename="vocab.txt")',
    'with open(vocab_path, encoding="utf-8") as f:',
    "    chars = list(f.read())",
    "vocab_size = len(chars)",
    "stoi = {ch: i for i, ch in enumerate(chars)}",
    "itos = {i: ch for i, ch in enumerate(chars)}",
    "encode = lambda s: [stoi.get(c, 0) for c in s]",
    'decode = lambda l: "".join([itos.get(i, "?") for i in l])',
    "",
    "# -- Model architecture ----------------------------------------------------",
    "class Head(nn.Module):",
    "    def __init__(self, head_size):",
    "        super().__init__()",
    "        self.key   = nn.Linear(n_embd, head_size, bias=False)",
    "        self.query = nn.Linear(n_embd, head_size, bias=False)",
    "        self.value = nn.Linear(n_embd, head_size, bias=False)",
    '        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))',
    "        self.dropout = nn.Dropout(dropout)",
    "    def forward(self, x):",
    "        B, T, C = x.shape",
    "        wei = (self.query(x) @ self.key(x).transpose(-2,-1)) * C**-0.5",
    '        wei = wei.masked_fill(self.tril[:T,:T]==0, float("-inf"))',
    "        wei = F.softmax(wei, dim=-1)",
    "        return self.dropout(wei) @ self.value(x)",
    "",
    "class MultiHeadAttention(nn.Module):",
    "    def __init__(self, num_heads, head_size):",
    "        super().__init__()",
    "        self.heads   = nn.ModuleList([Head(head_size) for _ in range(num_heads)])",
    "        self.proj    = nn.Linear(n_embd, n_embd)",
    "        self.dropout = nn.Dropout(dropout)",
    "    def forward(self, x):",
    "        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))",
    "",
    "class FeedForward(nn.Module):",
    "    def __init__(self, n_embd):",
    "        super().__init__()",
    "        self.net = nn.Sequential(",
    "            nn.Linear(n_embd, 4*n_embd), nn.ReLU(),",
    "            nn.Linear(4*n_embd, n_embd), nn.Dropout(dropout))",
    "    def forward(self, x):",
    "        return self.net(x)",
    "",
    "class Block(nn.Module):",
    "    def __init__(self, n_embd, n_head):",
    "        super().__init__()",
    "        h = n_embd // n_head",
    "        self.sa   = MultiHeadAttention(n_head, h)",
    "        self.ffwd = FeedForward(n_embd)",
    "        self.ln1  = nn.LayerNorm(n_embd)",
    "        self.ln2  = nn.LayerNorm(n_embd)",
    "    def forward(self, x):",
    "        x = x + self.sa(self.ln1(x))",
    "        return x + self.ffwd(self.ln2(x))",
    "",
    "class LoloLanguageModel(nn.Module):",
    "    def __init__(self):",
    "        super().__init__()",
    "        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)",
    "        self.position_embedding_table = nn.Embedding(block_size, n_embd)",
    "        self.blocks  = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])",
    "        self.ln_f    = nn.LayerNorm(n_embd)",
    "        self.lm_head = nn.Linear(n_embd, vocab_size)",
    "    def forward(self, idx, targets=None):",
    "        B, T = idx.shape",
    "        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=device))",
    "        x = self.ln_f(self.blocks(x))",
    "        logits = self.lm_head(x)",
    "        loss = None",
    "        if targets is not None:",
    "            B, T, C = logits.shape",
    "            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))",
    "        return logits, loss",
    "    @torch.no_grad()",
    "    def generate(self, idx, max_new_tokens, temperature=0.8):",
    "        for _ in range(max_new_tokens):",
    "            idx_cond = idx[:, -block_size:]",
    "            logits, _ = self(idx_cond)",
    "            probs = F.softmax(logits[:,-1,:] / temperature, dim=-1)",
    "            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)",
    "        return idx",
    "",
    "model = LoloLanguageModel().to(device)",
    'weights_path = hf_hub_download(repo_id=REPO, filename="lolo_tiny_llm.pt")',
    "model.load_state_dict(torch.load(weights_path, map_location=device))",
    "model.eval()",
    'print("Model loaded.")',
    "",
    "# -- RAG (dict-based) ------------------------------------------------------",
    "KB = {",
    '    "kotha": "Kotha is a Banglish compiler Labony built with C99, Flex, and Bison. 265+ opcode stack VM.",',
    "    \"astro\": \"AstroLongevity is Labony's space-biology research analyzing NASA GeneLab data.\",",
    "    \"linkieee\": \"Linkieee uses PEFT LoRA on TinyLlama and mGPT for LinkedIn content generation.\",",
    "    \"banglavoice\": \"BanglaVoice is Labony's paper in Data in Brief (Elsevier Q1). DOI: 10.1016/j.dib.2026.113078.\",",
    "    \"wiki\": \"Wiki AI is Labony's offline desktop voice assistant with Faster-Whisper STT.\",",
    "    \"tingo\": \"Tingo-Bingo is Labony's full-stack social platform for pet owners.\",",
    "    \"labony\": \"Labony Sur (Lolo) is an AI/Bioinformatics researcher at Daffodil International University, Dhaka.\",",
    '    "research": "Labony researches Drug Repurposing via Knowledge Graphs, AstroLongevity, and DNA-based Semantic Search.",',
    '    "publication": "Labony published BanglaVoice in Data in Brief (Elsevier Q1), July 2026.",',
    "}",
    "",
    "def rag_retrieve(query):",
    "    ql = query.lower()",
    "    for key, fact in KB.items():",
    "        if key in ql:",
    "            return fact",
    '    return ""',
    "",
    "# -- Session-isolated memory -----------------------------------------------",
    "_sessions = {}",
    "",
    "def recall(session_id, query):",
    "    qw = [w for w in query.lower().split() if len(w) > 3]",
    "    for turn in reversed(_sessions.get(session_id, [])):",
    '        if any(w in turn["user"].lower() for w in qw):',
    "            return 'You mentioned earlier: ' + repr(turn['user']) + '. '",
    '    return ""',
    "",
    "def remember(session_id, user, lolo):",
    '    _sessions.setdefault(session_id, []).append({"user": user, "lolo": lolo})',
    "    _sessions[session_id] = _sessions[session_id][-20:]",
    "",
    "# -- Web search fallback ---------------------------------------------------",
    'PORTFOLIO_KEYWORDS = {"labony","lolo","kotha","astro","linkieee","wiki","tingo",',
    '    "bioinformatics","compiler","project","research","skill","university","diu",',
    '    "publication","banglavoice","resume","education","who","your","you"}',
    "",
    "def web_search(query):",
    "    try:",
    "        with DDGS() as ddgs:",
    "            results = list(ddgs.text(query, max_results=1))",
    "        if results:",
    '            return "[Web]: " + results[0].get("body","")[:300]',
    "    except:",
    "        pass",
    '    return "[Web search unavailable]"',
    "",
    "# -- Gradio chat -----------------------------------------------------------",
    "def chat(message, history, session_id):",
    "    if not session_id:",
    "        session_id = str(uuid.uuid4())",
    "    tokens = set(message.lower().split())",
    "    if not (tokens & PORTFOLIO_KEYWORDS):",
    "        response = web_search(message)",
    "        remember(session_id, message, response)",
    "        return response, session_id",
    "    rag = rag_retrieve(message)",
    "    mem = recall(session_id, message)",
    '    ctx = (rag + "\\n" if rag else "") + (mem if mem else "") + message',
    "    ctx_t = torch.tensor(encode(ctx[-block_size:]), dtype=torch.long).unsqueeze(0)",
    "    out   = model.generate(ctx_t, max_new_tokens=180, temperature=0.8)[0].tolist()",
    "    response = decode(out[len(encode(ctx)):])",
    "    remember(session_id, message, response)",
    "    return response, session_id",
    "",
    "# -- Gradio interface ------------------------------------------------------",
    'with gr.Blocks(theme=gr.themes.Soft(), title="Lolo Portfolio AI") as demo:',
    '    gr.Markdown("## Lolo - Labony Sur Personal AI\\nBuilt from scratch with PyTorch. No OpenAI API.")',
    '    session_state = gr.State("")',
    "    chatbot = gr.Chatbot(height=420)",
    '    msg_box = gr.Textbox(placeholder="Ask about Labony, her projects, or anything else...", label="")',
    "    with gr.Row():",
    '        send_btn  = gr.Button("Send", variant="primary")',
    '        clear_btn = gr.Button("Clear")',
    "",
    "    def respond(user_msg, history, session_id):",
    "        response, session_id = chat(user_msg, history, session_id)",
    "        history = history + [[user_msg, response]]",
    '        return "", history, session_id',
    "",
    "    send_btn.click(respond, [msg_box, chatbot, session_state], [msg_box, chatbot, session_state])",
    "    msg_box.submit(respond, [msg_box, chatbot, session_state], [msg_box, chatbot, session_state])",
    '    clear_btn.click(lambda: ([], ""), outputs=[chatbot, session_state])',
    "",
    "    gr.Examples(",
    '        examples=["Who is Labony Sur?", "Tell me about the Kotha compiler",',
    '                  "What is AstroLongevity?", "ki obostha bro?"],',
    "        inputs=msg_box)",
    "",
    "demo.launch()",
]

# Build cell 10 source: writes each app line via repr() into a list, then joins
c10_source_lines = [
    "# Write a self-contained Gradio app.py and push to HF Spaces",
    "",
    "APP_LINES = [",
]
for ln in APP_LINES:
    c10_source_lines.append("    " + repr(ln) + ",")
c10_source_lines += [
    "]",
    'APP_CODE = "\\n".join(APP_LINES)',
    "",
    'with open("/kaggle/working/app.py", "w", encoding="utf-8") as f:',
    "    f.write(APP_CODE)",
    "",
    'with open("/kaggle/working/requirements.txt", "w") as f:',
    '    f.write("torch\\ngradio\\nhuggingface_hub\\nduckduckgo-search\\n")',
    "",
    'print("app.py and requirements.txt written to /kaggle/working/")',
    "",
    "if HF_TOKEN:",
    "    from huggingface_hub import HfApi",
    "    api = HfApi()",
    '    vocab_src = os.path.join(KAGGLE_DATA_PATH, "vocab.txt")',
    "    if os.path.exists(vocab_src):",
    '        api.upload_file(path_or_fileobj=vocab_src, path_in_repo="vocab.txt",',
    '                        repo_id=HF_REPO, token=HF_TOKEN)',
    '        print("vocab.txt pushed to", HF_REPO)',
    '    api.create_repo(repo_id=SPACE_ID, token=HF_TOKEN, repo_type="space",',
    '                    space_sdk="gradio", exist_ok=True, private=False)',
    '    for fname in ["app.py", "requirements.txt"]:',
    '        api.upload_file(path_or_fileobj=f"/kaggle/working/{fname}",',
    '                        path_in_repo=fname, repo_id=SPACE_ID,',
    '                        repo_type="space", token=HF_TOKEN)',
    '    print(f"Space deployed: https://huggingface.co/spaces/{SPACE_ID}")',
    '    print(f"Share this URL in your portfolio and LinkedIn.")',
    "else:",
    '    print("Set HF_TOKEN in Kaggle Secrets to enable auto-deployment.")',
    '    print("app.py is ready at /kaggle/working/app.py for manual upload.")',
]

cells.append(code_cell(NL.join(c10_source_lines)))

# ─────────────────────────────────────────────────────────────────────────────
# Assemble and write
# ─────────────────────────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "cells": cells,
}

OUT = r"d:\lolo-llm\Lolo_Pro.ipynb"
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)

# ─────────────────────────────────────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────────────────────────────────────
with open(OUT, encoding="utf-8") as f:
    nb = json.load(f)

total      = len(nb["cells"])
md_count   = sum(1 for c in nb["cells"] if c["cell_type"] == "markdown")
code_count = sum(1 for c in nb["cells"] if c["cell_type"] == "code")

print(f"Notebook written to: {OUT}")
print(f"Total cells  : {total}")
print(f"Markdown     : {md_count}")
print(f"Code         : {code_count}")
print()
for i, c in enumerate(nb["cells"]):
    src_preview = "".join(c["source"])[:70].replace("\n", " ")
    print(f"  Cell {i+1:>2} [{c['cell_type']:<8}]: {src_preview}")

assert total == 20,      f"FAIL: Expected 20 cells, got {total}"
assert md_count == 10,   f"FAIL: Expected 10 markdown cells, got {md_count}"
assert code_count == 10, f"FAIL: Expected 10 code cells, got {code_count}"
print()
print("All assertions passed. Notebook is valid.")
