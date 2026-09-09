# Lolo: A Biologically Inspired Personal Language Model

A character-level Transformer language model trained from scratch using PyTorch, designed as a personal AI identity system for a developer portfolio. No pre-trained weights, no third-party language model APIs, and no external inference services are used at any stage of this project.

The model is trained on a curated hybrid dataset composed of personal conversation logs, a structured professional biography, and open-source linguistic corpora. After training, the system is augmented with a Retrieval-Augmented Generation engine and a persistent self-learning memory layer before deployment to Hugging Face Spaces via a Gradio interface.

---

## Motivation

Most portfolio AI chatbots are thin wrappers around OpenAI or Anthropic APIs. This project takes the opposite approach: build the entire language modeling stack from first principles, understand every component at the mathematical level, and deploy a model that is architecturally and intellectually owned by its creator.

The design philosophy draws from biological neuroscience. Every major component of the model maps directly to a known mechanism in the human brain, from synaptic weight updates to hippocampal memory retrieval to cortical specialization.

---

## Architecture Overview

The core model is a decoder-only Transformer with causal self-attention, following the GPT lineage of language models.

```
Input Characters
      |
      v
Character-Level Tokenizer (Vocabulary built from dataset)
      |
      v
Token Embedding  +  Positional Embedding
      |
      v
[Transformer Block] x N
      |-- LayerNorm
      |-- Multi-Head Causal Self-Attention
      |-- Residual Connection
      |-- LayerNorm
      |-- Feed-Forward Network (4x expansion, ReLU)
      |-- Residual Connection
      |
      v
Final LayerNorm
      |
      v
Linear Projection to Vocabulary
      |
      v
Softmax -> Next Character Probability Distribution
```

### Hyperparameters (Professional Training Configuration)

| Parameter | Value | Rationale |
|---|---|---|
| `n_embd` | 128 | Embedding dimensionality; balances expressiveness and memory budget |
| `n_head` | 4 | Parallel attention heads for multi-aspect contextual focus |
| `n_layer` | 4 | Depth of the Transformer stack |
| `block_size` | 128 | Context window; maximum characters the model attends to |
| `max_iters` | 12,000 | Professional-grade training duration for this dataset scale |
| `learning_rate` | 5e-4 | Tuned for stable convergence on mixed-language data |
| `batch_size` | 32 | Parallel sequence samples per gradient update |
| `dropout` | 0.1 | Regularization to prevent memorization without generalization |

---

## Biological Analogues

This project maps each AI mechanism to a corresponding biological process in the human brain.

| Brain Mechanism | Biological Function | Implementation in This Project |
|---|---|---|
| Synaptic Weight Update | Strengthen connections between co-active neurons | `loss.backward()` + `optimizer.step()` |
| Long-Term Potentiation | Repeated firing physically reinforces synaptic connections | High-repetition identity data injection in `train.txt` |
| Synaptic Pruning | Remove unused connections to improve signal efficiency | `torch.nn.utils.prune` (L1 Unstructured, 20% sparsity) |
| Myelination | Insulate axons to accelerate signal propagation | FP16 Quantization via `model.half()` |
| Hippocampal Memory | Separate short-term and long-term memory retrieval | `memory_log.json` for conversational memory |
| Cortical Specialization | Different brain regions handle different cognitive tasks | Retrieval-Augmented Generation from `knowledge_base/` |
| CREB Gene Expression | Permanent structural change encoding long-term memory | Knowledge Distillation (Teacher-Student compression) |

---

## Dataset Strategy

The training corpus is a hybrid blend assembled from three sources, each serving a distinct purpose.

**Identity Layer (repeated 200x in training data)**
Structured text extracted from a professional CV and project documentation. High-frequency repetition causes the model to overfit on identity facts, ensuring reliable recall of personal and professional information. This mirrors the role of the hippocampus in consolidating personally significant memories.

**Conversational Layer**
Telegram group chat exports processed with Python. Raw JSON files are parsed, system messages and media attachments are stripped, and plain text messages are extracted. The resulting corpus consists predominantly of Banglish text (Bengali language written in Latin script), which is the natural register of the creator and their peer group.

**Linguistic Layer**
Scraped Bengali text from Wikipedia (via BeautifulSoup) and the TinyShakespeare corpus for English. These are sliced to controlled sizes to prevent linguistic overpowering of the identity and conversational layers.

---

## The Augmentation Layer (RAG + Self-Learning Memory)

After training, the base model is wrapped with two additional systems before deployment.

**Retrieval-Augmented Generation**
At inference time, the user query is compared against a local `knowledge_base/` directory of Markdown files using term-frequency overlap scoring. If a relevant document is found, its content is prepended to the model's context window before generation. This prevents hallucination on factual queries about projects and research without requiring fine-tuning.

**Persistent Self-Learning Memory**
Every user interaction is logged to `memory_log.json` with a rolling window of 50 entries. Before each generation, past interactions are scanned for keyword overlap with the current query. Relevant past exchanges are retrieved and injected into the context, giving the model conversational continuity across sessions.

---

## Training Platform

Training is performed on Kaggle Notebooks using a free-tier NVIDIA T4 GPU. The notebook is structured so that:

- Dataset files are loaded directly from a Kaggle Dataset object at `/kaggle/input/lolo-dataset/`
- Model checkpoints are auto-saved to `/kaggle/working/` at every evaluation interval
- Upon training completion, the model weights are pushed automatically to Hugging Face Hub using a token stored as a Kaggle Secret (`HF_TOKEN`)

This eliminates session interruption risk and avoids any dependency on Google Drive mounting or manual file management.

---

## Deployment

After training, the model is deployed to Hugging Face Spaces as a Gradio application.

The inference pipeline on deployment:

1. Query is received from the Gradio chat interface
2. RAG engine scans `knowledge_base/` for relevant facts
3. Self-learning memory is scanned for relevant past interactions
4. Context is assembled: retrieved facts + memory + user query
5. Assembled context is encoded and passed to the trained PyTorch model
6. Model generates a response autoregressively
7. Response is decoded, logged to memory, and returned to the user

The deployed model runs on CPU on the free Hugging Face Spaces tier. Because the model is small by design (under 5M parameters), inference latency is acceptable for conversational use.

---

## Eco-Friendly Edge Optimization

For local or mobile deployment, a post-training optimization pipeline reduces the model footprint.

```python
# Synaptic Pruning: remove the weakest 20% of weights
prune.global_unstructured(parameters_to_prune, pruning_method=prune.L1Unstructured, amount=0.2)

# FP16 Quantization: halve memory usage
model = model.half()
```

The resulting edge model uses approximately 50% less RAM and draws significantly less CPU power than the full-precision trained model, making it viable for deployment on devices with constrained compute budgets.

---

## Repository Structure

```
Lolo-Tiny-LLm/
|
|-- Lolo_Pro.ipynb              Full training pipeline (Kaggle-ready)
|
|-- colab_ready_data/           Dataset placeholder directory
|   |-- .gitkeep
|
|-- data/                       Raw data placeholder directory
|   |-- my-basic-data.txt       Structured personal and project biography
|   |-- my_qa_data.json         QA pair templates for conversational training
|   |-- .gitkeep
|
|-- .gitignore                  Excludes model weights, secrets, and raw datasets
|-- README.md
```

Large files (model weights `.pt`, training corpora `train.txt`/`val.txt`, and raw chat exports) are excluded from version control by `.gitignore`. Model weights are hosted on Hugging Face Hub. Training data must be reconstructed locally using the pipeline documented in the notebook.

---

## How to Reproduce

**1. Prepare the dataset locally**

Process your own Telegram exports, personal biography, and open-source corpora using the pipeline described in the notebook. Place `train.txt` and `val.txt` in `colab_ready_data/`.

**2. Upload to Kaggle**

Create a Kaggle Dataset named `lolo-dataset` and upload `train.txt` and `val.txt`. Add your Hugging Face token as a Kaggle Secret named `HF_TOKEN`.

**3. Run the notebook**

Open `Lolo_Pro.ipynb` on Kaggle, attach the `lolo-dataset` dataset, enable the T4 GPU accelerator, and run all cells. Training takes approximately 30 to 45 minutes.

**4. The model is automatically deployed**

Upon completion, the trained weights are pushed to your Hugging Face Hub repository and the Gradio application is deployed to your Hugging Face Space.

---

## Author

Labony Sur (Lolo)
AI, Bioinformatics, and Computational Biology Researcher
Daffodil International University, Dhaka, Bangladesh
labonysur473@gmail.com
