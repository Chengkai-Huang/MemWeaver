# MemWeaver

[![ACL 2026](https://img.shields.io/badge/ACL-2026-blue)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green)](#installation)
[![License](https://img.shields.io/badge/License-TBD-lightgrey)](#license)

**MemWeaver** is a hybrid long-term memory framework for LLM agents. It consolidates long-horizon conversational histories into three linked memory layers: temporally grounded **Graph Memory**, reusable **Experience Memory**, and evidence-preserving **Passage Memory**. At inference time, MemWeaver retrieves both structured knowledge and supporting textual evidence to support traceable multi-hop and temporal reasoning.

This repository contains the implementation for our ACL 2026 paper:

> **MemWeaver: Weaving Hybrid Memories for Traceable Long-Horizon Agentic Reasoning**  
> Juexiang Ye, Xue Li, Xinyu Yang, Chengkai Huang, Lanshun Nie, Lina Yao, Dechen Zhan  
> Accepted by **The 64th Annual Meeting of the Association for Computational Linguistics (ACL 2026)**, San Diego, California, July 2--7, 2026.

---

## Overview

Long-running LLM agents need memory systems that can preserve user-specific knowledge across many sessions, resolve temporal expressions, support compositional reasoning, and trace answers back to evidence. MemWeaver addresses these requirements through a tri-layer memory design:

- **Graph Memory (GM)** stores entities and relations as a temporally grounded knowledge graph.
- **Experience Memory (ExpM)** clusters semantically related dialogue units and abstracts recurring facts, preferences, and strategies.
- **Passage Memory (PM)** keeps raw dialogue passages for dense retrieval and evidence verification.

During inference, MemWeaver performs **dual-channel retrieval**:

1. **Structured retrieval** retrieves and expands relevant KG triples.
2. **Textual evidence retrieval** gathers linked passages, linked experiences, and globally retrieved raw passages.

The retrieved graph context and text context are then passed to a backbone LLM for answer generation.

```mermaid
flowchart LR
    A[Long-horizon dialogue sessions] --> B[Memory writing]
    B --> C[Graph Memory\nEntities + Relations + Time]
    B --> D[Experience Memory\nClusters + Reusable Experiences]
    B --> E[Passage Memory\nRaw Evidence]
    D --> C
    E --> C
    F[User question] --> G[Dual-channel retrieval]
    C --> G
    D --> G
    E --> G
    G --> H[Compact KG + Text Context]
    H --> I[Backbone LLM]
    I --> J[Answer]
```

---

## Repository Structure

```text
MemWeaver-main/
├── README.md
├── requirements.txt
├── data/
│   └── locomo10.json                         # 10-sample LoCoMo subset for quick evaluation
├── cached_advanced_kg_openai_deepseek-chat/  # Pre-built per-sample memories
│   ├── clusters_sample_*.pkl
│   └── kg_sample_*.pkl
├── load_dataset.py                           # LoCoMo data parser and dataclasses
├── memory_layer_kg.py                        # Core memory system: GM, ExpM, PM, retrieval
├── prompt.py                                 # Prompt templates and JSON schema helpers
├── test_advanced_kg.py                       # End-to-end evaluation script
└── utils.py                                  # Evaluation metrics
```

---

## Code Walkthrough

### `load_dataset.py`

Parses LoCoMo-style JSON files into Python dataclasses:

- `QA`: question, answer, evidence IDs, category, and optional adversarial answer.
- `Turn`: speaker, dialogue ID, and text.
- `Session`: session ID, timestamp, and turns.
- `Conversation`: speaker metadata and session dictionary.
- `LoCoMoSample`: one full long-horizon conversation sample.

If a dialogue turn contains an image with a BLIP caption, the loader converts it into text using the caption, so the released pipeline remains text-based.

### `prompt.py`

Contains prompts and JSON schemas for memory construction:

- entity extraction;
- relation extraction;
- temporal normalization;
- session-level KG review;
- schema-to-prompt conversion for models that do not support native JSON schema output.

### `memory_layer_kg.py`

Implements the core MemWeaver memory stack.

Main data structures:

- `Entity`, `Relation`: graph nodes and edges.
- `QAItem`: dialogue unit with speaker, timestamp, text, and embedding.
- `ExperienceItem`: reusable memory item with provenance.
- `Cluster`: semantic cluster of dialogue units.
- `PassageDoc`: raw evidence passage used by dense retrieval.

Main components:

- `KnowledgeGraph`: stores entities, semantic relations, passage nodes, experience nodes, and structural links such as `contains` and `about`.
- `QASManager`: converts dialogue turns into embedded `QAItem` objects.
- `PassageRetriever`: dense retriever over raw dialogue passages.
- `AgenticMemorySystem`: orchestrates clustering, experience induction, KG construction, memory updating, and dual-channel retrieval.

Important methods:

- `incremental_experiences_from_qas(...)`: builds and updates Experience Memory with DBSCAN clustering, LLM coherence checking, and buffered online updates.
- `extract_kg_from_qa_windows(...)`: writes dialogue units into Graph Memory through entity extraction, relation extraction, temporal normalization, passage linking, and session-level KG review.
- `rebuild_experience_subgraph_from_clusters()`: attaches experience nodes to related KG entities.
- `rebuild_retriever_from_qas(...)`: builds the global Passage Memory retriever.
- `graph_retrieve_passages(...)`: performs dual-channel retrieval and returns both KG triples and textual evidence.

### `test_advanced_kg.py`

Provides the evaluation wrapper and command-line interface.

- `AdvancedKGAgent` wraps `AgenticMemorySystem` for LoCoMo-style QA.
- `evaluate_dataset(...)` loads data, builds or loads memory caches, answers questions, computes metrics, and saves logs.
- `main()` exposes CLI options for model backend, context mode, cache path, categories, and retrieval budgets.

### `utils.py`

Computes evaluation metrics including Exact Match, F1, ROUGE, BLEU, BERTScore, METEOR, and SBERT similarity.

---

## Installation

### 1. Create an environment

```bash
conda create -n memweaver python=3.10 -y
conda activate memweaver
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the sentence encoder

The current code sets `TRANSFORMERS_OFFLINE=1` in `memory_layer_kg.py` for reproducible offline execution. Make sure the sentence-transformer model `all-MiniLM-L6-v2` is already available in your local Hugging Face cache.

If this is your first run on a new machine, you can either pre-download the encoder or disable the hard-coded offline mode in `memory_layer_kg.py`.

---

## Model Backends

The current release supports two LLM backends:

### Ollama backend

Install and start Ollama, then pull a model:

```bash
ollama pull qwen2.5:1.5b
```

Run MemWeaver with Ollama:

```bash
python test_advanced_kg.py \
  --model qwen2.5:1.5b \
  --backend ollama
```

### OpenAI-compatible backend

Set your API key and, if needed, a custom base URL:

```bash
export OPENAI_API_KEY="your_api_key"
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint/v1"
```

Run with an OpenAI-compatible model:

```bash
python test_advanced_kg.py \
  --model deepseek-chat \
  --backend openai
```

> Note: The CLI keeps `sglang_host` and `sglang_port` arguments for future extensions, but the current `LLMController` implements `openai` and `ollama` only.

---

## Quick Start

Evaluate on the included `data/locomo10.json` subset using the default cached memories:

```bash
python test_advanced_kg.py \
  --dataset data/locomo10.json \
  --model qwen2.5:1.5b \
  --backend ollama \
  --context_mode both \
  --categories 1,2,3,4 \
  --cache_dir cached_advanced_kg_openai_deepseek-chat
```

Outputs are saved to:

```text
output-KGmem/<dataset_name>/<model>.json
logs/
detailed_logs/
```

---

## Reproducing Different Memory Settings

MemWeaver supports three context modes:

```bash
# Full MemWeaver: Graph Memory + Experience Memory + Passage Memory
python test_advanced_kg.py --context_mode both

# KG-centered retrieval only
python test_advanced_kg.py --context_mode kg_only

# Experience Memory retrieval only
python test_advanced_kg.py --context_mode clusters_only
```

You can also adjust retrieval budgets:

```bash
python test_advanced_kg.py \
  --top_k_triples 6 \
  --max_experiences 6
```

Category IDs follow the LoCoMo convention used by this codebase:

| Category ID | Meaning     |
| ----------: | ----------- |
|           1 | Single-Hop  |
|           2 | Temporal    |
|           3 | Open-Domain |
|           4 | Multi-Hop   |
|           5 | Adversarial |

Example: evaluate only Temporal and Multi-Hop questions:

```bash
python test_advanced_kg.py --categories 2,4
```

---

## Memory Construction and Cache Behavior

The repository includes pre-built per-sample memories in:

```text
cached_advanced_kg_openai_deepseek-chat/
```

Each sample has two cache files:

- `clusters_sample_<idx>.pkl`: Experience Memory clusters and extracted experiences.
- `kg_sample_<idx>.pkl`: Graph Memory entities, relations, timestamps, and passage links.

When the cache exists, the evaluation script loads it directly. When a cache is missing, the script rebuilds the missing memory component using the active `--model` and `--backend`.

For faithful paper-style evaluation, use strong offline memory construction and then evaluate different backbone LLMs on the same fixed memory. The included cache is intended to make quick evaluation possible without reconstructing memory from scratch.

To force memory reconstruction, point `--cache_dir` to a new directory:

```bash
python test_advanced_kg.py \
  --model deepseek-chat \
  --backend openai \
  --cache_dir cached_new_run
```

---

## Using Your Own Data

Prepare a LoCoMo-style JSON file with the following high-level fields per sample:

```json
{
  "qa": [
    {
      "question": "...",
      "answer": "...",
      "evidence": ["..."],
      "category": 2
    }
  ],
  "conversation": {
    "speaker_a": "...",
    "speaker_b": "...",
    "session_1_date_time": "2023-01-01",
    "session_1": [
      {
        "speaker": "...",
        "dia_id": "...",
        "text": "..."
      }
    ]
  },
  "event_summary": {},
  "observation": {},
  "session_summary": {}
}
```

Then run:

```bash
python test_advanced_kg.py \
  --dataset data/your_dataset.json \
  --cache_dir cached_your_dataset
```

---

## Output Format

The main result JSON contains:

```json
{
  "model": "qwen2.5:1.5b",
  "dataset": "data/locomo10.json",
  "total_questions": 0,
  "context_config": {
    "use_clusters": true,
    "use_kg": true
  },
  "category_distribution": {},
  "aggregate_metrics": {},
  "individual_results": []
}
```

Detailed logs additionally store each question, prediction, reference answer, retrieved experiences, retrieved KG triples, the final prompt, and per-question metrics.

---

## Troubleshooting

### `Missing OpenAI API key`

Set the API key before using `--backend openai`:

```bash
export OPENAI_API_KEY="your_api_key"
```

### SentenceTransformer model cannot be loaded

The code runs in Hugging Face offline mode. Pre-cache `all-MiniLM-L6-v2` or disable the offline setting in `memory_layer_kg.py`.

### Ollama model not found

Pull the model first:

```bash
ollama pull qwen2.5:1.5b
```

### Cache is not being used

Check that `--cache_dir` points to a directory containing files named:

```text
clusters_sample_0.pkl
kg_sample_0.pkl
```

and so on for each sample index.

---

## Citation

If you use this code or find our work helpful, please cite:

```bibtex
@inproceedings{ye2026memweaver,
  title     = {MemWeaver: Weaving Hybrid Memories for Traceable Long-Horizon Agentic Reasoning},
  author    = {Ye, Juexiang and Li, Xue and Yang, Xinyu and Huang, Chengkai and Nie, Lanshun and Yao, Lina and Zhan, Dechen},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL 2026)},
  address   = {San Diego, California},
  month     = {July},
  year      = {2026}
}
```
---


## Acknowledgments

This repository builds on LoCoMo-style long-term conversational QA evaluation and uses standard open-source libraries including SentenceTransformers, scikit-learn, LiteLLM, NLTK, ROUGE, and BERTScore.
