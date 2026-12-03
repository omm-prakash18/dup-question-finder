# dup-question-finder 🔍

> **Production-grade NLP pipeline for semantic duplicate question detection and sub-millisecond vector search using TF-IDF, XGBoost, fine-tuned Sentence-BERT, FAISS, and FastAPI.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Sentence-Transformers](https://img.shields.io/badge/Sentence--Transformers-all--mpnet--base--v2-8A2BE2?style=flat-square)](https://www.sbert.net/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector--Search-009688?style=flat-square)](https://github.com/facebookresearch/faiss)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)

---

## 📌 Executive Summary

`dup-question-finder` is a high-performance NLP application built to identify duplicate questions and perform real-time semantic similarity retrieval across large-scale text corpora. 

It implements a hybrid architecture combining a **classical feature-engineered ML baseline** (TF-IDF, Fuzzy Matching, XGBoost) and a **bi-encoder Sentence-BERT + FAISS vector search engine** exposed via a production-grade FastAPI microservice.

---

## 📊 Performance Benchmarks

### 1. Classical Baseline vs Fine-tuned Sentence-BERT

| Pipeline Component | Model / Architecture | Accuracy | Precision | Recall | F1-Score | AUC-ROC / AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Classical ML Baseline** | TF-IDF + Fuzzy Ratios + XGBoost | 72.00% | 0.5836 | 86.21% | 0.6960 | **0.8261 AUC** |
| **Deep Retrieval System** | Fine-tuned `all-mpnet-base-v2` | **84.00%** | **0.7205** | **89.20%** | **0.7970** | **82.75% AP** |

### 2. Feature Importance (XGBoost Baseline)
- `fuzz_token_set_ratio`: **40.3%**
- `fuzz_ratio`: **17.2%**
- `common_word_ratio`: **7.2%**
- `tfidf_cosine`: **7.0%**
- `fuzz_partial_ratio`: **6.3%**

---

## 🏗 System Architecture

```mermaid
flowchart TD
    A[User / Client Query] --> B[FastAPI REST API /api/v1/search]
    B --> C{Retrieval Engine}
    C -->|Bi-Encoder Embedding| D[Fine-Tuned Sentence-BERT]
    D -->|768-Dim Dense Vector| E[FAISS IVFFlat Index]
    E -->|Nearest Neighbors| F[SQLite Metadata Lookup]
    F -->|Ranked Match Payload| B
    B --> G[JSON Response: Top-K Similar Questions]
```

---

## 📁 Repository Structure

```text
dup-question-finder/
├── api/                    # FastAPI microservice
│   ├── main.py             # App factory (create_app) + lifespan
│   ├── routes.py           # HTTP endpoints (sync handlers, run in thread pool)
│   ├── schemas.py          # Pydantic request/response validation
│   ├── security.py         # API-key auth, rate limit, body limit, security headers
│   ├── settings.py         # Runtime settings from config.yaml + environment
│   └── feedback_store.py   # SQLite feedback persistence
├── src/
│   ├── config.py           # Single config loader; resolves paths from the repo root
│   ├── data/               # Dataset download (pinned revision) & text cleaning
│   ├── evaluation/         # Retrieval metrics (Recall@K, MRR, AUC)
│   ├── features/           # TF-IDF & fuzzy feature extraction
│   ├── models/
│   │   ├── retriever.py    # Online retrieval: SBERT → FAISS → SQLite, cache, ingestion
│   │   ├── sbert_pipeline.py  # Offline: fine-tune SBERT, build FAISS index, evaluate
│   │   ├── baseline.py     # TF-IDF + XGBoost baseline
│   │   └── hybrid_search.py   # BM25 + Reciprocal Rank Fusion
│   └── monitoring/         # Drift detection & re-indexing
├── tests/                  # Unit, API, security & integration tests
├── config.yaml             # Paths, hyperparameters, pinned dataset/model revisions
├── requirements.txt        # Runtime dependencies (used by Docker)
├── requirements-dev.txt    # + test, lint, security & notebook tooling
├── .env.example            # Template for secrets / runtime settings
├── Dockerfile              # Slim, non-root, multi-stage image
└── docker-compose.yml      # Hardened local deployment
```

---

## 🚀 Quickstart Guide

### 1. Environment Setup

```bash
git clone https://github.com/omm-prakash18/dup-question-finder.git
cd dup-question-finder

python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux/macOS

# PyTorch first, from the index matching your hardware
pip install torch --index-url https://download.pytorch.org/whl/cpu     # CPU
# pip install torch --index-url https://download.pytorch.org/whl/cu126 # NVIDIA GPU

pip install -r requirements-dev.txt
```

> **Windows Smart App Control:** if imports fail with *"An Application Control
> policy has blocked this file"*, Windows is blocking a very new native wheel
> that has no reputation yet. Install a slightly older build of the package
> named in the error, e.g. `pip install "faiss-cpu==1.15.1" "regex==2026.9.29"`,
> or `"transformers<5.25"` (avoids the `kernels` dependency).

### 2. Run End-to-End Pipeline

```bash
python src/data/download_data.py     # QQP from HF Hub at a pinned commit
python src/data/preprocess.py
python src/models/baseline.py        # optional: TF-IDF + XGBoost baseline
python src/models/sbert_pipeline.py  # fine-tune SBERT, build FAISS index, evaluate
```

On CPU the SBERT step samples 1,000 training pairs and 1,000 corpus questions so
it finishes in minutes; set `USE_FULL_CORPUS=1` to index everything.

### 3. Launch the API

```bash
cp .env.example .env   # then set DQF_API_KEY to enable POST /questions
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive docs: `http://localhost:8000/docs` (disable with `DQF_ENABLE_DOCS=0`).

| Method | Path | Auth | Purpose |
| :-- | :-- | :-- | :-- |
| GET  | `/health` | – | Liveness / readiness |
| GET  | `/metrics` | – | Request count, cache hit rate, index size |
| POST | `/find_similar` | – | Top-K similar questions |
| POST | `/find_similar/batch` | – | Up to 100 queries at once |
| POST | `/questions` | `X-API-Key` | Add a question to the live index |
| POST | `/feedback` | – | Log relevance feedback |

### 4. Docker

```bash
docker compose up --build   # reads DQF_* settings from .env
```

---

## 🔒 Security

- **Auth on writes:** `POST /questions` requires `X-API-Key` (constant-time compare). With no `DQF_API_KEY` set, write endpoints are disabled.
- **Abuse limits:** per-IP rate limiting (`DQF_RATE_LIMIT_PER_MIN`), 256 KiB body limit, and bounded lengths on every user string, including batch items and feedback.
- **No information leaks:** clients get generic error messages and full details go only to the server logs. Security headers (CSP, `nosniff`, `DENY` framing) are set on every response.
- **CORS closed by default:** allow-list origins via `DQF_CORS_ORIGINS`.
- **Supply chain:** dependency floors are at patched versions (`pip-audit` clean). Dataset and base model are pinned to commit SHAs, and `trust_remote_code` is never enabled.
- **Container:** slim base image, non-root user, read-only root filesystem, all capabilities dropped, `no-new-privileges`, and the port bound to localhost.
- **CI:** ruff, bandit, pip-audit and pytest run on every push and PR.

---

## 🧪 Testing & Validation

```bash
pytest
```

Tests needing downloaded data or a trained model skip cleanly until the pipeline has been run.

- `tests/test_api.py`, `test_batch_endpoint.py`, `test_integration.py`: endpoints & validation
- `tests/test_security.py`: auth, rate limiting, body limits, error hygiene, headers, CORS
- `tests/test_retriever.py`: the real retriever with a fake encoder (cache correctness, atomic ingestion, concurrency, persistence)
- `tests/test_data.py`: leakage checks, nulls, class balance
- `tests/test_golden_set.py`: regression on 25 curated pairs
- `tests/test_model.py`: FAISS ↔ SQLite integrity, exact-match retrieval

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
