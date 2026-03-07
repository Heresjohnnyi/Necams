# NECAMS
### Neuro-Causal Multimodal System for Early Flare Prediction in SLE

![Version](https://img.shields.io/badge/version-1.0.0-0097A7?style=flat-square)
![Python](https://img.shields.io/badge/python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=flat-square&logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-22C55E?style=flat-square)
![Status](https://img.shields.io/badge/status-research-F59E0B?style=flat-square)

> **Clinical AI platform** predicting SLE flare events from biomarkers, clinical notes, and imaging — with causal explanations, counterfactual simulation, and a RAG-grounded private LLM assistant.

---

## Live Risk Preview

```
Patient SLE-7823 · Visit 6 · June 2024
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Flare Probability    82%   ⬛⬛⬛⬛⬛⬛⬛⬛░░   HIGH RISK
  Anti-dsDNA           142 IU/mL    ↑↑  (Normal: < 10)
  Complement C3         48 mg/dL    ↓↓  (Normal: 90–180)
  Complement C4          9 mg/dL    ↓↓  (Normal: 16–47)
  CRP                   38 mg/L     ↑   (Normal: < 10)
  ESR                   72 mm/hr    ↑   (Normal: < 20)
  Proteinuria         1420 mg/24h   ↑↑  (Normal: < 150)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  🔴 FLARE ALERT — Immediate clinical review recommended
```

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Architecture](#architecture)
4. [Neural Model](#neural-model)
5. [Causal Reasoning](#causal-reasoning)
6. [Biomarker Reference](#biomarker-reference)
7. [Data Pipeline](#data-pipeline)
8. [REST API](#rest-api)
9. [Quick Start](#quick-start)
10. [Technology Stack](#technology-stack)
11. [Project Structure](#project-structure)

---

## Overview

NECAMS integrates **five AI subsystems** into a single clinical decision support platform for SLE flare prediction:

| Subsystem | Technology | Purpose |
|---|---|---|
| Multimodal Prediction | PyTorch BiLSTM + ClinicalBERT + ResNet-50 | Fuse biomarkers, notes, and images across visits |
| Causal Reasoning | causal-learn (PC algo) + DoWhy | Identify causal pathways driving flare risk |
| Counterfactual Simulation | SEM (Structural Equation Model) | "What-if" intervention analysis |
| RAG Knowledge Base | FAISS + SentenceTransformers | Retrieve ACR/EULAR guidelines at inference time |
| Local LLM Assistant | LM Studio + FastAPI | Private on-premise clinical narrative generation |

---

## Key Features

### 01 · Multimodal Prediction
Fuses **biomarker panels**, **clinical notes** (Bio_ClinicalBERT), and **medical images** (ResNet-50) via gated cross-modal attention. Processes up to 24 longitudinal visits per patient.

### 02 · Causal Reasoning
The PC algorithm learns causal graph structure from cohort data. **12 expert-curated edges** encode SLE biomarker mechanisms with DoWhy-estimated effect sizes and refutation testing.

### 03 · Counterfactual Simulation
Ask *"What if Anti-dsDNA were reduced 30%?"* — the SEM propagates the intervention through the causal graph and recalculates risk with a full narrative explanation.

### 04 · RAG Knowledge Base
ACR/EULAR guidelines, SLEDAI-2K documentation, and lupus nephritis protocols are chunked (512 chars / 64 overlap), embedded with `all-MiniLM-L6-v2`, and indexed in FAISS for sub-millisecond retrieval.

### 05 · Private LLM Assistant
LM Studio runs a quantised LLM (Llama-3-8B-Instruct recommended) entirely on-premise. No patient data ever leaves the hospital network.

### 06 · SHAP Explainability
Shapley values attribute each of the 11 biomarkers' contribution to the prediction. Combined with ranked causal chains, every prediction is fully auditable by clinicians.

---

## Architecture

```
INPUT LAYER
  ┌────────────────┐   ┌────────────────┐   ┌────────────────┐
  │  Biomarker     │   │  Clinical      │   │  Medical       │
  │  Panel (11)    │   │  Notes (text)  │   │  Images (opt.) │
  └───────┬────────┘   └───────┬────────┘   └───────┬────────┘
          │                    │                     │
ENCODER LAYER
          ▼                    ▼                     ▼
  ┌────────────────┐   ┌────────────────┐   ┌────────────────┐
  │ TabularEncoder │   │  TextEncoder   │   │  ImageEncoder  │
  │  MLP 4-layer   │   │  ClinicalBERT  │   │  ResNet-50     │
  │  11→256 dim    │   │  768→256 dim   │   │  2048→256 dim  │
  └───────┬────────┘   └───────┬────────┘   └───────┬────────┘
          │                    │                     │
FUSION LAYER
          └────────────────────┴─────────────────────┘
                                 ▼
                    ┌─────────────────────────┐
                    │       GatedFusion        │
                    │  Cross-Modal Attention   │
                    │  4 heads · 256 dim       │
                    │  Softmax gating weights  │
                    └────────────┬────────────┘
                                 │
TEMPORAL LAYER                   ▼
                    ┌─────────────────────────┐
                    │  BiLSTM (2 layers)       │
                    │  hidden=256 · bidir=True │
                    │  Temporal Attention Pool │
                    │  Supports T=1…24 visits  │
                    └────────────┬────────────┘
                                 │
OUTPUT LAYER                     ▼
          ┌──────────────────────┼─────────────────────┐
          ▼                      ▼                      ▼
  ┌───────────────┐   ┌──────────────────┐   ┌─────────────────┐
  │ PredictionHead│   │ SHAP Attribution │   │ Causal + RAG    │
  │ Calibrated    │   │ 11 biomarker     │   │ + LLM Narrative │
  │ Focal BCE     │   │ Shapley values   │   │ Explanation     │
  └───────┬───────┘   └──────────────────┘   └─────────────────┘
          ▼
  flare_probability ∈ [0,1]
  risk_level ∈ {LOW, MODERATE, HIGH}
  confidence_interval: [lower, upper]
```

**Module hover guide:**

| Module | Layer | Details |
|---|---|---|
| `TabularEncoder` | Encoder | 4-layer MLP, BatchNorm1d, ReLU, Dropout 0.3/0.2. Maps 11 biomarkers → 256-dim. |
| `TextEncoder` | Encoder | Bio_ClinicalBERT [CLS] token, lower 8 layers frozen, projected 768→256. |
| `ImageEncoder` | Encoder | ResNet-50 global avg pool 2048→512→256, LayerNorm + GELU. |
| `GatedFusion` | Fusion | 3-token MultiheadAttention, 4 heads. Null embeddings for missing modalities. |
| `BiLSTM` | Temporal | 2-layer bidirectional, hidden 512 total. pack_padded_sequence for variable T. |
| `PredictionHead` | Output | 3-layer MLP, learnable temperature scaling, Focal BCE γ=2 pos_weight=3. |

---

## Neural Model

### Component Summary

| Component | Architecture | Output Dim | Pretrained On |
|---|---|---|---|
| Image Encoder | ResNet-50 + 2-layer projection | 256 | ImageNet-1K v2 |
| Text Encoder | Bio_ClinicalBERT + MLP | 256 | MIMIC-III notes |
| Tabular Encoder | 4-layer MLP + BatchNorm | 256 | — |
| Gated Fusion | MultiheadAttention (4 heads) | 256 | — |
| Temporal BiLSTM | 2-layer BiLSTM + attention | 512 | — |
| Prediction Head | 3-layer MLP + temperature | scalar | — |

### Loss Function

```python
# Focal BCE Loss — handles class imbalance (~20% flare prevalence)
FlarePredictionLoss(
    gamma      = 2.0,   # focal modulation
    pos_weight = 3.0,   # upweight flare class
)
```

### 6-Visit Flare Trajectory — Patient SLE-7823

```
Flare
Risk
 │
100% │                                                    ●  82%
     │                                               ↗
 75% │                                          ●  61%
     │                                     ↗
 50% │  ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ 65% threshold ─ ─ ─ ─ ─ ─
     │                        ●  39%
 25% │              ●  24%  ↗
     │   ●  12% → ● 18%
  0% └──────────────────────────────────────────────────────▶
        V1 Jan   V2 Feb   V3 Mar   V4 Apr   V5 May   V6 Jun ▲
```

### SHAP Feature Attribution — Visit 6

```
Anti-dsDNA      ██████████████████████████████░░░░░░░░  +0.31  142 IU/mL
Proteinuria     ████████████████████████░░░░░░░░░░░░░░  +0.22  1420 mg/24h
Complement C3   ◀████████████████████░░░░░░             -0.19  48 mg/dL
CRP             ████████████████░░░░░░░░░░░░░░░░░░░░░░  +0.14  38 mg/L
ESR             ██████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░  +0.09  72 mm/hr
Platelet Count  ◀███████░░░                             -0.07  128 ×10⁹/L
Complement C4   ◀██████░░                               -0.06  9 mg/dL

  ◀ negative (decreases risk)   █ positive (increases risk)
```

---

## Causal Reasoning

### SLE Causal Network

```
Anti-dsDNA ──────────────────────────────────────────────────────┐
    │                                                             │
    ├──→ Complement C3 ↓ ──→ Immune Activation ──→ CRP ↑ ───────→│
    │                   ↘                      ↘                  │
    ├──→ Complement C4 ↓  ╲                     ╲                 │
    │                       ╲                    ╲                │
    └──→ Proteinuria ↑ ──────────────────────────→ SLE FLARE ◄────┘
                                                    82% Risk
```

### Ranked Causal Pathways

**Pathway 1 — Strength: 0.73**
```
Anti-dsDNA ↑ → Complement C3 ↓ → Immune Activation → SLE Flare
```
*Mechanism: Immune complex formation → classical complement pathway consumption → systemic inflammation*

---

**Pathway 2 — Strength: 0.58**
```
Anti-dsDNA ↑ → Proteinuria ↑ → SLE Flare
```
*Mechanism: Glomerular immune complex deposition → lupus nephritis → renal flare*

---

**Pathway 3 — Strength: 0.41**
```
Immune Activation → CRP ↑ → SLE Flare
```
*Mechanism: Acute-phase response → hepatic CRP synthesis → systemic flare marker*

---

### Counterfactual Preview

> **Intervention:** Reduce Anti-dsDNA by 30%  
> **Effect propagation:** C3 rises to ~72 mg/dL → Immune activation decreases  
> **Result:** Flare risk drops from **82%** → **54%** (−28 percentage points)

---

## Biomarker Reference

### Patient SLE-7823 — Current Panel

| Biomarker | Reference Range | Patient Value | Deviation | Status |
|---|---|---|---|---|
| Anti-dsDNA | < 10 IU/mL | 142 IU/mL | +1320% | 🔴 HIGH ↑↑ |
| Complement C3 | 90–180 mg/dL | 48 mg/dL | −47% | 🟠 LOW ↓↓ |
| Complement C4 | 16–47 mg/dL | 9 mg/dL | −44% | 🟠 LOW ↓↓ |
| CRP | < 10 mg/L | 38 mg/L | +280% | 🔴 HIGH ↑ |
| ESR | < 20 mm/hr | 72 mm/hr | +260% | 🔴 HIGH ↑ |
| Proteinuria | < 150 mg/24h | 1,420 mg/24h | +847% | 🔴 HIGH ↑↑ |
| Platelet Count | 150–400 ×10⁹/L | 128 ×10⁹/L | −15% | 🟠 LOW ↓ |
| Haemoglobin | 12–16 g/dL | 10.2 g/dL | −15% | 🟠 LOW ↓ |
| WBC | 4.5–11 ×10⁹/L | 5.8 ×10⁹/L | — | 🟢 Normal |
| Lymphocytes | 1.0–4.8 ×10⁹/L | 0.9 ×10⁹/L | −6% | 🟠 LOW ↓ |
| ANA Titre | < 1:80 | 1:640 | — | 🔴 HIGH ↑↑ |

---

## Data Pipeline

### DVC Pipeline Stages

```
data/raw/
    │
    ▼  Stage 1: raw_ingest
data/staging/raw.parquet
    │
    ▼  Stage 2: validate
data/staging/validation_report.json
    │
    ▼  Stage 3: preprocess  (RobustScaler + median imputation)
data/staging/preprocessed.parquet
    │
    ▼  Stage 4: feature_engineering  (lag-1, delta, rolling stats)
data/processed/features.parquet
    │
    ▼  Stage 5: train_test_split  (patient-level, no visit leakage)
data/processed/train.parquet
data/processed/val.parquet
    │
    ▼  Stage 6: train  (BiLSTM + MLflow tracking)
models/checkpoints/best_model.pt
models/checkpoints/metrics.json
```

### Synthetic Patient Simulator — Markov States

```
● STABLE       (42%)   Anti-dsDNA < 10    C3 normal
    ↓ P=0.20
◐ MILD         (25%)   Anti-dsDNA ↑       ESR ↑
    ↓ P=0.20
⚠ PRE-FLARE   ( 8%)   Anti-dsDNA rising  C3↓
    ↓ P=0.45
🔴 FLARE       (13%)   Anti-dsDNA high    C3 very low
    ↓ P=0.60
↗ RECOVERY    (12%)   Improving on treatment
```

> Default: **500 patients × 12 visits** · ~15% flare prevalence

### Airflow DAG

```
raw_ingest → validate → preprocess → feature_engineering → train_test_split → dvc_push → train_model
```

Schedule: `@weekly` · Retries: 2 · Retry delay: 5 min

### Service Ports

| Service | Port | URL |
|---|---|---|
| FastAPI | 8000 | http://localhost:8000 |
| React Dashboard | 3000 | http://localhost:3000 |
| MLflow | 5000 | http://localhost:5000 |
| Airflow | 8080 | http://localhost:8080 |
| Prometheus | 9090 | http://localhost:9090 |
| Grafana | 3001 | http://localhost:3001 |
| Redis | 6379 | localhost:6379 |

---

## REST API

All clinical endpoints require a **JWT Bearer token**. Pydantic v2 enforces physiological range constraints at the API boundary.

| Method | Endpoint | Description | Auth |
|---|---|---|---|
| `POST` | `/api/v1/token` | Issue JWT from username + password | Public |
| `POST` | `/api/v1/predict` | Flare probability from 1–24 longitudinal visits. Returns probability, risk level, 95% CI, top 5 SHAP features. | JWT |
| `POST` | `/api/v1/explain` | Multi-layer explanation: SHAP + causal chains + RAG context + LLM narrative. | JWT |
| `POST` | `/api/v1/counterfactual` | What-if simulation: set/scale/shift intervention → SEM propagation → new risk + report. | JWT |
| `GET`  | `/api/v1/causal-graph` | Full causal graph as Cytoscape.js JSON with node metadata and edge mechanisms. | JWT |
| `POST` | `/api/v1/chat` | RAG-grounded LLM clinical assistant. Conversation history maintained. | JWT |
| `GET`  | `/api/v1/health` | Service health check — status, version, ISO timestamp. | Public |

> Full OpenAPI docs: `http://localhost:8000/api/docs`

---

## Quick Start

### Option A — Docker (Recommended)

```bash
# 1. Extract the project
unzip NECAMS.zip && cd necams_full

# 2. Configure environment
cp .env.example .env
# Edit .env — set NECAMS_SECRET_KEY to a strong random string

# 3. Start full stack
docker compose up -d

# 4. Verify health
curl http://localhost:8000/api/v1/health
# → {"status":"healthy","service":"NECAMS","version":"1.0.0"}
```

### Option B — Development

```bash
# Python 3.11+ required
pip install -r requirements.txt

# Generate synthetic training cohort
python simulator/patient.py
# → 500 patients × 12 visits → data/synthetic_cohort.parquet

# Run the full DVC pipeline
dvc repro

# Or train directly
python models/train.py \
  --train-data data/processed/train.parquet \
  --val-data   data/processed/val.parquet   \
  --epochs 50 --lr 1e-4 --embed-dim 256

# Start API with hot-reload
uvicorn api.main:app --reload --port 8000
```

### LM Studio Setup (Local LLM)

```bash
# 1. Download LM Studio from https://lmstudio.ai
# 2. Load model: Llama-3-8B-Instruct (Q4_K_M GGUF recommended)
# 3. Start local server on port 1234
# 4. Set environment variable:
export LM_STUDIO_URL=http://localhost:1234/v1
```

### Authentication

```bash
# Get token
curl -X POST http://localhost:8000/api/v1/token \
  -H "Content-Type: application/json" \
  -d '{"username": "dr_smith", "password": "any_password"}'

# Response
# {"access_token": "eyJ...", "token_type": "bearer"}
```

### Predict Flare Risk

```python
import requests

# Authenticate
token = requests.post("http://localhost:8000/api/v1/token",
    json={"username": "dr_smith", "password": "any"}
).json()["access_token"]

headers = {"Authorization": f"Bearer {token}"}

# Predict
result = requests.post("http://localhost:8000/api/v1/predict",
    headers=headers,
    json={
        "patient_id": "SLE-7823",
        "visits": [{
            "visit_date": "2024-06-01",
            "biomarkers": {
                "anti_dsdna":     142,
                "complement_c3":   48,
                "complement_c4":    9,
                "crp":             38,
                "esr":             72,
                "platelet_count": 128,
                "proteinuria":   1420
            }
        }]
    }
).json()

print(result["flare_probability"])  # 0.82
print(result["risk_level"])         # "HIGH"
print(result["confidence_interval"])# [0.74, 0.90]
```

### Counterfactual Simulation

```python
# "What if Anti-dsDNA were reduced by 30%?"
cf = requests.post("http://localhost:8000/api/v1/counterfactual",
    headers=headers,
    json={
        "patient_id":        "SLE-7823",
        "biomarkers":        {"Anti_dsDNA": 142, "complement_c3": 48},
        "variable":          "Anti_dsDNA",
        "intervention_type": "scale",
        "value":             0.70      # reduce by 30%
    }
).json()

print(cf["counterfactual_probability"])  # 0.54
print(cf["risk_change"])                 # -0.28
print(cf["narrative"])                   # "Reducing Anti-dsDNA by 30%..."
```

### Generate Synthetic Data

```python
from simulator.patient import SyntheticPatientSimulator

sim = SyntheticPatientSimulator(
    n_patients=500,
    n_visits=12,
    visit_interval_days=30,
    seed=42
)
df = sim.generate_cohort()

print(df.shape)                        # (6000, 18)
print(df["flare_label"].mean())        # ~0.15
print(df["disease_state"].value_counts())
# stable          2520  (42%)
# mild_activity   1500  (25%)
# recovery         720  (12%)
# flare            780  (13%)
# pre_flare        480  ( 8%)

sim.save_cohort("data/synthetic_cohort.parquet")
```

---

## Technology Stack

### Machine Learning

| Library | Version | Role |
|---|---|---|
| PyTorch | ≥ 2.1 | Core neural network framework |
| torchvision | ≥ 0.16 | ResNet-50 image encoder |
| transformers | ≥ 4.38 | Bio_ClinicalBERT text encoder |
| sentence-transformers | ≥ 2.6 | RAG embedding model |
| shap | ≥ 0.45 | Feature attribution |

### Causal Inference

| Library | Version | Role |
|---|---|---|
| causal-learn | ≥ 0.1.3 | PC algorithm for structure learning |
| dowhy | ≥ 0.11 | Causal effect estimation + refutation |
| econml | ≥ 0.15 | Heterogeneous treatment effects |
| networkx | ≥ 3.2 | Causal graph representation |

### RAG & Vector Search

| Library | Version | Role |
|---|---|---|
| faiss-cpu | ≥ 1.8 | Vector similarity search |
| pypdf | ≥ 4.0 | PDF document ingestion |

### Backend & Infrastructure

| Tool | Role |
|---|---|
| FastAPI ≥ 0.110 | REST API framework |
| Pydantic v2 | Schema validation |
| MLflow ≥ 2.10 | Experiment tracking |
| Apache Airflow ≥ 2.8 | Pipeline orchestration |
| DVC ≥ 3.40 | Data versioning |
| Docker Compose | Full-stack deployment |
| Prometheus + Grafana | Monitoring & dashboards |
| Redis | Caching |
| LM Studio | Local LLM inference |

### Frontend

| Tool | Role |
|---|---|
| React 18 | Clinical dashboard UI |
| Cytoscape.js | Interactive causal graph |
| Recharts | Longitudinal trajectory charts |
| Tailwind CSS | Utility-first styling |

---

## Project Structure

```
necams_full/
├── models/
│   ├── multimodal.py          # Full PyTorch NECAMSModel
│   └── train.py               # Training loop + MLflow logging
│
├── causal/
│   └── graph.py               # CausalGraph + ReasoningAgent
│
├── counterfactual/
│   └── engine.py              # What-if simulation engine (SEM)
│
├── rag/
│   └── pipeline.py            # FAISS RAG pipeline
│
├── api/
│   └── main.py                # FastAPI backend (7 endpoints + JWT)
│
├── simulator/
│   └── patient.py             # Synthetic patient cohort generator
│
├── dashboard/
│   └── App.jsx                # React clinical dashboard (7 pages)
│
├── pipeline/
│   └── necams_dag.py          # Apache Airflow DAG
│
├── monitoring/
│   └── prometheus.yml         # Prometheus scrape config
│
├── docker-compose.yml         # Full 7-service stack
├── dvc.yaml                   # Reproducible ML pipeline
├── Dockerfile                 # API container
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
└── README.md                  # This file
```

---

## Environment Configuration

```bash
# .env — copy from .env.example

# API security
NECAMS_SECRET_KEY=change-me-to-a-long-random-string
NECAMS_TOKEN_TTL_HOURS=24

# Local LLM
LM_STUDIO_URL=http://localhost:1234/v1

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000

# Redis
REDIS_URL=redis://localhost:6379/0
```

---

## Clinical Disclaimer

> ⚠️ **Research Tool** — NECAMS is intended as a research and decision-support tool. All model predictions **must be validated on local patient cohorts** before any clinical deployment. This system supports, but does not replace, clinical judgement. Consult ACR/EULAR guidelines and a qualified rheumatologist for all treatment decisions.

---

## License

MIT License — see `LICENSE` for details.

---

*NECAMS v1.0.0 · Built with PyTorch, FastAPI, React · MIT License*
