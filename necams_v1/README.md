# NECAMS
## Neuro-Causal Multimodal System for Early Flare Prediction in SLE

**Version 1.0.0** — Research-Grade Clinical AI Platform

---

### Quick Start

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Start the full stack
docker compose up -d

# 3. Generate synthetic training data
python simulator/patient.py

# 4. Run training
python models/train.py --epochs 50

# 5. Start API only (dev)
uvicorn api.main:app --reload --port 8000
```

### Service URLs

| Service    | URL                        |
|------------|----------------------------|
| API        | http://localhost:8000       |
| API Docs   | http://localhost:8000/api/docs |
| Dashboard  | http://localhost:3000       |
| MLflow     | http://localhost:5000       |
| Airflow    | http://localhost:8080       |
| Grafana    | http://localhost:3001       |
| Prometheus | http://localhost:9090       |

### LM Studio Setup

1. Download [LM Studio](https://lmstudio.ai)
2. Load a model (Llama-3-8B-Instruct GGUF recommended)
3. Start local server on port 1234
4. Set env var: `LM_STUDIO_URL=http://localhost:1234/v1`

### Project Structure

```
necams/
├── models/          # PyTorch multimodal architecture + training
├── causal/          # Causal graph, discovery, reasoning agent
├── counterfactual/  # What-if simulation engine
├── rag/             # FAISS knowledge retrieval pipeline
├── api/             # FastAPI backend
├── simulator/       # Synthetic patient data generator
├── pipeline/        # Airflow DAGs
├── dashboard/       # React clinical dashboard
├── monitoring/      # Prometheus + Grafana config
├── dvc.yaml         # Reproducible data pipeline
└── docker-compose.yml
```

### Authentication

```bash
# Get token
curl -X POST http://localhost:8000/api/v1/token \
  -H "Content-Type: application/json" \
  -d '{"username": "dr_smith", "password": "any_password"}'

# Use token
curl -X GET http://localhost:8000/api/v1/causal-graph \
  -H "Authorization: Bearer <token>"
```

### Example Prediction Request

```python
import requests

token = requests.post("http://localhost:8000/api/v1/token",
    json={"username": "dr", "password": "pass"}).json()["access_token"]

response = requests.post("http://localhost:8000/api/v1/predict",
    headers={"Authorization": f"Bearer {token}"},
    json={
        "patient_id": "SLE-7823",
        "visits": [{
            "visit_date": "2024-06-01",
            "biomarkers": {
                "anti_dsdna": 142, "complement_c3": 48, "complement_c4": 9,
                "crp": 38, "esr": 72, "platelet_count": 128, "proteinuria": 1420
            }
        }]
    }
)
print(response.json())
# {"flare_probability": 0.82, "risk_level": "HIGH", ...}
```

---

> **Important:** All model predictions require validation on local patient cohorts before clinical deployment. This system is intended as a research and decision-support tool.
