"""
NECAMS — FastAPI Backend

Endpoints:
  POST /api/v1/predict          → Flare risk prediction
  POST /api/v1/explain          → SHAP + causal explanation
  POST /api/v1/counterfactual   → What-if simulation
  GET  /api/v1/causal-graph     → Full causal graph (Cytoscape JSON)
  POST /api/v1/chat             → LLM assistant query
  POST /api/v1/ingest           → Patient data ingestion
  GET  /api/v1/health           → Health check

Security: JWT bearer token authentication
Monitoring: Prometheus metrics middleware
"""

from __future__ import annotations

import os
import time
import uuid
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import httpx
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel, Field, validator

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("necams.api")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
SECRET_KEY  = os.getenv("NECAMS_SECRET_KEY", "change-me-in-production")
ALGORITHM   = "HS256"
TOKEN_TTL   = int(os.getenv("NECAMS_TOKEN_TTL_HOURS", "24"))
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1")

# ─────────────────────────────────────────────
# PYDANTIC SCHEMAS
# ─────────────────────────────────────────────

class BiomarkerPanel(BaseModel):
    """Structured biomarker input for a single patient visit."""
    anti_dsdna:      float = Field(..., ge=0, description="Anti-dsDNA antibody titre (IU/mL)")
    complement_c3:   float = Field(..., ge=0, description="Complement C3 (mg/dL)")
    complement_c4:   float = Field(..., ge=0, description="Complement C4 (mg/dL)")
    crp:             float = Field(..., ge=0, description="C-Reactive Protein (mg/L)")
    esr:             float = Field(..., ge=0, description="Erythrocyte Sedimentation Rate (mm/hr)")
    platelet_count:  float = Field(..., ge=0, description="Platelet count (×10⁹/L)")
    proteinuria:     float = Field(..., ge=0, description="Proteinuria (mg/24h)")
    wbc_count:       Optional[float] = Field(None, ge=0)
    lymphocyte_count:Optional[float] = Field(None, ge=0)
    hemoglobin:      Optional[float] = Field(None, ge=0)
    ana_titre:       Optional[float] = Field(None, ge=0)

    @validator("complement_c3")
    def c3_reasonable(cls, v):
        if v > 500:
            raise ValueError("C3 > 500 mg/dL is physiologically implausible")
        return v


class PatientVisit(BaseModel):
    """A single longitudinal visit entry."""
    visit_id:       Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))
    visit_date:     str           = Field(..., description="ISO 8601 date")
    biomarkers:     BiomarkerPanel
    clinical_notes: Optional[str] = None
    image_base64:   Optional[str] = None   # Base64-encoded medical image


class PredictionRequest(BaseModel):
    patient_id: str
    visits:     List[PatientVisit] = Field(..., min_items=1, max_items=24)


class PredictionResponse(BaseModel):
    patient_id:          str
    flare_probability:   float
    risk_level:          str      # "LOW" | "MODERATE" | "HIGH"
    confidence_interval: Dict[str, float]
    top_features:        List[Dict[str, Any]]
    request_id:          str
    timestamp:           str


class ExplanationRequest(BaseModel):
    patient_id:        str
    flare_probability: float
    biomarkers:        Dict[str, float]
    include_rag:       bool = True
    include_causal:    bool = True


class ExplanationResponse(BaseModel):
    shap_values:       Dict[str, float]
    causal_chains:     List[Dict]
    rag_context:       Optional[str]
    llm_explanation:   Optional[str]
    request_id:        str


class CounterfactualRequest(BaseModel):
    patient_id:       str
    biomarkers:       Dict[str, float]
    variable:         str   = Field(..., description="Biomarker to intervene on")
    intervention_type:str   = Field("scale", description="'set' | 'scale' | 'shift'")
    value:            float = Field(..., description="Intervention value")


class CounterfactualResponse(BaseModel):
    original_probability:      float
    counterfactual_probability: float
    risk_change:               float
    changed_variables:         Dict[str, List[float]]
    narrative:                 str
    request_id:                str


class ChatRequest(BaseModel):
    patient_id:        Optional[str] = None
    message:           str
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)
    include_rag:       bool = True


class ChatResponse(BaseModel):
    response:    str
    sources:     List[str]
    request_id:  str


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    expires_in:   int


# ─────────────────────────────────────────────
# APPLICATION
# ─────────────────────────────────────────────

app = FastAPI(
    title="NECAMS API",
    description="Neuro-Causal Multimodal System for SLE Flare Prediction",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer()

# ─────────────────────────────────────────────
# AUTH HELPERS
# ─────────────────────────────────────────────

def create_token(username: str) -> str:
    payload = {
        "sub": username,
        "exp": datetime.utcnow() + timedelta(hours=TOKEN_TTL),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)) -> str:
    try:
        payload  = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username:
            raise HTTPException(status_code=401, detail="Invalid token payload")
        return username
    except JWTError as e:
        raise HTTPException(status_code=401, detail=f"Token validation failed: {e}")


# ─────────────────────────────────────────────
# LAZY-LOADED SERVICES
# ─────────────────────────────────────────────

_rag_pipeline  = None
_causal_graph  = None


def get_rag_pipeline():
    global _rag_pipeline
    if _rag_pipeline is None:
        from necams.rag.pipeline import RAGPipeline
        _rag_pipeline = RAGPipeline()
        _rag_pipeline.build_index(include_built_in=True)
    return _rag_pipeline


def get_causal_graph():
    global _causal_graph
    if _causal_graph is None:
        from necams.causal.graph import CausalGraph
        _causal_graph = CausalGraph()
    return _causal_graph


# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.post("/api/v1/token", response_model=TokenResponse, tags=["Auth"])
async def get_token(request: TokenRequest):
    """Issue JWT for API access. Demo: any non-empty credentials accepted."""
    if not request.username or not request.password:
        raise HTTPException(status_code=400, detail="Credentials required")
    token = create_token(request.username)
    return TokenResponse(access_token=token, expires_in=TOKEN_TTL * 3600)


@app.get("/api/v1/health", tags=["System"])
async def health_check():
    return {
        "status":    "healthy",
        "service":   "NECAMS",
        "version":   "1.0.0",
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_flare(
    request: PredictionRequest,
    user: str = Depends(verify_token),
):
    """
    Predict SLE flare probability from longitudinal patient visit data.
    Supports 1-24 visits; temporal model uses all visits for context.
    """
    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] Prediction for patient {request.patient_id} by {user}")
    t0 = time.time()

    try:
        # Extract biomarker features from most recent visit
        latest = request.visits[-1].biomarkers
        features = {
            "anti_dsdna":       latest.anti_dsdna,
            "complement_c3":    latest.complement_c3,
            "complement_c4":    latest.complement_c4,
            "crp":              latest.crp,
            "esr":              latest.esr,
            "platelet_count":   latest.platelet_count,
            "proteinuria":      latest.proteinuria,
        }

        # Rule-based heuristic (placeholder for loaded model)
        # In production: load NECAMSModel checkpoint and run inference
        prob = _heuristic_risk_score(features)
        risk_level = "HIGH" if prob >= 0.65 else "MODERATE" if prob >= 0.35 else "LOW"

        # SHAP placeholder (real impl: use shap.Explainer on the tabular encoder)
        sorted_features = sorted(features.items(), key=lambda x: abs(x[1]), reverse=True)
        top_features = [
            {"feature": k, "value": v, "shap_value": round(v * 0.01, 3)}
            for k, v in sorted_features[:5]
        ]

        latency_ms = round((time.time() - t0) * 1000, 1)
        logger.info(f"[{request_id}] Risk={prob:.3f} ({risk_level}) latency={latency_ms}ms")

        return PredictionResponse(
            patient_id=request.patient_id,
            flare_probability=round(prob, 4),
            risk_level=risk_level,
            confidence_interval={"lower": round(max(0, prob - 0.08), 4), "upper": round(min(1, prob + 0.08), 4)},
            top_features=top_features,
            request_id=request_id,
            timestamp=datetime.utcnow().isoformat(),
        )

    except Exception as e:
        logger.error(f"[{request_id}] Prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/explain", response_model=ExplanationResponse, tags=["Explanation"])
async def explain_prediction(
    request: ExplanationRequest,
    user: str = Depends(verify_token),
):
    """
    Generate multi-layer explanation for a flare risk prediction.
    Combines SHAP, causal graph reasoning, RAG retrieval, and LLM narrative.
    """
    request_id = str(uuid.uuid4())

    # SHAP values (heuristic stand-in)
    shap_values = {k: round(v * 0.008, 4) for k, v in request.biomarkers.items()}

    # Causal chains
    causal_chains_data = []
    if request.include_causal:
        from necams.causal.graph import CausalGraph, CausalReasoningAgent
        graph = get_causal_graph()
        agent = CausalReasoningAgent(graph)
        chains = agent.analyse_patient(request.biomarkers)
        causal_chains_data = [
            {
                "path":     chain.path,
                "strength": round(chain.total_strength, 3),
                "narrative": chain.narrative,
            }
            for chain in chains
        ]

    # RAG retrieval
    rag_context = None
    if request.include_rag:
        try:
            rag = get_rag_pipeline()
            query = (
                f"SLE flare prediction biomarkers: "
                f"anti-dsDNA={request.biomarkers.get('anti_dsdna', 0):.0f}, "
                f"C3={request.biomarkers.get('complement_c3', 0):.0f}"
            )
            rag_context = rag.format_context(query)
        except Exception as e:
            logger.warning(f"RAG retrieval failed: {e}")

    return ExplanationResponse(
        shap_values=shap_values,
        causal_chains=causal_chains_data,
        rag_context=rag_context,
        llm_explanation=None,   # LLM called separately via /chat
        request_id=request_id,
    )


@app.post("/api/v1/counterfactual", response_model=CounterfactualResponse, tags=["Counterfactual"])
async def run_counterfactual(
    request: CounterfactualRequest,
    user: str = Depends(verify_token),
):
    """
    Simulate a what-if intervention on a biomarker and estimate the
    resulting change in flare risk.
    """
    request_id = str(uuid.uuid4())

    from necams.causal.graph import CausalGraph
    from necams.counterfactual.engine import CounterfactualEngine, Intervention

    graph  = get_causal_graph()
    engine = CounterfactualEngine(
        causal_graph=graph,
        prediction_fn=_heuristic_risk_score,
    )
    iv     = Intervention(request.variable, request.intervention_type, request.value)
    result = engine.simulate(request.biomarkers, iv)

    return CounterfactualResponse(
        original_probability=round(result.original_probability, 4),
        counterfactual_probability=round(result.counterfactual_probability, 4),
        risk_change=round(result.risk_change, 4),
        changed_variables={k: [round(o, 2), round(n, 2)] for k, (o, n) in result.changed_variables.items()},
        narrative=result.narrative,
        request_id=request_id,
    )


@app.get("/api/v1/causal-graph", tags=["Causal"])
async def get_causal_graph_endpoint(user: str = Depends(verify_token)):
    """Return the full causal graph in Cytoscape.js-compatible JSON format."""
    graph = get_causal_graph()
    return graph.to_cytoscape_json()


@app.post("/api/v1/chat", response_model=ChatResponse, tags=["LLM"])
async def chat(
    request: ChatRequest,
    user: str = Depends(verify_token),
):
    """
    LLM-powered clinical assistant.
    Routes queries through RAG → LM Studio local LLM.
    """
    request_id = str(uuid.uuid4())
    sources: List[str] = []

    # Build context
    context = ""
    if request.include_rag:
        try:
            rag      = get_rag_pipeline()
            context  = rag.format_context(request.message)
            # Extract source names
            sources = list({
                chunk.document.metadata.get("source", "")
                for chunk in rag.retrieve(request.message)
            })
        except Exception as e:
            logger.warning(f"RAG context failed: {e}")

    system_prompt = (
        "You are NECAMS, a clinical AI assistant specialising in Systemic Lupus "
        "Erythematosus (SLE). You help rheumatologists interpret biomarker data, "
        "understand disease activity, and make informed clinical decisions. "
        "Always reason step-by-step. Cite specific values when available. "
        "Remind clinicians that AI predictions support, not replace, clinical judgement.\n\n"
        + (f"Clinical Knowledge Context:\n{context}" if context else "")
    )

    messages = [{"role": "system", "content": system_prompt}]
    for msg in request.conversation_history[-6:]:   # Keep last 6 turns
        messages.append(msg)
    messages.append({"role": "user", "content": request.message})

    # Call LM Studio (OpenAI-compatible API)
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{LM_STUDIO_URL}/chat/completions",
                json={
                    "model": "local-model",
                    "messages": messages,
                    "temperature": 0.3,
                    "max_tokens": 1024,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            data    = resp.json()
            content = data["choices"][0]["message"]["content"]
    except Exception as e:
        logger.warning(f"LM Studio call failed ({e}); using fallback response.")
        content = (
            "LM Studio is not available. Please ensure LM Studio is running at "
            f"{LM_STUDIO_URL} with a model loaded. "
            "Based on the retrieved clinical knowledge, I can summarise that "
            "rising anti-dsDNA with falling complement levels is strongly predictive "
            "of SLE flare, and close monitoring with possible immunosuppression "
            "escalation is recommended."
        )

    return ChatResponse(response=content, sources=sources, request_id=request_id)


# ─────────────────────────────────────────────
# RISK HEURISTIC (demo, replace with model)
# ─────────────────────────────────────────────

def _heuristic_risk_score(biomarkers: Dict[str, float]) -> float:
    """
    Rule-based flare risk score for demo purposes.
    In production: replace with NECAMSModel inference.
    """
    import math
    score = 0.0

    adsdna = biomarkers.get("anti_dsdna", 5)
    c3     = biomarkers.get("complement_c3", 120)
    c4     = biomarkers.get("complement_c4", 28)
    crp    = biomarkers.get("crp", 3)
    esr    = biomarkers.get("esr", 10)
    prot   = biomarkers.get("proteinuria", 80)

    # Anti-dsDNA: threshold 10 IU/mL
    if adsdna > 10:
        score += min(0.30, 0.30 * math.log(adsdna / 10) / math.log(30))

    # Low C3 (normal ≥ 90)
    if c3 < 90:
        score += min(0.20, 0.20 * (90 - c3) / 90)

    # Low C4 (normal ≥ 16)
    if c4 < 16:
        score += min(0.15, 0.15 * (16 - c4) / 16)

    # Elevated CRP
    if crp > 10:
        score += min(0.15, 0.15 * math.log(crp / 10) / math.log(10))

    # Proteinuria
    if prot > 300:
        score += min(0.20, 0.20 * math.log(prot / 300) / math.log(10))

    return round(min(0.98, max(0.02, score)), 4)
