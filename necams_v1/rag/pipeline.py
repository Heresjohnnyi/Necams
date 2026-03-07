"""
NECAMS — RAG Knowledge Retrieval Pipeline

Implements Retrieval-Augmented Generation for lupus clinical knowledge.

Pipeline:
  1. Document Loading   : PDF/text clinical guidelines and research papers
  2. Text Chunking      : Recursive character splitting with overlap
  3. Embedding          : SentenceTransformers (local, no API required)
  4. FAISS Indexing     : Flat L2 index for semantic similarity search
  5. Retrieval          : Top-k chunks with relevance scoring
  6. LLM Grounding      : Retrieved context injected into LLM prompt

Knowledge Sources:
  - ACR/EULAR SLE classification criteria
  - BILAG / SLEDAI scoring systems
  - Lupus nephritis treatment guidelines
  - Hydroxychloroquine monitoring guidelines
  - Biomarker reference ranges and clinical significance
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ─────────────────────────────────────────────
# 1. DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class Document:
    text: str
    metadata: Dict
    chunk_id: Optional[str] = None

    def __post_init__(self):
        if self.chunk_id is None:
            import hashlib
            self.chunk_id = hashlib.md5(self.text.encode()).hexdigest()[:12]


@dataclass
class RetrievedChunk:
    document: Document
    score: float       # Cosine similarity [0, 1]
    rank: int


# ─────────────────────────────────────────────
# 2. DOCUMENT LOADER
# ─────────────────────────────────────────────

class DocumentLoader:
    """Loads clinical documents from various formats."""

    @staticmethod
    def load_text_file(path: str) -> Document:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        return Document(
            text=text,
            metadata={"source": path, "type": "text"},
        )

    @staticmethod
    def load_pdf(path: str) -> Document:
        try:
            import pypdf
            reader = pypdf.PdfReader(path)
            text   = "\n".join(page.extract_text() for page in reader.pages)
            return Document(
                text=text,
                metadata={"source": path, "type": "pdf", "pages": len(reader.pages)},
            )
        except ImportError:
            raise ImportError("pypdf required: pip install pypdf")

    @classmethod
    def load_directory(cls, directory: str, extensions: Tuple = (".txt", ".pdf", ".md")) -> List[Document]:
        docs = []
        for path in Path(directory).rglob("*"):
            if path.suffix.lower() in extensions:
                try:
                    if path.suffix.lower() == ".pdf":
                        docs.append(cls.load_pdf(str(path)))
                    else:
                        docs.append(cls.load_text_file(str(path)))
                except Exception as e:
                    print(f"[Loader] Failed to load {path}: {e}")
        return docs

    @staticmethod
    def load_built_in_knowledge() -> List[Document]:
        """
        Returns embedded SLE clinical knowledge that ships with NECAMS.
        This ensures the RAG system works even without external documents.
        """
        knowledge_base = [
            {
                "text": (
                    "Anti-double stranded DNA (anti-dsDNA) antibodies are highly specific "
                    "for SLE (95-99% specificity) and are present in approximately 70% of "
                    "SLE patients. Rising anti-dsDNA titres are strongly associated with "
                    "disease flares, particularly lupus nephritis. Serial monitoring is "
                    "recommended every 3-6 months in stable patients and more frequently "
                    "during suspected flares. A fourfold rise in titre from nadir should "
                    "prompt clinical reassessment."
                ),
                "source": "NECAMS Built-in Knowledge Base",
                "category": "biomarker",
                "biomarker": "anti-dsDNA",
            },
            {
                "text": (
                    "Complement C3 and C4 levels are consumed during SLE disease activity "
                    "through immune complex-mediated classical pathway activation. Low C3 "
                    "(<90 mg/dL) and C4 (<16 mg/dL) in combination with elevated anti-dsDNA "
                    "constitute the serological 'triad' predictive of flare. C3 is more "
                    "sensitive; C4 may be persistently low in patients with C4 null alleles "
                    "independent of disease activity."
                ),
                "source": "NECAMS Built-in Knowledge Base",
                "category": "biomarker",
                "biomarker": "complement",
            },
            {
                "text": (
                    "The SLEDAI-2K (SLE Disease Activity Index 2000) is a validated 24-item "
                    "weighted score assessing disease activity across organ systems. "
                    "Scores: 0 = no activity, 1-5 = mild, 6-10 = moderate, 11-19 = high, "
                    "≥20 = very high activity. A change of ≥3 points indicates a clinically "
                    "meaningful flare. The score includes renal, neurological, musculoskeletal, "
                    "serosal, skin, and haematological components."
                ),
                "source": "NECAMS Built-in Knowledge Base",
                "category": "scoring",
            },
            {
                "text": (
                    "Hydroxychloroquine (HCQ) is recommended for all SLE patients without "
                    "contraindications (Grade A recommendation, ACR 2019 guidelines). "
                    "HCQ reduces flare frequency by 50%, prevents organ damage accrual, "
                    "reduces thrombotic risk, and improves overall survival. Standard dose: "
                    "≤5 mg/kg/day actual body weight to minimise retinal toxicity risk. "
                    "Annual ophthalmology review required after 5 years of use."
                ),
                "source": "NECAMS Built-in Knowledge Base",
                "category": "treatment",
            },
            {
                "text": (
                    "Lupus nephritis affects approximately 50% of SLE patients and is a "
                    "major cause of morbidity. Indication for renal biopsy: new proteinuria "
                    ">500 mg/24h, active urinary sediment, or unexplained renal impairment. "
                    "ISN/RPS Class III/IV nephritis requires induction with mycophenolate "
                    "mofetil (MMF) 2-3 g/day or cyclophosphamide plus high-dose "
                    "corticosteroids. Belimumab and voclosporin are approved adjunctive "
                    "agents for active lupus nephritis."
                ),
                "source": "NECAMS Built-in Knowledge Base",
                "category": "nephritis",
            },
            {
                "text": (
                    "Serological flare prediction: The combination of rising anti-dsDNA, "
                    "falling complement (C3/C4), and elevated CRP has a positive predictive "
                    "value of 78% for clinical flare within 3 months (Gordon et al., 2021). "
                    "Proteinuria ≥300 mg/24h increase from baseline indicates renal flare. "
                    "The Systemic Lupus Activity Questionnaire (SLAQ) patient-reported "
                    "measure correlates with SLEDAI and can supplement serological monitoring."
                ),
                "source": "NECAMS Built-in Knowledge Base",
                "category": "prediction",
            },
            {
                "text": (
                    "Cardiovascular risk management in SLE: Patients with SLE have a 5-10 "
                    "fold increased risk of cardiovascular events. Risk factors include "
                    "chronic corticosteroid use, antiphospholipid antibodies, hypertension, "
                    "and dyslipidaemia from disease and treatment. Annual cardiovascular "
                    "risk stratification, blood pressure monitoring, and lipid-lowering "
                    "therapy should be considered. Aspirin is recommended for "
                    "antiphospholipid antibody-positive patients without bleeding risk."
                ),
                "source": "NECAMS Built-in Knowledge Base",
                "category": "cardiovascular",
            },
            {
                "text": (
                    "Monitoring schedule for stable SLE: Clinical review every 3-6 months. "
                    "Laboratory panel (CBC, renal function, urinalysis, anti-dsDNA, C3/C4, "
                    "CRP/ESR) every 3-6 months in stable disease. More frequent monitoring "
                    "(monthly) during medication changes or suspected flare. "
                    "Annual assessments: ophthalmology (HCQ), bone density (if on steroids), "
                    "cardiovascular risk, blood pressure, lipids, vaccination status."
                ),
                "source": "NECAMS Built-in Knowledge Base",
                "category": "monitoring",
            },
        ]
        return [Document(text=d["text"], metadata={k: v for k, v in d.items() if k != "text"})
                for d in knowledge_base]


# ─────────────────────────────────────────────
# 3. TEXT CHUNKER
# ─────────────────────────────────────────────

class TextChunker:
    """Splits documents into overlapping chunks for fine-grained retrieval."""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap    = overlap

    def chunk(self, document: Document) -> List[Document]:
        text   = document.text
        chunks = []
        start  = 0
        idx    = 0

        while start < len(text):
            end   = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]

            # Prefer sentence boundaries
            if end < len(text):
                last_period = chunk_text.rfind(". ")
                if last_period > self.chunk_size // 2:
                    end = start + last_period + 1
                    chunk_text = text[start:end]

            chunks.append(Document(
                text=chunk_text.strip(),
                metadata={**document.metadata, "chunk_index": idx},
            ))
            start += self.chunk_size - self.overlap
            idx   += 1

        return chunks


# ─────────────────────────────────────────────
# 4. EMBEDDING MODEL
# ─────────────────────────────────────────────

class EmbeddingModel:
    """
    Wraps a SentenceTransformer model for local embedding generation.
    Default: 'all-MiniLM-L6-v2' (fast, 384-dim, clinically competent)
    For higher quality: 'pritamdeka/S-PubMedBert-MS-MARCO' (biomedical)
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or self.DEFAULT_MODEL
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: List[str]) -> np.ndarray:
        """Returns L2-normalised embeddings of shape (N, dim)."""
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.array(embeddings, dtype=np.float32)


# ─────────────────────────────────────────────
# 5. FAISS INDEX
# ─────────────────────────────────────────────

class FAISSKnowledgeStore:
    """
    FAISS-backed vector store for fast approximate nearest neighbour search
    over clinical document embeddings.
    """

    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self._index = None
        self._documents: List[Document] = []

    def _init_index(self):
        import faiss
        self._index = faiss.IndexFlatIP(self.embedding_dim)   # Inner product = cosine for L2-normed vecs

    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        if self._index is None:
            self.embedding_dim = embeddings.shape[1]
            self._init_index()
        self._index.add(embeddings)
        self._documents.extend(documents)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[RetrievedChunk]:
        if self._index is None or self._index.ntotal == 0:
            return []
        scores, indices = self._index.search(query_embedding.reshape(1, -1), top_k)
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:
                continue
            results.append(RetrievedChunk(
                document=self._documents[idx],
                score=float(score),
                rank=rank + 1,
            ))
        return results

    def save(self, path: str):
        import faiss, pickle
        faiss.write_index(self._index, f"{path}.faiss")
        with open(f"{path}.docs.pkl", "wb") as f:
            pickle.dump(self._documents, f)

    def load(self, path: str):
        import faiss, pickle
        self._index = faiss.read_index(f"{path}.faiss")
        with open(f"{path}.docs.pkl", "rb") as f:
            self._documents = pickle.load(f)


# ─────────────────────────────────────────────
# 6. RAG PIPELINE
# ─────────────────────────────────────────────

class RAGPipeline:
    """
    Full RAG pipeline orchestrator.

    build_index() → loads documents, chunks, embeds, indexes
    retrieve(query) → returns top-k relevant chunks
    format_context(query) → returns LLM-ready context string
    """

    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        top_k: int = 5,
    ):
        self.embedder = embedding_model or EmbeddingModel()
        self.chunker  = TextChunker(chunk_size, chunk_overlap)
        self.store    = FAISSKnowledgeStore()
        self.top_k    = top_k
        self._built   = False

    def build_index(
        self,
        documents: Optional[List[Document]] = None,
        knowledge_dir: Optional[str] = None,
        include_built_in: bool = True,
    ):
        """Build FAISS index from provided documents."""
        all_docs: List[Document] = []

        if include_built_in:
            all_docs.extend(DocumentLoader.load_built_in_knowledge())

        if documents:
            all_docs.extend(documents)

        if knowledge_dir and os.path.isdir(knowledge_dir):
            all_docs.extend(DocumentLoader.load_directory(knowledge_dir))

        # Chunk all documents
        all_chunks: List[Document] = []
        for doc in all_docs:
            all_chunks.extend(self.chunker.chunk(doc))

        print(f"[RAG] Indexing {len(all_chunks)} chunks from {len(all_docs)} documents...")

        # Embed all chunks in batch
        texts      = [c.text for c in all_chunks]
        embeddings = self.embedder.embed(texts)

        self.store.add_documents(all_chunks, embeddings)
        self._built = True
        print(f"[RAG] Index built. {self.store._index.ntotal} vectors indexed.")

    def retrieve(self, query: str) -> List[RetrievedChunk]:
        if not self._built:
            raise RuntimeError("Index not built. Call build_index() first.")
        query_emb = self.embedder.embed([query])
        return self.store.search(query_emb, self.top_k)

    def format_context(self, query: str, max_tokens: int = 2000) -> str:
        """Format retrieved chunks as context for the LLM prompt."""
        chunks = self.retrieve(query)
        context_parts = ["=== RETRIEVED CLINICAL KNOWLEDGE ===\n"]
        char_budget = max_tokens * 4   # rough chars-to-tokens ratio

        for chunk in chunks:
            source  = chunk.document.metadata.get("source", "Unknown")
            snippet = f"[Source: {source} | Relevance: {chunk.score:.2f}]\n{chunk.document.text}\n\n"
            if len("\n".join(context_parts)) + len(snippet) > char_budget:
                break
            context_parts.append(snippet)

        context_parts.append("=== END RETRIEVED KNOWLEDGE ===")
        return "\n".join(context_parts)
