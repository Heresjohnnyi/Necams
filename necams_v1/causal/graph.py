"""
NECAMS — Causal Discovery, Graph Representation, and Reasoning Agent

Modules:
  - CausalGraph          : NetworkX directed graph of SLE biomarker relationships
  - CausalDiscovery      : PC algorithm / DoWhy integration for structure learning
  - CausalReasoningAgent : Graph traversal + natural-language explanation generator
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# 1. CAUSAL GRAPH REPRESENTATION
# ─────────────────────────────────────────────

@dataclass
class CausalEdge:
    source: str
    target: str
    strength: float          # Estimated causal effect magnitude [0,1]
    confidence: float        # Bootstrap confidence [0,1]
    mechanism: str           # Clinical mechanism description
    literature_ref: str = ""


class CausalGraph:
    """
    Directed causal graph encoding known and learned SLE biomarker
    relationships.  Nodes represent clinical variables; edges represent
    directional causal influence with annotated mechanisms.
    """

    # ── Hard-coded expert prior edges from rheumatology literature ──
    PRIOR_EDGES: List[CausalEdge] = [
        CausalEdge(
            "Anti_dsDNA", "Complement_C3",
            strength=0.82, confidence=0.95,
            mechanism="Anti-dsDNA antibodies form immune complexes that "
                      "activate the classical complement pathway, consuming C3.",
        ),
        CausalEdge(
            "Anti_dsDNA", "Complement_C4",
            strength=0.78, confidence=0.93,
            mechanism="Complement C4 is consumed during classical pathway "
                      "activation triggered by immune complex deposition.",
        ),
        CausalEdge(
            "Complement_C3", "Immune_Activation",
            strength=0.75, confidence=0.90,
            mechanism="Low C3 reflects ongoing complement consumption, "
                      "amplifying downstream inflammatory cascade.",
        ),
        CausalEdge(
            "Complement_C4", "Immune_Activation",
            strength=0.71, confidence=0.88,
            mechanism="C4 depletion is a surrogate marker for immune-complex "
                      "mediated inflammation.",
        ),
        CausalEdge(
            "Immune_Activation", "CRP",
            strength=0.65, confidence=0.87,
            mechanism="Systemic inflammation elevates hepatic CRP synthesis.",
        ),
        CausalEdge(
            "Immune_Activation", "ESR",
            strength=0.60, confidence=0.85,
            mechanism="Elevated fibrinogen from acute-phase response raises ESR.",
        ),
        CausalEdge(
            "Immune_Activation", "Proteinuria",
            strength=0.70, confidence=0.89,
            mechanism="Immune complex deposition in glomeruli drives lupus nephritis.",
        ),
        CausalEdge(
            "Immune_Activation", "Platelet_Count",
            strength=-0.55, confidence=0.82,
            mechanism="Immune-mediated thrombocytopaenia reduces platelet count.",
        ),
        CausalEdge(
            "Immune_Activation", "SLE_Flare",
            strength=0.88, confidence=0.97,
            mechanism="Systemic immune dysregulation is the proximal cause of "
                      "clinical SLE flare.",
        ),
        CausalEdge(
            "CRP", "SLE_Flare",
            strength=0.45, confidence=0.80,
            mechanism="CRP elevation is a biomarker of active inflammation "
                      "associated with flare events.",
        ),
        CausalEdge(
            "Proteinuria", "SLE_Flare",
            strength=0.60, confidence=0.85,
            mechanism="New or worsening proteinuria indicates renal involvement "
                      "and active flare.",
        ),
        CausalEdge(
            "Anti_dsDNA", "SLE_Flare",
            strength=0.73, confidence=0.91,
            mechanism="Rising anti-dsDNA titre is strongly predictive of "
                      "imminent flare, particularly renal flare.",
        ),
    ]

    def __init__(self):
        self.graph = nx.DiGraph()
        self._node_metadata: Dict[str, Dict] = {}
        self._build_from_priors()

    def _build_from_priors(self):
        for edge in self.PRIOR_EDGES:
            self.graph.add_edge(
                edge.source,
                edge.target,
                strength=edge.strength,
                confidence=edge.confidence,
                mechanism=edge.mechanism,
                literature_ref=edge.literature_ref,
            )
        # Node-level metadata
        node_meta = {
            "Anti_dsDNA":       {"type": "biomarker", "unit": "IU/mL",  "normal_range": "<10"},
            "Complement_C3":    {"type": "biomarker", "unit": "mg/dL",  "normal_range": "90-180"},
            "Complement_C4":    {"type": "biomarker", "unit": "mg/dL",  "normal_range": "16-47"},
            "CRP":              {"type": "biomarker", "unit": "mg/L",   "normal_range": "<10"},
            "ESR":              {"type": "biomarker", "unit": "mm/hr",  "normal_range": "<20"},
            "Proteinuria":      {"type": "biomarker", "unit": "mg/24h", "normal_range": "<150"},
            "Platelet_Count":   {"type": "biomarker", "unit": "×10⁹/L","normal_range": "150-400"},
            "Immune_Activation":{"type": "state",    "unit": None,     "normal_range": None},
            "SLE_Flare":        {"type": "outcome",  "unit": None,     "normal_range": None},
        }
        nx.set_node_attributes(self.graph, node_meta)

    def add_learned_edge(self, edge: CausalEdge):
        self.graph.add_edge(
            edge.source, edge.target,
            strength=edge.strength,
            confidence=edge.confidence,
            mechanism=edge.mechanism,
        )

    def get_causal_paths(self, source: str, target: str) -> List[List[str]]:
        """Return all simple directed paths from source to target."""
        try:
            return list(nx.all_simple_paths(self.graph, source, target))
        except (nx.NodeNotFound, nx.NetworkXError):
            return []

    def to_cytoscape_json(self) -> Dict:
        """Serialise graph for Cytoscape.js rendering."""
        nodes = []
        for node, data in self.graph.nodes(data=True):
            nodes.append({
                "data": {
                    "id": node,
                    "label": node.replace("_", " "),
                    "type": data.get("type", "biomarker"),
                    "unit": data.get("unit"),
                    "normal_range": data.get("normal_range"),
                }
            })
        edges = []
        for src, tgt, data in self.graph.edges(data=True):
            edges.append({
                "data": {
                    "id": f"{src}__{tgt}",
                    "source": src,
                    "target": tgt,
                    "strength": round(data.get("strength", 0), 3),
                    "confidence": round(data.get("confidence", 0), 3),
                    "mechanism": data.get("mechanism", ""),
                }
            })
        return {"nodes": nodes, "edges": edges}

    def to_json(self) -> str:
        return json.dumps(self.to_cytoscape_json(), indent=2)


# ─────────────────────────────────────────────
# 2. CAUSAL DISCOVERY (data-driven structure learning)
# ─────────────────────────────────────────────

class CausalDiscovery:
    """
    Learns causal structure from observational biomarker data.
    Combines:
      - PC algorithm (causal-learn) for skeleton discovery
      - DoWhy for effect estimation and refutation
    Prior expert edges are used as soft constraints.
    """

    def __init__(self, prior_graph: Optional[CausalGraph] = None):
        self.prior_graph = prior_graph or CausalGraph()

    def discover(self, data: pd.DataFrame, alpha: float = 0.05) -> CausalGraph:
        """
        Run PC algorithm on biomarker panel data.

        Parameters
        ----------
        data  : DataFrame with one column per biomarker, rows = patient visits
        alpha : significance threshold for conditional independence tests
        """
        try:
            from causallearn.search.ConstraintBased.PC import pc
            from causallearn.utils.cit import fisherz

            node_names = list(data.columns)
            cg = pc(data.to_numpy(), alpha=alpha, ci_test=fisherz,
                    node_names=node_names)
            result_graph = CausalGraph()
            # Integrate learned edges into the prior graph
            for i, src in enumerate(node_names):
                for j, tgt in enumerate(node_names):
                    if cg.graph[i, j] == -1 and cg.graph[j, i] == 1:
                        # Directed edge src → tgt
                        if not result_graph.graph.has_edge(src, tgt):
                            result_graph.add_learned_edge(CausalEdge(
                                source=src, target=tgt,
                                strength=0.5, confidence=0.7,
                                mechanism="Data-driven discovery (PC algorithm)",
                            ))
            return result_graph

        except ImportError:
            # Graceful fallback if causal-learn not installed
            print("[CausalDiscovery] causal-learn not available; returning prior graph.")
            return self.prior_graph

    def estimate_effect(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        graph: CausalGraph,
    ) -> Dict:
        """
        Estimate average treatment effect using DoWhy.
        Returns ATE, confidence interval, and refutation results.
        """
        try:
            import dowhy
            from dowhy import CausalModel

            dot_graph = "digraph {"
            for src, tgt in graph.graph.edges():
                dot_graph += f" {src} -> {tgt};"
            dot_graph += "}"

            model = CausalModel(
                data=data,
                treatment=treatment,
                outcome=outcome,
                graph=dot_graph,
            )
            identified = model.identify_effect()
            estimate   = model.estimate_effect(
                identified,
                method_name="backdoor.linear_regression",
            )
            refute = model.refute_estimate(
                identified, estimate,
                method_name="random_common_cause",
            )
            return {
                "ate":         float(estimate.value),
                "refutation":  str(refute),
                "estimand":    str(identified),
            }
        except ImportError:
            return {"error": "dowhy not installed"}


# ─────────────────────────────────────────────
# 3. CAUSAL REASONING AGENT
# ─────────────────────────────────────────────

@dataclass
class CausalChain:
    path: List[str]
    total_strength: float
    mechanisms: List[str]
    narrative: str


class CausalReasoningAgent:
    """
    Traverses the causal graph to generate human-readable explanations.

    Capabilities:
      - Find all causal paths from a set of biomarkers to SLE flare
      - Rank paths by causal strength
      - Generate clinical narrative for each path
      - Answer structured questions about causal relationships
    """

    def __init__(self, graph: CausalGraph):
        self.graph = graph

    def analyse_patient(
        self,
        patient_biomarkers: Dict[str, float],
        top_n_paths: int = 3,
    ) -> List[CausalChain]:
        """
        Given observed biomarker values, identify the strongest causal
        chains leading to SLE flare risk.
        """
        # Identify aberrant biomarkers as candidate source nodes
        aberrant = self._flag_aberrant(patient_biomarkers)
        chains: List[CausalChain] = []

        for biomarker in aberrant:
            paths = self.graph.get_causal_paths(biomarker, "SLE_Flare")
            for path in paths:
                strength = self._path_strength(path)
                mechanisms = self._path_mechanisms(path)
                narrative  = self._build_narrative(path, mechanisms, patient_biomarkers)
                chains.append(CausalChain(
                    path=path,
                    total_strength=strength,
                    mechanisms=mechanisms,
                    narrative=narrative,
                ))

        chains.sort(key=lambda c: c.total_strength, reverse=True)
        return chains[:top_n_paths]

    def _flag_aberrant(self, biomarkers: Dict[str, float]) -> List[str]:
        """Return biomarkers that are outside normal ranges."""
        thresholds = {
            "Anti_dsDNA": ("high",   10.0),
            "Complement_C3": ("low",  90.0),
            "Complement_C4": ("low",  16.0),
            "CRP":           ("high", 10.0),
            "ESR":           ("high", 20.0),
            "Proteinuria":   ("high", 150.0),
        }
        aberrant = []
        for key, (direction, threshold) in thresholds.items():
            val = biomarkers.get(key)
            if val is None:
                continue
            if direction == "high" and val > threshold:
                aberrant.append(key)
            elif direction == "low" and val < threshold:
                aberrant.append(key)
        return aberrant

    def _path_strength(self, path: List[str]) -> float:
        """Geometric mean of edge strengths along path."""
        strengths = []
        for i in range(len(path) - 1):
            data = self.graph.graph.get_edge_data(path[i], path[i+1]) or {}
            strengths.append(abs(data.get("strength", 0.5)))
        return float(np.prod(strengths) ** (1.0 / max(len(strengths), 1)))

    def _path_mechanisms(self, path: List[str]) -> List[str]:
        mechanisms = []
        for i in range(len(path) - 1):
            data = self.graph.graph.get_edge_data(path[i], path[i+1]) or {}
            mechanisms.append(data.get("mechanism", "Unknown mechanism"))
        return mechanisms

    def _build_narrative(
        self,
        path: List[str],
        mechanisms: List[str],
        biomarkers: Dict[str, float],
    ) -> str:
        arrow_path = " → ".join(p.replace("_", " ") for p in path)
        lines = [f"Causal chain: {arrow_path}\n"]
        for i, (node, mechanism) in enumerate(zip(path[:-1], mechanisms)):
            val = biomarkers.get(node)
            val_str = f" (observed: {val:.1f})" if val is not None else ""
            lines.append(f"  Step {i+1}: {node.replace('_',' ')}{val_str}")
            lines.append(f"    → {mechanism}")
        return "\n".join(lines)

    def explain_prediction(
        self,
        patient_biomarkers: Dict[str, float],
        flare_probability: float,
    ) -> str:
        """Generate a structured clinical explanation for the given risk score."""
        chains = self.analyse_patient(patient_biomarkers)
        risk_label = (
            "HIGH" if flare_probability >= 0.65 else
            "MODERATE" if flare_probability >= 0.35 else "LOW"
        )
        lines = [
            f"SLE Flare Risk Assessment",
            f"━" * 40,
            f"Predicted flare probability: {flare_probability:.1%}  [{risk_label} RISK]",
            "",
            "Primary causal drivers identified:",
        ]
        for i, chain in enumerate(chains, 1):
            lines.append(f"\n[{i}] {chain.narrative}")
        return "\n".join(lines)
