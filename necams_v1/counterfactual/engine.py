"""
NECAMS — Counterfactual Reasoning Engine

Enables clinical "what-if" simulations by:
  1. Applying an intervention to a biomarker
  2. Propagating effects through the causal graph
  3. Re-running the prediction model on the modified biomarkers
  4. Comparing original vs counterfactual risk

Example:
  "What if Anti-dsDNA were reduced by 30%?"
  → C3 increases, immune activation decreases
  → New flare probability: 0.54 (was 0.82)
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import networkx as nx


# ─────────────────────────────────────────────
# 1. INTERVENTION SPECIFICATION
# ─────────────────────────────────────────────

@dataclass
class Intervention:
    """
    Specifies a hypothetical intervention on a biomarker.

    Types:
      - 'set'      : Fix variable to a specific value
      - 'scale'    : Multiply by a factor  (e.g. 0.7 = −30%)
      - 'shift'    : Add an absolute delta  (e.g. +50)
      - 'percentile': Set to a population percentile
    """
    variable: str
    intervention_type: str       # 'set' | 'scale' | 'shift' | 'percentile'
    value: float

    def apply(self, original_value: float) -> float:
        if self.intervention_type == "set":
            return self.value
        elif self.intervention_type == "scale":
            return original_value * self.value
        elif self.intervention_type == "shift":
            return original_value + self.value
        elif self.intervention_type == "percentile":
            # Would require population reference — placeholder
            return original_value * self.value
        raise ValueError(f"Unknown intervention type: {self.intervention_type}")

    def describe(self, original_value: float) -> str:
        new_val = self.apply(original_value)
        change  = new_val - original_value
        pct     = (change / original_value * 100) if original_value != 0 else 0
        sign    = "+" if pct >= 0 else ""
        return (
            f"{self.variable}: {original_value:.1f} → {new_val:.1f} "
            f"({sign}{pct:.1f}%)"
        )


# ─────────────────────────────────────────────
# 2. CAUSAL PROPAGATION
# ─────────────────────────────────────────────

class CausalPropagator:
    """
    Propagates interventional effects through the causal graph using
    a linear structural equation model (SEM) approximation.

    Each edge weight is treated as a linear causal coefficient.
    Effects are propagated in topological order.
    """

    def __init__(self, graph):
        """
        Parameters
        ----------
        graph : CausalGraph (from necams.causal.graph)
        """
        self.graph = graph.graph   # networkx DiGraph

    def propagate(
        self,
        original_biomarkers: Dict[str, float],
        intervention: Intervention,
    ) -> Dict[str, float]:
        """
        Apply an intervention and propagate effects through the causal graph.

        Returns the full modified biomarker dict.
        """
        modified = dict(original_biomarkers)

        # Step 1: Apply intervention to the target variable
        orig_val = modified.get(intervention.variable, 0.0)
        new_val  = intervention.apply(orig_val)
        delta    = new_val - orig_val
        modified[intervention.variable] = new_val

        # Step 2: Propagate delta in topological order
        try:
            topo_order = list(nx.topological_sort(self.graph))
        except nx.NetworkXUnfeasible:
            return modified  # Cycle detected — skip propagation

        # Accumulate deltas for each downstream node
        node_deltas: Dict[str, float] = {intervention.variable: delta}

        for node in topo_order:
            if node not in node_deltas:
                continue
            incoming_delta = node_deltas[node]
            for successor in self.graph.successors(node):
                edge_data = self.graph.get_edge_data(node, successor) or {}
                strength  = edge_data.get("strength", 0.5)
                propagated_delta = incoming_delta * strength

                if successor not in node_deltas:
                    node_deltas[successor] = 0.0
                node_deltas[successor] += propagated_delta

        # Step 3: Apply accumulated deltas to biomarker values
        for node, delta in node_deltas.items():
            if node in modified and node != "SLE_Flare" and node != "Immune_Activation":
                modified[node] = max(0.0, modified[node] + delta)

        return modified


# ─────────────────────────────────────────────
# 3. COUNTERFACTUAL ENGINE
# ─────────────────────────────────────────────

@dataclass
class CounterfactualResult:
    intervention: Intervention
    original_biomarkers: Dict[str, float]
    counterfactual_biomarkers: Dict[str, float]
    original_probability: float
    counterfactual_probability: float
    changed_variables: Dict[str, Tuple[float, float]]   # var -> (original, new)
    risk_change: float                                    # positive = increased risk
    narrative: str


class CounterfactualEngine:
    """
    Main counterfactual simulation interface.

    Usage:
        engine = CounterfactualEngine(causal_graph, prediction_fn)
        result = engine.simulate(
            biomarkers    = patient_biomarkers,
            intervention  = Intervention("Anti_dsDNA", "scale", 0.70),
        )
    """

    def __init__(
        self,
        causal_graph,
        prediction_fn: Callable[[Dict[str, float]], float],
        significance_threshold: float = 0.05,
    ):
        """
        Parameters
        ----------
        causal_graph      : CausalGraph instance
        prediction_fn     : Callable that maps biomarker dict → flare probability
        significance_threshold : Minimum biomarker change to report
        """
        self.propagator = CausalPropagator(causal_graph)
        self.predict    = prediction_fn
        self.threshold  = significance_threshold

    def simulate(
        self,
        biomarkers: Dict[str, float],
        intervention: Intervention,
    ) -> CounterfactualResult:
        """Run a single counterfactual simulation."""

        # 1. Compute original risk
        orig_prob = self.predict(biomarkers)

        # 2. Propagate intervention through causal graph
        cf_biomarkers = self.propagator.propagate(biomarkers, intervention)

        # 3. Compute counterfactual risk
        cf_prob = self.predict(cf_biomarkers)

        # 4. Identify significantly changed variables
        changed = {}
        for key in set(biomarkers) | set(cf_biomarkers):
            orig = biomarkers.get(key, 0.0)
            new  = cf_biomarkers.get(key, 0.0)
            if orig != 0.0 and abs((new - orig) / orig) > self.threshold:
                changed[key] = (orig, new)

        # 5. Generate narrative
        narrative = self._build_narrative(
            intervention, biomarkers, cf_biomarkers,
            orig_prob, cf_prob, changed,
        )

        return CounterfactualResult(
            intervention=intervention,
            original_biomarkers=biomarkers,
            counterfactual_biomarkers=cf_biomarkers,
            original_probability=orig_prob,
            counterfactual_probability=cf_prob,
            changed_variables=changed,
            risk_change=cf_prob - orig_prob,
            narrative=narrative,
        )

    def simulate_multiple(
        self,
        biomarkers: Dict[str, float],
        interventions: List[Intervention],
    ) -> List[CounterfactualResult]:
        """Simulate a panel of interventions and return ranked results."""
        results = [self.simulate(biomarkers, iv) for iv in interventions]
        # Sort by absolute risk reduction (best reduction first)
        results.sort(key=lambda r: r.risk_change)
        return results

    def optimal_intervention(
        self,
        biomarkers: Dict[str, float],
        candidate_variables: Optional[List[str]] = None,
        scale_factors: Optional[List[float]] = None,
    ) -> CounterfactualResult:
        """
        Search over candidate interventions to find the one that
        maximally reduces flare probability.
        """
        if candidate_variables is None:
            candidate_variables = ["Anti_dsDNA", "CRP", "ESR", "Proteinuria"]
        if scale_factors is None:
            scale_factors = [0.5, 0.7, 0.9]

        interventions = [
            Intervention(var, "scale", factor)
            for var in candidate_variables
            for factor in scale_factors
        ]
        results = self.simulate_multiple(biomarkers, interventions)
        return results[0]   # Best risk reducer

    def _build_narrative(
        self,
        intervention: Intervention,
        original: Dict[str, float],
        counterfactual: Dict[str, float],
        orig_prob: float,
        cf_prob: float,
        changed: Dict[str, Tuple[float, float]],
    ) -> str:
        risk_change = cf_prob - orig_prob
        direction   = "reduced" if risk_change < 0 else "increased"
        abs_change  = abs(risk_change)

        orig_val = original.get(intervention.variable, 0.0)
        lines = [
            "━" * 50,
            "COUNTERFACTUAL SIMULATION REPORT",
            "━" * 50,
            "",
            f"Intervention: {intervention.describe(orig_val)}",
            "",
            f"Original flare probability  : {orig_prob:.1%}",
            f"Counterfactual probability  : {cf_prob:.1%}",
            f"Risk change                 : {'+' if risk_change>=0 else ''}{risk_change:.1%}  "
            f"({'⬆ INCREASED' if risk_change>0 else '⬇ REDUCED'} by {abs_change:.1%})",
            "",
            "Downstream biomarker effects:",
        ]
        for var, (orig, new) in changed.items():
            if var == intervention.variable:
                continue
            pct = ((new - orig) / orig * 100) if orig != 0 else 0
            arrow = "↑" if pct > 0 else "↓"
            lines.append(
                f"  {var.replace('_',' '):<25}: "
                f"{orig:.1f} → {new:.1f}  ({arrow} {abs(pct):.1f}%)"
            )

        lines += [
            "",
            "Clinical interpretation:",
            f"  Reducing {intervention.variable.replace('_',' ')} has {direction} "
            f"the predicted flare risk from {orig_prob:.1%} to {cf_prob:.1%}.",
        ]
        return "\n".join(lines)
