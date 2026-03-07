"""
NECAMS — Synthetic Patient Simulator

Generates realistic longitudinal SLE patient trajectories using a
Markov transition model with state-conditioned biomarker distributions.

Disease States:
  0 — Stable
  1 — Mild Activity
  2 — Pre-Flare
  3 — Flare
  4 — Recovery

Output: pandas DataFrame matching the NECAMS dataset schema.
"""

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# 1. DISEASE STATE MODEL
# ─────────────────────────────────────────────

class DiseaseState:
    STABLE        = 0
    MILD_ACTIVITY = 1
    PRE_FLARE     = 2
    FLARE         = 3
    RECOVERY      = 4

    LABELS = {
        0: "stable",
        1: "mild_activity",
        2: "pre_flare",
        3: "flare",
        4: "recovery",
    }


# ─────────────────────────────────────────────
# 2. MARKOV TRANSITION MATRIX
# ─────────────────────────────────────────────

#  From\To   Stable  Mild   Pre-F   Flare   Recov
TRANSITION_MATRIX = np.array([
    [0.70,   0.20,   0.07,   0.02,   0.01],   # from Stable
    [0.25,   0.45,   0.20,   0.07,   0.03],   # from Mild
    [0.05,   0.15,   0.30,   0.45,   0.05],   # from Pre-Flare
    [0.02,   0.05,   0.08,   0.25,   0.60],   # from Flare
    [0.40,   0.35,   0.15,   0.05,   0.05],   # from Recovery
], dtype=np.float64)


# ─────────────────────────────────────────────
# 3. BIOMARKER DISTRIBUTIONS PER STATE
# ─────────────────────────────────────────────

# Each biomarker: (mean, std) per state [Stable, Mild, Pre-Flare, Flare, Recovery]
BIOMARKER_DISTRIBUTIONS: Dict[str, List[Tuple[float, float]]] = {
    "anti_dsdna":    [(5,   2),   (25,  8),   (65,  15),  (150, 30),  (40,  12)],
    "complement_c3": [(120, 15),  (95,  12),  (72,  10),  (42,  8),   (80,  12)],
    "complement_c4": [(28,  4),   (22,  4),   (16,  3),   (8,   2),   (18,  4)],
    "crp":           [(3,   1.5), (12,  5),   (25,  8),   (58,  20),  (18,  7)],
    "esr":           [(10,  5),   (22,  8),   (42,  12),  (85,  25),  (30,  10)],
    "platelet_count":[(280, 40),  (245, 40),  (200, 35),  (110, 30),  (180, 35)],
    "proteinuria":   [(80,  30),  (200, 60),  (450, 100), (1800,400), (300, 80)],
    "wbc_count":     [(6.5, 1.2), (5.8, 1.1), (4.5, 0.9), (3.2, 0.8), (4.8, 1.0)],
    "lymphocyte_count":[(1.8,0.3),(1.4,0.3), (1.1,0.2),  (0.7,0.2),  (1.3,0.3)],
    "hemoglobin":    [(12.5,1.2), (11.8,1.1),(11.0,1.0), (9.8, 1.0), (11.2,1.0)],
    "ana_titre":     [(40, 20),   (80, 30),   (160, 40),  (320, 60),  (120, 35)],
}

# Clinical note templates per state (filled with f-string substitution)
NOTE_TEMPLATES = {
    DiseaseState.STABLE: [
        "Patient reports no new symptoms. Joints are non-tender. "
        "Skin examination unremarkable. Continues current hydroxychloroquine regimen.",
        "Routine review. Patient well. No rashes, alopecia, or serositis. "
        "Fatigue mildly improved. Lab results reviewed with patient.",
    ],
    DiseaseState.MILD_ACTIVITY: [
        "Patient reports mild joint achiness, particularly in MCPs and wrists. "
        "Mild malar erythema noted. ESR mildly elevated. Adjusting NSAID dose.",
        "Mild disease activity. Patient notes increased fatigue over past 2 weeks. "
        "Small lymphadenopathy palpated. Monitoring closely.",
    ],
    DiseaseState.PRE_FLARE: [
        "Rising anti-dsDNA noted. C3 and C4 declining. Patient reports "
        "increasing joint pain and new onset of hair thinning. "
        "Considering prednisolone taper. Close follow-up in 2 weeks.",
        "Serological signs of impending flare. Anti-dsDNA titre has tripled "
        "since last visit. Patient symptomatic with pleuritic chest pain and "
        "facial rash. Initiating increased immunosuppression.",
    ],
    DiseaseState.FLARE: [
        "Active flare confirmed. Fever, polyarthritis, facial butterfly rash. "
        "Renal function declining — proteinuria {prot:.0f} mg/24h. "
        "Anti-dsDNA {adsdna:.0f} IU/mL. Admitting for IV methylprednisolone.",
        "Severe lupus flare. SLEDAI score elevated. Emergency immunosuppression "
        "initiated. Nephrology consulted for renal involvement. "
        "Patient hospitalised.",
    ],
    DiseaseState.RECOVERY: [
        "Post-flare recovery. Symptoms improving on prednisolone. "
        "Anti-dsDNA falling. C3 trending upward. Tapering steroids cautiously.",
        "Recovering from recent flare. Patient improving. Renal function "
        "stabilising. Plan to continue current regimen and review in 4 weeks.",
    ],
}


# ─────────────────────────────────────────────
# 4. SYNTHETIC PATIENT SIMULATOR
# ─────────────────────────────────────────────

class SyntheticPatientSimulator:
    """
    Generates longitudinal SLE patient cohorts using:
    - Markov chain for disease state transitions
    - State-conditioned Gaussian biomarker sampling
    - Template-based clinical note generation
    - Optional inter-patient correlation modelling
    """

    def __init__(
        self,
        n_patients: int = 500,
        n_visits: int = 12,
        visit_interval_days: int = 30,
        seed: Optional[int] = 42,
    ):
        self.n_patients = n_patients
        self.n_visits   = n_visits
        self.visit_interval = visit_interval_days
        self.rng = np.random.default_rng(seed)

    def generate_cohort(self) -> pd.DataFrame:
        """Generate a full synthetic patient cohort as a DataFrame."""
        records = []
        for _ in range(self.n_patients):
            patient_records = self._simulate_patient()
            records.extend(patient_records)
        return pd.DataFrame(records)

    def _simulate_patient(self) -> List[Dict]:
        patient_id = str(uuid.uuid4())[:8]
        # Sample initial state — most patients start stable
        state = self.rng.choice(
            [DiseaseState.STABLE, DiseaseState.MILD_ACTIVITY],
            p=[0.65, 0.35],
        )
        base_date = pd.Timestamp("2020-01-01") + pd.Timedelta(
            days=int(self.rng.integers(0, 365))
        )
        records = []
        prev_biomarkers = None

        for visit_idx in range(self.n_visits):
            visit_date = base_date + pd.Timedelta(
                days=visit_idx * self.visit_interval + int(self.rng.integers(-5, 5))
            )
            biomarkers = self._sample_biomarkers(state, prev_biomarkers)
            note       = self._generate_note(state, biomarkers)
            flare_label = 1 if state == DiseaseState.FLARE else 0

            records.append({
                "patient_id":     patient_id,
                "visit_time":     visit_date,
                "visit_number":   visit_idx + 1,
                "disease_state":  DiseaseState.LABELS[state],
                "flare_label":    flare_label,
                "clinical_notes": note,
                **{f"bm_{k}": v for k, v in biomarkers.items()},
            })

            # Transition to next state
            state = self.rng.choice(5, p=TRANSITION_MATRIX[state])
            prev_biomarkers = biomarkers

        return records

    def _sample_biomarkers(
        self,
        state: int,
        prev: Optional[Dict[str, float]] = None,
        autocorr: float = 0.4,
    ) -> Dict[str, float]:
        """
        Sample biomarker values conditioned on disease state.
        Adds temporal autocorrelation from previous visit.
        """
        biomarkers = {}
        for bm, dists in BIOMARKER_DISTRIBUTIONS.items():
            mean, std = dists[state]
            new_val = float(self.rng.normal(mean, std))
            if prev is not None and bm in prev:
                new_val = autocorr * prev[bm] + (1 - autocorr) * new_val
            # Clamp to physiologically plausible range
            new_val = max(new_val, 0.1)
            biomarkers[bm] = round(new_val, 2)
        return biomarkers

    def _generate_note(self, state: int, biomarkers: Dict[str, float]) -> str:
        templates = NOTE_TEMPLATES[state]
        template  = self.rng.choice(templates)
        try:
            return template.format(
                prot=biomarkers.get("proteinuria", 0),
                adsdna=biomarkers.get("anti_dsdna", 0),
            )
        except KeyError:
            return template

    def save_cohort(self, path: str = "data/synthetic_cohort.parquet"):
        """Generate and persist the cohort to parquet for DVC versioning."""
        df = self.generate_cohort()
        df.to_parquet(path, index=False)
        print(f"[Simulator] Saved {len(df)} visit records for "
              f"{self.n_patients} patients to {path}")
        return df


# ─────────────────────────────────────────────
# 5. QUICK-START
# ─────────────────────────────────────────────

if __name__ == "__main__":
    sim = SyntheticPatientSimulator(n_patients=200, n_visits=10, seed=0)
    df  = sim.generate_cohort()
    print(df.head(10).to_string())
    print(f"\nFlare prevalence: {df['flare_label'].mean():.1%}")
    print(f"State distribution:\n{df['disease_state'].value_counts(normalize=True)}")
