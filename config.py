"""
Central configuration and single source of truth for SeepageRL:
Zero-Retraining Multi-Objective Traffic Signal Control (`Seepage-FRAP-EDF`).
"""

import os
from pathlib import Path
import sys
from typing import Dict, Tuple
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Operational Mode
USE_RL = True

# RL Hyperparameters
ALPHA_INIT = 0.30
ALPHA_MIN = 0.015
GAMMA = 0.90
EPSILON_START = 0.50
EPSILON_MIN = 0.04
EPSILON_DECAY = 0.9985

# Disjoint Seed Partitions
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(100001, 101001))
VAL_SEEDS: Tuple[int, ...] = tuple(range(50001, 50021))
TEST_SEEDS: Tuple[int, ...] = tuple(range(1, 31))

assert set(TRAIN_SEEDS).isdisjoint(VAL_SEEDS), "Train and Val seeds must be disjoint"
assert set(TRAIN_SEEDS).isdisjoint(TEST_SEEDS), "Train and Test seeds must be disjoint"
assert set(VAL_SEEDS).isdisjoint(TEST_SEEDS), "Val and Test seeds must be disjoint"

# Signal Timing Constraints (MUTCD / IRC:93 4-Phase Split Phasing + Adaptive Early Gap-Out)
APPROACH_ORDER: Tuple[str, str, str, str] = ("North", "East", "South", "West")
YELLOW_DURATION = 3
ALL_RED_DURATION = 2
GREEN_DURATION_OPTIONS: Tuple[int, int, int] = (6, 11, 16)
MAX_GREEN_DURATION = max(GREEN_DURATION_OPTIONS)

# Adaptive Green Mode Specs per approach: (min_green_sec, max_green_sec, early_gap_out, label)
GREEN_MODE_SPECS: Tuple[Tuple[int, int, bool, str], ...] = (
    (3, 6, True, "3-6s"),
    (4, 11, True, "4-11s"),
    (5, 16, True, "5-16s"),
)
assert tuple(spec[1] for spec in GREEN_MODE_SPECS) == GREEN_DURATION_OPTIONS

# Starvation Target Horizon & Look-Ahead Margin (Pillar 2 Predictive Multi-Leg EDF Masking)
# Note: With 4-phase split phasing (5s intergreen + up to 3.5s HV lag per switch),
# W_max serves as a soft starvation-mitigation target envelope rather than a zero-violation invariant under heavy surge.
STARVATION_WAIT_THRESHOLD = 60.0   # W_target in seconds
STARVATION_LOOKAHEAD_MARGIN = 10.0  # Base EDF headroom before W_target
ENABLE_STARVATION_MASK = True

# Canonical Multi-Objective Preference Profiles w_m in Simplex^3
# Order of orthogonal reward heads:
#   [0] Commuter & 2W Clearance Rate (r_commuter)
#   [1] System Delay & Queue Fairness (r_fairness)
#   [2] Heavy-Freight & Transit Progression (r_freight)
CANONICAL_PROFILES: Dict[str, np.ndarray] = {
    "balanced":           np.array([0.30, 0.50, 0.20], dtype=np.float64),
    "commuter_priority":  np.array([0.70, 0.25, 0.05], dtype=np.float64),
    "freight_priority":   np.array([0.05, 0.25, 0.70], dtype=np.float64),
    "emergency_corridor": np.array([0.05, 0.10, 0.85], dtype=np.float64),
}

TRAFFIC_PROFILE = "balanced"

PROFILE_METADATA = {
    "balanced": {"color": (46, 204, 113)},
    "commuter_priority": {"color": (52, 152, 219)},
    "freight_priority": {"color": (230, 126, 34)},
    "emergency_corridor": {"color": (231, 76, 60)},
}

# Physical Heterogeneous Vehicle Characteristics (IRC Urban Traffic PCU)
PCU_WEIGHTS: Dict[str, float] = {
    "bike": 0.40,
    "rickshaw": 0.80,
    "car": 1.00,
    "bus": 2.20,
    "truck": 2.50,
}

# Pillar 1 Seepage Dynamics Parameters (single source of truth)
S_BURST = 3.60          # Front-seeped 2W burst discharge rate (veh/sec/approach)
S_SAT = 1.20            # Main platoon saturation flow rate (PCU/sec/approach)
ALPHA_MAX = 0.75        # Max fraction of 2Ws able to filter to stop-line box
TAU_SEEP = 12.0         # Red-phase seepage accumulation time constant (sec)
TAU_LAG_MAX = 3.50      # Max heavy-vehicle startup inertia lag (sec)
LAMBDA_HV = 0.45        # Exponential growth rate of HV startup lag
BETA_BLOCK = 1.50       # Lateral pore-blockage multiplier per HV share

# State Discretization Cutoffs (Single Source of Truth, Strictly Aligned to GREEN_MODE_SPECS & Pre-EDF Trigger)
# 5 per-leg clearance buckets: 0=Empty, (0,2.5], (2.5,6.0] (Mode 0), (6.0,11.0] (Mode 1), >11.0s (Mode 2)
LEG_CLEAR_TIME_CUTOFFS: Tuple[float, float, float, float] = (0.0, 2.5, 6.0, 11.0)
# 4 per-leg wait buckets: [0,12], (12,26], (26,40] (warning runway), >40.0s (pre-EDF urgent window)
LEG_WAIT_TIME_CUTOFFS: Tuple[float, float, float] = (12.0, 26.0, 40.0)
# Coarsened opponent buckets for Pairwise Competition FRAP: (0=Empty, <=6.0s Mode0, >6.0s) & (<=12, (12,26], (26,40], >40)
PAIR_OPP_CLEAR_CUTOFFS: Tuple[float, float] = (0.0, 6.0)
# Global StateTuple cutoffs (aligned to Mode boundaries & Pre-EDF urgency window)
CLEAR_TIME_CUTOFFS: Tuple[float, float, float, float] = LEG_CLEAR_TIME_CUTOFFS
WAIT_TIME_CUTOFFS: Tuple[float, float] = (20.0, 40.0)

# Unobserved per-cycle execution jitter for out-of-distribution robustness evaluation
DEFAULT_STOCHASTIC_JITTER = 0.0

# Left-Hand Drive (LHD / IRC:93) Turning Intent Distribution
TURN_PROBABILITIES: Dict[str, float] = {
    "left": 0.20,
    "straight": 0.60,
    "right": 0.20,
}

# Reward Shaping Constants (Centered Positive-Q SMDP Scales Across All 3 Orthogonal Heads)
REWARD_SWITCH_OVERHEAD = 0.35
REWARD_COMMUTER_SCALE = 3.80
REWARD_QUEUE_PCU_PENALTY = 0.16
REWARD_MEAN_WAIT_PENALTY = 0.07
REWARD_MAX_WAIT_PENALTY = 0.06
REWARD_FREIGHT_DISCHARGE_SCALE = 3.60
REWARD_FREIGHT_WAIT_PENALTY = 0.16
REWARD_COMMUTER_BASELINE = 2.5
REWARD_FAIRNESS_BASELINE = 5.5
REWARD_FREIGHT_BASELINE = 2.5

# Action Space (12 Adaptive Single-Approach Macro-Actions): (Approach_Str, Phase_Int, Max_Green_Sec)
ACTION_SPACE: Dict[int, Tuple[str, int, int]] = {
    p_idx * len(GREEN_DURATION_OPTIONS) + m_idx: (app_str, p_idx, green_max)
    for p_idx, app_str in enumerate(APPROACH_ORDER)
    for m_idx, green_max in enumerate(GREEN_DURATION_OPTIONS)
}

# Scenario Definitions Calibrated Against 4-Phase Split-Phasing Effective Capacity
# Note: Under 4-phase switching (5s intergreen, max green 16s), practical effective green ratio ~ 0.68-0.76:
#   S1: (2*0.17 + 2*0.13) * 0.775 = 0.465 PCU/s vs ~0.82 PCU/s seepage capacity -> V/C ~ 0.57
#   S2: (2*0.14 + 2*0.14) * 1.040 = 0.582 PCU/s vs ~0.80 PCU/s mixed capacity -> V/C ~ 0.73
#   S3: (2*0.085 + 2*0.105) * 1.479 = 0.562 PCU/s vs ~0.72 PCU/s HV-lag capacity -> V/C ~ 0.78
#   S5: (2*0.12 + 2*0.16) * 1.575 = 0.882 PCU/s vs 0.714 PCU/s max HV ceiling -> V/C ~ 1.24
SCENARIO_CONFIGS = {
    "S1_2W_SURGE": {
        "description": "High two-wheeler surge (effective V/C ~ 0.57, morning commuter peak)",
        "target_vc": 0.57,
        "arrival_prob_ns": 0.17,
        "arrival_prob_ew": 0.13,
        "class_probs": {
            "bike": 0.55,
            "rickshaw": 0.15,
            "car": 0.20,
            "bus": 0.05,
            "truck": 0.05,
        },
    },
    "S2_BALANCED": {
        "description": "Balanced urban mixed traffic (lag-adjusted V/C ~ 0.73)",
        "target_vc": 0.73,
        "arrival_prob_ns": 0.14,
        "arrival_prob_ew": 0.14,
        "class_probs": {
            "bike": 0.35,
            "rickshaw": 0.10,
            "car": 0.35,
            "bus": 0.10,
            "truck": 0.10,
        },
    },
    "S3_FREIGHT": {
        "description": "Heavy industrial freight corridor (lag-adjusted V/C ~ 0.78)",
        "target_vc": 0.78,
        "arrival_prob_ns": 0.085,
        "arrival_prob_ew": 0.105,
        "class_probs": {
            "bike": 0.20,
            "rickshaw": 0.05,
            "car": 0.30,
            "bus": 0.22,
            "truck": 0.23,
        },
    },
    "S4_REGIME_SHIFT": {
        "description": "Dynamic regime shift: S1_2W_SURGE pre-midpoint -> S3_FREIGHT post-midpoint",
        "target_vc": 0.68,
        "shift_fraction": 0.5,
        "pre_regime": "S1_2W_SURGE",
        "post_regime": "S3_FREIGHT",
        # Uniform fallback parameters (midpoint blend) for closed-form schedulers
        "arrival_prob_ns": 0.1275,
        "arrival_prob_ew": 0.1175,
        "class_probs": {
            "bike": 0.375,
            "rickshaw": 0.10,
            "car": 0.25,
            "bus": 0.135,
            "truck": 0.14,
        },
    },
    "S5_OVERLOAD_STRESS": {
        "description": "Oversaturated stress test (V/C ~ 1.24, above 4-phase 16s HV capacity ceiling)",
        "target_vc": 1.24,
        "arrival_prob_ns": 0.12,
        "arrival_prob_ew": 0.16,
        "class_probs": {
            "bike": 0.15,
            "rickshaw": 0.05,
            "car": 0.30,
            "bus": 0.25,
            "truck": 0.25,
        },
    },
}

# Storage paths
MODEL_DIR = str(ROOT_DIR / "models")
MODEL_PATH = os.path.join(MODEL_DIR, "seepage_vector_qbank.npz")
