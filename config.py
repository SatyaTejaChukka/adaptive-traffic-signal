"""
Central configuration and single source of truth for SeepageRL:
Zero-Retraining Multi-Objective Traffic Signal Control.
"""

import os
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent

# Operational Mode
USE_RL = True
RL_TRAINING_MODE = False
RL_EVAL_MODE = True
LOAD_MODEL_ON_START = True
SAVE_MODEL_ON_EXIT = False

# RL Hyperparameters
ALPHA_INIT = 0.35
ALPHA_MIN = 0.05
GAMMA = 0.95
EPSILON_START = 0.35
EPSILON_MIN = 0.02
EPSILON_DECAY = 0.998

# Disjoint Seed Partitions (BUG-04 fix)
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
DEFAULT_GREEN_DURATION = 11
MIN_GREEN_DURATION = 3
MAX_GREEN_DURATION = 16
GREEN_DURATION_OPTIONS: Tuple[int, int, int] = (6, 11, 16)

# Adaptive Green Mode Specs per approach: (min_green_sec, max_green_sec, early_gap_out, label)
GREEN_MODE_SPECS: Tuple[Tuple[int, int, bool, str], ...] = (
    (3, 6, True, "3-6s"),
    (4, 11, True, "4-11s"),
    (5, 16, True, "5-16s"),
)

# Hard Starvation Constraint Bound & Look-Ahead Margin (Pillar 2 EDF Action Masking)
STARVATION_WAIT_THRESHOLD = 60.0   # W_max in seconds
STARVATION_LOOKAHEAD_MARGIN = 10.0  # Base EDF headroom before W_max
ENABLE_STARVATION_MASK = True

# Canonical Multi-Objective Preference Profiles w_m in Simplex^3
# Order of orthogonal reward heads:
#   [0] Commuter & 2W Clearance Rate (r_commuter)
#   [1] Fairness & Delay/Queue Control (r_fairness)
#   [2] Heavy-Freight & Transit Progression (r_freight)
CANONICAL_PROFILES: Dict[str, np.ndarray] = {
    "balanced":           np.array([0.30, 0.50, 0.20], dtype=np.float64),
    "commuter_priority":  np.array([0.70, 0.25, 0.05], dtype=np.float64),
    "freight_priority":   np.array([0.05, 0.25, 0.70], dtype=np.float64),
    "emergency_corridor": np.array([0.05, 0.10, 0.85], dtype=np.float64),
}

TRAFFIC_PROFILE = "balanced"

PROFILE_METADATA = {
    "balanced": {
        "title": "Balanced Mixed Flow",
        "desc": "Balances total delay fairness with mixed commuter and freight flow.",
        "weights": (0.30, 0.50, 0.20),
        "color": (46, 204, 113),
    },
    "commuter_priority": {
        "title": "Peak Commuter Rush",
        "desc": "Prioritizes rapid motorcycle, rickshaw, and car clearance.",
        "weights": (0.70, 0.25, 0.05),
        "color": (52, 152, 219),
    },
    "freight_priority": {
        "title": "Industrial Logistics Corridor",
        "desc": "Prioritizes heavy trucks and buses to minimize stopping inertia.",
        "weights": (0.05, 0.25, 0.70),
        "color": (230, 126, 34),
    },
    "emergency_corridor": {
        "title": "Emergency Preemption Mode",
        "desc": "Maximum corridor priority weighting for critical transit/freight.",
        "weights": (0.05, 0.10, 0.85),
        "color": (231, 76, 60),
    },
}

# Physical Heterogeneous Vehicle Characteristics (IRC / Indian Urban Traffic PCU)
PCU_WEIGHTS: Dict[str, float] = {
    "bike": 0.40,
    "rickshaw": 0.80,
    "car": 1.00,
    "bus": 2.20,
    "truck": 2.50,
}

PRIORITY_WEIGHTS: Dict[str, float] = {
    "bike": 1.00,
    "rickshaw": 1.10,
    "car": 1.00,
    "bus": 1.60,
    "truck": 1.80,
}

# Pillar 1 Seepage Dynamics Parameters (single source of truth)
S_BURST = 3.60          # Front-seeped 2W burst discharge rate (veh/sec/approach)
S_SAT = 1.20            # Main platoon saturation flow rate (PCU/sec/approach)
ALPHA_MAX = 0.75        # Max fraction of 2Ws able to filter to stop-line box
TAU_SEEP = 12.0         # Red-phase seepage accumulation time constant (sec)
TAU_LAG_MAX = 3.50      # Max heavy-vehicle startup inertia lag (sec)
LAMBDA_HV = 0.45        # Exponential growth rate of HV startup lag
BETA_BLOCK = 1.50       # Lateral pore-blockage multiplier per HV share

# State discretization cutoffs (single source of truth)
# 5 per-leg clearance buckets: 0=Empty, (0,2.5], (2.5,5.0], (5.0,10.0], >10.0s
LEG_CLEAR_TIME_CUTOFFS: Tuple[float, float, float, float] = (0.0, 2.5, 5.0, 10.0)
# 4 per-leg wait buckets aligned to W_max = 60s starvation horizon
LEG_WAIT_TIME_CUTOFFS: Tuple[float, float, float] = (15.0, 30.0, 45.0)
# Joint StateTuple cutoffs (used by legacy / scalar baselines M2 and counterfactual fallback)
CLEAR_TIME_CUTOFFS: Tuple[float, float, float, float] = (0.0, 3.5, 7.5, 12.5)
WAIT_TIME_CUTOFFS: Tuple[float, float] = (20.0, 40.0)

# Unobserved per-cycle execution jitter for out-of-distribution robustness evaluation
DEFAULT_STOCHASTIC_JITTER = 0.0

# Left-Hand Drive (LHD / IRC:93) Turning Intent Distribution
TURN_PROBABILITIES: Dict[str, float] = {
    "left": 0.20,
    "straight": 0.60,
    "right": 0.20,
}

# Reward shaping constants (single source of truth)
REWARD_SWITCH_OVERHEAD = 0.30
REWARD_COMMUTER_SCALE = 2.80
REWARD_QUEUE_PCU_PENALTY = 0.40
REWARD_MEAN_WAIT_PENALTY = 0.30
REWARD_MAX_WAIT_PENALTY = 0.25
REWARD_FREIGHT_DISCHARGE_SCALE = 3.50
REWARD_FREIGHT_WAIT_PENALTY = 0.55
REWARD_FAIRNESS_BASELINE = 7.0  # Keeps steady-state Q > 0 to avoid SMDP discounting bias toward long dt

# Action Space (12 Adaptive Single-Approach Macro-Actions): (Approach_Str, Phase_Int, Max_Green_Sec)
# Modes per approach: 0=Quick (3-6s gap-out), 1=Standard (4-11s gap-out), 2=Flush (5-16s gap-out)
ACTION_SPACE: Dict[int, Tuple[str, int, int]] = {
    0: ("North", 0, 6),
    1: ("North", 0, 11),
    2: ("North", 0, 16),
    3: ("East", 1, 6),
    4: ("East", 1, 11),
    5: ("East", 1, 16),
    6: ("South", 2, 6),
    7: ("South", 2, 11),
    8: ("South", 2, 16),
    9: ("West", 3, 6),
    10: ("West", 3, 11),
    11: ("West", 3, 16),
}

# Scenario Definitions Calibrated by Target Volume-to-Capacity (V/C) Ratio
# Single-approach saturation capacity = 1.20 PCU/s (+2W seepage burst);
# 4-phase effective green ratio (with 3s Yellow + 2s All-Red) ~ 0.62-0.75 => capacity ~ 0.68-0.85 PCU/s.
SCENARIO_CONFIGS = {
    "S1_2W_SURGE": {
        "description": "High two-wheeler surge (V/C ~ 0.62, morning commuter peak)",
        "target_vc": 0.62,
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
        "description": "Balanced urban mixed traffic (lag-adjusted V/C ~ 0.74)",
        "target_vc": 0.74,
        "arrival_prob_ns": 0.12,
        "arrival_prob_ew": 0.12,
        "class_probs": {
            "bike": 0.35,
            "rickshaw": 0.10,
            "car": 0.35,
            "bus": 0.10,
            "truck": 0.10,
        },
    },
    "S3_FREIGHT": {
        "description": "Heavy industrial freight corridor (lag-adjusted V/C ~ 0.80)",
        "target_vc": 0.80,
        "arrival_prob_ns": 0.07,
        "arrival_prob_ew": 0.10,
        "class_probs": {
            "bike": 0.20,
            "rickshaw": 0.05,
            "car": 0.30,
            "bus": 0.22,
            "truck": 0.23,
        },
    },
    "S4_REGIME_SHIFT": {
        "description": "Dynamic regime shift: S1_2W_SURGE [0, T/2) -> S3_FREIGHT [T/2, T]",
        "target_vc": 0.71,
        "shift_fraction": 0.5,
    },
    "S5_OVERLOAD_STRESS": {
        "description": "Oversaturated stress test (V/C ~ 1.24, above single-leg capacity ceiling)",
        "target_vc": 1.24,
        "arrival_prob_ns": 0.14,
        "arrival_prob_ew": 0.19,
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
MODEL_META_PATH = os.path.join(MODEL_DIR, "seepage_vector_qbank_meta.json")
LEGACY_MODEL_PATH = os.path.join(MODEL_DIR, "traffic_qtable.pkl")
