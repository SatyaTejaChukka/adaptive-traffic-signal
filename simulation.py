"""
SeepageRL: Unified Single-Threaded Interactive Research Console & Visualizer.

Fixes applied:
  - BUG-08: Wraps `HeadlessTrafficEnv` directly as the single physics & decision truth
  - BUG-09: Zero recursion (`repeat()` removed), cached sprites, bounded queue rendering
  - BUG-10: Live dynamic signal countdown badges (never frozen at "30")
  - BUG-11: Single-threaded accumulator loop, side-effect-free imports, pathlib assets,
            cross-platform font fallbacks, and `--headless` CLI mode
  - BUG-12 / GAP-09: Wait warning auroras, visual 2W seepage in bike boxes, vehicle class badges,
                     fixed brake lights, decision-source badge, signed attribution bar, and sparkline
"""

from dataclasses import dataclass
import argparse
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import (
    APPROACH_ORDER,
    ENABLE_STARVATION_MASK,
    GREEN_MODE_SPECS,
    MAX_GREEN_DURATION,
    MODEL_PATH,
    PCU_WEIGHTS,
    PROFILE_METADATA,
    STARVATION_WAIT_THRESHOLD,
    TRAFFIC_PROFILE,
    USE_RL,
)
from counterfactual_explainer import CounterfactualIntrospector, CounterfactualReport
from headless_runner import HeadlessTrafficEnv
from rl_agent import (
    NUM_ACTIONS,
    DecomposedVectorQLearner,
    compute_starvation_mask,
    is_starvation_mask_active,
)
from rl_state import SeepageParams, compute_seepage_clear_time

ROOT_DIR = Path(__file__).resolve().parent
IMAGES_DIR = ROOT_DIR / "images"

# Native canvas & screen layout
SIM_NATIVE_W = 1400
SIM_NATIVE_H = 800
VIEW_W = 1060
VIEW_H = 606
BOTTOM_H = 194
SIDEBAR_W = 420
WINDOW_WIDTH = VIEW_W + SIDEBAR_W
WINDOW_HEIGHT = VIEW_H + BOTTOM_H

SCENARIO_CYCLE = ["S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"]

# Mapping between SimCore 4 approaches and visual canvas directions
APPROACH_TO_DIR = {"North": "down", "South": "up", "West": "right", "East": "left"}
DIR_TO_APPROACH = {v: k for k, v in APPROACH_TO_DIR.items()}


class SimSession:
    """
    Side-effect-free simulation session wrapping `HeadlessTrafficEnv` (`SimCore`).
    Can be stepped deterministically in headless tests or driven by Pygame at 60 FPS.
    """

    def __init__(
        self,
        scenario_id: str = "S2_BALANCED",
        seed: int = 1,
        sim_duration_sec: float = 1800.0,
        active_profile: str = TRAFFIC_PROFILE,
        use_rl: bool = USE_RL,
        enable_mask: bool = ENABLE_STARVATION_MASK,
        model_path: str = MODEL_PATH,
    ) -> None:
        self.params = SeepageParams()
        self.scenario_id = scenario_id
        self.seed = seed
        self.sim_duration_sec = sim_duration_sec
        self.env = HeadlessTrafficEnv(
            sim_duration_sec=sim_duration_sec,
            warmup_sec=0.0,
            seed=seed,
            scenario_id=scenario_id,
            params=self.params,
        )
        self.agent = DecomposedVectorQLearner(active_profile=active_profile)
        if os.path.exists(model_path):
            try:
                self.agent.load(model_path)
            except ValueError:
                pass
        self.introspector = CounterfactualIntrospector(params=self.params)

        self.controller_mode_rl = use_rl
        self.starvation_mask_active = enable_mask
        self.active_profile = active_profile
        self.agent.set_active_profile(active_profile)

        self.last_action: int = 1
        self.last_mask: np.ndarray = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self.last_mask_forced: bool = False
        self.last_q_values: np.ndarray = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self.last_report: Optional[CounterfactualReport] = None
        self.last_decision_source: str = "init"
        self.last_telemetry: Dict[str, Any] = {}
        self.throughput_history: List[float] = [0.0] * 40
        self.wait_history: List[float] = [0.0] * 40
        self.decision_log: List[Dict[str, Any]] = []

    def reset_scenario(self, scenario_id: Optional[str] = None, seed: Optional[int] = None) -> None:
        if scenario_id is not None:
            self.scenario_id = scenario_id
        if seed is not None:
            self.seed = seed
        self.env = HeadlessTrafficEnv(
            sim_duration_sec=self.sim_duration_sec,
            warmup_sec=0.0,
            seed=self.seed,
            scenario_id=self.scenario_id,
            params=self.params,
        )
        self.last_mask_forced = False
        self.last_report = None
        self.last_decision_source = "init"
        self.throughput_history = [0.0] * 40
        self.wait_history = [0.0] * 40
        self.decision_log = []

    def set_profile(self, profile_name: str) -> None:
        self.active_profile = profile_name
        self.agent.set_active_profile(profile_name)

    def _choose_action(self) -> int:
        state, telemetry = self.env.get_state_and_telemetry()
        self.last_telemetry = telemetry

        q_counts_by_app = {
            app: sum(telemetry["approach_counts"][app].values())
            for app in APPROACH_ORDER
        }
        total_q = sum(q_counts_by_app.values())

        mask = compute_starvation_mask(
            wait_by_approach=telemetry["wait_by_approach"],
            t_clear_by_approach=telemetry["t_clear_by_approach"],
            q_count_by_approach=q_counts_by_app,
            w_max=STARVATION_WAIT_THRESHOLD,
            enable_mask=self.starvation_mask_active,
            current_phase=state[4],
        )
        self.last_mask = mask
        self.last_mask_forced = is_starvation_mask_active(mask, q_counts_by_app)
        mask_forced = self.last_mask_forced

        if not self.controller_mode_rl:
            next_phase = (int(state[4]) + 1) % 4
            action = next_phase * 3 + 1
            self.last_decision_source = "fixed_timer"
            self.last_report = None
            self.last_q_values = np.zeros(NUM_ACTIONS, dtype=np.float64)
            return action

        q_cgpi, eff_q = self.agent.compute_cgpi_q_values(state, telemetry=telemetry)
        self.last_q_values = q_cgpi

        is_seen = self.agent.has_visited_state(state, telemetry=telemetry)
        if total_q == 0:
            src = "idle"
        elif mask_forced:
            src = "starvation_mask"
        elif is_seen:
            src = "learned_cgpi"
        else:
            src = "unseen_fallback"

        action, _ = self.agent.select_action(state, mask, training=False, telemetry=telemetry)
        self.last_decision_source = src

        self.last_report = self.introspector.explain_decision(
            state=state,
            q_vectors_active=eff_q,
            q_bank_state=self.agent.get_state_q_bank(state, telemetry=telemetry),
            mask=mask,
            active_profile=self.active_profile,
            active_weights=self.agent.active_weights,
            t_clear_by_approach=telemetry["t_clear_by_approach"],
            wait_by_approach=telemetry["wait_by_approach"],
            w_max=STARVATION_WAIT_THRESHOLD,
            chosen_action_override=action,
            decision_source=src,
            full_q_bank=self.agent.q_bank,
            leg_states_by_approach=telemetry.get("leg_states"),
            approach_counts_by_approach=telemetry["approach_counts"],
            red_elapsed_by_approach=self.env.red_elapsed,
        )
        self.decision_log.append({
            "t": int(self.env.current_time),
            "state": list(state),
            "action": action,
            "source": src,
            "mask_forced": self.last_report.mask_forced_decision,
            "margin": self.last_report.scalar_margin,
            "contributions": self.last_report.component_contributions,
            "profile_flips": self.last_report.profile_flips,
            "opposing_trucks_to_flip": self.last_report.opposing_trucks_to_flip,
            "narrative": self.last_report.narrative_summary,
        })
        return action

    def export_decision_log_jsonl(self, filepath: str) -> None:
        """Writes per-decision structured JSON lines for auditability (ADV-07)."""
        import json as _json
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            for rec in self.decision_log:
                f.write(_json.dumps(rec) + "\n")

    def step_one_second(self) -> None:
        if self.env.needs_decision():
            act = self._choose_action()
            self.last_action = act
            mask_active = bool(getattr(self, "last_mask_forced", False))
            if self.controller_mode_rl:
                self.env.begin_macro_action(act, mask_active=mask_active)
            else:
                self.env.begin_macro_action(
                    act, mask_active=False, allow_gap_out=False, green_override=10
                )

        self.env.tick_one_second(active_profile=self.active_profile)
        _, tel = self.env.get_state_and_telemetry()
        self.last_telemetry = tel

        total_passed = sum(self.env.class_discharged_counts.values())
        tp = float(total_passed) / max(1.0, self.env.current_time)
        self.throughput_history.append(tp)
        if len(self.throughput_history) > 40:
            self.throughput_history.pop(0)

        max_w = max(tel["wait_by_approach"].values())
        self.wait_history.append(max_w)
        if len(self.wait_history) > 40:
            self.wait_history.pop(0)

    def run_headless(self, max_seconds: Optional[int] = None) -> Any:
        limit = int(max_seconds if max_seconds is not None else self.sim_duration_sec)
        for _ in range(limit):
            if self.env.current_time >= self.sim_duration_sec:
                break
            self.step_one_second()
        return self.env.get_episode_metrics()


# ---------------------------------------------------------------------
# Pygame UI Button Component
# ---------------------------------------------------------------------
class UIButton:
    def __init__(self, rect: Tuple[int, int, int, int], label: str, hotkey: str, color: Tuple[int, int, int]):
        import pygame
        self.rect = pygame.Rect(rect)
        self.label = label
        self.hotkey = hotkey
        self.base_color = color
        self.is_hovered = False
        self.is_active = False

    def check_hover(self, mouse_pos: Tuple[int, int]) -> bool:
        self.is_hovered = self.rect.collidepoint(mouse_pos)
        return self.is_hovered

    def draw(self, surface: Any, font: Any, font_small: Any) -> None:
        import pygame
        if self.is_active:
            bg_col = self.base_color
            border_col = (255, 255, 255)
            border_w = 2
        elif self.is_hovered:
            bg_col = tuple(min(255, c + 35) for c in self.base_color)
            border_col = (200, 210, 235)
            border_w = 2
        else:
            bg_col = self.base_color
            border_col = tuple(max(0, c - 25) for c in self.base_color)
            border_w = 1

        pygame.draw.rect(surface, bg_col, self.rect, border_radius=6)
        pygame.draw.rect(surface, border_col, self.rect, border_w, border_radius=6)

        txt_surf = font.render(self.label, True, (255, 255, 255))
        t_rect = txt_surf.get_rect(center=(self.rect.centerx, self.rect.centery - (4 if self.hotkey else 0)))
        surface.blit(txt_surf, t_rect)

        if self.hotkey:
            hk_surf = font_small.render(f"[{self.hotkey}]", True, (210, 220, 240))
            hk_rect = hk_surf.get_rect(center=(self.rect.centerx, self.rect.centery + 10))
            surface.blit(hk_surf, hk_rect)


# ---------------------------------------------------------------------
# Pygame Interactive Application (Single-Threaded, Zero-Leak Renderer)
# ---------------------------------------------------------------------
def _load_font(pygame_mod: Any, preferred: str, size: int, bold: bool = False) -> Any:
    try:
        return pygame_mod.font.SysFont(preferred, size, bold=bold)
    except Exception:
        return pygame_mod.font.Font(None, size + 2)


# Approach geometry on the 1400x800 native canvas (left-hand traffic matching mod_int.png)
APPROACH_GEOMETRY: Dict[str, Dict[str, Any]] = {
    "North": {
        "dir": "down",
        "axis": "y",
        "sign": 1.0,
        "stop_pos": 265.0,
        "s_enter": 70.0,
        "box_edge": 335.0,
        "entry_s": -330.0,
        "exit_s": 1050.0,
        "lane_centers": (773.0, 746.0, 712.0),
        "box_s": (57.0, 41.0, 25.0),
        "box_lat": (765.0, 744.0, 723.0, 702.0),
        "left":  {"out_dir": "right", "exit_edge": 790.0, "out_lanes": (350.0, 376.0, 410.0)},
        "right": {"out_dir": "left",  "exit_edge": 590.0, "out_lanes": (514.0, 488.0, 454.0)},
    },
    "East": {
        "dir": "left",
        "axis": "x",
        "sign": -1.0,
        "stop_pos": 860.0,
        "s_enter": 70.0,
        "box_edge": 790.0,
        "entry_s": -610.0,
        "exit_s": 1060.0,
        "lane_centers": (514.0, 488.0, 454.0),
        "box_s": (52.0, 36.0, 20.0),
        "box_lat": (505.0, 484.0, 463.0, 442.0),
        "left":  {"out_dir": "down", "exit_edge": 533.0, "out_lanes": (773.0, 746.0, 712.0)},
        "right": {"out_dir": "up",   "exit_edge": 335.0, "out_lanes": (607.0, 634.0, 668.0)},
    },
    "South": {
        "dir": "up",
        "axis": "y",
        "sign": -1.0,
        "stop_pos": 595.0,
        "s_enter": 62.0,
        "box_edge": 533.0,
        "entry_s": -320.0,
        "exit_s": 1050.0,
        "lane_centers": (607.0, 634.0, 668.0),
        "box_s": (52.0, 36.0, 20.0),
        "box_lat": (605.0, 626.0, 647.0, 668.0),
        "left":  {"out_dir": "left",  "exit_edge": 590.0, "out_lanes": (514.0, 488.0, 454.0)},
        "right": {"out_dir": "right", "exit_edge": 790.0, "out_lanes": (350.0, 376.0, 410.0)},
    },
    "West": {
        "dir": "right",
        "axis": "x",
        "sign": 1.0,
        "stop_pos": 520.0,
        "s_enter": 70.0,
        "box_edge": 590.0,
        "entry_s": -590.0,
        "exit_s": 1060.0,
        "lane_centers": (350.0, 376.0, 410.0),
        "box_s": (62.0, 46.0, 30.0),
        "box_lat": (350.0, 371.0, 392.0, 413.0),
        "left":  {"out_dir": "up",   "exit_edge": 335.0, "out_lanes": (607.0, 634.0, 668.0)},
        "right": {"out_dir": "down", "exit_edge": 533.0, "out_lanes": (773.0, 746.0, 712.0)},
    },
}

DIR_UNIT_VEC: Dict[str, Tuple[float, float]] = {
    "right": (1.0, 0.0),
    "left": (-1.0, 0.0),
    "down": (0.0, 1.0),
    "up": (0.0, -1.0),
}

VEHICLE_KINEMATICS: Dict[str, Tuple[float, float, float]] = {
    # (max_speed px/s, accel px/s^2, decel px/s^2)
    "bike": (290.0, 340.0, 420.0),
    "rickshaw": (245.0, 250.0, 340.0),
    "car": (265.0, 240.0, 340.0),
    "bus": (205.0, 150.0, 240.0),
    "truck": (195.0, 140.0, 230.0),
}


@dataclass
class VisualVehicle:
    """Continuous-position visual proxy for a discrete SimCore vehicle."""

    obj_id: int
    approach: str
    dir_name: str
    v_class: str
    turn: str
    lane: int
    length: float
    width: float
    s: float
    lat: float
    speed: float = 0.0
    accel: float = 0.0
    state: str = "queued"  # "queued" | "departing"
    is_seeping: bool = False
    seep_slot_idx: Optional[int] = None
    seep_target_s: float = 0.0
    seep_target_lat: float = 0.0


def _eval_quadratic_bezier_arc(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    dist_along: float,
    out_vec: Tuple[float, float],
) -> Tuple[float, float, float, float]:
    """Evaluates center (cx, cy) and tangent (dx, dy) along a C1 quadratic Bezier curve."""
    steps = 16
    pts = []
    cum = [0.0]
    for i in range(steps + 1):
        t = i / float(steps)
        u = 1.0 - t
        bx = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0]
        by = u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1]
        pts.append((bx, by))
        if i > 0:
            seg = math.hypot(bx - pts[i - 1][0], by - pts[i - 1][1])
            cum.append(cum[-1] + seg)

    total_len = cum[-1]
    if dist_along >= total_len:
        rem = dist_along - total_len
        return p2[0] + out_vec[0] * rem, p2[1] + out_vec[1] * rem, out_vec[0], out_vec[1]

    for i in range(1, len(cum)):
        if dist_along <= cum[i]:
            seg_len = max(1e-6, cum[i] - cum[i - 1])
            frac = (dist_along - cum[i - 1]) / seg_len
            x0, y0 = pts[i - 1]
            x1, y1 = pts[i]
            cx = x0 + (x1 - x0) * frac
            cy = y0 + (y1 - y0) * frac
            dx = (x1 - x0) / seg_len
            dy = (y1 - y0) / seg_len
            return cx, cy, dx, dy

    return p2[0], p2[1], out_vec[0], out_vec[1]


class VisualTrafficTracker:
    """
    Maintains smooth 60 FPS continuous kinematics (arrivals, queue creep, 2W seepage,
    and single-approach LHD turning discharge) synchronized to `HeadlessTrafficEnv`.
    """

    def __init__(self, sprite_cache: Dict[Tuple[str, str], Any]) -> None:
        self.sprite_cache = sprite_cache
        self.vehicles_by_app: Dict[str, List[VisualVehicle]] = {app: [] for app in APPROACH_GEOMETRY}
        self.green_release_times: Dict[int, float] = {}
        self._initialized = False
        self._last_env_id: Optional[int] = None
        self._last_sim_time: float = -1.0
        self._last_discharged: Dict[str, int] = {}
        self._transient_id_seq = -1

    def _compute_green_release_schedule(self, env: Any, tick_progress: float) -> Dict[int, float]:
        """
        Exact replica of `HeadlessTrafficEnv._discharge_one_second` over `_live_green_rem`
        to compute smooth continuous `time_to_go` (in sim-seconds) for every vehicle
        guaranteed to clear during the current green phase. Eliminates stop-and-go
        stuttering at the stop line between 1-second simulation ticks.
        """
        if env.is_yellow == 1 or getattr(env, "is_all_red", 0) == 1 or env._live_green_rem <= 0:
            return {}

        app = APPROACH_ORDER[env.current_phase]
        queue = list(env.queues[app])
        if not queue:
            return {}

        params = env.params
        g_rem = int(env._live_green_rem)
        if getattr(env, "_live_green_initialized", False) and app in env._phase_discharge_state:
            st = dict(env._phase_discharge_state[app])
        else:
            counts = {k: 0 for k in params.pcu_weights}
            for qv in queue:
                if qv.vehicle_class in counts:
                    counts[qv.vehicle_class] += 1
            _, bd = compute_seepage_clear_time(counts, float(env.red_elapsed.get(app, 0.0)), params)
            st = {
                "seep_bikes_rem": float(int(round(bd["seeped_bikes"]))),
                "seep_ricks_rem": float(int(round(bd["seeped_ricks"]))),
                "burst_credit": 0.0,
                "lag_remaining": float(bd["t_lag"]),
                "platoon_pcu_credit": 0.0,
            }

        release_map: Dict[int, float] = {}
        sim_q = list(queue)

        for tick_idx in range(g_rem):
            if not sim_q:
                break
            rem_sec = 1.0
            t_cursor = float(tick_idx)

            # Stage 1: Front-seeped two-wheeler burst discharge
            seep_pool = int(st["seep_bikes_rem"] + st["seep_ricks_rem"])
            if seep_pool > 0 and sim_q:
                st["burst_credit"] += params.s_burst * rem_sec
                possible_burst = min(seep_pool, int(math.floor(st["burst_credit"] + 1e-9)))
                if possible_burst > 0:
                    new_q = []
                    burst_done = 0
                    for qv in sim_q:
                        if burst_done < possible_burst:
                            if qv.vehicle_class == "bike" and st["seep_bikes_rem"] > 0:
                                st["seep_bikes_rem"] -= 1.0
                                burst_done += 1
                                t_fin = t_cursor + (burst_done / params.s_burst)
                                t_start = max(0.0, t_fin - (1.0 / params.s_burst))
                                release_map[id(qv)] = t_start - tick_progress
                                continue
                            if qv.vehicle_class == "rickshaw" and st["seep_ricks_rem"] > 0:
                                st["seep_ricks_rem"] -= 1.0
                                burst_done += 1
                                t_fin = t_cursor + (burst_done / params.s_burst)
                                t_start = max(0.0, t_fin - (1.0 / params.s_burst))
                                release_map[id(qv)] = t_start - tick_progress
                                continue
                        new_q.append(qv)
                    sim_q = new_q
                    used_burst = burst_done / params.s_burst
                    st["burst_credit"] = max(0.0, st["burst_credit"] - burst_done)
                    rem_sec = max(0.0, rem_sec - used_burst)
                    t_cursor += used_burst
            else:
                st["burst_credit"] = 0.0

            # Stage 2: Heavy-vehicle startup inertia lag
            if rem_sec > 0.0 and st["lag_remaining"] > 0.0:
                lag_used = min(rem_sec, st["lag_remaining"])
                st["lag_remaining"] -= lag_used
                rem_sec -= lag_used
                t_cursor += lag_used

            # Stage 3: Strict-FIFO main platoon saturation flow
            if rem_sec > 0.0 and sim_q:
                credit_start = st["platoon_pcu_credit"]
                st["platoon_pcu_credit"] += rem_sec * params.s_sat
                pcu_consumed = 0.0
                while sim_q:
                    head = sim_q[0]
                    pcu = params.pcu_weights.get(head.vehicle_class, 1.0)
                    if st["platoon_pcu_credit"] + 1e-9 >= pcu:
                        st["platoon_pcu_credit"] -= pcu
                        popped = sim_q.pop(0)
                        t_need = max(0.0, (pcu_consumed + pcu - credit_start) / params.s_sat)
                        t_fin = t_cursor + t_need
                        t_start = max(0.0, t_fin - (pcu / params.s_sat))
                        release_map[id(popped)] = t_start - tick_progress
                        pcu_consumed += pcu
                    else:
                        break

        return release_map

    def _sprite_dims(self, dir_name: str, v_class: str) -> Tuple[float, float]:
        sp = self.sprite_cache.get((dir_name, v_class))
        if sp is None:
            return (40.0, 20.0) if dir_name in ("right", "left") else (20.0, 40.0)
        r = sp.get_rect()
        if dir_name in ("right", "left"):
            return float(r.width), float(r.height)
        return float(r.height), float(r.width)

    def _pick_lane(self, app: str, v_class: str, turn: str = "straight") -> int:
        if v_class == "bike":
            return 0
        # LHD lane discipline: right turns prefer inner lane 2; left/straight balance across 1 & 2
        tails = {1: 0.0, 2: 0.0}
        for vv in self.vehicles_by_app[app]:
            if vv.lane in tails and vv.state == "queued":
                tails[vv.lane] = min(tails[vv.lane], vv.s - vv.length)
        if turn == "right" and tails[2] >= tails[1] - 35.0:
            return 2
        if turn == "left" and tails[1] >= tails[2] - 35.0:
            return 1
        return 1 if tails[1] >= tails[2] else 2

    def _lane_tail_s(self, app: str, lane: int) -> float:
        tail = 0.0
        for vv in self.vehicles_by_app[app]:
            if vv.lane == lane and not vv.is_seeping:
                tail = min(tail, vv.s - vv.length)
        return tail

    def _assign_seep_slots(self, app: str, env: Any, tel: Dict[str, Any]) -> None:
        geom = APPROACH_GEOMETRY[app]
        active_app = APPROACH_ORDER[env.current_phase]
        is_red_or_yellow = (app != active_app) or (env.is_yellow == 1) or (getattr(env, "is_all_red", 0) == 1)

        queued_2w = [
            vv for vv in self.vehicles_by_app[app]
            if vv.state == "queued" and vv.v_class in ("bike", "rickshaw")
        ]
        if not is_red_or_yellow:
            for vv in queued_2w:
                if vv.is_seeping:
                    continue
                vv.seep_slot_idx = None
            return

        bd = tel.get("approach_breakdowns", {}).get(app, {})
        alpha_seep = bd.get("alpha_seep", 0.0)
        n_bikes = sum(1 for vv in queued_2w if vv.v_class == "bike")
        n_ricks = sum(1 for vv in queued_2w if vv.v_class == "rickshaw")
        bike_target = min(12, int(round(alpha_seep * n_bikes)))
        rick_target = min(max(0, 12 - bike_target), int(round(0.5 * alpha_seep * n_ricks)))

        used_slots = {
            vv.seep_slot_idx
            for vv in queued_2w
            if vv.is_seeping and vv.seep_slot_idx is not None
        }
        already_bikes = sum(1 for vv in queued_2w if vv.is_seeping and vv.v_class == "bike")
        already_ricks = sum(1 for vv in queued_2w if vv.is_seeping and vv.v_class == "rickshaw")

        for vv in queued_2w:
            if vv.is_seeping:
                continue
            if vv.v_class == "bike" and already_bikes >= bike_target:
                continue
            if vv.v_class == "rickshaw" and already_ricks >= rick_target:
                continue
            free_slot = next((idx for idx in range(12) if idx not in used_slots), None)
            if free_slot is None:
                break
            col_i = free_slot % 4
            row_i = free_slot // 4
            vv.is_seeping = True
            vv.seep_slot_idx = free_slot
            vv.seep_target_s = geom["box_s"][row_i]
            vv.seep_target_lat = geom["box_lat"][col_i]
            used_slots.add(free_slot)
            if vv.v_class == "bike":
                already_bikes += 1
            else:
                already_ricks += 1

    def sync(self, env: Any, tel: Dict[str, Any], tick_progress: float = 0.0) -> None:
        env_id = id(env)
        sim_time = float(env.current_time)

        if (not self._initialized) or (env_id != self._last_env_id) or (sim_time < self._last_sim_time):
            self.vehicles_by_app = {app: [] for app in APPROACH_GEOMETRY}
            for app, geom in APPROACH_GEOMETRY.items():
                dir_name = geom["dir"]
                lane_rear = [0.0, 0.0, 0.0]
                for qv in env.queues[app][:40]:
                    turn = getattr(qv, "turn", "straight")
                    lane = self._pick_lane(app, qv.vehicle_class, turn)
                    length, width = self._sprite_dims(dir_name, qv.vehicle_class)
                    s_pos = lane_rear[lane]
                    lane_rear[lane] = s_pos - length - 10.0
                    self.vehicles_by_app[app].append(
                        VisualVehicle(
                            obj_id=id(qv),
                            approach=app,
                            dir_name=dir_name,
                            v_class=qv.vehicle_class,
                            turn=turn,
                            lane=lane,
                            length=length,
                            width=width,
                            s=s_pos,
                            lat=geom["lane_centers"][lane],
                            speed=0.0,
                            state="queued",
                        )
                    )
                self._assign_seep_slots(app, env, tel)
            self._initialized = True
            self._last_env_id = env_id
            self._last_sim_time = sim_time
            self._last_discharged = dict(env.class_discharged_counts)
            self.green_release_times = self._compute_green_release_schedule(env, tick_progress)
            return

        discharged_deltas = {
            k: max(0, env.class_discharged_counts.get(k, 0) - self._last_discharged.get(k, 0))
            for k in env.class_discharged_counts
        }
        moved_to_departing: Dict[str, int] = {k: 0 for k in env.class_discharged_counts}

        for app, geom in APPROACH_GEOMETRY.items():
            dir_name = geom["dir"]
            live_queue = env.queues[app]
            live_ids = {id(v) for v in live_queue}
            tracked_ids = set()

            for vv in self.vehicles_by_app[app]:
                if vv.state == "queued":
                    tracked_ids.add(vv.obj_id)
                    if vv.obj_id not in live_ids:
                        vv.state = "departing"
                        vv.is_seeping = False
                        moved_to_departing[vv.v_class] = moved_to_departing.get(vv.v_class, 0) + 1

            for qv in live_queue[:48]:
                qid = id(qv)
                if qid in tracked_ids:
                    continue
                turn = getattr(qv, "turn", "straight")
                lane = self._pick_lane(app, qv.vehicle_class, turn)
                length, width = self._sprite_dims(dir_name, qv.vehicle_class)
                tail_s = self._lane_tail_s(app, lane)
                spawn_s = min(geom["entry_s"], tail_s - length - 18.0)
                max_spd = VEHICLE_KINEMATICS[qv.vehicle_class][0]
                self.vehicles_by_app[app].append(
                    VisualVehicle(
                        obj_id=qid,
                        approach=app,
                        dir_name=dir_name,
                        v_class=qv.vehicle_class,
                        turn=turn,
                        lane=lane,
                        length=length,
                        width=width,
                        s=spawn_s,
                        lat=geom["lane_centers"][lane],
                        speed=max_spd * 0.85,
                        state="queued",
                    )
                )

            self._assign_seep_slots(app, env, tel)

        # Free-flow vehicles arriving and exiting within the same 1s tick on Green (active approach only)
        if sim_time > self._last_sim_time and env.is_yellow == 0 and getattr(env, "is_all_red", 0) == 0:
            active_app = APPROACH_ORDER[env.current_phase]
            geom = APPROACH_GEOMETRY[active_app]
            dir_name = geom["dir"]
            for cls_name, delta in discharged_deltas.items():
                extra = delta - moved_to_departing.get(cls_name, 0)
                for idx in range(max(0, min(extra, 3))):
                    turn = ("straight", "left", "right")[idx % 3]
                    lane = 0 if cls_name == "bike" else self._pick_lane(active_app, cls_name, turn)
                    length, width = self._sprite_dims(dir_name, cls_name)
                    tail_s = self._lane_tail_s(active_app, lane)
                    spawn_s = min(-80.0, tail_s - length - 24.0)
                    max_spd = VEHICLE_KINEMATICS[cls_name][0]
                    self.vehicles_by_app[active_app].append(
                        VisualVehicle(
                            obj_id=self._transient_id_seq,
                            approach=active_app,
                            dir_name=dir_name,
                            v_class=cls_name,
                            turn=turn,
                            lane=lane,
                            length=length,
                            width=width,
                            s=spawn_s,
                            lat=geom["lane_centers"][lane],
                            speed=max_spd * 0.9,
                            state="departing",
                        )
                    )
                    self._transient_id_seq -= 1

        self._last_env_id = env_id
        self._last_sim_time = sim_time
        self._last_discharged = dict(env.class_discharged_counts)
        self.green_release_times = self._compute_green_release_schedule(env, tick_progress)

    def _step_vehicle(
        self,
        vv: VisualVehicle,
        s_limit: float,
        target_lat: float,
        dt_sim: float,
        paced_speed: Optional[float] = None,
    ) -> None:
        max_spd, accel_rate, decel_rate = VEHICLE_KINEMATICS[vv.v_class]
        dist = s_limit - vv.s

        if vv.state == "departing" and s_limit >= APPROACH_GEOMETRY[vv.approach]["exit_s"]:
            target_speed = max_spd
        elif dist <= 0.3:
            if dist >= -0.3:
                vv.s = s_limit
            vv.speed = 0.0
            vv.accel = 0.0
            if not (vv.is_seeping and vv.s < -24.0):
                vv.lat += (target_lat - vv.lat) * min(1.0, dt_sim * 10.0)
            return
        else:
            v_stop = math.sqrt(max(0.0, 2.0 * decel_rate * dist))
            target_speed = min(max_spd, v_stop)
            if paced_speed is not None:
                target_speed = min(target_speed, max(0.0, paced_speed))

        dv = target_speed - vv.speed
        if dv >= 0.0:
            step_dv = min(dv, accel_rate * dt_sim)
        else:
            step_dv = max(dv, -decel_rate * dt_sim)

        vv.accel = step_dv / max(dt_sim, 1e-6)
        vv.speed = max(0.0, vv.speed + step_dv)
        vv.s = min(s_limit, vv.s + vv.speed * dt_sim)

        # Lateral easing (enter Bike Box near s >= -24; keep entry lat frozen once inside intersection)
        if vv.state == "departing" and vv.s >= APPROACH_GEOMETRY[vv.approach]["s_enter"]:
            return
        if vv.is_seeping and vv.s < -24.0:
            desired_lat = APPROACH_GEOMETRY[vv.approach]["lane_centers"][0]
        else:
            desired_lat = target_lat
        vv.lat += (desired_lat - vv.lat) * min(1.0, dt_sim * 8.0)

    def _platoon_target(self, vv: VisualVehicle, geom: Dict[str, Any]) -> Tuple[float, Optional[float]]:
        """Computes `(base_s_limit, paced_speed)` using continuous green-release prediction."""
        if vv.state == "departing":
            return geom["exit_s"] + 200.0, None

        t_go = self.green_release_times.get(vv.obj_id)
        if t_go is not None:
            if t_go <= 0.0 or vv.s >= 0.0:
                return geom["exit_s"] + 200.0, None
            dist_to_line = -vv.s
            return geom["exit_s"] + 200.0, dist_to_line / max(t_go, 0.05)

        return (0.0 if not vv.is_seeping else vv.seep_target_s), None

    def update(self, dt_sim: float) -> None:
        if dt_sim <= 0.0:
            return

        # Sub-step high speeds (e.g. 4x) to prevent overshoot and keep motion silky smooth
        sub_steps = max(1, int(math.ceil(dt_sim / (1.0 / 60.0))))
        sub_dt = dt_sim / sub_steps

        for _ in range(sub_steps):
            for app, geom in APPROACH_GEOMETRY.items():
                vlist = self.vehicles_by_app[app]
                if not vlist:
                    continue

                # Release Bike Box column lock once a departing bike has cleared the intersection
                for vv in vlist:
                    if vv.state == "departing" and vv.seep_slot_idx is not None and vv.s >= 220.0:
                        vv.seep_slot_idx = None

                # 1. Non-seeping vehicles outside Bike Box column locks, grouped by lane (0, 1, 2)
                for lane in (0, 1, 2):
                    chain = sorted(
                        (
                            vv for vv in vlist
                            if vv.lane == lane and not vv.is_seeping and vv.seep_slot_idx is None
                        ),
                        key=lambda x: x.s,
                        reverse=True,
                    )
                    for idx, vv in enumerate(chain):
                        base_limit, paced_spd = self._platoon_target(vv, geom)
                        if idx > 0:
                            leader = chain[idx - 1]
                            gap = 12.0 if (vv.state == "departing" or paced_spd is not None) else 9.0
                            s_limit = min(base_limit, leader.s - leader.length - gap)
                        else:
                            s_limit = base_limit
                        self._step_vehicle(vv, s_limit, geom["lane_centers"][lane], sub_dt, paced_spd)

                # 2. Seeping or launching Bike Box 2Ws grouped by column so parallel bikes never collide
                for col_i in range(4):
                    box_chain = sorted(
                        (
                            vv for vv in vlist
                            if (vv.seep_slot_idx is not None) and (vv.seep_slot_idx % 4 == col_i)
                        ),
                        key=lambda x: x.s,
                        reverse=True,
                    )
                    for idx, vv in enumerate(box_chain):
                        if vv.state == "departing":
                            base_limit, paced_spd = geom["exit_s"] + 200.0, None
                        else:
                            t_go = self.green_release_times.get(vv.obj_id)
                            if t_go is not None:
                                if t_go <= 0.0:
                                    base_limit, paced_spd = geom["exit_s"] + 200.0, None
                                else:
                                    box_front = geom["box_s"][0]
                                    dist_box = max(0.0, box_front - vv.s)
                                    base_limit = geom["exit_s"] + 200.0
                                    paced_spd = dist_box / max(t_go, 0.05)
                            else:
                                base_limit, paced_spd = vv.seep_target_s, None
                        if idx > 0:
                            leader = box_chain[idx - 1]
                            gap = 12.0 if base_limit > vv.seep_target_s else 8.0
                            s_limit = min(base_limit, leader.s - leader.length - gap)
                        else:
                            s_limit = base_limit
                        self._step_vehicle(vv, s_limit, vv.seep_target_lat, sub_dt, paced_spd)

                # Despawn vehicles that have cleared off-screen downstream
                self.vehicles_by_app[app] = [
                    vv for vv in vlist
                    if not (vv.state == "departing" and vv.s - vv.length > geom["exit_s"])
                ]

    def get_draw_list(self, app: str) -> List[Tuple[VisualVehicle, float, float, float, float]]:
        """Returns `(vv, center_x, center_y, dir_x, dir_y)` along straight or curved LHD turn paths."""
        geom = APPROACH_GEOMETRY[app]
        axis = geom["axis"]
        sign = geom["sign"]
        stop_pos = geom["stop_pos"]
        s_enter = geom["s_enter"]
        in_dx, in_dy = DIR_UNIT_VEC[geom["dir"]]
        result: List[Tuple[VisualVehicle, float, float, float, float]] = []

        for vv in self.vehicles_by_app[app]:
            s_center = vv.s - vv.length * 0.5
            if vv.turn == "straight" or s_center <= s_enter:
                if axis == "x":
                    cx = stop_pos + sign * s_center
                    cy = vv.lat
                else:
                    cx = vv.lat
                    cy = stop_pos + sign * s_center
                result.append((vv, cx, cy, in_dx, in_dy))
                continue

            turn_cfg = geom[vv.turn]
            out_vec = DIR_UNIT_VEC[turn_cfg["out_dir"]]
            out_lat = turn_cfg["out_lanes"][vv.lane]
            box_edge = geom["box_edge"]
            exit_edge = turn_cfg["exit_edge"]

            if axis == "x":
                p0 = (box_edge, vv.lat)
                p2 = (out_lat, exit_edge)
                p1 = (out_lat, vv.lat)
            else:
                p0 = (vv.lat, box_edge)
                p2 = (exit_edge, out_lat)
                p1 = (vv.lat, out_lat)

            cx, cy, dx, dy = _eval_quadratic_bezier_arc(p0, p1, p2, s_center - s_enter, out_vec)
            result.append((vv, cx, cy, dx, dy))
        return result


class SimulationApp:
    """Single-threaded Pygame cockpit rendering `SimSession` state."""

    CLASS_BADGE_COLORS = {
        "bike": (0, 220, 240),       # Cyan
        "rickshaw": (241, 196, 15),  # Yellow
        "car": (245, 248, 252),      # White
        "bus": (52, 152, 219),       # Blue
        "truck": (230, 90, 40),      # Orange-Red
    }

    def __init__(self, session: Optional[SimSession] = None, headless_display: bool = False) -> None:
        if headless_display:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

        import pygame
        self.pygame = pygame
        pygame.init()

        self.session = session if session is not None else SimSession()
        self.paused = False
        self.playback_speed = 1.0

        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("SeepageRL Research Console — Unified Physics & XAI Cockpit")
        self.sim_surface = pygame.Surface((SIM_NATIVE_W, SIM_NATIVE_H))

        # Cached assets loaded relative to __file__ and pre-converted for fast 60 FPS blits
        self.background = pygame.image.load(str(IMAGES_DIR / "mod_int.png")).convert()
        self.red_signal = pygame.image.load(str(IMAGES_DIR / "signals" / "red.png")).convert_alpha()
        self.yellow_signal = pygame.image.load(str(IMAGES_DIR / "signals" / "yellow.png")).convert_alpha()
        self.green_signal = pygame.image.load(str(IMAGES_DIR / "signals" / "green.png")).convert_alpha()

        self.sprite_cache: Dict[Tuple[str, str], Any] = {}
        self.shadow_cache: Dict[Tuple[str, str], Any] = {}
        for d in ("right", "down", "left", "up"):
            for cls_name in ("bike", "rickshaw", "car", "bus", "truck"):
                img_path = IMAGES_DIR / d / f"{cls_name}.png"
                if img_path.exists():
                    sp = pygame.image.load(str(img_path)).convert_alpha()
                    self.sprite_cache[(d, cls_name)] = sp
                    w, h = sp.get_rect().size
                    sh = pygame.Surface((w + 6, h + 6), pygame.SRCALPHA)
                    pygame.draw.ellipse(sh, (0, 0, 0, 65), (0, 0, w + 4, h + 4))
                    self.shadow_cache[(d, cls_name)] = sh

        # Pre-baked reusable alpha overlay and signal halos (eliminates per-frame Surface allocations)
        self.fx_surface = pygame.Surface((SIM_NATIVE_W, SIM_NATIVE_H), pygame.SRCALPHA)
        self.halo_cache: Dict[str, Any] = {}
        for name, col in (
            ("green", (46, 204, 113, 75)),
            ("yellow", (241, 196, 15, 80)),
            ("red", (231, 76, 60, 55)),
        ):
            halo = pygame.Surface((120, 120), pygame.SRCALPHA)
            pygame.draw.circle(halo, col, (60, 60), 28)
            pygame.draw.circle(halo, (col[0], col[1], col[2], col[3] // 2), (60, 60), 44)
            self.halo_cache[name] = halo

        self.tracker = VisualTrafficTracker(self.sprite_cache)
        self.rot_sprite_cache: Dict[Tuple[str, int], Any] = {}
        self.rot_shadow_cache: Dict[Tuple[str, int], Any] = {}
        self.anim_time: float = 0.0
        self.disp_app_t: Dict[str, float] = {a: 0.0 for a in APPROACH_ORDER}

        # Cross-platform font fallbacks
        self.font_title = _load_font(pygame, "Segoe UI", 16, bold=True)
        self.font_header = _load_font(pygame, "Segoe UI", 13, bold=True)
        self.font_normal = _load_font(pygame, "Segoe UI", 12)
        self.font_bold = _load_font(pygame, "Segoe UI", 12, bold=True)
        self.font_small = _load_font(pygame, "Segoe UI", 11)
        self.font_mono = _load_font(pygame, "Consolas", 11)
        self.font_mono_bold = _load_font(pygame, "Consolas", 12, bold=True)
        self.font_timer = _load_font(pygame, "Segoe UI", 16, bold=True)

        # Obsidian Theme Colors
        self.C_BG = (15, 17, 26)
        self.C_CARD = (22, 25, 38)
        self.C_CARD_BORDER = (42, 47, 71)
        self.C_TEXT_WHITE = (245, 248, 252)
        self.C_TEXT_MUTED = (145, 155, 178)
        self.C_ACCENT_BLUE = (41, 128, 185)
        self.C_ACCENT_GREEN = (39, 174, 96)
        self.C_ACCENT_ORANGE = (211, 84, 0)
        self.C_ACCENT_RED = (192, 57, 43)
        self.C_ACCENT_PURPLE = (142, 68, 173)
        self.C_ACCENT_CYAN = (22, 160, 133)

        # Order matches APPROACH_ORDER: 0=North, 1=East, 2=South, 3=West
        self.signal_coords = [(810, 230), (810, 570), (530, 570), (530, 230)]
        self.signal_timer_coords = [(810, 200), (810, 540), (530, 540), (530, 200)]
        self.init_buttons()

    def init_buttons(self) -> None:
        by = VIEW_H + 42
        bw = 94
        bh = 38
        gx = 7
        bx = 524

        self.btn_balanced = UIButton((bx, by, bw, bh), "Balanced", "1", (30, 80, 50))
        bx += bw + gx
        self.btn_commuter = UIButton((bx, by, bw, bh), "Commuter", "2", (25, 65, 100))
        bx += bw + gx
        self.btn_freight = UIButton((bx, by, bw, bh), "Freight", "3", (110, 55, 15))
        bx += bw + gx
        self.btn_emergency = UIButton((bx, by, bw, bh), "Emergency", "4", (110, 25, 25))
        bx += bw + gx
        self.btn_scenario = UIButton((bx, by, 92, bh), "Scenario", "N", (50, 60, 90))

        by2 = by + bh + 10
        bx = 524
        self.btn_mode = UIButton((bx, by2, bw, bh), "RL / Fixed", "M", (45, 52, 75))
        bx += bw + gx
        self.btn_mask = UIButton((bx, by2, bw, bh), "Mask ON/OFF", "S", (45, 52, 75))
        bx += bw + gx
        self.btn_pause = UIButton((bx, by2, 78, bh), "Pause", "Spc", (55, 60, 85))
        bx += 78 + gx
        self.btn_speed = UIButton((bx, by2, 62, bh), "Speed", "+/-", (55, 60, 85))
        bx += 62 + gx
        self.btn_truck_surge = UIButton((bx, by2, 72, bh), "+ Trucks", "B", (90, 45, 15))
        bx += 72 + gx
        self.btn_bike_surge = UIButton((bx, by2, 72, bh), "+ Bikes", "T", (20, 80, 70))

        self.buttons = [
            self.btn_balanced, self.btn_commuter, self.btn_freight, self.btn_emergency,
            self.btn_scenario, self.btn_mode, self.btn_mask, self.btn_pause,
            self.btn_speed, self.btn_truck_surge, self.btn_bike_surge,
        ]

    def _wait_aurora_color(self, wait_sec: float) -> Tuple[int, int, int, int]:
        w_amber = STARVATION_WAIT_THRESHOLD / 3.0
        w_red = (2.0 * STARVATION_WAIT_THRESHOLD) / 3.0
        if wait_sec >= w_red:
            pulse = int(140 + 100 * abs(math.sin(self.anim_time * 5.0)))
            return (231, 76, 60, pulse)
        if wait_sec >= w_amber:
            return (243, 156, 18, 190)
        return (46, 204, 113, 150)

    def render_bike_boxes_and_auroras(self, tel: Dict[str, Any]) -> None:
        """Draws translucent stop-line 2W reservoirs and wait-time warning auroras (GAP-09)."""
        pygame = self.pygame
        s = self.fx_surface
        s.fill((0, 0, 0, 0))

        boxes = [
            ("West", (535, 340, 50, 85), (588, 340, 5, 85)),
            ("East", (805, 430, 50, 85), (800, 430, 5, 85)),
            ("North", (690, 275, 85, 50), (690, 326, 85, 5)),
            ("South", (595, 540, 85, 50), (595, 535, 85, 5)),
        ]
        pulse = int(28 + 16 * math.sin(self.anim_time * 3.0))
        wait_by_app = tel.get("wait_by_approach", {})

        for app, box_rect, aurora_rect in boxes:
            pygame.draw.rect(s, (46, 204, 113, pulse), box_rect, border_radius=4)
            pygame.draw.rect(s, (46, 204, 113, 170), box_rect, 2, border_radius=4)
            w_app = wait_by_app.get(app, 0.0)
            pygame.draw.rect(s, self._wait_aurora_color(w_app), aurora_rect, border_radius=2)

        self.sim_surface.blit(s, (0, 0))

    def _get_rotated_sprite_and_shadow(self, v_cls: str, dir_name: str, dx: float, dy: float) -> Tuple[Any, Any]:
        angle_deg = round(math.degrees(math.atan2(-dy, dx)) / 2.0) * 2 % 360
        if angle_deg == 0:
            return self.sprite_cache[("right", v_cls)], self.shadow_cache[("right", v_cls)]
        if angle_deg == 90:
            return self.sprite_cache[("up", v_cls)], self.shadow_cache[("up", v_cls)]
        if angle_deg == 180:
            return self.sprite_cache[("left", v_cls)], self.shadow_cache[("left", v_cls)]
        if angle_deg == 270:
            return self.sprite_cache[("down", v_cls)], self.shadow_cache[("down", v_cls)]

        key = (v_cls, angle_deg)
        if key not in self.rot_sprite_cache:
            base_sp = self.sprite_cache[("right", v_cls)]
            base_sh = self.shadow_cache[("right", v_cls)]
            self.rot_sprite_cache[key] = self.pygame.transform.rotozoom(base_sp, angle_deg, 1.0)
            self.rot_shadow_cache[key] = self.pygame.transform.rotozoom(base_sh, angle_deg, 1.0)
        return self.rot_sprite_cache[key], self.rot_shadow_cache[key]

    def render_queues_and_seepage(self, tel: Dict[str, Any]) -> None:
        """Renders smoothly animated straight & LHD-turning vehicles from `VisualTrafficTracker`."""
        del tel
        release_map = self.tracker.green_release_times
        for app in APPROACH_ORDER:
            for vv, cx, cy, dx, dy in self.tracker.get_draw_list(app):
                if (vv.dir_name, vv.v_class) not in self.sprite_cache:
                    continue
                has_green_go = (vv.obj_id in release_map) and (release_map[vv.obj_id] <= 0.25 or vv.speed >= 12.0)
                is_braking = ((vv.speed < 12.0 and vv.s <= 65.0) and not has_green_go) or (vv.accel < -30.0)
                self._draw_vehicle_sprite(vv, cx, cy, dx, dy, braking=is_braking)

    def _draw_vehicle_sprite(
        self,
        vv: VisualVehicle,
        cx: float,
        cy: float,
        dx: float,
        dy: float,
        braking: bool,
    ) -> None:
        pygame = self.pygame
        sprite, shadow = self._get_rotated_sprite_and_shadow(vv.v_class, vv.dir_name, dx, dy)

        if shadow is not None:
            sh_rect = shadow.get_rect(center=(int(round(cx + 2)), int(round(cy + 2))))
            self.sim_surface.blit(shadow, sh_rect.topleft)
        sp_rect = sprite.get_rect(center=(int(round(cx)), int(round(cy))))
        self.sim_surface.blit(sprite, sp_rect.topleft)

        # Vehicle class colored badge dot
        badge_col = self.CLASS_BADGE_COLORS.get(vv.v_class, (255, 255, 255))
        pygame.draw.circle(self.sim_surface, badge_col, (int(round(cx)), int(round(cy))), 3)

        # Perpendicular right-hand vector relative to heading (dx, dy)
        rx, ry = -dy, dx
        half_l = vv.length * 0.45
        half_w = vv.width * 0.28

        # Dual rear brake lights oriented along heading
        if braking:
            for side in (-1.0, 1.0):
                bx = cx - dx * half_l + rx * (side * half_w)
                by = cy - dy * half_l + ry * (side * half_w)
                pygame.draw.circle(self.sim_surface, (255, 45, 45), (int(round(bx)), int(round(by))), 3)

        # Blinking amber turn indicator on vehicles intending left or right turns
        if vv.turn != "straight" and vv.s > -160.0 and int(self.anim_time * 4.0) % 2 == 0:
            side = -1.0 if vv.turn == "left" else 1.0
            tx = cx + dx * half_l + rx * (side * half_w)
            ty = cy + dy * half_l + ry * (side * half_w)
            pygame.draw.circle(self.sim_surface, (255, 195, 25), (int(round(tx)), int(round(ty))), 3)

    def render_signals(self) -> None:
        """Draws 4-phase single-approach signals, All-Red clearance badges, and radial bloom halos."""
        pygame = self.pygame
        env = self.session.env
        is_all_red = getattr(env, "is_all_red", 0) == 1

        for idx, app in enumerate(APPROACH_ORDER):
            sc = self.signal_coords[idx]
            is_active = (idx == env.current_phase) and (not is_all_red)
            tag = app[0]

            if is_active:
                if env.is_yellow == 1:
                    self.sim_surface.blit(self.yellow_signal, sc)
                    halo = self.halo_cache["yellow"]
                    badge_txt = f"{tag}:Y{env._live_yellow_rem}"
                else:
                    self.sim_surface.blit(self.green_signal, sc)
                    halo = self.halo_cache["green"]
                    badge_txt = f"{tag}:{env._live_green_rem}s"
            else:
                self.sim_surface.blit(self.red_signal, sc)
                halo = self.halo_cache["red"]
                if is_all_red:
                    badge_txt = f"{tag}:AR{env._live_all_red_rem}"
                else:
                    red_sec = int(env.red_elapsed[app])
                    badge_txt = f"{tag}:R{red_sec}"

            self.sim_surface.blit(halo, (sc[0] - 44, sc[1] - 16))

            tx, ty = self.signal_timer_coords[idx]
            badge_w, badge_h = 68, 24
            b_surf = pygame.Surface((badge_w, badge_h), pygame.SRCALPHA)
            pygame.draw.rect(b_surf, (0, 0, 0, 215), (0, 0, badge_w, badge_h), border_radius=5)
            border_c = (243, 156, 18) if is_all_red else (200, 210, 230)
            pygame.draw.rect(b_surf, border_c, (0, 0, badge_w, badge_h), 1, border_radius=5)
            t_render = self.font_timer.render(badge_txt, True, (255, 255, 255))
            b_surf.blit(t_render, t_render.get_rect(center=(badge_w // 2, badge_h // 2)))
            self.sim_surface.blit(b_surf, (tx - 16, ty - 2))

    def render_sidebar(self) -> None:
        pygame = self.pygame
        sb_x = VIEW_W
        pygame.draw.rect(self.screen, self.C_BG, (sb_x, 0, SIDEBAR_W, WINDOW_HEIGHT))
        pygame.draw.line(self.screen, self.C_CARD_BORDER, (sb_x, 0), (sb_x, WINDOW_HEIGHT), 2)

        sess = self.session
        env = sess.env
        tel = sess.last_telemetry or env.get_state_and_telemetry()[1]
        meta = PROFILE_METADATA.get(sess.active_profile, PROFILE_METADATA["balanced"])
        y = 10
        cw = SIDEBAR_W - 20

        # Card 1: Header & Status
        pygame.draw.rect(self.screen, self.C_CARD, (sb_x + 10, y, cw, 78), border_radius=6)
        pygame.draw.rect(self.screen, self.C_CARD_BORDER, (sb_x + 10, y, cw, 78), 1, border_radius=6)
        self.screen.blit(self.font_title.render("SEEPAGERL RESEARCH CONSOLE", True, self.C_TEXT_WHITE), (sb_x + 20, y + 6))

        mode_str = "RL (C-GPI)" if sess.controller_mode_rl else "Fixed Timer"
        mode_col = self.C_ACCENT_GREEN if sess.controller_mode_rl else self.C_ACCENT_ORANGE
        self.screen.blit(self.font_bold.render(f"Mode: {mode_str}", True, mode_col), (sb_x + 20, y + 29))
        self.screen.blit(self.font_bold.render(f"Profile: {sess.active_profile.upper()}", True, meta["color"]), (sb_x + 165, y + 29))
        stat_str = f"t={int(env.current_time)}s | Scen: {sess.scenario_id} | {self.playback_speed:.1f}x | {'PAUSED' if self.paused else 'LIVE'}"
        self.screen.blit(self.font_small.render(stat_str, True, self.C_TEXT_MUTED), (sb_x + 20, y + 52))
        y += 86

        # Card 2: Pillar 1 Physics Telemetry (All 4 Approaches)
        c2_h = 152
        pygame.draw.rect(self.screen, self.C_CARD, (sb_x + 10, y, cw, c2_h), border_radius=6)
        pygame.draw.rect(self.screen, self.C_CARD_BORDER, (sb_x + 10, y, cw, c2_h), 1, border_radius=6)
        active_lbl = APPROACH_ORDER[env.current_phase].upper()
        phase_state = "ALL-RED" if getattr(env, "is_all_red", 0) == 1 else ("YELLOW" if env.is_yellow == 1 else "GREEN")
        self.screen.blit(self.font_header.render(f"PILLAR 1: 4-LEG SEEPAGE ({active_lbl}: {phase_state})", True, self.C_ACCENT_CYAN), (sb_x + 20, y + 7))

        t_map = tel["t_clear_by_approach"]
        w_map = tel["wait_by_approach"]
        bd_map = tel["approach_breakdowns"]
        row_y = y + 29
        bar_cols = [self.C_ACCENT_BLUE, self.C_ACCENT_ORANGE, self.C_ACCENT_CYAN, self.C_ACCENT_PURPLE]
        for idx, (app, bcol) in enumerate(zip(APPROACH_ORDER, bar_cols)):
            is_cur = (idx == env.current_phase) and not getattr(env, "is_all_red", 0)
            tag_c = self.C_ACCENT_GREEN if is_cur else self.C_TEXT_WHITE
            seep_pct = bd_map[app]["alpha_seep"] * 100.0
            line_txt = f"{app:<5} Tc={t_map[app]:4.1f}s Sp={seep_pct:2.0f}% W={w_map[app]:4.1f}s"
            self.screen.blit(self.font_mono.render(line_txt, True, tag_c), (sb_x + 20, row_y))
            pygame.draw.rect(self.screen, (32, 36, 54), (sb_x + 275, row_y + 4, 115, 6), border_radius=3)
            bar_w = int(min(1.0, self.disp_app_t[app] / float(MAX_GREEN_DURATION)) * 115)
            if bar_w > 0:
                pygame.draw.rect(self.screen, bcol, (sb_x + 275, row_y + 4, bar_w, 6), border_radius=3)
            row_y += 23

        max_w = max(w_map.values())
        w_col = self.C_ACCENT_RED if max_w >= STARVATION_WAIT_THRESHOLD - 5.0 else self.C_ACCENT_GREEN
        self.screen.blit(self.font_small.render(f"W_max Bound: {STARVATION_WAIT_THRESHOLD:.0f}s | Peak Wait: {max_w:.1f}s (4-Phase LHD)", True, w_col), (sb_x + 20, y + 127))
        y += c2_h + 8

        # Card 3: Pillar 2 Action Mask, Source Tag & Q-Values (12 Actions: N/E/S/W x 3-6s/4-11s/5-16s)
        c3_h = 158
        pygame.draw.rect(self.screen, self.C_CARD, (sb_x + 10, y, cw, c3_h), border_radius=6)
        pygame.draw.rect(self.screen, self.C_CARD_BORDER, (sb_x + 10, y, cw, c3_h), 1, border_radius=6)
        self.screen.blit(self.font_header.render("PILLAR 2: FRAP C-GPI & EDF MASK", True, self.C_ACCENT_ORANGE), (sb_x + 20, y + 7))

        src_tag = sess.last_decision_source.upper()
        self.screen.blit(self.font_mono_bold.render(f"Src: {src_tag}", True, self.C_ACCENT_CYAN), (sb_x + 252, y + 8))

        # 4 rows (N, E, S, W) x 3 gap-out modes (3-6s, 4-11s, 5-16s)
        qv = sess.last_q_values
        for p_i, app in enumerate(APPROACH_ORDER):
            py = y + 29 + p_i * 25
            self.screen.blit(self.font_mono_bold.render(app[0], True, self.C_TEXT_MUTED), (sb_x + 20, py + 4))
            for g_i in range(3):
                a_idx = p_i * 3 + g_i
                mode_label = GREEN_MODE_SPECS[g_i][3]
                px = sb_x + 36 + g_i * 58
                pw, ph = 52, 20
                is_chosen = a_idx == sess.last_action
                is_masked = not np.isfinite(sess.last_mask[a_idx])
                col = self.C_ACCENT_GREEN if is_chosen else ((45, 25, 25) if is_masked else (30, 35, 50))
                border = (255, 255, 255) if is_chosen else (self.C_ACCENT_RED if is_masked else self.C_CARD_BORDER)
                pygame.draw.rect(self.screen, col, (px, py, pw, ph), border_radius=4)
                pygame.draw.rect(self.screen, border, (px, py, pw, ph), 1, border_radius=4)
                t_surf = self.font_mono_bold.render(mode_label, True, (255, 255, 255) if not is_masked else (180, 100, 100))
                self.screen.blit(t_surf, t_surf.get_rect(center=(px + pw // 2, py + ph // 2)))
            q_row_txt = f"Q={qv[p_i*3]:+.1f} {qv[p_i*3+1]:+.1f} {qv[p_i*3+2]:+.1f}"
            self.screen.blit(self.font_mono.render(q_row_txt, True, self.C_TEXT_MUTED), (sb_x + 216, py + 4))

        m_active = bool(getattr(sess, "last_mask_forced", False))
        m_txt = "EDF LOOK-AHEAD MASK ACTIVE (W_max Guard)" if m_active else "EDF Mask Idle: All Eligible Legs Valid"
        self.screen.blit(self.font_small.render(m_txt, True, self.C_ACCENT_RED if m_active else self.C_TEXT_MUTED), (sb_x + 20, y + 135))
        y += c3_h + 8

        # Card 4: Pillar 3 EQPI
        c4_h = 192
        pygame.draw.rect(self.screen, self.C_CARD, (sb_x + 10, y, cw, c4_h), border_radius=6)
        pygame.draw.rect(self.screen, self.C_CARD_BORDER, (sb_x + 10, y, cw, c4_h), 1, border_radius=6)
        self.screen.blit(self.font_header.render("PILLAR 3: EXACT COUNTERFACTUALS (EQPI)", True, self.C_ACCENT_GREEN), (sb_x + 20, y + 7))

        rep = sess.last_report
        if rep is not None:
            self.screen.blit(self.font_bold.render(f"Chosen: {rep.chosen_phase}-{rep.chosen_green_sec}s  vs  {rep.runner_up_phase}-{rep.runner_up_green_sec}s", True, self.C_TEXT_WHITE), (sb_x + 20, y + 28))
            self.screen.blit(self.font_mono.render(f"Margin dQ={rep.scalar_margin:+.2f} | Simplex L2={rep.min_weight_shift_l2:.3f}", True, self.C_TEXT_MUTED), (sb_x + 20, y + 47))

            # Signed Component Contribution Bar (proportional to abs(contrib_i), exact signs shown)
            c_com = abs(rep.component_contributions["commuter"])
            c_fai = abs(rep.component_contributions["fairness"])
            c_frg = abs(rep.component_contributions["freight"])
            tot_abs = max(1e-9, c_com + c_fai + c_frg)
            w_com = int((c_com / tot_abs) * 360)
            w_fai = int((c_fai / tot_abs) * 360)
            w_frg = max(0, 360 - w_com - w_fai)
            bx, by = sb_x + 20, y + 67
            pygame.draw.rect(self.screen, self.C_ACCENT_BLUE, (bx, by, w_com, 10))
            pygame.draw.rect(self.screen, self.C_ACCENT_ORANGE, (bx + w_com, by, w_fai, 10))
            pygame.draw.rect(self.screen, self.C_ACCENT_PURPLE, (bx + w_com + w_fai, by, w_frg, 10))

            c_str = (
                f"Comm:{rep.component_contributions['commuter']:+.2f} | "
                f"Fair:{rep.component_contributions['fairness']:+.2f} | "
                f"Frgt:{rep.component_contributions['freight']:+.2f}"
            )
            self.screen.blit(self.font_mono.render(c_str, True, self.C_TEXT_WHITE), (sb_x + 20, y + 83))

            opp = rep.tipping_phase or rep.runner_up_phase
            self.screen.blit(self.font_bold.render("EXACT TIPPING POINTS (RUNNER-UP):", True, self.C_ACCENT_ORANGE), (sb_x + 20, y + 106))
            self.screen.blit(self.font_normal.render(f"• +{rep.opposing_trucks_to_flip} Trucks | +{rep.opposing_buses_to_flip} Buses | +{rep.opposing_cars_to_flip} Cars on {opp}", True, self.C_TEXT_WHITE), (sb_x + 20, y + 126))
            self.screen.blit(self.font_normal.render(f"• +{rep.opposing_bikes_to_flip} Bikes or +{rep.opposing_wait_sec_to_mask_flip:.1f}s Wait triggers flip", True, self.C_TEXT_WHITE), (sb_x + 20, y + 146))
        else:
            self.screen.blit(self.font_normal.render(f"Controller: {sess.last_decision_source}", True, self.C_TEXT_MUTED), (sb_x + 20, y + 40))
        y += c4_h + 8

        # Card 5: Profile-Flip Sensitivity
        c5_h = 72
        pygame.draw.rect(self.screen, self.C_CARD, (sb_x + 10, y, cw, c5_h), border_radius=6)
        pygame.draw.rect(self.screen, self.C_CARD_BORDER, (sb_x + 10, y, cw, c5_h), 1, border_radius=6)
        self.screen.blit(self.font_header.render("INSTANT PROFILE FLIP SENSITIVITY", True, self.C_ACCENT_PURPLE), (sb_x + 20, y + 7))

        if rep and rep.profile_flips:
            fl = rep.profile_flips[0]
            flip_txt = f"Flips to {fl[1]}-{fl[2]}s under '{fl[0].replace('_', ' ')}'"
            f_col = self.C_ACCENT_ORANGE
        else:
            flip_txt = "Action invariant across all 4 canonical profiles"
            f_col = self.C_ACCENT_GREEN
        self.screen.blit(self.font_normal.render(flip_txt, True, f_col), (sb_x + 20, y + 29))
        self.screen.blit(self.font_small.render("Evaluated analytically on Simplex^3 in <0.1 ms", True, self.C_TEXT_MUTED), (sb_x + 20, y + 49))

    def render_bottom_panel(self, tel: Dict[str, Any]) -> None:
        pygame = self.pygame
        by = VIEW_H
        pygame.draw.rect(self.screen, self.C_BG, (0, by, VIEW_W, BOTTOM_H))
        pygame.draw.line(self.screen, self.C_CARD_BORDER, (0, by), (VIEW_W, by), 2)

        # Left Panel: Queue Breakdown + Live Sparkline
        pygame.draw.rect(self.screen, self.C_CARD, (10, by + 10, 495, BOTTOM_H - 20), border_radius=6)
        pygame.draw.rect(self.screen, self.C_CARD_BORDER, (10, by + 10, 495, BOTTOM_H - 20), 1, border_radius=6)
        self.screen.blit(self.font_header.render("LIVE QUEUE COMPOSITION & THROUGHPUT", True, self.C_TEXT_WHITE), (20, by + 16))

        c_map = tel["approach_counts"]
        classes = ["bike", "rickshaw", "car", "bus", "truck"]
        labels = ["2W", "Auto", "Car", "Bus", "Truck"]
        cols = [self.CLASS_BADGE_COLORS[c] for c in classes]

        self.screen.blit(self.font_bold.render("Class", True, self.C_TEXT_MUTED), (20, by + 38))
        for idx, hdr in enumerate(("N", "E", "S", "W", "PCU")):
            self.screen.blit(self.font_bold.render(hdr, True, self.C_TEXT_MUTED), (76 + idx * 30, by + 38))

        ty = by + 58
        for cls_name, lbl, col in zip(classes, labels, cols):
            pygame.draw.circle(self.screen, col, (25, ty + 6), 4)
            self.screen.blit(self.font_normal.render(lbl, True, self.C_TEXT_WHITE), (35, ty))
            for a_i, app in enumerate(APPROACH_ORDER):
                c_col = self.C_ACCENT_BLUE if a_i % 2 == 0 else self.C_ACCENT_ORANGE
                self.screen.blit(self.font_mono_bold.render(str(c_map[app][cls_name]), True, c_col), (76 + a_i * 30, ty))
            self.screen.blit(self.font_mono.render(f"{PCU_WEIGHTS[cls_name]:.1f}", True, self.C_TEXT_MUTED), (196, ty))
            ty += 20

        # Throughput Sparkline + Totals
        bx = 240
        pygame.draw.rect(self.screen, (18, 20, 32), (bx, by + 38, 255, 130), border_radius=6)
        pygame.draw.rect(self.screen, self.C_CARD_BORDER, (bx, by + 38, 255, 130), 1, border_radius=6)

        total_p = sum(self.session.env.class_discharged_counts.values())
        cur_tp = float(total_p) / max(1.0, self.session.env.current_time)
        self.screen.blit(self.font_small.render(f"Cleared: {total_p}  |  Rate: {cur_tp:.2f} veh/s", True, self.C_ACCENT_GREEN), (bx + 10, by + 46))

        hist = self.session.throughput_history
        if len(hist) >= 2:
            max_tp = max(2.0, max(hist))
            pts = [
                (bx + 10 + (i / (len(hist) - 1)) * 235.0, by + 152 - (v / max_tp) * 75.0)
                for i, v in enumerate(hist)
            ]
            pygame.draw.aalines(self.screen, self.C_ACCENT_CYAN, False, pts)

        # Right Panel: Interactive Buttons
        pygame.draw.rect(self.screen, self.C_CARD, (515, by + 10, VIEW_W - 525, BOTTOM_H - 20), border_radius=6)
        pygame.draw.rect(self.screen, self.C_CARD_BORDER, (515, by + 10, VIEW_W - 525, BOTTOM_H - 20), 1, border_radius=6)
        self.screen.blit(self.font_header.render("OPERATOR CONTROLS (CLICK OR HOTKEYS)", True, self.C_ACCENT_GREEN), (525, by + 16))

        sess = self.session
        self.btn_balanced.is_active = sess.active_profile == "balanced"
        self.btn_commuter.is_active = sess.active_profile == "commuter_priority"
        self.btn_freight.is_active = sess.active_profile == "freight_priority"
        self.btn_emergency.is_active = sess.active_profile == "emergency_corridor"
        self.btn_mode.is_active = sess.controller_mode_rl
        self.btn_mask.is_active = sess.starvation_mask_active
        self.btn_pause.is_active = self.paused

        for btn in self.buttons:
            btn.draw(self.screen, self.font_bold, self.font_small)

    def _cycle_scenario(self) -> None:
        idx = SCENARIO_CYCLE.index(self.session.scenario_id) if self.session.scenario_id in SCENARIO_CYCLE else 0
        next_scen = SCENARIO_CYCLE[(idx + 1) % len(SCENARIO_CYCLE)]
        self.session.reset_scenario(scenario_id=next_scen)

    def handle_click(self, pos: Tuple[int, int]) -> None:
        sess = self.session
        if self.btn_balanced.rect.collidepoint(pos):
            sess.set_profile("balanced")
        elif self.btn_commuter.rect.collidepoint(pos):
            sess.set_profile("commuter_priority")
        elif self.btn_freight.rect.collidepoint(pos):
            sess.set_profile("freight_priority")
        elif self.btn_emergency.rect.collidepoint(pos):
            sess.set_profile("emergency_corridor")
        elif self.btn_scenario.rect.collidepoint(pos):
            self._cycle_scenario()
        elif self.btn_mode.rect.collidepoint(pos):
            sess.controller_mode_rl = not sess.controller_mode_rl
        elif self.btn_mask.rect.collidepoint(pos):
            sess.starvation_mask_active = not sess.starvation_mask_active
        elif self.btn_pause.rect.collidepoint(pos):
            self.paused = not self.paused
        elif self.btn_speed.rect.collidepoint(pos):
            speeds = [0.5, 1.0, 2.0, 4.0]
            i = speeds.index(self.playback_speed) if self.playback_speed in speeds else 1
            self.playback_speed = speeds[(i + 1) % len(speeds)]
        elif self.btn_truck_surge.rect.collidepoint(pos):
            sess.env.inject_vehicles("East", "truck", 3)
            sess.env.inject_vehicles("West", "bus", 2)
        elif self.btn_bike_surge.rect.collidepoint(pos):
            sess.env.inject_vehicles("North", "bike", 6)
            sess.env.inject_vehicles("South", "bike", 6)

    def handle_key(self, event: Any) -> None:
        pygame = self.pygame
        sess = self.session
        if event.key == pygame.K_1:
            sess.set_profile("balanced")
        elif event.key == pygame.K_2:
            sess.set_profile("commuter_priority")
        elif event.key == pygame.K_3:
            sess.set_profile("freight_priority")
        elif event.key == pygame.K_4:
            sess.set_profile("emergency_corridor")
        elif event.key == pygame.K_n:
            self._cycle_scenario()
        elif event.key == pygame.K_m:
            sess.controller_mode_rl = not sess.controller_mode_rl
        elif event.key == pygame.K_s:
            sess.starvation_mask_active = not sess.starvation_mask_active
        elif event.key == pygame.K_SPACE:
            self.paused = not self.paused
        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
            self.playback_speed = min(4.0, self.playback_speed * 2.0)
        elif event.key in (pygame.K_MINUS, pygame.K_UNDERSCORE):
            self.playback_speed = max(0.5, self.playback_speed / 2.0)
        elif event.key == pygame.K_b:
            sess.env.inject_vehicles("East", "truck", 3)
            sess.env.inject_vehicles("West", "bus", 2)
        elif event.key == pygame.K_t:
            sess.env.inject_vehicles("North", "bike", 6)
            sess.env.inject_vehicles("South", "bike", 6)
        elif event.key == pygame.K_p:
            pygame.image.save(self.screen, str(IMAGES_DIR / "dashboard_screenshot.png"))

    def run_loop(self, max_frames: Optional[int] = None, screenshot_path: Optional[str] = None) -> None:
        pygame = self.pygame
        clock = pygame.time.Clock()
        accumulator = 1.0 if (self.session.env.current_time == 0.0 and not self.paused and max_frames is None) else 0.0
        frames = 0

        while True:
            dt_sec = min(clock.tick(60) / 1000.0, 0.05)
            self.anim_time += dt_sec
            mouse_pos = pygame.mouse.get_pos()
            for btn in self.buttons:
                btn.check_hover(mouse_pos)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)
                elif event.type == pygame.KEYDOWN:
                    self.handle_key(event)

            _, tel = self.session.env.get_state_and_telemetry()
            if not self.paused:
                dt_sim = dt_sec * self.playback_speed
                accumulator += dt_sim
                ticks_this_frame = 0
                while accumulator >= 1.0 and ticks_this_frame < 4:
                    self.session.step_one_second()
                    accumulator -= 1.0
                    ticks_this_frame += 1
                    _, tel = self.session.env.get_state_and_telemetry()
                    self.tracker.sync(self.session.env, tel, max(0.0, min(0.999, accumulator)))
            else:
                dt_sim = 0.0

            self.session.last_telemetry = tel
            self.tracker.sync(self.session.env, tel, max(0.0, min(0.999, accumulator)))
            self.tracker.update(dt_sim)

            bar_alpha = min(1.0, dt_sec * 8.0)
            t_map = tel["t_clear_by_approach"]
            for app in APPROACH_ORDER:
                self.disp_app_t[app] += (t_map[app] - self.disp_app_t[app]) * bar_alpha

            self.sim_surface.blit(self.background, (0, 0))
            self.render_bike_boxes_and_auroras(tel)
            self.render_queues_and_seepage(tel)
            self.render_signals()

            scaled_sim = pygame.transform.smoothscale(self.sim_surface, (VIEW_W, VIEW_H))
            self.screen.blit(scaled_sim, (0, 0))
            self.render_bottom_panel(tel)
            self.render_sidebar()

            pygame.display.flip()
            frames += 1
            if max_frames is not None and frames >= max_frames:
                if screenshot_path is not None:
                    pygame.image.save(self.screen, screenshot_path)
                pygame.quit()
                return


def main() -> None:
    parser = argparse.ArgumentParser(description="SeepageRL Unified Interactive Console & Headless Runner")
    parser.add_argument("--headless", action="store_true", help="Run without Pygame GUI and print metrics")
    parser.add_argument("--scenario", default="S2_BALANCED", choices=SCENARIO_CYCLE)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--duration", type=float, default=300.0)
    args = parser.parse_args()

    session = SimSession(scenario_id=args.scenario, seed=args.seed, sim_duration_sec=args.duration)
    if args.headless:
        metrics = session.run_headless()
        print(
            f"[HEADLESS] {args.scenario} seed={args.seed} | "
            f"Throughput={metrics.throughput_veh_per_sec:.3f} veh/s | "
            f"MeanDelay={metrics.mean_delay_uncensored_sec:.2f}s | "
            f"W95={metrics.w_95_sec:.1f}s | Wmax={metrics.w_max_sec:.1f}s"
        )
        return

    app = SimulationApp(session=session)
    app.run_loop()


if __name__ == "__main__":
    main()
    sys.exit(0)
