"""Gymnasium environment wrapping headless Eclipse SUMO SL2015 via ``libsumo`` (`v2` Phase 0)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from config import ACTION_SPACE, GREEN_MODE_SPECS, STARVATION_WAIT_THRESHOLD
from seepage_gen import import_libsumo
from seepage_gen.networks import (
    APPROACHES_4WAY,
    JunctionSpec,
    NetworkSpec,
    build_network,
    build_vtype_xml,
    load_v2_anchors,
    resolve_sumo_binary,
)
from seepagerl.config.schema import ApproachConflictConfig, SignalTimingConfig
from seepagerl.control.shield import LegalPhaseShield
from seepagerl.environment.signal import SignalAutomaton
from seepagerl.environment.types import SignalState

# Features per movement slot: [e_PCU, r_PCU, rho_A, phi_2W_front, dQ_PCU, v_bar]
NUM_MOVEMENT_SLOTS = 8
FEATURES_PER_SLOT = 6
OBS_DIM = NUM_MOVEMENT_SLOTS * FEATURES_PER_SLOT + 8 + 4  # 60 float32
MAX_NEIGHBORS = 5

VTYPE_TO_CLASS: Dict[str, str] = {
    "moto_2w": "bike",
    "auto_3w": "rickshaw",
    "car": "car",
    "lcv": "lcv",
    "bus_hv": "bus",
    "truck_hv": "truck",
}


@dataclass
class JunctionRuntime:
    """Signal automaton, legal shield, TLS state map, and previous-step queue memory."""

    spec: JunctionSpec
    automaton: SignalAutomaton
    shield: LegalPhaseShield
    tls_state_map: Dict[Tuple[str, str], str]
    prev_pcu_by_app: Dict[str, float]


def _build_default_route_file(
    net_spec: NetworkSpec,
    out_path: Path,
    anchors: Mapping[str, Any],
    sim_duration_sec: float,
    seed: int,
) -> Path:
    """Build a deterministic mixed-traffic baseline ``.rou.xml`` when none is provided."""
    rng = random.Random(int(seed))
    vtype_xml = build_vtype_xml(anchors)
    vtypes_cfg = anchors["sumo_sublane_v2"]["vtypes"]
    cls_names = ["bike", "rickshaw", "car", "lcv", "bus", "truck"]
    cls_weights = [0.45, 0.15, 0.25, 0.05, 0.05, 0.05]

    lines: List[str] = ["<routes>", vtype_xml]
    for r_id, edges in net_spec.routes:
        lines.append(f'    <route id="{r_id}" edges="{" ".join(edges)}"/>')

    # Baseline demand ~ 0.35 veh/s per entry route scaled across routes
    route_ids = [r_id for r_id, _ in net_spec.routes]
    veh_events: List[Tuple[float, str, str]] = []
    rate_per_sec = 0.45 * max(1, len(net_spec.junction_order))
    t = 0.5
    while t < sim_duration_sec:
        gap = rng.expovariate(rate_per_sec)
        t += max(0.2, gap)
        if t >= sim_duration_sec:
            break
        cls_choice = rng.choices(cls_names, weights=cls_weights, k=1)[0]
        sumo_type = str(vtypes_cfg[cls_choice]["sumo_id"])
        route_choice = rng.choice(route_ids)
        veh_events.append((t, sumo_type, route_choice))

    veh_events.sort(key=lambda item: item[0])
    for idx, (dep_t, sumo_type, r_id) in enumerate(veh_events):
        lines.append(
            f'    <vehicle id="v_{idx}" type="{sumo_type}" route="{r_id}" '
            f'depart="{dep_t:.2f}" departLane="best" departPos="free" departSpeed="0"/>'
        )
    lines.append("</routes>")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


class SeepageLibsumoEnv(gym.Env):
    """Gymnasium environment executing SUMO SL2015 via ``libsumo`` with ``LegalPhaseShield``."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        topology_id: str = "E1_ISO_SYMM",
        approach_width_m: float = 7.0,
        step_length_sec: float = 0.5,
        rl_dt_sec: float = 10.0,
        lateral_resolution_m: Optional[float] = None,
        sim_duration_sec: float = 600.0,
        route_file: Optional[Path] = None,
        work_dir: Optional[Path] = None,
        seed: int = 42,
        strict_shield: bool = False,
        detector_noise: Optional[Mapping[str, float]] = None,
        anchors: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.topology_id = topology_id
        self.approach_width_m = float(approach_width_m)
        self.step_length_sec = float(step_length_sec)
        self.rl_dt_sec = float(rl_dt_sec)
        self.sim_duration_sec = float(sim_duration_sec)
        self.base_seed = int(seed)
        self.strict_shield = bool(strict_shield)
        self.detector_noise = dict(detector_noise or {})
        self.anchors = dict(anchors) if anchors is not None else load_v2_anchors()

        if self.rl_dt_sec <= 0.0 or abs(self.rl_dt_sec - round(self.rl_dt_sec)) > 1e-6:
            raise ValueError(f"rl_dt_sec must be a positive integer number of seconds, got {rl_dt_sec}")
        if abs(1.0 / self.step_length_sec - round(1.0 / self.step_length_sec)) > 1e-6:
            raise ValueError(f"1.0 must be an integer multiple of step_length_sec={step_length_sec}")

        self._substeps_per_sec = int(round(1.0 / self.step_length_sec))
        self._secs_per_rl_step = int(round(self.rl_dt_sec))

        self._owns_workdir = work_dir is None
        self.work_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="seepage_v2_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.net_spec = build_network(
            topology_id=self.topology_id,
            work_dir=self.work_dir,
            approach_width_m=self.approach_width_m,
            lefthand=True,
            lateral_resolution_m=lateral_resolution_m,
        )
        self.custom_route_file = Path(route_file) if route_file is not None else None

        self.num_junctions = len(self.net_spec.junction_order)
        if self.num_junctions == 1:
            self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(OBS_DIM,), dtype=np.float32)
            self.action_space = spaces.Discrete(len(ACTION_SPACE))
        else:
            self.observation_space = spaces.Box(
                low=-10.0, high=10.0, shape=(self.num_junctions, OBS_DIM), dtype=np.float32
            )
            self.action_space = spaces.MultiDiscrete([len(ACTION_SPACE)] * self.num_junctions)

        self._libsumo = import_libsumo()
        self._sumo_bin = resolve_sumo_binary("sumo")
        self._sim_active = False
        self._sumocfg_path = self.work_dir / f"{self.topology_id}.sumocfg"
        self._runtimes: Dict[str, JunctionRuntime] = {}
        self._edge_lengths: Dict[str, float] = {}
        self._sim_time_sec = 0.0
        self._shield_interventions = 0
        self._episode_departed = 0
        self._episode_arrived = 0
        self._incidents: List[Dict[str, Any]] = []
        self._active_incident_lanes: set[str] = set()
        self._incident_orig_speeds: Dict[str, float] = {}
        self._obs_rng = np.random.default_rng(self.base_seed + 9001)
        self._neighbor_adj = self._build_neighbor_matrix()

        vtypes = self.anchors["sumo_sublane_v2"]["vtypes"]
        self._sumo_type_pcu: Dict[str, float] = {
            spec["sumo_id"]: float(spec["pcu_chandra"]) for spec in vtypes.values()
        }
        self._sumo_type_dims: Dict[str, Tuple[float, float]] = {
            spec["sumo_id"]: (float(spec["length_m"]), float(spec["width_m"])) for spec in vtypes.values()
        }

    def _build_neighbor_matrix(self) -> np.ndarray:
        j_to_idx = {jid: i for i, jid in enumerate(self.net_spec.junction_order)}
        adj = np.full((self.num_junctions, MAX_NEIGHBORS), -1, dtype=np.int32)
        for i, jid in enumerate(self.net_spec.junction_order):
            nbrs = self.net_spec.junctions[jid].neighbors[:MAX_NEIGHBORS]
            for slot, nj in enumerate(nbrs):
                adj[i, slot] = j_to_idx[nj]
        return adj

    def _init_junction_runtimes(self) -> None:
        timing = SignalTimingConfig()
        conflicts = ApproachConflictConfig()
        self._runtimes = {}
        for jid in self.net_spec.junction_order:
            jspec = self.net_spec.junctions[jid]
            automaton = SignalAutomaton(timing=timing, conflicts=conflicts)
            shield = LegalPhaseShield(timing=timing, conflicts=conflicts)
            tls_map = self._build_tls_state_map(jid, jspec)
            self._runtimes[jid] = JunctionRuntime(
                spec=jspec,
                automaton=automaton,
                shield=shield,
                tls_state_map=tls_map,
                prev_pcu_by_app={a: 0.0 for a in APPROACHES_4WAY},
            )

        self._edge_lengths = {}
        for jspec in self.net_spec.junctions.values():
            for eid in list(jspec.in_edges.values()) + list(jspec.out_edges.values()):
                if eid not in self._edge_lengths:
                    lane_id = f"{eid}_0"
                    self._edge_lengths[eid] = float(self._libsumo.lane.getLength(lane_id))

    def _build_tls_state_map(self, tls_id: str, jspec: JunctionSpec) -> Dict[Tuple[str, str], str]:
        links = self._libsumo.trafficlight.getControlledLinks(tls_id)
        n_links = len(links)
        edge_to_app = {eid: app for app, eid in jspec.in_edges.items()}
        states: Dict[Tuple[str, str], str] = {}
        for app in APPROACHES_4WAY:
            in_edge = jspec.in_edges.get(app)
            g_chars = ["r"] * n_links
            y_chars = ["r"] * n_links
            if in_edge is not None:
                for idx, group in enumerate(links):
                    if group and any(conn[0].startswith(f"{in_edge}_") for conn in group):
                        g_chars[idx] = "G"
                        y_chars[idx] = "y"
            states[(app, "GREEN")] = "".join(g_chars)
            states[(app, "YELLOW")] = "".join(y_chars)
        states[("ALL", "ALL_RED")] = "r" * n_links
        # Sanity ensure every configured in_edge matched at least one signal link
        matched = {
            edge_to_app[conn[0].rsplit("_", 1)[0]]
            for group in links
            for conn in group
            if conn[0].rsplit("_", 1)[0] in edge_to_app
        }
        if not matched:
            raise RuntimeError(f"TLS {tls_id} controlled links did not match {jspec.in_edges}")
        return states

    def _write_sumocfg(self, route_path: Path) -> None:
        cfg_xml = f"""<configuration>
    <input>
        <net-file value="{self.net_spec.net_path.resolve()}"/>
        <route-files value="{route_path.resolve()}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{int(self.sim_duration_sec + 60)}"/>
        <step-length value="{self.step_length_sec}"/>
    </time>
    <processing>
        <lateral-resolution value="{self.net_spec.lateral_resolution_m}"/>
        <time-to-teleport value="-1"/>
    </processing>
</configuration>
"""
        self._sumocfg_path.write_text(cfg_xml, encoding="utf-8")

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        ep_seed = int(self.base_seed if seed is None else seed)
        self._obs_rng = np.random.default_rng(ep_seed + 9001)
        self._sim_time_sec = 0.0
        self._shield_interventions = 0
        self._episode_departed = 0
        self._episode_arrived = 0
        self._incidents = list((options or {}).get("incidents", []))
        self._active_incident_lanes = set()
        self._incident_orig_speeds = {}
        if options and "detector_noise" in options:
            self.detector_noise = dict(options["detector_noise"] or {})

        route_override = (options or {}).get("route_file")
        if route_override is not None:
            route_path = Path(route_override)
        elif self.custom_route_file is not None:
            route_path = self.custom_route_file
        else:
            route_path = self.work_dir / f"{self.topology_id}_seed{ep_seed}.rou.xml"
            _build_default_route_file(
                self.net_spec,
                route_path,
                self.anchors,
                sim_duration_sec=self.sim_duration_sec,
                seed=ep_seed,
            )

        self._write_sumocfg(route_path)
        cmd = [
            self._sumo_bin,
            "-c",
            str(self._sumocfg_path),
            "--seed",
            str(ep_seed),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ]
        if self._sim_active:
            try:
                self._libsumo.load(cmd[1:])
            except Exception:
                self._libsumo.close()
                self._libsumo.start(cmd)
        else:
            try:
                self._libsumo.close()
            except Exception:
                pass
            self._libsumo.start(cmd)
            self._sim_active = True

        self._init_junction_runtimes()
        self._apply_tls_states()

        obs_batch, masks, raw_info = self._collect_observations()
        obs_out = obs_batch[0] if self.num_junctions == 1 else obs_batch
        info = {
            "obs_batch": obs_batch,
            "action_mask": masks[0] if self.num_junctions == 1 else masks,
            "action_mask_batch": masks,
            "neighbor_indices": self._neighbor_adj.copy(),
            "sim_time_sec": self._sim_time_sec,
            "shield_interventions": self._shield_interventions,
            "junction_metrics": raw_info,
        }
        return obs_out, info

    def _apply_tls_states(self) -> None:
        for jid, rt in self._runtimes.items():
            sig: SignalState = rt.automaton.state
            state_str = (
                rt.tls_state_map[("ALL", "ALL_RED")]
                if sig.color == "ALL_RED"
                else rt.tls_state_map[(sig.current_approach, sig.color)]
            )
            self._libsumo.trafficlight.setRedYellowGreenState(jid, state_str)

    def _valid_action_mask_for_junction(self, rt: JunctionRuntime) -> np.ndarray:
        mask = np.zeros(len(ACTION_SPACE), dtype=bool)
        sig = rt.automaton.state
        at_boundary, _ = rt.shield.is_decision_boundary(sig)
        if not at_boundary:
            # Mid-interval lock: expose only a no-op keep token matching current phase/mode 0
            keep_idx = int(sig.phase_idx) * len(GREEN_MODE_SPECS)
            if 0 <= keep_idx < len(ACTION_SPACE):
                mask[keep_idx] = True
            return mask

        for a_idx in rt.shield.legal_action_indices(sig):
            app, _p_idx, _g = ACTION_SPACE[a_idx]
            if app in rt.spec.approaches:
                mask[a_idx] = True
        return mask

    def _measure_edge_stats(self, eid: str, width_m: float) -> Dict[str, float]:
        edge_len = self._edge_lengths.get(eid, 250.0)
        vids = list(self._libsumo.edge.getLastStepVehicleIDs(eid))
        q_pcu = 0.0
        run_pcu = 0.0
        area_sum = 0.0
        z1_pcu = 0.0
        z1_2w3w_pcu = 0.0
        speed_sum = 0.0
        max_wait = 0.0
        stopped_pcu_wait = 0.0
        queue_count = 0

        for vid in vids:
            vtype = self._libsumo.vehicle.getTypeID(vid)
            pcu = self._sumo_type_pcu.get(vtype, 1.0)
            vlen, vwid = self._sumo_type_dims.get(vtype, (4.0, 1.6))
            pos = float(self._libsumo.vehicle.getLanePosition(vid))
            spd = float(self._libsumo.vehicle.getSpeed(vid))
            wait_s = float(self._libsumo.vehicle.getWaitingTime(vid))

            dist_to_stop = max(0.0, edge_len - pos)
            speed_sum += spd
            if spd < 1.5:
                q_pcu += pcu
                queue_count += 1
                stopped_pcu_wait += pcu * wait_s
                max_wait = max(max_wait, wait_s)
            elif dist_to_stop <= 180.0:
                run_pcu += pcu

            if dist_to_stop <= 60.0:
                area_sum += vlen * vwid
            if dist_to_stop <= 15.0:
                z1_pcu += pcu
                if vtype in ("moto_2w", "auto_3w"):
                    z1_2w3w_pcu += pcu

        rho_a = min(1.5, area_sum / max(1e-3, width_m * 60.0))
        phi_2w = z1_2w3w_pcu / max(1e-3, z1_pcu) if z1_pcu > 0.0 else 0.0
        v_bar = (speed_sum / len(vids)) if vids else 16.0
        occ = float(self._libsumo.edge.getLastStepOccupancy(eid))

        # Observation-only LemgoRL detector noise (never leaks into simulator physics)
        q_miss = float(self.detector_noise.get("eta_queue", 0.0))
        w_drop = float(self.detector_noise.get("eta_wait", 0.0))
        if q_miss > 0.0 and q_pcu > 0.0:
            q_pcu = max(0.0, q_pcu * (1.0 + float(self._obs_rng.normal(0.0, q_miss))))
        if w_drop > 0.0 and self._obs_rng.random() < w_drop:
            max_wait = 0.0

        return {
            "q_pcu": q_pcu,
            "run_pcu": run_pcu,
            "rho_a": rho_a,
            "phi_2w": phi_2w,
            "v_bar": v_bar,
            "max_wait": max_wait,
            "stopped_pcu_wait": stopped_pcu_wait,
            "queue_count": float(queue_count),
            "occ": occ,
        }

    def _collect_observations(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict[str, Any]]]:
        obs_batch = np.zeros((self.num_junctions, OBS_DIM), dtype=np.float32)
        masks = np.zeros((self.num_junctions, len(ACTION_SPACE)), dtype=bool)
        raw_info: Dict[str, Dict[str, Any]] = {}

        for j_idx, jid in enumerate(self.net_spec.junction_order):
            rt = self._runtimes[jid]
            jspec = rt.spec
            sig = rt.automaton.state
            masks[j_idx] = self._valid_action_mask_for_junction(rt)

            # Outgoing link pressure for Efficient Pressure e_PCU and spillback detection
            out_pcu: Dict[str, float] = {}
            max_out_occ = 0.0
            for app, out_eid in jspec.out_edges.items():
                out_stats = self._measure_edge_stats(out_eid, jspec.approach_widths_m.get(app, 7.0))
                out_pcu[app] = out_stats["q_pcu"]
                max_out_occ = max(max_out_occ, out_stats["occ"])

            mean_out_pcu = sum(out_pcu.values()) / max(1, len(out_pcu))
            max_opp_wait = 0.0
            total_in_q_pcu = 0.0
            total_stopped_pcu_wait = 0.0
            app_stats_map: Dict[str, Dict[str, float]] = {}

            for a_i, app in enumerate(APPROACHES_4WAY):
                if app not in jspec.in_edges:
                    continue
                in_eid = jspec.in_edges[app]
                st = self._measure_edge_stats(in_eid, jspec.approach_widths_m[app])
                app_stats_map[app] = st
                prev_q = rt.prev_pcu_by_app.get(app, st["q_pcu"])
                dq_pcu = (prev_q - st["q_pcu"]) / max(1.0, self.rl_dt_sec)
                rt.prev_pcu_by_app[app] = st["q_pcu"]

                # Fill two movement slots per approach (primary + frontal/right split representation)
                e_pcu = (st["q_pcu"] - mean_out_pcu) / 20.0
                r_pcu = st["run_pcu"] / 20.0
                slot_vec = np.array(
                    [
                        np.clip(e_pcu, -5.0, 5.0),
                        np.clip(r_pcu, 0.0, 5.0),
                        np.clip(st["rho_a"], 0.0, 1.5),
                        np.clip(st["phi_2w"], 0.0, 1.0),
                        np.clip(dq_pcu / 3.0, -3.0, 3.0),
                        np.clip(st["v_bar"] / 16.0, 0.0, 1.5),
                    ],
                    dtype=np.float32,
                )
                base0 = (a_i * 2) * FEATURES_PER_SLOT
                base1 = (a_i * 2 + 1) * FEATURES_PER_SLOT
                obs_batch[j_idx, base0 : base0 + FEATURES_PER_SLOT] = slot_vec
                obs_batch[j_idx, base1 : base1 + FEATURES_PER_SLOT] = slot_vec

                obs_batch[j_idx, 48 + 4 + a_i] = 1.0  # valid approach mask flag
                if app == sig.current_approach and sig.color == "GREEN":
                    obs_batch[j_idx, 48 + a_i] = 1.0  # active phase one-hot
                else:
                    max_opp_wait = max(max_opp_wait, st["max_wait"])
                total_in_q_pcu += st["q_pcu"]
                total_stopped_pcu_wait += st["stopped_pcu_wait"]

            obs_batch[j_idx, 56] = float(np.clip(float(sig.green_elapsed_sec) / 16.0, 0.0, 10.0))
            obs_batch[j_idx, 57] = float(np.clip(float(max_opp_wait) / STARVATION_WAIT_THRESHOLD, 0.0, 10.0))
            obs_batch[j_idx, 58] = float(np.clip(max_out_occ, 0.0, 1.0))
            obs_batch[j_idx, 59] = 1.0 if max_opp_wait >= STARVATION_WAIT_THRESHOLD else 0.0

            raw_info[jid] = {
                "max_opp_wait_sec": max_opp_wait,
                "max_out_occ": max_out_occ,
                "total_in_q_pcu": total_in_q_pcu,
                "total_stopped_pcu_wait": total_stopped_pcu_wait,
                "app_stats": app_stats_map,
            }

        return obs_batch, masks, raw_info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if not self._sim_active:
            raise RuntimeError("Call reset() before step()")

        if self.num_junctions == 1:
            req_actions = [int(action)]
        else:
            arr = np.asarray(action, dtype=np.int64).reshape(-1)
            if len(arr) != self.num_junctions:
                raise ValueError(f"Expected {self.num_junctions} actions, got {len(arr)}")
            req_actions = [int(x) for x in arr]

        # Enforce LegalPhaseShield per junction at boundary
        for j_idx, jid in enumerate(self.net_spec.junction_order):
            rt = self._runtimes[jid]
            req = req_actions[j_idx]
            valid_mask = self._valid_action_mask_for_junction(rt)
            at_boundary, block_reason = rt.shield.is_decision_boundary(rt.automaton.state)

            if at_boundary:
                if not (0 <= req < len(ACTION_SPACE)) or not valid_mask[req]:
                    if self.strict_shield:
                        raise ValueError(f"LegalPhaseShield rejected action {req} on {jid}")
                    self._shield_interventions += 1
                    legal_indices = np.flatnonzero(valid_mask)
                    req = int(legal_indices[0])
                rt.automaton.request(req, allow_gap_out=True)
            else:
                expected_keep = int(rt.automaton.state.phase_idx) * len(GREEN_MODE_SPECS)
                if req != expected_keep and (not (0 <= req < len(ACTION_SPACE)) or not valid_mask[req]):
                    if self.strict_shield:
                        raise ValueError(f"LegalPhaseShield locked ({block_reason}) on {jid}; got {req}")
                    self._shield_interventions += 1

        # Execute rl_dt_sec seconds (each 1s signal tick = substeps_per_sec SUMO 0.5s steps)
        co2_mg_by_j = {jid: 0.0 for jid in self.net_spec.junction_order}
        pmx_mg_by_j = {jid: 0.0 for jid in self.net_spec.junction_order}
        spillback_hits = {jid: 0 for jid in self.net_spec.junction_order}
        starve_hits = {jid: 0 for jid in self.net_spec.junction_order}

        for _sec in range(self._secs_per_rl_step):
            self._update_incidents(self._sim_time_sec)
            self._apply_tls_states()
            for _sub in range(self._substeps_per_sec):
                self._libsumo.simulationStep()
                self._sim_time_sec += self.step_length_sec
                self._episode_departed += int(self._libsumo.simulation.getDepartedNumber())
                self._episode_arrived += int(self._libsumo.simulation.getArrivedNumber())
                for jid, rt in self._runtimes.items():
                    for in_eid in rt.spec.in_edges.values():
                        co2_mg_by_j[jid] += float(self._libsumo.edge.getCO2Emission(in_eid)) * self.step_length_sec
                        pmx_mg_by_j[jid] += float(self._libsumo.edge.getPMxEmission(in_eid)) * self.step_length_sec

            for jid, rt in self._runtimes.items():
                rt.automaton.tick()
                sig = rt.automaton.state
                active_app = sig.current_approach
                in_eid = rt.spec.in_edges.get(active_app)
                if in_eid is not None and sig.color == "GREEN":
                    if int(self._libsumo.edge.getLastStepHaltingNumber(in_eid)) == 0:
                        rt.automaton.gap_out()

                max_out_occ = max(
                    (float(self._libsumo.edge.getLastStepOccupancy(oe)) for oe in rt.spec.out_edges.values()),
                    default=0.0,
                )
                if max_out_occ > 0.85:
                    spillback_hits[jid] += 1
                max_wait_any = max(
                    (float(self._libsumo.edge.getWaitingTime(ie)) for ie in rt.spec.in_edges.values()),
                    default=0.0,
                )
                # Edge waitingTime is cumulative; use individual vehicle wait threshold for exact check
                if max_wait_any > STARVATION_WAIT_THRESHOLD:
                    for ie in rt.spec.in_edges.values():
                        if any(
                            float(self._libsumo.vehicle.getWaitingTime(vid)) > STARVATION_WAIT_THRESHOLD
                            for vid in self._libsumo.edge.getLastStepVehicleIDs(ie)
                        ):
                            starve_hits[jid] += 1
                            break

        obs_batch, masks, raw_info = self._collect_observations()
        reward_vec = np.zeros((self.num_junctions, 3), dtype=np.float32)
        cmdp_cost_vec = np.zeros((self.num_junctions, 2), dtype=np.float32)

        for j_idx, jid in enumerate(self.net_spec.junction_order):
            j_raw = raw_info[jid]
            # Strictly non-positive 3-head reward vector: [delay, throughput_deficit, emissions]
            r_delay = -float(j_raw["total_stopped_pcu_wait"]) / max(1.0, 100.0 * self.rl_dt_sec)
            r_tput = -float(j_raw["total_in_q_pcu"]) / 50.0
            co2_kg = co2_mg_by_j[jid] * 1e-6
            pmx_g = pmx_mg_by_j[jid] * 1e-3
            r_emis = -(co2_kg + 10.0 * pmx_g)
            reward_vec[j_idx, 0] = min(0.0, r_delay)
            reward_vec[j_idx, 1] = min(0.0, r_tput)
            reward_vec[j_idx, 2] = min(0.0, r_emis)

            cmdp_cost_vec[j_idx, 0] = float(spillback_hits[jid]) / float(self._secs_per_rl_step)
            cmdp_cost_vec[j_idx, 1] = float(starve_hits[jid]) / float(self._secs_per_rl_step)

        terminated = False
        truncated = bool(self._sim_time_sec >= self.sim_duration_sec - 1e-6)
        scalar_reward = float(reward_vec.mean())
        obs_out = obs_batch[0] if self.num_junctions == 1 else obs_batch

        info = {
            "obs_batch": obs_batch,
            "action_mask": masks[0] if self.num_junctions == 1 else masks,
            "action_mask_batch": masks,
            "reward_vec": reward_vec[0] if self.num_junctions == 1 else reward_vec,
            "reward_vec_batch": reward_vec,
            "cmdp_cost_vec": cmdp_cost_vec[0] if self.num_junctions == 1 else cmdp_cost_vec,
            "cmdp_cost_vec_batch": cmdp_cost_vec,
            "neighbor_indices": self._neighbor_adj.copy(),
            "co2_mg_by_junction": co2_mg_by_j,
            "pmx_mg_by_junction": pmx_mg_by_j,
            "sim_time_sec": self._sim_time_sec,
            "episode_departed": self._episode_departed,
            "episode_arrived": self._episode_arrived,
            "active_incidents": len(self._active_incident_lanes),
            "shield_interventions": self._shield_interventions,
            "junction_metrics": raw_info,
        }
        return obs_out, scalar_reward, terminated, truncated, info

    def _update_incidents(self, sim_t: float) -> None:
        if not self._incidents:
            return
        should_block: set[str] = set()
        for inc in self._incidents:
            if float(inc["start_sec"]) <= sim_t < float(inc["end_sec"]):
                should_block.add(str(inc["lane_id"]))
        for lid in should_block - self._active_incident_lanes:
            try:
                if lid not in self._incident_orig_speeds:
                    self._incident_orig_speeds[lid] = float(self._libsumo.lane.getMaxSpeed(lid))
                # Bottleneck speed preserves SUMO departLane permissions while forcing sublane weaving/queues
                self._libsumo.lane.setMaxSpeed(lid, 0.2)
                self._active_incident_lanes.add(lid)
            except Exception:
                pass
        for lid in list(self._active_incident_lanes - should_block):
            try:
                self._libsumo.lane.setMaxSpeed(lid, self._incident_orig_speeds.get(lid, 16.0))
            except Exception:
                pass
            self._active_incident_lanes.discard(lid)

    def close(self) -> None:
        if self._sim_active:
            try:
                self._libsumo.close()
            except Exception:
                pass
            self._sim_active = False
        if self._owns_workdir and self.work_dir.exists():
            import shutil

            shutil.rmtree(self.work_dir, ignore_errors=True)
