"""Independent Eclipse SUMO Sublane Model cross-validation via TraCI (`Phase C3`).

Generates a four-arm heterogeneous signalized intersection network with
`--lateral-resolution 0.2` so narrow two-wheelers and rickshaws filter
laterally beside passenger cars and heavy vehicles under an independent
microscopic Krauss + SL2015 sublane dynamics engine.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple


def _require_sumo_stack() -> Tuple[Any, Any]:
    """Import SUMO's Python tools without shadowing PyPI ``libsumo`` in site-packages."""
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        sumo_binary = shutil.which("sumo")
        if sumo_binary:
            sumo_home = str(Path(sumo_binary).resolve().parent.parent)
            os.environ["SUMO_HOME"] = sumo_home

    try:
        import sumolib  # type: ignore
        import traci  # type: ignore
        return sumolib, traci
    except ImportError:
        pass

    if sumo_home:
        tools_dir = str(Path(sumo_home).expanduser() / "tools")
        if Path(tools_dir).is_dir() and tools_dir not in sys.path:
            sys.path.append(tools_dir)

    try:
        import sumolib  # type: ignore
        import traci  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Eclipse SUMO Python tools were not found. Set SUMO_HOME to the SUMO install directory "
            "or add its `tools` directory to PYTHONPATH."
        ) from exc
    return sumolib, traci

from config import (
    ACTION_SPACE,
    APPROACH_ORDER,
    GREEN_MODE_SPECS,
    ROOT_DIR,
    SCENARIO_CONFIGS,
    TURN_PROBABILITIES,
)
from rl_state import SeepageParams, build_seepage_rl_state
from seepagerl.control.shield import LegalPhaseShield
from seepagerl.environment.metrics import QueuedVehicle
from seepagerl.environment.signal import SignalAutomaton
from seepagerl.environment.types import Observation, SignalState
from seepagerl.model.calibration import CalibrationSample
from seepagerl.model.seepage import SeepageClearancePredictor

APPROACH_TO_IN_EDGE: Dict[str, str] = {
    "North": "N_in",
    "East": "E_in",
    "South": "S_in",
    "West": "W_in",
}
APPROACH_TO_OUT_EDGE: Dict[str, str] = {
    "North": "S_out",
    "East": "W_out",
    "South": "N_out",
    "West": "E_out",
}
TURN_TARGET_OUT: Dict[Tuple[str, str], str] = {
    ("North", "straight"): "S_out",
    ("North", "left"): "E_out",
    ("North", "right"): "W_out",
    ("East", "straight"): "W_out",
    ("East", "left"): "S_out",
    ("East", "right"): "N_out",
    ("South", "straight"): "N_out",
    ("South", "left"): "W_out",
    ("South", "right"): "E_out",
    ("West", "straight"): "E_out",
    ("West", "left"): "N_out",
    ("West", "right"): "S_out",
}
SUMO_VTYPE_GUI_COLORS: Dict[str, str] = {
    "bike": "255,196,0",
    "rickshaw": "0,210,255",
    "car": "80,170,255",
    "bus": "210,100,255",
    "truck": "255,90,90",
}


def load_sumo_reference_spec() -> Dict[str, Any]:
    path = Path(ROOT_DIR) / "configs" / "literature_parameters.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["sumo_sublane_reference"]


def build_sumo_intersection_files(work_dir: Path, lefthand: bool = True) -> Path:
    """Write node/edge/type XML and compile a clean 4-arm SUMO `.net.xml` via `netconvert`."""
    sumolib, _ = _require_sumo_stack()
    work_dir.mkdir(parents=True, exist_ok=True)
    nod_path = work_dir / "intersection.nod.xml"
    edg_path = work_dir / "intersection.edg.xml"
    net_path = work_dir / "intersection.net.xml"

    nod_xml = """<nodes>
    <node id="J0" x="0.0" y="0.0" type="traffic_light" tl="J0"/>
    <node id="N" x="0.0" y="250.0" type="priority"/>
    <node id="S" x="0.0" y="-250.0" type="priority"/>
    <node id="E" x="250.0" y="0.0" type="priority"/>
    <node id="W" x="-250.0" y="0.0" type="priority"/>
</nodes>
"""
    edg_xml = """<edges>
    <edge id="N_in"  from="N" to="J0" numLanes="2" speed="16.0" width="3.5"/>
    <edge id="N_out" from="J0" to="N" numLanes="2" speed="16.0" width="3.5"/>
    <edge id="S_in"  from="S" to="J0" numLanes="2" speed="16.0" width="3.5"/>
    <edge id="S_out" from="J0" to="S" numLanes="2" speed="16.0" width="3.5"/>
    <edge id="E_in"  from="E" to="J0" numLanes="2" speed="16.0" width="3.5"/>
    <edge id="E_out" from="J0" to="E" numLanes="2" speed="16.0" width="3.5"/>
    <edge id="W_in"  from="W" to="J0" numLanes="2" speed="16.0" width="3.5"/>
    <edge id="W_out" from="J0" to="W" numLanes="2" speed="16.0" width="3.5"/>
</edges>
"""
    nod_path.write_text(nod_xml, encoding="utf-8")
    edg_path.write_text(edg_xml, encoding="utf-8")

    import subprocess

    netconvert_bin = sumolib.checkBinary("netconvert")
    cmd = [
        netconvert_bin,
        "--node-files", str(nod_path),
        "--edge-files", str(edg_path),
        "--output-file", str(net_path),
        "--no-turnarounds", "true",
        "--tls.guess", "true",
        "--no-warnings", "true",
    ]
    if lefthand:
        cmd.extend(["--lefthand", "true"])
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return net_path


def _vtype_xml_block(sumo_ref: Mapping[str, Any]) -> str:
    lines = []
    for cls_name, vt in sumo_ref["vtypes"].items():
        accel = float(vt.get("accel_mps2", 2.2))
        lines.append(
            f'    <vType id="{cls_name}" vClass="{vt["vClass"]}" '
            f'color="{SUMO_VTYPE_GUI_COLORS.get(cls_name, "255,220,80")}" '
            f'length="{vt["length_m"]}" width="{vt["width_m"]}" '
            f'minGap="{vt["minGap_m"]}" minGapLat="{vt["minGapLat_m"]}" '
            f'maxSpeed="{vt["maxSpeed_mps"]}" maxSpeedLat="{vt["maxSpeedLat_mps"]}" '
            f'lcSublane="{vt["lcSublane"]}" lcPushy="{vt["lcPushy"]}" '
            f'latAlignment="compact" accel="{accel}" decel="4.0" sigma="0.25"/>'
        )
    return "\n".join(lines)


def _build_tls_state_map(conn: Any, tls_id: str = "J0") -> Dict[Tuple[str, str], str]:
    """Inspect `getControlledLinks` to build conflict-free G/y/r states per single approach."""
    links = conn.trafficlight.getControlledLinks(tls_id)
    n_links = len(links)
    states: Dict[Tuple[str, str], str] = {}

    for app in APPROACH_ORDER:
        edge_id = APPROACH_TO_IN_EDGE[app]
        g_chars = ["r"] * n_links
        y_chars = ["r"] * n_links
        for idx, group in enumerate(links):
            if group and any(conn_tuple[0].startswith(f"{edge_id}_") for conn_tuple in group):
                g_chars[idx] = "G"
                y_chars[idx] = "y"
        states[(app, "GREEN")] = "".join(g_chars)
        states[(app, "YELLOW")] = "".join(y_chars)
    states[("ALL", "ALL_RED")] = "r" * n_links
    return states


def _tls_state_string(sig: SignalState, state_map: Mapping[Tuple[str, str], str]) -> str:
    if sig.color == "ALL_RED":
        return state_map[("ALL", "ALL_RED")]
    return state_map[(sig.current_approach, sig.color)]


def collect_sumo_discharge_trials(
    trials_spec: Optional[List[Dict[str, Any]]] = None,
    seed: int = 777,
    lateral_resolution_m: float = 0.2,
    port_base: Optional[int] = None,
) -> List[CalibrationSample]:
    """Run controlled stopped-queue release trials in SUMO Sublane Mode (`Phase C3`).

    For each trial, spawns mixed vehicles on `N_in` behind a RED light held for
    `red_elapsed_sec`, counts vehicles accumulated at the approach, switches `North`
    to GREEN, and measures exact queue discharge clearance time until every vehicle
    from the stopped queue clears `N_in`.
    """
    if trials_spec is None:
        rng = random.Random(int(seed))
        trials_spec = []
        regimes = [
            ("2w_heavy", {"bike": (6, 12), "rickshaw": (1, 3), "car": (1, 3), "bus": (0, 0), "truck": (0, 0)}),
            ("balanced", {"bike": (3, 7), "rickshaw": (1, 2), "car": (2, 5), "bus": (0, 1), "truck": (0, 1)}),
            ("hv_heavy", {"bike": (1, 4), "rickshaw": (0, 2), "car": (2, 4), "bus": (1, 2), "truck": (1, 2)}),
        ]
        splits = ("train", "train", "val", "test")
        for idx in range(18):
            reg_name, ranges = regimes[idx % len(regimes)]
            counts = {k: rng.randint(lo, hi) for k, (lo, hi) in ranges.items()}
            trials_spec.append({
                "sample_id": f"sumo_trial_{idx:02d}",
                "split": splits[idx % len(splits)],
                "regime": reg_name,
                "counts": counts,
                "red_elapsed_sec": float(rng.choice((10, 18, 25))),
            })

    sumolib, traci = _require_sumo_stack()
    sumo_ref = load_sumo_reference_spec()
    sumo_bin = sumolib.checkBinary("sumo")
    results: List[CalibrationSample] = []

    with tempfile.TemporaryDirectory(prefix="seepage_sumo_cal_") as tmp:
        tmp_dir = Path(tmp)
        net_path = build_sumo_intersection_files(tmp_dir)
        vtype_xml = _vtype_xml_block(sumo_ref)

        for t_idx, spec in enumerate(trials_spec):
            rou_path = tmp_dir / f"trial_{t_idx}.rou.xml"
            cfg_path = tmp_dir / f"trial_{t_idx}.sumocfg"
            counts = {k: int(spec["counts"].get(k, 0)) for k in ("bike", "rickshaw", "car", "bus", "truck")}
            red_hold = int(round(float(spec["red_elapsed_sec"])))

            veh_lines = [
                "<routes>",
                vtype_xml,
                '    <route id="r_NS" edges="N_in S_out"/>',
            ]
            # Order spawning deterministically spaced on the 250m approach well before red release
            spawn_seq: List[str] = []
            for cls_name in ("car", "truck", "bus", "rickshaw", "bike"):
                spawn_seq.extend([cls_name] * counts[cls_name])
            for v_i, cls_name in enumerate(spawn_seq):
                veh_lines.append(
                    f'    <vehicle id="v_{t_idx}_{v_i}" type="{cls_name}" route="r_NS" '
                    f'depart="{0 if v_i < 6 else 1}" departLane="best" departPos="free" departSpeed="max"/>'
                )
            veh_lines.append("</routes>")
            rou_path.write_text("\n".join(veh_lines), encoding="utf-8")

            cfg_xml = f"""<configuration>
    <input>
        <net-file value="{net_path.name}"/>
        <route-files value="{rou_path.name}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="120"/>
        <step-length value="1.0"/>
    </time>
    <processing>
        <lateral-resolution value="{lateral_resolution_m}"/>
        <time-to-teleport value="-1"/>
    </processing>
</configuration>
"""
            cfg_path.write_text(cfg_xml, encoding="utf-8")
            label = f"sumo_cal_{t_idx}_{seed}"
            start_kw: Dict[str, Any] = {"label": label}
            if port_base is not None:
                start_kw["port"] = int(port_base) + t_idx
            traci.start([sumo_bin, "-c", str(cfg_path), "--seed", str(seed + t_idx), "--no-step-log", "true"], **start_kw)
            try:
                conn = traci.getConnection(label)
                state_map = _build_tls_state_map(conn, "J0")
                n_green = state_map[("North", "GREEN")]
                all_red = state_map[("ALL", "ALL_RED")]

                # Phase 1: Hold all red long enough for spawned vehicles to queue up behind stop line
                conn.trafficlight.setRedYellowGreenState("J0", all_red)
                hold_steps = max(25, red_hold + 12)
                for _ in range(hold_steps):
                    conn.simulationStep()

                queued_ids = list(conn.edge.getLastStepVehicleIDs("N_in"))
                actual_counts = {k: 0 for k in ("bike", "rickshaw", "car", "bus", "truck")}
                for vid in queued_ids:
                    vtype = conn.vehicle.getTypeID(vid)
                    if vtype in actual_counts:
                        actual_counts[vtype] += 1

                # Phase 2: Release North GREEN and measure exact time until all queued_ids leave N_in
                conn.trafficlight.setRedYellowGreenState("J0", n_green)
                remaining = set(queued_ids)
                clear_sec = 0.0
                for step_g in range(1, 70):
                    conn.simulationStep()
                    on_edge = set(conn.edge.getLastStepVehicleIDs("N_in"))
                    remaining.intersection_update(on_edge)
                    if not remaining:
                        clear_sec = float(step_g)
                        break
                else:
                    clear_sec = 70.0

                results.append(
                    CalibrationSample(
                        sample_id=str(spec["sample_id"]),
                        split=str(spec["split"]),
                        regime=str(spec["regime"]),
                        vehicle_counts=actual_counts,
                        red_elapsed_sec=float(red_hold),
                        observed_clear_sec=clear_sec,
                    )
                )
            finally:
                try:
                    traci.getConnection(label).close()
                except Exception:
                    pass

    return results


@dataclass(frozen=True)
class SUMOCrossSimResult:
    """Closed-loop controller metrics observed inside Eclipse SUMO Sublane TraCI."""

    controller_id: str
    scenario_id: str
    seed: int
    sim_duration_sec: float
    total_arrived: int
    total_discharged: int
    residual_queue: int
    mean_delay_uncensored_sec: float
    w_95_sec: float
    w_max_sec: float
    throughput_veh_per_sec: float
    decisions_count: int
    shield_blocks: int
    class_delay: Dict[str, float]


def run_sumo_closed_loop_episode(
    controller: Any,
    controller_id: str,
    scenario_id: str = "S2_BALANCED",
    seed: int = 1,
    sim_duration_sec: float = 300.0,
    params: SeepageParams = SeepageParams(),
    lateral_resolution_m: float = 0.2,
    port: Optional[int] = None,
    gui: bool = False,
    gui_delay_ms: int = 80,
    output_dir: Optional[Path | str] = None,
) -> SUMOCrossSimResult:
    """Execute an observation-driven controller in SUMO Sublane through TraCI.

    Set ``gui=True`` to launch ``sumo-gui``. If ``output_dir`` is supplied, keep
    the generated network, routes, and SUMO config there for later inspection in
    NetEdit; otherwise the temporary scenario files are removed after the run.
    """
    if int(gui_delay_ms) < 0:
        raise ValueError("gui_delay_ms must be >= 0")
    sumolib, traci = _require_sumo_stack()
    sumo_ref = load_sumo_reference_spec()
    sumo_bin = sumolib.checkBinary("sumo-gui" if gui else "sumo")
    predictor = SeepageClearancePredictor(params=params)
    signal = SignalAutomaton()
    shield = LegalPhaseShield(timing=signal.timing, conflicts=signal.conflicts)

    rng = random.Random(int(seed))
    total_ticks = int(math.ceil(sim_duration_sec))
    turn_choices = list(TURN_PROBABILITIES.keys())
    turn_weights = list(TURN_PROBABILITIES.values())
    cfg_s = SCENARIO_CONFIGS.get(scenario_id, SCENARIO_CONFIGS["S2_BALANCED"])
    vtype_xml = _vtype_xml_block(sumo_ref)

    spawn_events: List[Tuple[int, str, str, str]] = []
    for t in range(total_ticks):
        if scenario_id == "S4_REGIME_SHIFT":
            frac = float(SCENARIO_CONFIGS["S4_REGIME_SHIFT"].get("shift_fraction", 0.5))
            c = SCENARIO_CONFIGS["S1_2W_SURGE"] if t < frac * total_ticks else SCENARIO_CONFIGS["S3_FREIGHT"]
        else:
            c = cfg_s
        classes = list(c["class_probs"].keys())
        weights = list(c["class_probs"].values())
        for app in ("North", "South"):
            if rng.random() < c["arrival_prob_ns"]:
                spawn_events.append((t, app, rng.choices(classes, weights=weights, k=1)[0], rng.choices(turn_choices, weights=turn_weights, k=1)[0]))
        for app in ("East", "West"):
            if rng.random() < c["arrival_prob_ew"]:
                spawn_events.append((t, app, rng.choices(classes, weights=weights, k=1)[0], rng.choices(turn_choices, weights=turn_weights, k=1)[0]))

    if output_dir is None:
        scenario_context = tempfile.TemporaryDirectory(prefix="seepage_sumo_eval_")
    else:
        retained_dir = Path(output_dir).expanduser().resolve()
        retained_dir.mkdir(parents=True, exist_ok=True)
        scenario_context = nullcontext(str(retained_dir))

    with scenario_context as tmp:
        tmp_dir = Path(tmp)
        net_path = build_sumo_intersection_files(tmp_dir)
        rou_lines = ["<routes>", vtype_xml]
        for app, in_e in APPROACH_TO_IN_EDGE.items():
            for turn in ("left", "straight", "right"):
                out_e = TURN_TARGET_OUT[(app, turn)]
                rou_lines.append(f'    <route id="r_{app}_{turn}" edges="{in_e} {out_e}"/>')
        for idx, (t_dep, app, v_cls, turn) in enumerate(spawn_events):
            rou_lines.append(
                f'    <vehicle id="v_{idx}" type="{v_cls}" route="r_{app}_{turn}" '
                f'depart="{t_dep}" departLane="best" departPos="free" departSpeed="0"/>'
            )
        rou_lines.append("</routes>")
        rou_path = tmp_dir / "eval.rou.xml"
        cfg_path = tmp_dir / "eval.sumocfg"
        rou_path.write_text("\n".join(rou_lines), encoding="utf-8")

        gui_settings_line = ""
        if gui:
            gui_settings_path = tmp_dir / "viewsettings.xml"
            gui_settings_path.write_text(
                """<viewsettings>
    <scheme name="real world"/>
    <viewport zoom="100" x="0" y="0" angle="0"/>
    <vehicles vehicleColorer="0" vehicle_minSize="3.0" 
              vehicle_exaggeration="3.0" vehicle_constantSize="1"/>
</viewsettings>
""",
                encoding="utf-8",
            )
            gui_settings_line = '        <gui-settings-file value="viewsettings.xml"/>\n'

        cfg_xml = f"""<configuration>
    <input>
        <net-file value="{net_path.name}"/>
        <route-files value="{rou_path.name}"/>
{gui_settings_line.rstrip()}
    </input>
    <time>
        <begin value="0"/>
        <end value="{total_ticks + 10}"/>
        <step-length value="1.0"/>
    </time>
    <processing>
        <lateral-resolution value="{lateral_resolution_m}"/>
        <time-to-teleport value="-1"/>
    </processing>
</configuration>
"""
        cfg_path.write_text(cfg_xml, encoding="utf-8")

        label = f"sumo_eval_{controller_id}_{scenario_id}_{seed}"
        eval_kw: Dict[str, Any] = {"label": label}
        if port is not None:
            eval_kw["port"] = int(port)
        sumo_args = [sumo_bin, "-c", str(cfg_path), "--seed", str(seed), "--no-step-log", "true"]
        if gui:
            sumo_args.extend(["--delay", str(int(gui_delay_ms))])
        traci.start(sumo_args, **eval_kw)

        depart_tick: Dict[str, float] = {}
        veh_class_map: Dict[str, str] = {}
        completed_delays: List[float] = []
        class_delays: Dict[str, List[float]] = {k: [] for k in ("bike", "rickshaw", "car", "bus", "truck")}
        discharged = 0
        decisions_count = 0
        shield_blocks = 0
        red_elapsed: Dict[str, float] = {a: 0.0 for a in APPROACH_ORDER}
        active_allow_gap = True
        active_platoon_in_motion = False

        try:
            conn = traci.getConnection(label)
            state_map = _build_tls_state_map(conn, "J0")

            seen_in_junction_exit: set[str] = set()

            for t in range(total_ticks):
                # Observe per-approach stopped/slow queues from SUMO TraCI
                q_counts: Dict[str, Dict[str, int]] = {}
                max_waits: Dict[str, float] = {}
                t_clears: Dict[str, float] = {}
                synthetic_queues: Dict[str, List[QueuedVehicle]] = {}
                pcus: Dict[str, float] = {}

                for app in APPROACH_ORDER:
                    edge_id = APPROACH_TO_IN_EDGE[app]
                    vids = conn.edge.getLastStepVehicleIDs(edge_id)
                    c_dict = {k: 0 for k in ("bike", "rickshaw", "car", "bus", "truck")}
                    app_q_objs: List[QueuedVehicle] = []
                    m_wait = 0.0
                    for vid in vids:
                        vcls = conn.vehicle.getTypeID(vid)
                        if vid not in depart_tick:
                            depart_tick[vid] = float(t)
                            veh_class_map[vid] = vcls
                        spd = float(conn.vehicle.getSpeed(vid))
                        w_sec = float(conn.vehicle.getAccumulatedWaitingTime(vid))
                        # Count approaching vehicles queued or waiting near signal
                        if spd < 2.0 or w_sec > 0.0:
                            c_dict[vcls] = c_dict.get(vcls, 0) + 1
                            m_wait = max(m_wait, w_sec)
                            app_q_objs.append(QueuedVehicle(vehicle_class=vcls, arrival_time=float(t) - w_sec, wait_time=w_sec))
                    q_counts[app] = c_dict
                    max_waits[app] = m_wait
                    pcus[app] = sum(c_dict[k] * params.pcu_weights.get(k, 1.0) for k in c_dict)
                    tc, _ = predictor.predict_point(
                        c_dict,
                        red_elapsed[app],
                        in_motion=active_platoon_in_motion and app == signal.state.current_approach,
                    )
                    t_clears[app] = tc
                    synthetic_queues[app] = app_q_objs

                if signal.legal_action_indices():
                    st_tuple, tel = build_seepage_rl_state(
                        queues=synthetic_queues,
                        red_elapsed=red_elapsed,
                        current_phase=signal.state.phase_idx,
                        params=params,
                        active_platoon_in_motion=active_platoon_in_motion,
                    )
                    obs = Observation(
                        sim_time_sec=float(t),
                        signal_state=signal.state,
                        global_state_tuple=st_tuple,
                        queue_counts_by_approach=q_counts,
                        estimated_pcu_by_approach=pcus,
                        max_wait_sec_by_approach=max_waits,
                        clearance_sec_by_approach=t_clears,
                        leg_states=dict(tel["leg_states"]),
                        pair_states=dict(tel["pair_states"]),
                        observation_confidence=1.0,
                    )
                    prop = controller.act(obs, training=False)
                    s_chk = shield.check_request(prop.action_idx, signal.state, green_budget_override=prop.green_override)
                    if not s_chk.allowed:
                        shield_blocks += 1
                        fallback = signal.legal_action_indices()[0]
                        signal.request(fallback)
                        active_allow_gap = True
                    else:
                        prev_phase = signal.state.phase_idx
                        signal.request(
                            prop.action_idx,
                            green_budget_override=prop.green_override,
                            allow_gap_out=prop.allow_gap_out,
                        )
                        if ACTION_SPACE[prop.action_idx][1] != prev_phase:
                            active_platoon_in_motion = False
                        active_allow_gap = bool(prop.allow_gap_out and GREEN_MODE_SPECS[prop.action_idx % 3][2])
                    decisions_count += 1

                conn.trafficlight.setRedYellowGreenState("J0", _tls_state_string(signal.state, state_map))
                conn.simulationStep()

                # Track completed vehicles entering outgoing edges
                for out_edge in APPROACH_TO_OUT_EDGE.values():
                    for vid in conn.edge.getLastStepVehicleIDs(out_edge):
                        if vid not in seen_in_junction_exit:
                            seen_in_junction_exit.add(vid)
                            discharged += 1
                            t0_arr = depart_tick.get(vid, float(t))
                            delay_val = max(0.0, float(t + 1) - t0_arr)
                            completed_delays.append(delay_val)
                            cls_v = veh_class_map.get(vid, "car")
                            if cls_v in class_delays:
                                class_delays[cls_v].append(delay_val)

                # Update timers + signal automaton tick
                if signal.state.color == "GREEN":
                    act_app = signal.state.current_approach
                    red_elapsed[act_app] = 0.0
                    for a in APPROACH_ORDER:
                        if a != act_app:
                            red_elapsed[a] += 1.0
                    active_platoon_in_motion = len(conn.edge.getLastStepVehicleIDs(APPROACH_TO_IN_EDGE[act_app])) > 0
                else:
                    for a in APPROACH_ORDER:
                        red_elapsed[a] += 1.0

                signal.tick()
                if signal.state.color == "GREEN":
                    act_app = signal.state.current_approach
                    rem_v = len(conn.edge.getLastStepVehicleIDs(APPROACH_TO_IN_EDGE[act_app]))
                    if active_allow_gap and signal.state.green_elapsed_sec >= signal.state.green_min_sec and rem_v == 0:
                        signal.gap_out()

            # Add uncensored residual queue waits
            uncensored = list(completed_delays)
            residual = 0
            for app in APPROACH_ORDER:
                for vid in conn.edge.getLastStepVehicleIDs(APPROACH_TO_IN_EDGE[app]):
                    if vid not in seen_in_junction_exit:
                        residual += 1
                        w_val = float(total_ticks) - depart_tick.get(vid, float(total_ticks))
                        uncensored.append(max(0.0, w_val))
                        cls_v = veh_class_map.get(vid, "car")
                        if cls_v in class_delays:
                            class_delays[cls_v].append(max(0.0, w_val))
        finally:
            try:
                traci.getConnection(label).close()
            except Exception:
                pass

    import numpy as np

    mean_unc = float(np.mean(uncensored)) if uncensored else 0.0
    w95 = float(np.percentile(uncensored, 95)) if uncensored else 0.0
    wmax = float(np.max(uncensored)) if uncensored else 0.0
    return SUMOCrossSimResult(
        controller_id=controller_id,
        scenario_id=scenario_id,
        seed=int(seed),
        sim_duration_sec=float(sim_duration_sec),
        total_arrived=discharged + residual,
        total_discharged=discharged,
        residual_queue=residual,
        mean_delay_uncensored_sec=round(mean_unc, 3),
        w_95_sec=round(w95, 2),
        w_max_sec=round(wmax, 2),
        throughput_veh_per_sec=round(float(discharged) / max(1.0, sim_duration_sec), 4),
        decisions_count=decisions_count,
        shield_blocks=shield_blocks,
        class_delay={k: round(float(np.mean(v)) if v else 0.0, 3) for k, v in class_delays.items()},
    )
