"""SUMO SL2015 road network builders (`E1..E4`) and HBEFA4 vType specifications (`v2` Phase 0)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Tuple

from config import ROOT_DIR
from seepage_gen import ensure_clean_libsumo_env

APPROACHES_4WAY: Tuple[str, ...] = ("North", "East", "South", "West")
APPROACHES_3WAY_T: Tuple[str, ...] = ("North", "East", "West")


@dataclass(frozen=True)
class JunctionSpec:
    """Topology metadata for one signalized junction inside a SUMO network."""

    junction_id: str
    approaches: Tuple[str, ...]
    in_edges: Dict[str, str]
    out_edges: Dict[str, str]
    approach_widths_m: Dict[str, float]
    neighbors: Tuple[str, ...]


@dataclass(frozen=True)
class NetworkSpec:
    """Compiled SUMO network description shared across ``SeepageLibsumoEnv`` and calibration."""

    topology_id: str
    net_path: Path
    junctions: Dict[str, JunctionSpec]
    junction_order: Tuple[str, ...]
    routes: Tuple[Tuple[str, Tuple[str, ...]], ...]
    lateral_resolution_m: float
    lefthand: bool


def load_v2_anchors(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load verified SUMO ``HBEFA4`` classes, ``Indo-HCM`` targets, and behavioral priors."""
    target = path or (Path(ROOT_DIR) / "configs" / "v2_calibration_anchors.json")
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_sumo_binary(name: str) -> str:
    """Locate a SUMO executable (``netconvert``, ``sumo``, etc.) cleanly."""
    sumo_home = ensure_clean_libsumo_env()
    found = shutil.which(name)
    if found:
        return found
    if sumo_home:
        cand = Path(sumo_home) / "bin" / (f"{name}.exe" if Path("C:/Windows").exists() else name)
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(f"Could not find SUMO binary '{name}' on PATH or under SUMO_HOME={sumo_home!r}")


def build_vtype_xml(anchors: Optional[Mapping[str, Any]] = None) -> str:
    """Generate SUMO ``<vType>`` XML using verified ``HBEFA4`` emission classes and SL2015 priors."""
    data = anchors if anchors is not None else load_v2_anchors()
    vtypes = data["sumo_sublane_v2"]["vtypes"]
    lines: List[str] = []
    for _cls_name, spec in vtypes.items():
        tau_attr = f' tau="{spec["tau"]}"' if "tau" in spec else ""
        lines.append(
            f'    <vType id="{spec["sumo_id"]}" vClass="{spec["vClass"]}" '
            f'emissionClass="{spec["emission_class"]}" '
            f'color="{spec["gui_color"]}" '
            f'length="{spec["length_m"]}" width="{spec["width_m"]}" '
            f'minGap="{spec["minGap_m"]}" minGapLat="{spec["minGapLat_m"]}" '
            f'maxSpeed="{spec["maxSpeed_mps"]}" maxSpeedLat="{spec["maxSpeedLat_mps"]}" '
            f'latAlignment="{spec["latAlignment"]}" '
            f'lcSublane="{spec["lcSublane"]}" lcPushy="{spec["lcPushy"]}" '
            f'lcAssertive="{spec["lcAssertive"]}" lcImpatience="{spec["lcImpatience"]}" '
            f'accel="{spec["accel_mps2"]}" decel="{spec["decel_mps2"]}" sigma="{spec["sigma"]}"{tau_attr}/>'
        )
    return "\n".join(lines)


def _lanes_for_width(width_m: float, lane_width_m: float = 3.5) -> Tuple[int, float]:
    n_lanes = max(1, int(round(float(width_m) / lane_width_m)))
    per_lane = float(width_m) / n_lanes
    return n_lanes, per_lane


def _choose_lat_res(min_lane_width_m: float, override: Optional[float] = None) -> float:
    if override is not None:
        return float(override)
    if abs(min_lane_width_m - 3.6) < 0.05:
        return 0.6
    return 0.5


def _run_netconvert(nod_path: Path, edg_path: Path, net_path: Path, lefthand: bool) -> None:
    netconvert_bin = resolve_sumo_binary("netconvert")
    cmd = [
        netconvert_bin,
        "--node-files",
        str(nod_path),
        "--edge-files",
        str(edg_path),
        "--output-file",
        str(net_path),
        "--no-turnarounds",
        "true",
        "--tls.guess",
        "true",
        "--no-warnings",
        "true",
    ]
    if lefthand:
        cmd.extend(["--lefthand", "true"])
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _build_isolated_4way(
    work_dir: Path,
    topology_id: str,
    ns_width_m: float,
    ew_width_m: float,
    lefthand: bool,
    lateral_resolution_m: Optional[float],
) -> NetworkSpec:
    nod_path = work_dir / f"{topology_id}.nod.xml"
    edg_path = work_dir / f"{topology_id}.edg.xml"
    net_path = work_dir / f"{topology_id}.net.xml"

    nod_xml = """<nodes>
    <node id="J0" x="0.0" y="0.0" type="traffic_light" tl="J0"/>
    <node id="N" x="0.0" y="250.0" type="priority"/>
    <node id="S" x="0.0" y="-250.0" type="priority"/>
    <node id="E" x="250.0" y="0.0" type="priority"/>
    <node id="W" x="-250.0" y="0.0" type="priority"/>
</nodes>
"""
    ns_lanes, ns_lw = _lanes_for_width(ns_width_m)
    ew_lanes, ew_lw = _lanes_for_width(ew_width_m)
    edg_xml = f"""<edges>
    <edge id="N_in"  from="N" to="J0" numLanes="{ns_lanes}" speed="16.0" width="{ns_lw:.2f}"/>
    <edge id="N_out" from="J0" to="N" numLanes="{ns_lanes}" speed="16.0" width="{ns_lw:.2f}"/>
    <edge id="S_in"  from="S" to="J0" numLanes="{ns_lanes}" speed="16.0" width="{ns_lw:.2f}"/>
    <edge id="S_out" from="J0" to="S" numLanes="{ns_lanes}" speed="16.0" width="{ns_lw:.2f}"/>
    <edge id="E_in"  from="E" to="J0" numLanes="{ew_lanes}" speed="16.0" width="{ew_lw:.2f}"/>
    <edge id="E_out" from="J0" to="E" numLanes="{ew_lanes}" speed="16.0" width="{ew_lw:.2f}"/>
    <edge id="W_in"  from="W" to="J0" numLanes="{ew_lanes}" speed="16.0" width="{ew_lw:.2f}"/>
    <edge id="W_out" from="J0" to="W" numLanes="{ew_lanes}" speed="16.0" width="{ew_lw:.2f}"/>
</edges>
"""
    nod_path.write_text(nod_xml, encoding="utf-8")
    edg_path.write_text(edg_xml, encoding="utf-8")
    _run_netconvert(nod_path, edg_path, net_path, lefthand=lefthand)

    j0 = JunctionSpec(
        junction_id="J0",
        approaches=APPROACHES_4WAY,
        in_edges={"North": "N_in", "East": "E_in", "South": "S_in", "West": "W_in"},
        out_edges={"North": "N_out", "East": "E_out", "South": "S_out", "West": "W_out"},
        approach_widths_m={"North": ns_width_m, "South": ns_width_m, "East": ew_width_m, "West": ew_width_m},
        neighbors=("J0",),
    )
    routes = (
        ("r_N_S", ("N_in", "S_out")),
        ("r_N_E", ("N_in", "E_out")),
        ("r_N_W", ("N_in", "W_out")),
        ("r_S_N", ("S_in", "N_out")),
        ("r_S_W", ("S_in", "W_out")),
        ("r_S_E", ("S_in", "E_out")),
        ("r_E_W", ("E_in", "W_out")),
        ("r_E_N", ("E_in", "N_out")),
        ("r_E_S", ("E_in", "S_out")),
        ("r_W_E", ("W_in", "E_out")),
        ("r_W_S", ("W_in", "S_out")),
        ("r_W_N", ("W_in", "N_out")),
    )
    return NetworkSpec(
        topology_id=topology_id,
        net_path=net_path,
        junctions={"J0": j0},
        junction_order=("J0",),
        routes=routes,
        lateral_resolution_m=_choose_lat_res(min(ns_lw, ew_lw), lateral_resolution_m),
        lefthand=lefthand,
    )


def _build_corridor_2x2(
    work_dir: Path,
    approach_width_m: float,
    lefthand: bool,
    lateral_resolution_m: Optional[float],
) -> NetworkSpec:
    nod_path = work_dir / "E3_CORRIDOR_2X2.nod.xml"
    edg_path = work_dir / "E3_CORRIDOR_2X2.edg.xml"
    net_path = work_dir / "E3_CORRIDOR_2X2.net.xml"

    nod_xml = """<nodes>
    <node id="J00" x="0.0" y="0.0" type="traffic_light" tl="J00"/>
    <node id="J10" x="250.0" y="0.0" type="traffic_light" tl="J10"/>
    <node id="J01" x="0.0" y="250.0" type="traffic_light" tl="J01"/>
    <node id="J11" x="250.0" y="250.0" type="traffic_light" tl="J11"/>
    <node id="W0" x="-250.0" y="0.0" type="priority"/>
    <node id="E0" x="500.0" y="0.0" type="priority"/>
    <node id="W1" x="-250.0" y="250.0" type="priority"/>
    <node id="E1" x="500.0" y="250.0" type="priority"/>
    <node id="S0" x="0.0" y="-250.0" type="priority"/>
    <node id="N0" x="0.0" y="500.0" type="priority"/>
    <node id="S1" x="250.0" y="-250.0" type="priority"/>
    <node id="N1" x="250.0" y="500.0" type="priority"/>
</nodes>
"""
    n_lanes, lw = _lanes_for_width(approach_width_m)
    edge_pairs = [
        ("W0_J00", "W0", "J00"), ("J00_W0", "J00", "W0"),
        ("J00_J10", "J00", "J10"), ("J10_J00", "J10", "J00"),
        ("J10_E0", "J10", "E0"), ("E0_J10", "E0", "J10"),
        ("W1_J01", "W1", "J01"), ("J01_W1", "J01", "W1"),
        ("J01_J11", "J01", "J11"), ("J11_J01", "J11", "J01"),
        ("J11_E1", "J11", "E1"), ("E1_J11", "E1", "J11"),
        ("S0_J00", "S0", "J00"), ("J00_S0", "J00", "S0"),
        ("J00_J01", "J00", "J01"), ("J01_J00", "J01", "J00"),
        ("J01_N0", "J01", "N0"), ("N0_J01", "N0", "J01"),
        ("S1_J10", "S1", "J10"), ("J10_S1", "J10", "S1"),
        ("J10_J11", "J10", "J11"), ("J11_J10", "J11", "J10"),
        ("J11_N1", "J11", "N1"), ("N1_J11", "N1", "J11"),
    ]
    edg_lines = ["<edges>"]
    for eid, u, v in edge_pairs:
        edg_lines.append(f'    <edge id="{eid}" from="{u}" to="{v}" numLanes="{n_lanes}" speed="16.0" width="{lw:.2f}"/>')
    edg_lines.append("</edges>\n")
    nod_path.write_text(nod_xml, encoding="utf-8")
    edg_path.write_text("\n".join(edg_lines), encoding="utf-8")
    _run_netconvert(nod_path, edg_path, net_path, lefthand=lefthand)

    w_map = {a: float(approach_width_m) for a in APPROACHES_4WAY}
    junctions = {
        "J00": JunctionSpec(
            junction_id="J00",
            approaches=APPROACHES_4WAY,
            in_edges={"North": "J01_J00", "East": "J10_J00", "South": "S0_J00", "West": "W0_J00"},
            out_edges={"North": "J00_J01", "East": "J00_J10", "South": "J00_S0", "West": "J00_W0"},
            approach_widths_m=w_map,
            neighbors=("J00", "J10", "J01"),
        ),
        "J10": JunctionSpec(
            junction_id="J10",
            approaches=APPROACHES_4WAY,
            in_edges={"North": "J11_J10", "East": "E0_J10", "South": "S1_J10", "West": "J00_J10"},
            out_edges={"North": "J10_J11", "East": "J10_E0", "South": "J10_S1", "West": "J10_J00"},
            approach_widths_m=w_map,
            neighbors=("J10", "J00", "J11"),
        ),
        "J01": JunctionSpec(
            junction_id="J01",
            approaches=APPROACHES_4WAY,
            in_edges={"North": "N0_J01", "East": "J11_J01", "South": "J00_J01", "West": "W1_J01"},
            out_edges={"North": "J01_N0", "East": "J01_J11", "South": "J01_J00", "West": "J01_W1"},
            approach_widths_m=w_map,
            neighbors=("J01", "J00", "J11"),
        ),
        "J11": JunctionSpec(
            junction_id="J11",
            approaches=APPROACHES_4WAY,
            in_edges={"North": "N1_J11", "East": "E1_J11", "South": "J10_J11", "West": "J01_J11"},
            out_edges={"North": "J11_N1", "East": "J11_E1", "South": "J11_J10", "West": "J11_J01"},
            approach_widths_m=w_map,
            neighbors=("J11", "J10", "J01"),
        ),
    }
    routes = (
        ("r_W0_E0", ("W0_J00", "J00_J10", "J10_E0")),
        ("r_E0_W0", ("E0_J10", "J10_J00", "J00_W0")),
        ("r_W1_E1", ("W1_J01", "J01_J11", "J11_E1")),
        ("r_E1_W1", ("E1_J11", "J11_J01", "J01_W1")),
        ("r_S0_N0", ("S0_J00", "J00_J01", "J01_N0")),
        ("r_N0_S0", ("N0_J01", "J01_J00", "J00_S0")),
        ("r_S1_N1", ("S1_J10", "J10_J11", "J11_N1")),
        ("r_N1_S1", ("N1_J11", "J11_J10", "J10_S1")),
        ("r_W0_N1", ("W0_J00", "J00_J10", "J10_J11", "J11_N1")),
        ("r_S0_E1", ("S0_J00", "J00_J01", "J01_J11", "J11_E1")),
        ("r_N1_W0", ("N1_J11", "J11_J01", "J01_J00", "J00_W0")),
        ("r_E1_S0", ("E1_J11", "J11_J10", "J10_J00", "J00_S0")),
    )
    return NetworkSpec(
        topology_id="E3_CORRIDOR_2X2",
        net_path=net_path,
        junctions=junctions,
        junction_order=("J00", "J10", "J01", "J11"),
        routes=routes,
        lateral_resolution_m=_choose_lat_res(lw, lateral_resolution_m),
        lefthand=lefthand,
    )


def _build_held_out_t(
    work_dir: Path,
    approach_width_m: float,
    lefthand: bool,
    lateral_resolution_m: Optional[float],
) -> NetworkSpec:
    nod_path = work_dir / "E4_HELD_OUT_T.nod.xml"
    edg_path = work_dir / "E4_HELD_OUT_T.edg.xml"
    net_path = work_dir / "E4_HELD_OUT_T.net.xml"

    nod_xml = """<nodes>
    <node id="J0" x="0.0" y="0.0" type="traffic_light" tl="J0"/>
    <node id="N" x="0.0" y="250.0" type="priority"/>
    <node id="E" x="250.0" y="0.0" type="priority"/>
    <node id="W" x="-250.0" y="0.0" type="priority"/>
</nodes>
"""
    n_lanes, lw = _lanes_for_width(approach_width_m)
    edg_xml = f"""<edges>
    <edge id="N_in"  from="N" to="J0" numLanes="{n_lanes}" speed="16.0" width="{lw:.2f}"/>
    <edge id="N_out" from="J0" to="N" numLanes="{n_lanes}" speed="16.0" width="{lw:.2f}"/>
    <edge id="E_in"  from="E" to="J0" numLanes="{n_lanes}" speed="16.0" width="{lw:.2f}"/>
    <edge id="E_out" from="J0" to="E" numLanes="{n_lanes}" speed="16.0" width="{lw:.2f}"/>
    <edge id="W_in"  from="W" to="J0" numLanes="{n_lanes}" speed="16.0" width="{lw:.2f}"/>
    <edge id="W_out" from="J0" to="W" numLanes="{n_lanes}" speed="16.0" width="{lw:.2f}"/>
</edges>
"""
    nod_path.write_text(nod_xml, encoding="utf-8")
    edg_path.write_text(edg_xml, encoding="utf-8")
    _run_netconvert(nod_path, edg_path, net_path, lefthand=lefthand)

    j0 = JunctionSpec(
        junction_id="J0",
        approaches=APPROACHES_3WAY_T,
        in_edges={"North": "N_in", "East": "E_in", "West": "W_in"},
        out_edges={"North": "N_out", "East": "E_out", "West": "W_out"},
        approach_widths_m={a: float(approach_width_m) for a in APPROACHES_3WAY_T},
        neighbors=("J0",),
    )
    routes = (
        ("r_N_E", ("N_in", "E_out")),
        ("r_N_W", ("N_in", "W_out")),
        ("r_E_W", ("E_in", "W_out")),
        ("r_E_N", ("E_in", "N_out")),
        ("r_W_E", ("W_in", "E_out")),
        ("r_W_N", ("W_in", "N_out")),
    )
    return NetworkSpec(
        topology_id="E4_HELD_OUT_T",
        net_path=net_path,
        junctions={"J0": j0},
        junction_order=("J0",),
        routes=routes,
        lateral_resolution_m=_choose_lat_res(lw, lateral_resolution_m),
        lefthand=lefthand,
    )


def build_network(
    topology_id: str,
    work_dir: Path,
    approach_width_m: float = 7.0,
    lefthand: bool = True,
    lateral_resolution_m: Optional[float] = None,
) -> NetworkSpec:
    """Compile one of the 4 ``v2`` SUMO SL2015 road topologies (``E1..E4``)."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if topology_id == "E1_ISO_SYMM":
        return _build_isolated_4way(
            work_dir, topology_id, approach_width_m, approach_width_m, lefthand, lateral_resolution_m
        )
    if topology_id == "E2_ISO_ASYM":
        return _build_isolated_4way(
            work_dir, topology_id, 7.0, 3.5, lefthand, lateral_resolution_m
        )
    if topology_id == "E3_CORRIDOR_2X2":
        return _build_corridor_2x2(
            work_dir, approach_width_m, lefthand, lateral_resolution_m
        )
    if topology_id == "E4_HELD_OUT_T":
        return _build_held_out_t(
            work_dir, approach_width_m, lefthand, lateral_resolution_m
        )
    raise ValueError(f"Unknown v2 topology_id={topology_id!r}")
