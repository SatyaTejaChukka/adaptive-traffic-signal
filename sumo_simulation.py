"""Run a SeepageRL observation-driven controller in Eclipse SUMO.

Examples
--------
Run the queue-pressure proxy in the SUMO GUI and retain its files::

    python sumo_simulation.py

Run a previously exported V6 Pairwise-FRAP policy::

    python sumo_simulation.py --controller edge --model artifacts/runs/<run_id>/edge_policy_v6.json

Run headlessly::

    python sumo_simulation.py --headless --duration 900
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

from config import ROOT_DIR, SCENARIO_CONFIGS

# Support direct execution from a source checkout without requiring `pip install -e .`.
_SRC_DIR = str(Path(ROOT_DIR) / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


def _build_controller(args: argparse.Namespace) -> Any:
    from seepagerl.control.baselines import FixedTimePolicy, LongestQueueProxyPolicy, WebsterFixedPolicy

    if args.controller == "fixed":
        return FixedTimePolicy()
    if args.controller == "webster":
        return WebsterFixedPolicy(scenario_id=args.scenario)
    if args.controller == "queue":
        return LongestQueueProxyPolicy()
    if args.controller == "edge":
        from seepagerl.control.morl import V6EdgePolicyController

        if not args.model:
            raise ValueError("--model is required when --controller=edge")
        model_path = Path(args.model).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"V6 edge policy not found: {model_path}")
        controller = V6EdgePolicyController(
            filepath=str(model_path),
            active_profile=args.profile,
        )
        if controller.failed_closed:
            raise ValueError(f"V6 policy failed integrity/schema checks: {controller.fail_reason}")
        return controller
    raise ValueError(f"Unsupported controller: {args.controller}")


def _new_run_dir(requested: str | None) -> Path:
    if requested:
        out_dir = Path(requested).expanduser().resolve()
        reserved = (
            "intersection.nod.xml",
            "intersection.edg.xml",
            "intersection.net.xml",
            "eval.rou.xml",
            "eval.sumocfg",
            "summary.json",
        )
        existing = [name for name in reserved if (out_dir / name).exists()]
        if existing:
            raise FileExistsError(
                f"Output directory already contains SUMO run files: {out_dir} ({', '.join(existing)})"
            )
        return out_dir

    base = Path(ROOT_DIR) / "artifacts" / "sumo_gui_runs"
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    out_dir = base / f"sumo_{stamp}"
    suffix = 1
    while out_dir.exists():
        out_dir = base / f"sumo_{stamp}_{suffix}"
        suffix += 1
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a SeepageRL controller in Eclipse SUMO GUI or headless SUMO."
    )
    parser.add_argument(
        "--scenario",
        choices=tuple(SCENARIO_CONFIGS),
        default="S2_BALANCED",
        help="Traffic demand scenario.",
    )
    parser.add_argument("--seed", type=int, default=1, help="SUMO and arrival-generation seed.")
    parser.add_argument("--duration", type=float, default=300.0, help="Simulation horizon in seconds.")
    parser.add_argument(
        "--controller",
        choices=("queue", "fixed", "webster", "edge"),
        default="queue",
        help="Controller policy; 'edge' loads an exported V6 Pairwise-FRAP JSON policy.",
    )
    parser.add_argument("--model", help="V6 edge-policy JSON path (required for --controller edge).")
    parser.add_argument(
        "--profile",
        choices=(
            "balanced",
            "commuter_priority",
            "freight_priority",
            "heavy_freight_priority",
            "emergency_corridor",
        ),
        default="balanced",
        help="Preference profile for a V6 edge policy.",
    )
    parser.add_argument("--headless", action="store_true", help="Use the SUMO command-line simulator.")
    parser.add_argument(
        "--gui-delay-ms",
        type=int,
        default=80,
        help="SUMO GUI delay between steps; set 0 for fastest playback.",
    )
    parser.add_argument(
        "--lateral-resolution",
        type=float,
        default=0.2,
        help="SUMO Sublane lateral resolution in meters.",
    )
    parser.add_argument(
        "--output-dir",
        help="Run directory to retain .net.xml, .rou.xml, .sumocfg, and summary.json.",
    )
    args = parser.parse_args(argv)

    if args.duration <= 0.0:
        parser.error("--duration must be greater than zero")
    if args.gui_delay_ms < 0:
        parser.error("--gui-delay-ms must be non-negative")
    if args.lateral_resolution <= 0.0:
        parser.error("--lateral-resolution must be greater than zero")

    try:
        from seepagerl.model.validation import run_sumo_closed_loop_episode

        controller = _build_controller(args)
        run_dir = _new_run_dir(args.output_dir)
        gui = not args.headless
        print(
            f"SUMO {'GUI' if gui else 'headless'} | controller={controller.controller_id} | "
            f"scenario={args.scenario} | seed={args.seed} | duration={args.duration:g}s",
            flush=True,
        )
        result = run_sumo_closed_loop_episode(
            controller=controller,
            controller_id=controller.controller_id,
            scenario_id=args.scenario,
            seed=args.seed,
            sim_duration_sec=args.duration,
            lateral_resolution_m=args.lateral_resolution,
            gui=gui,
            gui_delay_ms=args.gui_delay_ms,
            output_dir=run_dir,
        )
        summary_path = run_dir / "summary.json"
        summary_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        print(json.dumps(asdict(result), indent=2))
        print(f"SUMO files and result saved in: {run_dir}")
        print(f"Open the retained scenario in NetEdit with: netedit --sumocfg-file \"{run_dir / 'eval.sumocfg'}\"")
        return 0
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"SUMO run failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
