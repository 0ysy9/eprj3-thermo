"""Command-line interface for eprj3-thermo.

Subcommands:
  parse      Parse .eprj3/.epcb2/.epro2 into decoupled board_physics.json
  solve      Run 2.5D FVM electro-thermal + Biot-Savart + EMI split-plane solver
  optimize   Plan obstacle-avoiding same-net thermal via array (or safe-skip on MCPCB)
  writeback  Idempotently write/replace planned vias into an isolated .eprj3 copy via lceda-pro CLI
  run        End-to-end closed loop: parse -> solve -> optimize -> (optional writeback) -> re-solve -> HTML/MD report
  mcp        Start lightweight stdio MCP server
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from eprj3_thermo import __version__
from eprj3_thermo.optimizer import (
    evaluate_before_after,
    generate_sweep_markdown,
    plan_thermal_vias,
    run_design_sweep,
)
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.report import (
    generate_html_report,
    generate_markdown_report,
    generate_sweep_html_report,
    generate_transient_html_report,
)
from eprj3_thermo.solver import (
    infer_default_heat_sources,
    merge_sim_config,
    run_coupled_simulation,
    run_transient_thermal_simulation,
)
from eprj3_thermo.writeback import MANIFEST_FILENAME, writeback_thermal_vias


def _load_sim_config(args: argparse.Namespace, board_data: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if getattr(args, "config", None):
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if getattr(args, "substrate", None):
        cfg["substrate"] = args.substrate
    if getattr(args, "copper_oz", None) is not None:
        cfg["copper_oz"] = args.copper_oz
    if getattr(args, "grid_mm", None) is not None:
        cfg["grid_mm"] = args.grid_mm
    if getattr(args, "b_grid_mm", None) is not None:
        cfg["b_field_grid_mm"] = args.b_grid_mm
    if getattr(args, "z_mm", None) is not None:
        cfg["z_mm"] = args.z_mm
    if getattr(args, "t_amb", None) is not None:
        cfg["t_amb_c"] = args.t_amb
    if getattr(args, "temp_dependent_cu", False):
        cfg["temp_dependent_cu"] = True
    if getattr(args, "nonlinear_convection", False):
        cfg["nonlinear_convection"] = True
    if getattr(args, "emissivity", None) is not None:
        cfg["emissivity"] = args.emissivity
    if getattr(args, "auto_heat", False) and board_data is not None and not cfg.get("heat_sources"):
        cfg["heat_sources"] = infer_default_heat_sources(
            board_data, default_power_w=float(getattr(args, "auto_heat_w", 1.5))
        )
    return merge_sim_config(cfg)


def _cmd_parse(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(bp, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "source_name": bp["source_name"],
        "bbox_mm": bp["board"]["bbox_mm"],
        "copper_layers": [c["name"] for c in bp["copper_layers"]],
        "parse_stats": bp["parse_stats"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    cfg = _load_sim_config(args, board_data=bp)
    res = run_coupled_simulation(bp, cfg)
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(
            json.dumps(res.summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        generate_html_report(bp, res, output_path=out / "thermal_emi_report.html")
        (out / "report.md").write_text(generate_markdown_report(res), encoding="utf-8")
    print(json.dumps(res.summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    cfg = _load_sim_config(args, board_data=bp)
    before = run_coupled_simulation(bp, cfg)
    plan = plan_thermal_vias(
        bp,
        before,
        target_net=args.net,
        t_threshold_c=args.threshold,
        pitch_mm=args.pitch,
        hole_diameter_mm=args.hole_mm,
        via_diameter_mm=args.via_mm,
        clearance_mm=args.clearance,
        max_vias=args.max_vias,
        force=args.force,
    )
    eval_res = evaluate_before_after(bp, cfg, plan, before_result=before)
    payload = {"plan": plan, "comparison": eval_res["comparison"]}
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_writeback(args: argparse.Namespace) -> int:
    plan_data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    planned_vias = plan_data.get("plan", plan_data).get("planned_vias", [])
    res = writeback_thermal_vias(
        source_project=args.source,
        output_dir=args.output_dir,
        planned_vias=planned_vias,
        cli_bin=args.cli or os.environ.get("LCEDA_CLI_BIN", "lceda-pro"),
        verify_reopen=not args.no_verify_reopen,
        allow_existing_copy=args.allow_existing_copy,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    cfg = _load_sim_config(args, board_data=bp)
    before = run_coupled_simulation(bp, cfg)
    plan = plan_thermal_vias(
        bp,
        before,
        target_net=args.net,
        t_threshold_c=args.threshold,
        pitch_mm=args.pitch,
        hole_diameter_mm=args.hole_mm,
        via_diameter_mm=args.via_mm,
        clearance_mm=args.clearance,
        max_vias=args.max_vias,
        force=args.force,
    )

    should_eco_clear = bool(
        args.writeback_dir
        and args.allow_existing_copy
        and (Path(args.writeback_dir) / MANIFEST_FILENAME).exists()
    )
    wb_result = None
    if args.writeback_dir and (plan["planned_count"] > 0 or should_eco_clear):
        wb_result = writeback_thermal_vias(
            source_project=args.input,
            output_dir=args.writeback_dir,
            planned_vias=plan["planned_vias"],
            cli_bin=args.cli or os.environ.get("LCEDA_CLI_BIN", "lceda-pro"),
            verify_reopen=not args.no_verify_reopen,
            allow_existing_copy=args.allow_existing_copy,
        )
        bp_after = load_board_physics(args.writeback_dir)
        after = run_coupled_simulation(bp_after, cfg)
        comparison = {
            "vias_added": wb_result["created_count"],
            "T_top_before_c": before.summary["thermal"]["T_top_max_c"],
            "T_top_after_c": after.summary["thermal"]["T_top_max_c"],
            "delta_T_top_c": round(
                after.summary["thermal"]["T_top_max_c"] - before.summary["thermal"]["T_top_max_c"], 2
            ),
            "T_bot_before_c": before.summary["thermal"]["T_bot_max_c"],
            "T_bot_after_c": after.summary["thermal"]["T_bot_max_c"],
            "delta_T_bot_c": round(
                after.summary["thermal"]["T_bot_max_c"] - before.summary["thermal"]["T_bot_max_c"], 2
            ),
        }
    else:
        ev = evaluate_before_after(bp, cfg, plan, before_result=before)
        after = ev["after"]
        comparison = ev["comparison"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "board_physics.json").write_text(
        json.dumps(bp, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "before": before.summary,
                "after": after.summary,
                "plan": plan,
                "comparison": comparison,
                "writeback": wb_result,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    generate_html_report(
        bp,
        before,
        after=after,
        plan=plan,
        writeback_result=wb_result,
        output_path=out_dir / "thermal_emi_report.html",
    )
    (out_dir / "report.md").write_text(
        generate_markdown_report(before, after=after, plan=plan, writeback_result=wb_result),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "source": bp["source_name"],
                "substrate": cfg["substrate"],
                "comparison": comparison,
                "plan_status": plan["status"],
                "planned_vias": plan["planned_count"],
                "writeback": wb_result,
                "artifacts": ["board_physics.json", "summary.json", "thermal_emi_report.html", "report.md"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    cfg = _load_sim_config(args, board_data=bp)
    sweep_res = run_design_sweep(
        bp,
        base_sim_config=cfg,
        target_net=args.net,
        t_threshold_c=args.threshold,
        pitch_mm=args.pitch,
        hole_diameter_mm=args.hole_mm,
        via_diameter_mm=args.via_mm,
        clearance_mm=args.clearance,
        max_vias=args.max_vias,
        force_vias=True,
    )
    md = generate_sweep_markdown(sweep_res)
    artifacts: list[str] = []
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "sweep_summary.json").write_text(
            json.dumps(sweep_res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out / "sweep_report.md").write_text(md, encoding="utf-8")
        generate_sweep_html_report(sweep_res, output_path=out / "sweep_report.html")
        artifacts = ["sweep_summary.json", "sweep_report.md", "sweep_report.html"]
    payload = {**sweep_res, "artifacts": artifacts}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_transient(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    cfg = _load_sim_config(args, board_data=bp)
    tr_res = run_transient_thermal_simulation(
        bp,
        sim_config=cfg,
        duration_s=args.duration_s,
        dt_s=args.dt_s,
        load_mode=args.load_mode,
        pulse_period_s=args.period_s,
        duty_cycle=args.duty,
    )
    artifacts: list[str] = []
    if args.output:
        out = Path(args.output)
        if out.suffix.lower() == ".json":
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(tr_res, indent=2, ensure_ascii=False), encoding="utf-8")
            artifacts = [out.name]
        else:
            out.mkdir(parents=True, exist_ok=True)
            (out / "transient_summary.json").write_text(
                json.dumps(tr_res, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            generate_transient_html_report(tr_res, output_path=out / "transient_report.html")
            artifacts = ["transient_summary.json", "transient_report.html"]
    payload = {**tr_res, "artifacts": artifacts} if artifacts else tr_res
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_mcp(_args: argparse.Namespace) -> int:
    from eprj3_thermo.mcp_server import run_stdio_server

    run_stdio_server()
    return 0


def _add_sim_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=str, default=None, help="Path to sim_config.json")
    p.add_argument("--substrate", choices=["fr4", "aluminum_mcpcb"], default=None)
    p.add_argument("--copper-oz", type=float, default=None)
    p.add_argument("--grid-mm", type=float, default=None)
    p.add_argument("--b-grid-mm", type=float, default=None)
    p.add_argument("--z-mm", type=float, default=None)
    p.add_argument("--t-amb", type=float, default=None)
    p.add_argument(
        "--temp-dependent-cu",
        action="store_true",
        default=False,
        help="Enable bidirectional temperature-dependent copper conductivity coupling",
    )
    p.add_argument(
        "--nonlinear-convection",
        action="store_true",
        default=False,
        help="Enable temperature-dependent natural convection + Stefan-Boltzmann radiation",
    )
    p.add_argument(
        "--emissivity",
        type=float,
        default=None,
        help="Surface hemispherical emissivity in [0, 1] for nonlinear radiation (default: 0.85)",
    )
    p.add_argument(
        "--auto-heat",
        action="store_true",
        default=False,
        help="Heuristically infer 1-2 default heat sources when sim_config has no heat_sources",
    )
    p.add_argument(
        "--auto-heat-w",
        type=float,
        default=1.5,
        help="Total default power (W) used by --auto-heat (default: 1.5)",
    )


def _add_opt_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--net", type=str, default=None, help="Target copper net for thermal vias")
    p.add_argument("--threshold", type=float, default=80.0, help="Hotspot temperature threshold (C)")
    p.add_argument("--pitch", type=float, default=1.2, help="Thermal via pitch (mm)")
    p.add_argument("--hole-mm", type=float, default=0.30, help="Via drill diameter (mm)")
    p.add_argument("--via-mm", type=float, default=0.60, help="Via pad outer diameter (mm)")
    p.add_argument("--clearance", type=float, default=0.25, help="Foreign-net clearance (mm)")
    p.add_argument("--max-vias", type=int, default=36, help="Maximum thermal vias to place")
    p.add_argument("--force", action="store_true", help="Plan vias even if peak T is below threshold")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eprj3-thermo",
        description="2.5D FVM electro-thermal & Biot-Savart near-field solver with thermal via writeback",
    )
    parser.add_argument("--version", action="version", version=f"eprj3-thermo {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_parse = sub.add_parser("parse", help="Parse .eprj3/.epcb2/.epro2 into board_physics.json")
    p_parse.add_argument("input", help="Input .eprj3/.epcb2/.epro2/.json path")
    p_parse.add_argument("-o", "--output", default=None, help="Output board_physics.json path")
    p_parse.set_defaults(func=_cmd_parse)

    p_solve = sub.add_parser("solve", help="Run coupled 2.5D electro-thermal & near-field magnetic solver")
    p_solve.add_argument("input", help="Input .eprj3/.epcb2/.epro2 or board_physics.json")
    _add_sim_flags(p_solve)
    p_solve.add_argument("-o", "--out-dir", default=None, help="Optional output directory for HTML/MD/JSON")
    p_solve.set_defaults(func=_cmd_solve)

    p_opt = sub.add_parser("optimize", help="Plan obstacle-avoiding thermal via array and estimate delta-T")
    p_opt.add_argument("input", help="Input .eprj3/.epcb2/.epro2 or board_physics.json")
    _add_sim_flags(p_opt)
    _add_opt_flags(p_opt)
    p_opt.add_argument("-o", "--output", default=None, help="Output plan JSON path")
    p_opt.set_defaults(func=_cmd_optimize)

    p_wb = sub.add_parser("writeback", help="Write/replace planned vias into an isolated .eprj3 copy via CLI")
    p_wb.add_argument("source", help="Source .eprj3 project path")
    p_wb.add_argument("--plan", required=True, help="Plan JSON file produced by `optimize`")
    p_wb.add_argument("--output-dir", required=True, help="Isolated output copy directory")
    p_wb.add_argument("--cli", default=None, help="CLI binary (default: $LCEDA_CLI_BIN or lceda-pro)")
    p_wb.add_argument("--no-verify-reopen", action="store_true", help="Skip fresh-session reopen check")
    p_wb.add_argument("--allow-existing-copy", action="store_true", help="Allow ECO round-2 update on existing copy")
    p_wb.set_defaults(func=_cmd_writeback)

    p_run = sub.add_parser("run", help="Run full closed loop: parse -> solve -> optimize -> report (+ optional writeback)")
    p_run.add_argument("input", help="Input .eprj3/.epcb2/.epro2 or board_physics.json")
    _add_sim_flags(p_run)
    _add_opt_flags(p_run)
    p_run.add_argument("-o", "--out-dir", default="out", help="Output directory for HTML/MD/JSON artifacts")
    p_run.add_argument("--writeback-dir", default=None, help="Optional isolated copy dir for CLI via writeback")
    p_run.add_argument("--cli", default=None, help="CLI binary (default: $LCEDA_CLI_BIN or lceda-pro)")
    p_run.add_argument("--no-verify-reopen", action="store_true")
    p_run.add_argument("--allow-existing-copy", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_sweep = sub.add_parser(
        "sweep",
        help="Compare 4 classic engineering variants (FR-4 1oz/2oz/thermal vias vs Aluminum MCPCB)",
    )
    p_sweep.add_argument("input", help="Input .eprj3/.epcb2/.epro2 or board_physics.json")
    _add_sim_flags(p_sweep)
    _add_opt_flags(p_sweep)
    p_sweep.add_argument(
        "-o", "--out-dir", default=None, help="Output directory for sweep_summary.json, sweep_report.md & sweep_report.html"
    )
    p_sweep.set_defaults(func=_cmd_sweep)

    p_tr = sub.add_parser(
        "transient",
        help="Run 2.5D implicit Backward-Euler transient thermal response (step or pulsed duty load)",
    )
    p_tr.add_argument("input", help="Input .eprj3/.epcb2/.epro2 or board_physics.json")
    _add_sim_flags(p_tr)
    p_tr.add_argument("--duration-s", type=float, default=120.0, help="Total transient duration (s)")
    p_tr.add_argument("--dt-s", type=float, default=5.0, help="Time step size (s)")
    p_tr.add_argument("--load-mode", choices=["step", "pulse"], default="step", help="Power waveform mode")
    p_tr.add_argument("--period-s", type=float, default=10.0, help="Pulse period (s) when --load-mode pulse")
    p_tr.add_argument("--duty", type=float, default=0.5, help="Pulse duty cycle in (0, 1] when --load-mode pulse")
    p_tr.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output directory (writes transient_summary.json & transient_report.html) or .json file path",
    )
    p_tr.set_defaults(func=_cmd_transient)

    p_mcp = sub.add_parser("mcp", help="Start lightweight stdio MCP server")
    p_mcp.set_defaults(func=_cmd_mcp)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
