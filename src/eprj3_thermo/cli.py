"""Command-line interface for eprj3-thermo.

Subcommands:
  parse      Parse .eprj3/.epcb2/.epro2 into decoupled board_physics.json
  solve      Run 2.5D FVM electro-thermal + Biot-Savart + EMI split-plane solver
  optimize   Plan obstacle-avoiding same-net thermal via array (or safe-skip on MCPCB)
  widen      Plan obstacle-avoiding DC bottleneck trace widening (+ optional Before/After & CLI ECO writeback)
  emi-fix    Plan obstacle-avoiding GND/return-net EMI stitching vias (+ optional Before/After & CLI ECO writeback)
  snapshots  Export offline high-res PNG multiphysics field snapshots + strict JSON highlights for multimodal AI
  writeback  Idempotently write/replace planned vias into an isolated .eprj3 copy via lceda-pro CLI
  run        End-to-end closed loop: parse -> solve -> optimize -> (optional --widen-tracks / --emi-stitching / --dfm-audit / --export-snapshots / writeback) -> report
  sweep      Compare 4 classic engineering variants (FR-4 1oz/2oz/thermal vias vs Aluminum MCPCB)
  transient  Run 2.5D implicit Backward-Euler transient thermal response (step or pulsed duty load)
  mcp        Start lightweight stdio MCP server
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any

from eprj3_thermo import __version__
from eprj3_thermo.dfm import audit_electrical_thermal_dfm
from eprj3_thermo.optimizer import (
    evaluate_before_after,
    evaluate_emi_stitching_before_after,
    evaluate_trace_widening_before_after,
    generate_sweep_markdown,
    plan_emi_stitching_vias,
    plan_thermal_vias,
    plan_trace_widening,
    run_design_sweep,
)
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.report import (
    dumps_strict_json,
    generate_html_report,
    generate_markdown_report,
    generate_sweep_html_report,
    generate_transient_html_report,
    render_multiphysics_snapshots,
)
from eprj3_thermo.solver import (
    CoupledSimulationResult,
    infer_default_heat_sources,
    merge_sim_config,
    run_coupled_simulation,
    run_transient_thermal_simulation,
)
from eprj3_thermo.writeback import (
    EMI_MANIFEST_FILENAME,
    MANIFEST_FILENAME,
    TRACK_MANIFEST_FILENAME,
    writeback_emi_vias,
    writeback_thermal_vias,
    writeback_trace_widening,
)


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
        out.write_text(dumps_strict_json(bp), encoding="utf-8")
    summary = {
        "source_name": bp["source_name"],
        "bbox_mm": bp["board"]["bbox_mm"],
        "copper_layers": [c["name"] for c in bp["copper_layers"]],
        "parse_stats": bp["parse_stats"],
    }
    print(dumps_strict_json(summary))
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    cfg = _load_sim_config(args, board_data=bp)
    res = run_coupled_simulation(bp, cfg)
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(dumps_strict_json(res.summary), encoding="utf-8")
        generate_html_report(bp, res, output_path=out / "thermal_emi_report.html")
        (out / "report.md").write_text(generate_markdown_report(res), encoding="utf-8")
    print(dumps_strict_json(res.summary))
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
        out.write_text(dumps_strict_json(payload), encoding="utf-8")
    print(dumps_strict_json(payload))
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
    print(dumps_strict_json(res))
    return 0


def _pick_primary_power_net(res: CoupledSimulationResult, net_hint: str | None = None) -> dict[str, Any] | None:
    pns = res.summary.get("power_nets") or []
    if net_hint:
        for p in pns:
            if p.get("net") == net_hint and not p.get("is_return_path"):
                return p
    for p in pns:
        if not p.get("is_return_path"):
            return p
    return pns[0] if pns else None


def _pack_stage_metrics(
    res: CoupledSimulationResult,
    *,
    base_res: CoupledSimulationResult | None = None,
    net_hint: str | None = None,
    vias_added: int = 0,
    tracks_widened: int = 0,
) -> dict[str, Any]:
    th = res.summary["thermal"]
    pn = _pick_primary_power_net(res, net_hint)
    t_top = float(th["T_top_max_c"])
    t_bot = float(th["T_bot_max_c"])
    ir_mv = float(pn["ir_drop_mv"]) if pn else None
    j_pk = float(pn["j_peak_amm2"]) if pn else None
    stage: dict[str, Any] = {
        "T_top_max_c": round(t_top, 2),
        "T_bot_max_c": round(t_bot, 2),
        "primary_ir_drop_mv": round(ir_mv, 3) if ir_mv is not None else None,
        "primary_j_peak_amm2": round(j_pk, 2) if j_pk is not None else None,
        "peak_B_uT": res.summary["magnetic_near_field"]["peak_B_uT"],
        "vias_added": int(vias_added),
        "tracks_widened": int(tracks_widened),
    }
    if base_res is not None:
        base_th = base_res.summary["thermal"]
        base_pn = _pick_primary_power_net(base_res, net_hint)
        stage["delta_T_top_c"] = round(t_top - float(base_th["T_top_max_c"]), 2)
        stage["delta_T_bot_c"] = round(t_bot - float(base_th["T_bot_max_c"]), 2)
        if ir_mv is not None and base_pn is not None:
            stage["delta_ir_drop_mv"] = round(ir_mv - float(base_pn["ir_drop_mv"]), 3)
        if j_pk is not None and base_pn is not None:
            stage["delta_j_peak_amm2"] = round(j_pk - float(base_pn["j_peak_amm2"]), 2)
    return stage


def _cmd_widen(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    cfg = _load_sim_config(args, board_data=bp)
    before = run_coupled_simulation(bp, cfg)
    wplan = plan_trace_widening(
        bp,
        before,
        clearance_mm=args.clearance,
        board_edge_margin_mm=args.board_edge_margin,
        max_width_mm=args.max_width,
    )

    should_track_eco = bool(
        args.writeback_dir
        and args.allow_existing_copy
        and (Path(args.writeback_dir) / TRACK_MANIFEST_FILENAME).exists()
    )
    wb_result: dict[str, Any] | None = None
    if args.writeback_dir and (wplan["planned_count"] > 0 or should_track_eco):
        wb_result = writeback_trace_widening(
            source_project=args.input,
            output_dir=args.writeback_dir,
            planned_tracks=wplan["planned_tracks"],
            cli_bin=args.cli or os.environ.get("LCEDA_CLI_BIN", "lceda-pro"),
            allow_existing_copy=args.allow_existing_copy,
        )

    comparison: dict[str, Any] | None = None
    if args.eval_before_after:
        if wb_result is not None and wb_result.get("status") in ("written", "restored_empty"):
            bp_after = load_board_physics(args.writeback_dir)
            after = run_coupled_simulation(bp_after, cfg)
            net_hint = wplan["planned_tracks"][0]["net"] if wplan["planned_tracks"] else None
            pn_b = _pick_primary_power_net(before, net_hint)
            pn_a = _pick_primary_power_net(after, net_hint)
            ir_b = float(pn_b["ir_drop_mv"]) if pn_b else 0.0
            ir_a = float(pn_a["ir_drop_mv"]) if pn_a else 0.0
            j_b = float(pn_b["j_peak_amm2"]) if pn_b else 0.0
            j_a = float(pn_a["j_peak_amm2"]) if pn_a else 0.0
            t_top_b = float(before.summary["thermal"]["T_top_max_c"])
            t_top_a = float(after.summary["thermal"]["T_top_max_c"])
            t_bot_b = float(before.summary["thermal"]["T_bot_max_c"])
            t_bot_a = float(after.summary["thermal"]["T_bot_max_c"])
            comparison = {
                "tracks_widened": int(wb_result.get("modified_count", 0)),
                "ir_drop_before_mv": round(ir_b, 3),
                "ir_drop_after_mv": round(ir_a, 3),
                "delta_ir_drop_mv": round(ir_a - ir_b, 3),
                "j_peak_before_amm2": round(j_b, 2),
                "j_peak_after_amm2": round(j_a, 2),
                "delta_j_peak_amm2": round(j_a - j_b, 2),
                "T_top_before_c": round(t_top_b, 2),
                "T_top_after_c": round(t_top_a, 2),
                "delta_T_top_c": round(t_top_a - t_top_b, 2),
                "T_bot_before_c": round(t_bot_b, 2),
                "T_bot_after_c": round(t_bot_a, 2),
                "delta_T_bot_c": round(t_bot_a - t_bot_b, 2),
            }
        else:
            ev = evaluate_trace_widening_before_after(bp, cfg, wplan, before_result=before)
            comparison = ev["comparison"]

    payload = {
        "source": bp["source_name"],
        "plan": wplan,
        "comparison": comparison,
        "writeback": wb_result,
    }
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(dumps_strict_json(payload), encoding="utf-8")
    print(dumps_strict_json(payload))
    return 0


def _compare_emi_results(
    before: CoupledSimulationResult,
    after: CoupledSimulationResult,
    emi_vias_added: int,
) -> dict[str, Any]:
    from eprj3_thermo.optimizer import _sample_bmag_at_crossings

    crossings = (before.summary.get("emi_split_plane") or {}).get("crossings") or []
    b_before = float(before.summary["magnetic_near_field"]["peak_B_uT"])
    b_after = float(after.summary["magnetic_near_field"]["peak_B_uT"])
    b_red_pct = round(((b_before - b_after) / b_before) * 100.0, 2) if b_before > 1e-9 else 0.0
    sb_before = _sample_bmag_at_crossings(before, crossings)
    sb_after = _sample_bmag_at_crossings(after, crossings)
    sb_delta = round(sb_after - sb_before, 3) if (sb_before is not None and sb_after is not None) else None
    sb_red = (
        round(((sb_before - sb_after) / sb_before) * 100.0, 2)
        if (sb_before is not None and sb_after is not None and sb_before > 1e-9)
        else (0.0 if sb_before is not None else None)
    )
    t_top_b = float(before.summary["thermal"]["T_top_max_c"])
    t_top_a = float(after.summary["thermal"]["T_top_max_c"])
    t_bot_b = float(before.summary["thermal"]["T_bot_max_c"])
    t_bot_a = float(after.summary["thermal"]["T_bot_max_c"])
    pns_b = before.summary.get("power_nets") or []
    pns_a = after.summary.get("power_nets") or []
    prim_b = next((p for p in pns_b if not p.get("is_return_path")), pns_b[0] if pns_b else None)
    prim_a = next((p for p in pns_a if not p.get("is_return_path")), pns_a[0] if pns_a else None)
    ret_b = next((p for p in pns_b if p.get("is_return_path")), None)
    ret_a = next((p for p in pns_a if p.get("is_return_path")), None)
    ir_pb = float(prim_b["ir_drop_mv"]) if prim_b else None
    ir_pa = float(prim_a["ir_drop_mv"]) if prim_a else None
    ir_rb = float(ret_b["ir_drop_mv"]) if ret_b else None
    ir_ra = float(ret_a["ir_drop_mv"]) if ret_a else None
    return {
        "emi_vias_added": int(emi_vias_added),
        "peak_B_before_uT": round(b_before, 3),
        "peak_B_after_uT": round(b_after, 3),
        "delta_peak_B_uT": round(b_after - b_before, 3),
        "peak_B_reduction_pct": b_red_pct,
        "split_crossings_B_before_uT": sb_before,
        "split_crossings_B_after_uT": sb_after,
        "delta_split_B_uT": sb_delta,
        "split_B_reduction_pct": sb_red,
        "T_top_before_c": round(t_top_b, 2),
        "T_top_after_c": round(t_top_a, 2),
        "delta_T_top_c": round(t_top_a - t_top_b, 2),
        "T_bot_before_c": round(t_bot_b, 2),
        "T_bot_after_c": round(t_bot_a, 2),
        "delta_T_bot_c": round(t_bot_a - t_bot_b, 2),
        "primary_ir_drop_before_mv": round(ir_pb, 3) if ir_pb is not None else None,
        "primary_ir_drop_after_mv": round(ir_pa, 3) if ir_pa is not None else None,
        "delta_primary_ir_drop_mv": round(ir_pa - ir_pb, 3) if (ir_pb is not None and ir_pa is not None) else None,
        "return_ir_drop_before_mv": round(ir_rb, 3) if ir_rb is not None else None,
        "return_ir_drop_after_mv": round(ir_ra, 3) if ir_ra is not None else None,
        "delta_return_ir_drop_mv": round(ir_ra - ir_rb, 3) if (ir_rb is not None and ir_ra is not None) else None,
    }


def _cmd_emi_fix(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    cfg = _load_sim_config(args, board_data=bp)
    before = run_coupled_simulation(bp, cfg)
    emi_plan = plan_emi_stitching_vias(
        bp,
        before,
        return_net=args.return_net,
        b_threshold_ratio=args.b_threshold_ratio,
        pitch_mm=args.pitch,
        hole_diameter_mm=args.hole_mm,
        via_diameter_mm=args.via_mm,
        clearance_mm=args.clearance,
        board_edge_margin_mm=args.board_edge_margin,
        max_vias=args.max_vias,
    )

    should_emi_eco = bool(
        args.writeback_dir
        and args.allow_existing_copy
        and (Path(args.writeback_dir) / EMI_MANIFEST_FILENAME).exists()
    )
    wb_result: dict[str, Any] | None = None
    if args.writeback_dir and (emi_plan["planned_count"] > 0 or should_emi_eco):
        wb_result = writeback_emi_vias(
            source_project=args.input,
            output_dir=args.writeback_dir,
            planned_vias=emi_plan["planned_vias"],
            cli_bin=args.cli or os.environ.get("LCEDA_CLI_BIN", "lceda-pro"),
            verify_reopen=not args.no_verify_reopen,
            allow_existing_copy=args.allow_existing_copy,
        )

    comparison: dict[str, Any] | None = None
    if args.eval_before_after:
        if wb_result is not None and wb_result.get("status") in ("written", "cleared_empty"):
            bp_after = load_board_physics(args.writeback_dir)
            after = run_coupled_simulation(bp_after, cfg)
            comparison = _compare_emi_results(before, after, int(wb_result.get("created_count", 0)))
        else:
            ev = evaluate_emi_stitching_before_after(bp, cfg, emi_plan, before_result=before)
            comparison = ev["comparison"]

    payload = {
        "source": bp["source_name"],
        "plan": emi_plan,
        "comparison": comparison,
        "writeback": wb_result,
    }
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(dumps_strict_json(payload), encoding="utf-8")
    print(dumps_strict_json(payload))
    return 0


def _cmd_snapshots(args: argparse.Namespace) -> int:
    bp = load_board_physics(args.input)
    cfg = _load_sim_config(args, board_data=bp)
    res = run_coupled_simulation(bp, cfg)
    manifest = render_multiphysics_snapshots(bp, res, args.out_dir, dpi=args.dpi)
    print(dumps_strict_json(manifest))
    return 0


def _parse_net_voltages_arg(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    s = raw.strip()
    if s.startswith("{"):
        data = json.loads(s)
    else:
        data = json.loads(Path(s).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("--net-voltages-json must decode to a JSON object mapping net names to voltages")
    return {str(k): float(v) for k, v in data.items()}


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
    bp_after_vias = bp
    if args.writeback_dir and (plan["planned_count"] > 0 or should_eco_clear):
        wb_result = writeback_thermal_vias(
            source_project=args.input,
            output_dir=args.writeback_dir,
            planned_vias=plan["planned_vias"],
            cli_bin=args.cli or os.environ.get("LCEDA_CLI_BIN", "lceda-pro"),
            verify_reopen=not args.no_verify_reopen,
            allow_existing_copy=args.allow_existing_copy,
        )
        bp_after_vias = load_board_physics(args.writeback_dir)
        after_vias = run_coupled_simulation(bp_after_vias, cfg)
        vias_added = int(wb_result["created_count"])
    else:
        ev = evaluate_before_after(bp, cfg, plan, before_result=before)
        after_vias = ev["after"]
        vias_added = int(ev["comparison"]["vias_added"])

    after = after_vias
    bp_final = bp_after_vias
    if wb_result is None and plan.get("planned_vias"):
        bp_final = copy.deepcopy(bp)
        bp_final["vias"] = list(bp_final.get("vias") or []) + list(plan["planned_vias"])
    joint_eco: dict[str, Any] | None = None
    if getattr(args, "widen_tracks", False):
        bp_for_widen = bp_final
        widening_plan = plan_trace_widening(
            bp_for_widen,
            after_vias,
            clearance_mm=args.clearance,
            board_edge_margin_mm=args.widen_board_edge_margin,
            max_width_mm=args.widen_max_width,
        )
        wb_tracks_result: dict[str, Any] | None = None
        tracks_widened = 0
        if args.writeback_dir:
            copy_already_managed = wb_result is not None or (
                args.allow_existing_copy and (Path(args.writeback_dir) / TRACK_MANIFEST_FILENAME).exists()
            )
            should_track_eco = bool(
                args.allow_existing_copy and (Path(args.writeback_dir) / TRACK_MANIFEST_FILENAME).exists()
            )
            if widening_plan["planned_count"] > 0 or should_track_eco:
                wb_tracks_result = writeback_trace_widening(
                    source_project=args.input,
                    output_dir=args.writeback_dir,
                    planned_tracks=widening_plan["planned_tracks"],
                    cli_bin=args.cli or os.environ.get("LCEDA_CLI_BIN", "lceda-pro"),
                    allow_existing_copy=bool(args.allow_existing_copy or copy_already_managed),
                )
                tracks_widened = int(wb_tracks_result.get("modified_count", 0))
                bp_after_joint = load_board_physics(args.writeback_dir)
                bp_final = bp_after_joint
                after = run_coupled_simulation(bp_after_joint, cfg)
        elif widening_plan["planned_count"] > 0:
            bp_joint = copy.deepcopy(bp)
            width_map = {
                str(pt["track_id"]): float(pt["target_width_mm"])
                for pt in widening_plan["planned_tracks"]
            }
            for trk in bp_joint.get("tracks", []):
                tid = str(trk.get("id", ""))
                if tid in width_map:
                    trk["width_mm"] = width_map[tid]
            after = run_coupled_simulation(bp_joint, cfg, extra_vias=plan["planned_vias"])
            bp_final = copy.deepcopy(bp_joint)
            if plan.get("planned_vias"):
                bp_final["vias"] = list(bp_final.get("vias") or []) + list(plan["planned_vias"])
            tracks_widened = len(widening_plan["planned_tracks"])

        net_hint = (
            widening_plan["planned_tracks"][0]["net"]
            if widening_plan.get("planned_tracks")
            else None
        )
        joint_eco = {
            "enabled": True,
            "widening_plan": widening_plan,
            "writeback_tracks": wb_tracks_result,
            "stages": {
                "before": _pack_stage_metrics(before, net_hint=net_hint, vias_added=0, tracks_widened=0),
                "vias_only": _pack_stage_metrics(
                    after_vias,
                    base_res=before,
                    net_hint=net_hint,
                    vias_added=vias_added,
                    tracks_widened=0,
                ),
                "vias_and_widening": _pack_stage_metrics(
                    after,
                    base_res=before,
                    net_hint=net_hint,
                    vias_added=vias_added,
                    tracks_widened=tracks_widened,
                ),
            },
        }

    emi_stitching: dict[str, Any] | None = None
    emi_planned_vias: list[dict[str, Any]] | None = None
    if getattr(args, "emi_stitching", False):
        pre_emi_res = after
        emi_plan = plan_emi_stitching_vias(
            bp_final,
            pre_emi_res,
            return_net=getattr(args, "emi_return_net", None),
            pitch_mm=float(getattr(args, "emi_pitch", 1.5)),
            hole_diameter_mm=args.hole_mm,
            via_diameter_mm=args.via_mm,
            clearance_mm=args.clearance,
            board_edge_margin_mm=float(getattr(args, "emi_board_edge_margin", 0.5)),
            max_vias=int(getattr(args, "emi_max_vias", 32)),
        )
        emi_planned_vias = emi_plan.get("planned_vias") or []
        wb_emi_result: dict[str, Any] | None = None
        if args.writeback_dir:
            wb_tracks_ran = bool(joint_eco and joint_eco.get("writeback_tracks") is not None)
            copy_already_managed = wb_result is not None or wb_tracks_ran or (
                args.allow_existing_copy and (Path(args.writeback_dir) / EMI_MANIFEST_FILENAME).exists()
            )
            should_emi_eco = bool(
                args.allow_existing_copy and (Path(args.writeback_dir) / EMI_MANIFEST_FILENAME).exists()
            )
            if emi_plan["planned_count"] > 0 or should_emi_eco:
                wb_emi_result = writeback_emi_vias(
                    source_project=args.input,
                    output_dir=args.writeback_dir,
                    planned_vias=emi_plan["planned_vias"],
                    cli_bin=args.cli or os.environ.get("LCEDA_CLI_BIN", "lceda-pro"),
                    verify_reopen=not args.no_verify_reopen,
                    allow_existing_copy=bool(args.allow_existing_copy or copy_already_managed),
                )
                bp_final = load_board_physics(args.writeback_dir)
                after = run_coupled_simulation(bp_final, cfg)
                emi_comp = _compare_emi_results(
                    pre_emi_res, after, int(wb_emi_result.get("created_count", 0))
                )
            else:
                emi_comp = _compare_emi_results(pre_emi_res, after, 0)
        elif emi_plan["planned_count"] > 0:
            ev_emi = evaluate_emi_stitching_before_after(
                bp_final, cfg, emi_plan, before_result=pre_emi_res
            )
            after = ev_emi["after"]
            emi_comp = ev_emi["comparison"]
            bp_final = copy.deepcopy(bp_final)
            bp_final["vias"] = list(bp_final.get("vias") or []) + list(emi_plan["planned_vias"])
        else:
            emi_comp = _compare_emi_results(pre_emi_res, after, 0)

        emi_stitching = {
            "enabled": True,
            "plan": emi_plan,
            "comparison": emi_comp,
            "writeback_emi": wb_emi_result,
        }

    comparison = {
        "vias_added": vias_added,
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

    dfm_audit: dict[str, Any] | None = None
    if getattr(args, "dfm_audit", False):
        net_voltages = _parse_net_voltages_arg(getattr(args, "net_voltages_json", None))
        dfm_audit = audit_electrical_thermal_dfm(
            bp_final,
            after,
            max_temp_c=args.dfm_max_temp,
            min_clearance_mm=args.dfm_min_clearance,
            min_edge_margin_mm=args.dfm_min_edge_margin,
            net_voltages=net_voltages,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = ["board_physics.json", "summary.json", "thermal_emi_report.html", "report.md"]

    snapshots_manifest: dict[str, Any] | None = None
    if getattr(args, "export_snapshots", False):
        snap_dir = out_dir / "snapshots"
        snapshots_manifest = render_multiphysics_snapshots(
            bp,
            before,
            snap_dir,
            after_result=after if after is not before else None,
            planned_vias=plan.get("planned_vias") or None,
            emi_vias=emi_planned_vias or None,
            dpi=int(getattr(args, "snapshots_dpi", 160)),
        )
        artifacts.extend(f"snapshots/{im['filename']}" for im in snapshots_manifest["images"])
        artifacts.append("snapshots/snapshots_manifest.json")

    summary_payload: dict[str, Any] = {
        "before": before.summary,
        "after": after.summary,
        "plan": plan,
        "comparison": comparison,
        "writeback": wb_result,
    }
    if joint_eco is not None:
        summary_payload["joint_eco"] = joint_eco
    if emi_stitching is not None:
        summary_payload["emi_stitching"] = emi_stitching
    if dfm_audit is not None:
        summary_payload["dfm_audit"] = dfm_audit
    if snapshots_manifest is not None:
        summary_payload["snapshots"] = snapshots_manifest

    (out_dir / "board_physics.json").write_text(dumps_strict_json(bp), encoding="utf-8")
    (out_dir / "summary.json").write_text(dumps_strict_json(summary_payload), encoding="utf-8")
    generate_html_report(
        bp,
        before,
        after=after,
        plan=plan,
        writeback_result=wb_result,
        output_path=out_dir / "thermal_emi_report.html",
        joint_eco=joint_eco,
        dfm_audit=dfm_audit,
        emi_stitching=emi_stitching,
    )
    (out_dir / "report.md").write_text(
        generate_markdown_report(
            before,
            after=after,
            plan=plan,
            writeback_result=wb_result,
            joint_eco=joint_eco,
            dfm_audit=dfm_audit,
            emi_stitching=emi_stitching,
        ),
        encoding="utf-8",
    )

    stdout_payload: dict[str, Any] = {
        "source": bp["source_name"],
        "substrate": cfg["substrate"],
        "comparison": comparison,
        "plan_status": plan["status"],
        "planned_vias": plan["planned_count"],
        "writeback": wb_result,
        "artifacts": artifacts,
    }
    if joint_eco is not None:
        stdout_payload["joint_eco"] = joint_eco
    if emi_stitching is not None:
        stdout_payload["emi_stitching"] = emi_stitching
    if dfm_audit is not None:
        stdout_payload["dfm_audit"] = dfm_audit
    if snapshots_manifest is not None:
        stdout_payload["snapshots"] = snapshots_manifest
    print(dumps_strict_json(stdout_payload))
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
        (out / "sweep_summary.json").write_text(dumps_strict_json(sweep_res), encoding="utf-8")
        (out / "sweep_report.md").write_text(md, encoding="utf-8")
        generate_sweep_html_report(sweep_res, output_path=out / "sweep_report.html")
        artifacts = ["sweep_summary.json", "sweep_report.md", "sweep_report.html"]
    payload = {**sweep_res, "artifacts": artifacts}
    print(dumps_strict_json(payload))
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
            out.write_text(dumps_strict_json(tr_res), encoding="utf-8")
            artifacts = [out.name]
        else:
            out.mkdir(parents=True, exist_ok=True)
            (out / "transient_summary.json").write_text(dumps_strict_json(tr_res), encoding="utf-8")
            generate_transient_html_report(tr_res, output_path=out / "transient_report.html")
            artifacts = ["transient_summary.json", "transient_report.html"]
    payload = {**tr_res, "artifacts": artifacts} if artifacts else tr_res
    print(dumps_strict_json(payload))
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

    p_widen = sub.add_parser(
        "widen",
        help="Plan obstacle-avoiding DC bottleneck trace widening (+ optional Before/After & CLI ECO writeback)",
    )
    p_widen.add_argument("input", help="Input .eprj3/.epcb2/.epro2 or board_physics.json")
    _add_sim_flags(p_widen)
    p_widen.add_argument("--clearance", type=float, default=0.25, help="Same-layer foreign-net clearance (mm)")
    p_widen.add_argument(
        "--board-edge-margin",
        type=float,
        default=0.5,
        help="Minimum clearance to board outline and internal cutouts (mm)",
    )
    p_widen.add_argument("--max-width", type=float, default=6.0, help="Maximum allowed widened track width (mm)")
    p_widen.add_argument(
        "--eval-before-after",
        action="store_true",
        default=False,
        help="Re-run coupled simulation to quantify Before vs After IR-Drop, J_peak, and temperature delta",
    )
    p_widen.add_argument("-o", "--output", default=None, help="Optional output JSON path for plan and comparison")
    p_widen.add_argument("--writeback-dir", default=None, help="Optional isolated copy dir for CLI track writeback")
    p_widen.add_argument("--cli", default=None, help="CLI binary (default: $LCEDA_CLI_BIN or lceda-pro)")
    p_widen.add_argument(
        "--allow-existing-copy",
        action="store_true",
        default=False,
        help="Allow ECO round-2+ update/rollback in an existing managed copy directory",
    )
    p_widen.set_defaults(func=_cmd_widen)

    p_emi = sub.add_parser(
        "emi-fix",
        help="Plan obstacle-avoiding GND/return-net EMI stitching vias (+ optional Before/After & CLI ECO writeback)",
    )
    p_emi.add_argument("input", help="Input .eprj3/.epcb2/.epro2 or board_physics.json")
    _add_sim_flags(p_emi)
    p_emi.add_argument("--return-net", type=str, default=None, help="Return/GND net for stitching vias (auto-detected if omitted)")
    p_emi.add_argument("--b-threshold-ratio", type=float, default=0.5, help="Magnetic hot-loop threshold ratio in (0, 1] (default: 0.5)")
    p_emi.add_argument("--pitch", type=float, default=1.5, help="EMI stitching via pitch (mm, default: 1.5)")
    p_emi.add_argument("--hole-mm", type=float, default=0.30, help="Via drill diameter (mm, default: 0.30)")
    p_emi.add_argument("--via-mm", type=float, default=0.60, help="Via pad outer diameter (mm, default: 0.60)")
    p_emi.add_argument("--clearance", type=float, default=0.25, help="All-layer foreign-net clearance (mm, default: 0.25)")
    p_emi.add_argument("--board-edge-margin", type=float, default=0.5, help="Board/cutout edge margin (mm, default: 0.5)")
    p_emi.add_argument("--max-vias", type=int, default=32, help="Maximum EMI stitching vias (default: 32)")
    p_emi.add_argument(
        "--eval-before-after",
        action="store_true",
        default=False,
        help="Re-run coupled solver to quantify Before vs After |B|_max, split-gap |B|, T, and IR-Drop deltas",
    )
    p_emi.add_argument("-o", "--output", default=None, help="Optional output JSON path for EMI plan and comparison")
    p_emi.add_argument("--writeback-dir", default=None, help="Optional isolated copy dir for CLI EMI via writeback")
    p_emi.add_argument("--cli", default=None, help="CLI binary (default: $LCEDA_CLI_BIN or lceda-pro)")
    p_emi.add_argument("--no-verify-reopen", action="store_true", help="Skip fresh-session reopen check")
    p_emi.add_argument(
        "--allow-existing-copy",
        action="store_true",
        default=False,
        help="Allow ECO round-2+ update/clear in an existing managed copy directory",
    )
    p_emi.set_defaults(func=_cmd_emi_fix)

    p_snap = sub.add_parser(
        "snapshots",
        help="Export offline high-res PNG multiphysics field snapshots + strict JSON highlights for multimodal AI",
    )
    p_snap.add_argument("input", help="Input .eprj3/.epcb2/.epro2 or board_physics.json")
    _add_sim_flags(p_snap)
    p_snap.add_argument("-o", "--out-dir", default="out_snapshots", help="Output directory for PNG snapshots & manifest")
    p_snap.add_argument("--dpi", type=int, default=160, help="Output PNG resolution in DPI (default: 160)")
    p_snap.set_defaults(func=_cmd_snapshots)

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
    p_run.add_argument(
        "--widen-tracks",
        action="store_true",
        default=False,
        help="Enable joint ECO closed loop: plan obstacle-avoiding trace widening after thermal vias",
    )
    p_run.add_argument(
        "--widen-board-edge-margin",
        type=float,
        default=0.5,
        help="Board/cutout edge margin (mm) used by --widen-tracks (default: 0.5)",
    )
    p_run.add_argument(
        "--widen-max-width",
        type=float,
        default=6.0,
        help="Maximum track width (mm) used by --widen-tracks (default: 6.0)",
    )
    p_run.add_argument(
        "--emi-stitching",
        action="store_true",
        default=False,
        help="Enable 3-field ECO loop: plan obstacle-avoiding GND/return-net EMI stitching vias after thermal/track ECO",
    )
    p_run.add_argument("--emi-return-net", type=str, default=None, help="Return/GND net for --emi-stitching")
    p_run.add_argument("--emi-pitch", type=float, default=1.5, help="EMI stitching via pitch (mm, default: 1.5)")
    p_run.add_argument("--emi-max-vias", type=int, default=32, help="Max EMI stitching vias (default: 32)")
    p_run.add_argument(
        "--emi-board-edge-margin",
        type=float,
        default=0.5,
        help="Board/cutout edge margin (mm) used by --emi-stitching (default: 0.5)",
    )
    p_run.add_argument(
        "--export-snapshots",
        action="store_true",
        default=False,
        help="Export offline high-res PNG physical field snapshots + before/after delta under <out-dir>/snapshots",
    )
    p_run.add_argument("--snapshots-dpi", type=int, default=160, help="PNG snapshot DPI for --export-snapshots (default: 160)")
    p_run.add_argument(
        "--dfm-audit",
        action="store_true",
        default=False,
        help="Enable opt-in IPC-2152 / IPC-2221B electrical-thermal & drill DFM compliance audit",
    )
    p_run.add_argument(
        "--dfm-max-temp",
        type=float,
        default=105.0,
        help="Maximum allowed board/hotspot temperature (C) for --dfm-audit (default: 105.0)",
    )
    p_run.add_argument(
        "--dfm-min-clearance",
        type=float,
        default=0.20,
        help="Baseline minimum foreign-net clearance (mm) for --dfm-audit (default: 0.20)",
    )
    p_run.add_argument(
        "--dfm-min-edge-margin",
        type=float,
        default=0.50,
        help="Minimum track-to-board/cutout edge clearance (mm) for --dfm-audit (default: 0.50)",
    )
    p_run.add_argument(
        "--net-voltages-json",
        type=str,
        default=None,
        help="Optional JSON file path or inline JSON object mapping net names to voltages (V) for IPC-2221B",
    )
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
