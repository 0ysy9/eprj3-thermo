"""Lightweight stdio MCP Server for eprj3-thermo (compatible with mcp 1.x and 2.x).

Exposes 10 deterministic tools:
  1. parse_board_physics
  2. solve_electro_thermal_emi
  3. plan_and_writeback_vias
  4. get_default_sim_config
  5. run_design_sweep
  6. run_transient_thermal
  7. plan_trace_widening
  8. writeback_trace_widening
  9. plan_and_writeback_emi_vias
  10. render_multiphysics_snapshots
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eprj3_thermo.optimizer import (
    evaluate_before_after,
    evaluate_emi_stitching_before_after,
    evaluate_trace_widening_before_after,
    generate_sweep_markdown,
    plan_emi_stitching_vias,
    plan_thermal_vias,
)
from eprj3_thermo.optimizer import plan_trace_widening as _plan_trace_widening
from eprj3_thermo.optimizer import run_design_sweep as _run_design_sweep
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.report import (
    dumps_strict_json,
    generate_html_report,
    generate_markdown_report,
    generate_sweep_html_report,
    generate_transient_html_report,
)
from eprj3_thermo.report import (
    render_multiphysics_snapshots as _render_multiphysics_snapshots,
)
from eprj3_thermo.solver import get_default_sim_config as _default_sim_config
from eprj3_thermo.solver import (
    infer_default_heat_sources,
    run_coupled_simulation,
    run_transient_thermal_simulation,
)
from eprj3_thermo.writeback import (
    EMI_MANIFEST_FILENAME,
    MANIFEST_FILENAME,
    writeback_emi_vias,
    writeback_thermal_vias,
)
from eprj3_thermo.writeback import writeback_trace_widening as _writeback_trace_widening

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass  # mcp >= 2.0
    _MCP_MAJOR = 2
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass  # mcp 1.x
    _MCP_MAJOR = 1


def _apply_coupling_overrides(
    sim_config: dict[str, Any] | None,
    temp_dependent_cu: bool = False,
    cu_alpha_per_k: float = 0.00393,
    nonlinear_convection: bool = False,
    emissivity: float = 0.85,
    auto_heat: bool = False,
    board_data: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Merge optional MCP physics & heuristic overrides onto sim_config without clobbering explicit user keys."""
    alpha_customized = abs(float(cu_alpha_per_k) - 0.00393) >= 1e-12
    eps_customized = abs(float(emissivity) - 0.85) >= 1e-12
    if (
        sim_config is None
        and not temp_dependent_cu
        and not alpha_customized
        and not nonlinear_convection
        and not eps_customized
        and not auto_heat
    ):
        return None
    merged = dict(sim_config) if sim_config else {}
    if temp_dependent_cu:
        merged["temp_dependent_cu"] = True
    elif "temp_dependent_cu" not in merged:
        merged["temp_dependent_cu"] = False
    if alpha_customized or "cu_alpha_per_k" not in merged:
        merged["cu_alpha_per_k"] = float(cu_alpha_per_k)
    if nonlinear_convection:
        merged["nonlinear_convection"] = True
    elif "nonlinear_convection" not in merged:
        merged["nonlinear_convection"] = False
    if eps_customized or "emissivity" not in merged:
        merged["emissivity"] = float(emissivity)
    if auto_heat and board_data is not None and not merged.get("heat_sources"):
        merged["heat_sources"] = infer_default_heat_sources(board_data)
    return merged


def create_mcp_server() -> Any:
    """Create and configure the eprj3-thermo MCP server instance."""
    mcp = _MCPServerClass("eprj3-thermo")

    @mcp.tool()
    def get_default_sim_config() -> dict[str, Any]:
        """Return default 2.5D electro-thermal and Biot-Savart simulation parameters & assumptions."""
        return _default_sim_config()

    @mcp.tool()
    def parse_board_physics(input_path: str, output_json: str | None = None) -> dict[str, Any]:
        """Parse an EasyEDA Pro (.eprj3/.epcb2/.epro2) project into the decoupled board_physics contract."""
        bp = load_board_physics(input_path)
        if output_json:
            out = Path(output_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(dumps_strict_json(bp), encoding="utf-8")
        return {
            "schema_version": bp.get("schema_version"),
            "source_name": bp.get("source_name"),
            "bbox_mm": bp["board"]["bbox_mm"],
            "copper_layers": bp["copper_layers"],
            "nets": bp["nets"],
            "parse_stats": bp.get("parse_stats", {}),
            "saved_json": bool(output_json),
        }

    @mcp.tool()
    def solve_electro_thermal_emi(
        input_path: str,
        sim_config: dict[str, Any] | None = None,
        output_dir: str | None = None,
        temp_dependent_cu: bool = False,
        cu_alpha_per_k: float = 0.00393,
        nonlinear_convection: bool = False,
        emissivity: float = 0.85,
        auto_heat: bool = False,
    ) -> dict[str, Any]:
        """Run coupled 2.5D FVM DC IR-Drop, steady-state thermal, Biot-Savart near-field, and EMI split-plane check.

        Args:
            input_path: Path to an EasyEDA Pro project (.eprj3/.epcb2/.epro2) or board_physics.json.
            sim_config: Optional simulation configuration dict (merged onto default parameters).
            output_dir: Optional output directory to save summary.json, thermal_emi_report.html, and report.md.
            temp_dependent_cu: Enable optional bidirectional electro-thermal sigma(T) iterations.
            cu_alpha_per_k: Copper temperature coefficient of resistance at 20 C (1/K, default 0.00393).
            nonlinear_convection: Enable temperature-dependent natural convection + Stefan-Boltzmann radiation.
            emissivity: Surface hemispherical emissivity in [0, 1] when nonlinear_convection is enabled (default 0.85).
            auto_heat: Heuristically infer 1-2 default heat sources when sim_config has no heat_sources.
        """
        bp = load_board_physics(input_path)
        eff_cfg = _apply_coupling_overrides(
            sim_config,
            temp_dependent_cu=temp_dependent_cu,
            cu_alpha_per_k=cu_alpha_per_k,
            nonlinear_convection=nonlinear_convection,
            emissivity=emissivity,
            auto_heat=auto_heat,
            board_data=bp,
        )
        res = run_coupled_simulation(bp, eff_cfg)
        artifacts: list[str] = []
        if output_dir:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "summary.json").write_text(dumps_strict_json(res.summary), encoding="utf-8")
            generate_html_report(bp, res, output_path=out / "thermal_emi_report.html")
            (out / "report.md").write_text(generate_markdown_report(res), encoding="utf-8")
            artifacts = ["summary.json", "thermal_emi_report.html", "report.md"]
        return {"summary": res.summary, "artifacts": artifacts}

    @mcp.tool()
    def plan_and_writeback_vias(
        input_path: str,
        sim_config: dict[str, Any] | None = None,
        target_net: str | None = None,
        t_threshold_c: float = 80.0,
        pitch_mm: float = 1.2,
        hole_diameter_mm: float = 0.30,
        via_diameter_mm: float = 0.60,
        clearance_mm: float = 0.25,
        max_vias: int = 36,
        force: bool = False,
        execute_writeback: bool = False,
        output_copy_dir: str | None = None,
        cli_bin: str | None = None,
        verify_reopen: bool = True,
        allow_existing_copy: bool = False,
        report_dir: str | None = None,
        temp_dependent_cu: bool = False,
        cu_alpha_per_k: float = 0.00393,
    ) -> dict[str, Any]:
        """Plan obstacle-avoiding thermal vias, optionally write back via lceda-pro CLI, and evaluate Before vs After delta-T.

        Args:
            input_path: Path to an EasyEDA Pro project (.eprj3/.epcb2/.epro2) or board_physics.json.
            sim_config: Optional simulation configuration dict (merged onto default parameters).
            target_net: Copper net for thermal via stitching (auto-detected from top hotspot if omitted).
            t_threshold_c: Over-temperature threshold (deg C) for planning thermal vias.
            pitch_mm: Center-to-center thermal via lattice pitch (mm).
            hole_diameter_mm: Thermal via drill diameter (mm, default 0.30).
            via_diameter_mm: Thermal via pad outer diameter (mm, default 0.60).
            clearance_mm: Minimum clearance to all-layer foreign copper, keepouts, and slots (mm).
            max_vias: Maximum number of planned thermal vias.
            force: Plan vias around top-20% hotspot even when peak temperature is below t_threshold_c.
            execute_writeback: If True, execute idempotent lceda-pro CLI writeback on an isolated copy.
            output_copy_dir: Isolated output copy directory (required when execute_writeback=True).
            cli_bin: Optional path to lceda-pro CLI binary.
            verify_reopen: Re-open written copy in a fresh CLI session to verify persisted vias.
            allow_existing_copy: Allow ECO update in an existing managed copy directory with manifest.
            report_dir: Optional directory to save thermal_emi_report.html and report.md.
            temp_dependent_cu: Enable optional bidirectional electro-thermal sigma(T) iterations.
            cu_alpha_per_k: Copper temperature coefficient of resistance at 20 C (1/K, default 0.00393).
        """
        bp = load_board_physics(input_path)
        eff_cfg = _apply_coupling_overrides(sim_config, temp_dependent_cu, cu_alpha_per_k)
        before = run_coupled_simulation(bp, eff_cfg)
        plan = plan_thermal_vias(
            bp,
            before,
            target_net=target_net,
            t_threshold_c=t_threshold_c,
            pitch_mm=pitch_mm,
            hole_diameter_mm=hole_diameter_mm,
            via_diameter_mm=via_diameter_mm,
            clearance_mm=clearance_mm,
            max_vias=max_vias,
            force=force,
        )

        should_eco_clear = bool(
            execute_writeback
            and output_copy_dir
            and allow_existing_copy
            and (Path(output_copy_dir) / MANIFEST_FILENAME).exists()
        )
        wb_result: dict[str, Any] | None = None
        if execute_writeback and (plan["planned_count"] > 0 or should_eco_clear):
            if not output_copy_dir:
                raise ValueError("output_copy_dir is required when execute_writeback=True")
            wb_result = writeback_thermal_vias(
                source_project=input_path,
                output_dir=output_copy_dir,
                planned_vias=plan["planned_vias"],
                cli_bin=cli_bin,
                verify_reopen=verify_reopen,
                allow_existing_copy=allow_existing_copy,
            )
            bp_after = load_board_physics(output_copy_dir)
            after = run_coupled_simulation(bp_after, eff_cfg)
            eval_res = {
                "before": before,
                "after": after,
                "comparison": {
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
                },
            }
        else:
            eval_res = evaluate_before_after(bp, eff_cfg or {}, plan, before_result=before)

        artifacts: list[str] = []
        if report_dir:
            out = Path(report_dir)
            out.mkdir(parents=True, exist_ok=True)
            generate_html_report(
                bp,
                eval_res["before"],
                after=eval_res["after"],
                plan=plan,
                writeback_result=wb_result,
                output_path=out / "thermal_emi_report.html",
            )
            (out / "report.md").write_text(
                generate_markdown_report(
                    eval_res["before"],
                    after=eval_res["after"],
                    plan=plan,
                    writeback_result=wb_result,
                ),
                encoding="utf-8",
            )
            artifacts = ["thermal_emi_report.html", "report.md"]

        return {
            "plan": plan,
            "comparison": eval_res["comparison"],
            "writeback": wb_result,
            "artifacts": artifacts,
        }

    @mcp.tool()
    def run_design_sweep(
        input_path: str,
        sim_config: dict[str, Any] | None = None,
        target_net: str | None = None,
        t_threshold_c: float = 80.0,
        pitch_mm: float = 1.2,
        hole_diameter_mm: float = 0.30,
        via_diameter_mm: float = 0.60,
        clearance_mm: float = 0.25,
        max_vias: int = 36,
        auto_heat: bool = False,
        output_dir: str | None = None,
    ) -> dict[str, Any]:
        """Compare 4 classic PCB thermal engineering schemes (FR-4 1oz, FR-4 2oz, FR-4 1oz+vias, Aluminum MCPCB).

        Args:
            input_path: Path to an EasyEDA Pro project (.eprj3/.epcb2/.epro2) or board_physics.json.
            sim_config: Optional base simulation configuration dict.
            target_net: Target copper net for FR-4 thermal via array (auto-detected if omitted).
            t_threshold_c: Hotspot temperature threshold (deg C) for thermal via placement.
            pitch_mm: Thermal via center-to-center pitch (mm).
            hole_diameter_mm: Thermal via drill diameter (mm).
            via_diameter_mm: Thermal via pad outer diameter (mm).
            clearance_mm: Minimum clearance to all-layer foreign copper, drills, and keepouts (mm).
            max_vias: Maximum number of planned thermal vias.
            auto_heat: Heuristically infer 1-2 default heat sources when sim_config has no heat_sources.
            output_dir: Optional output directory to save sweep_summary.json, sweep_report.md, and sweep_report.html.
        """
        bp = load_board_physics(input_path)
        eff_cfg = _apply_coupling_overrides(sim_config, auto_heat=auto_heat, board_data=bp)
        sweep_res = _run_design_sweep(
            bp,
            base_sim_config=eff_cfg,
            target_net=target_net,
            t_threshold_c=t_threshold_c,
            pitch_mm=pitch_mm,
            hole_diameter_mm=hole_diameter_mm,
            via_diameter_mm=via_diameter_mm,
            clearance_mm=clearance_mm,
            max_vias=max_vias,
            force_vias=True,
        )
        artifacts: list[str] = []
        if output_dir:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "sweep_summary.json").write_text(dumps_strict_json(sweep_res), encoding="utf-8")
            (out / "sweep_report.md").write_text(generate_sweep_markdown(sweep_res), encoding="utf-8")
            generate_sweep_html_report(sweep_res, output_path=out / "sweep_report.html")
            artifacts = ["sweep_summary.json", "sweep_report.md", "sweep_report.html"]
        return {**sweep_res, "artifacts": artifacts}

    @mcp.tool()
    def run_transient_thermal(
        input_path: str,
        sim_config: dict[str, Any] | None = None,
        duration_s: float = 120.0,
        dt_s: float = 5.0,
        load_mode: str = "step",
        pulse_period_s: float = 10.0,
        duty_cycle: float = 0.5,
        auto_heat: bool = False,
        output_dir: str | None = None,
    ) -> dict[str, Any]:
        """Run 2.5D implicit Backward-Euler transient thermal simulation (step or periodic PWM pulse load).

        Args:
            input_path: Path to an EasyEDA Pro project (.eprj3/.epcb2/.epro2) or board_physics.json.
            sim_config: Optional simulation configuration dict.
            duration_s: Total transient simulation duration in seconds (default 120.0).
            dt_s: Implicit Backward-Euler time step in seconds (default 5.0).
            load_mode: Power waveform mode, either 'step' or 'pulse' (default 'step').
            pulse_period_s: PWM period in seconds when load_mode='pulse' (default 10.0).
            duty_cycle: PWM duty cycle in (0, 1] when load_mode='pulse' (default 0.5).
            auto_heat: Heuristically infer 1-2 default heat sources when sim_config has no heat_sources.
            output_dir: Optional output directory to save transient_summary.json and transient_report.html.
        """
        bp = load_board_physics(input_path)
        eff_cfg = _apply_coupling_overrides(sim_config, auto_heat=auto_heat, board_data=bp)
        tr_res = run_transient_thermal_simulation(
            bp,
            sim_config=eff_cfg,
            duration_s=duration_s,
            dt_s=dt_s,
            load_mode=load_mode,
            pulse_period_s=pulse_period_s,
            duty_cycle=duty_cycle,
        )
        artifacts: list[str] = []
        if output_dir:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "transient_summary.json").write_text(dumps_strict_json(tr_res), encoding="utf-8")
            generate_transient_html_report(tr_res, output_path=out / "transient_report.html")
            artifacts = ["transient_summary.json", "transient_report.html"]
        return {**tr_res, "artifacts": artifacts}

    @mcp.tool()
    def plan_trace_widening(
        input_path: str,
        sim_config: dict[str, Any] | None = None,
        clearance_mm: float = 0.25,
        board_edge_margin_mm: float = 0.5,
        max_width_mm: float = 6.0,
        evaluate_before_after: bool = True,
        temp_dependent_cu: bool = False,
        cu_alpha_per_k: float = 0.00393,
        nonlinear_convection: bool = False,
        emissivity: float = 0.85,
        auto_heat: bool = False,
        output_json: str | None = None,
    ) -> dict[str, Any]:
        """Plan obstacle-avoiding widening for DC bottleneck LINE tracks and optionally evaluate Before/After deltas.

        Args:
            input_path: Path to an EasyEDA Pro project (.eprj3/.epcb2/.epro2) or board_physics.json.
            sim_config: Optional simulation configuration dict (merged onto default parameters).
            clearance_mm: Minimum same-layer clearance to foreign copper, vias, pads, pours, keepouts, and holes (mm).
            board_edge_margin_mm: Minimum clearance to board outline and internal cutouts (mm).
            max_width_mm: Upper cap on target track width (mm, default 6.0).
            evaluate_before_after: If True, re-run coupled simulation to quantify IR-Drop, J_peak, and T_top deltas.
            temp_dependent_cu: Enable optional bidirectional electro-thermal sigma(T) iterations.
            cu_alpha_per_k: Copper temperature coefficient of resistance at 20 C (1/K, default 0.00393).
            nonlinear_convection: Enable temperature-dependent natural convection + Stefan-Boltzmann radiation.
            emissivity: Surface hemispherical emissivity in [0, 1] when nonlinear_convection is enabled (default 0.85).
            auto_heat: Heuristically infer 1-2 default heat sources when sim_config has no heat_sources.
            output_json: Optional output path to save strict RFC 8259 JSON planning/comparison results.
        """
        bp = load_board_physics(input_path)
        eff_cfg = _apply_coupling_overrides(
            sim_config,
            temp_dependent_cu=temp_dependent_cu,
            cu_alpha_per_k=cu_alpha_per_k,
            nonlinear_convection=nonlinear_convection,
            emissivity=emissivity,
            auto_heat=auto_heat,
            board_data=bp,
        )
        before = run_coupled_simulation(bp, eff_cfg)
        wplan = _plan_trace_widening(
            bp,
            before,
            clearance_mm=clearance_mm,
            board_edge_margin_mm=board_edge_margin_mm,
            max_width_mm=max_width_mm,
        )
        comparison = (
            evaluate_trace_widening_before_after(bp, eff_cfg or {}, wplan, before_result=before)["comparison"]
            if evaluate_before_after
            else None
        )
        payload = {
            "source_name": bp.get("source_name"),
            "plan": wplan,
            "comparison": comparison,
            "saved_json": bool(output_json),
        }
        if output_json:
            out = Path(output_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(dumps_strict_json(payload), encoding="utf-8")
        return payload

    @mcp.tool()
    def writeback_trace_widening(
        source_project: str,
        output_copy_dir: str,
        planned_tracks: list[dict[str, Any]],
        cli_bin: str | None = None,
        allow_existing_copy: bool = False,
    ) -> dict[str, Any]:
        """Idempotently write planned track widenings (with ECO round-2+ rollback) to an isolated .eprj3 copy.

        Args:
            source_project: Path to source .eprj3 file or project directory (never mutated in-place).
            output_copy_dir: Isolated output copy directory (or existing managed copy when allow_existing_copy=True).
            planned_tracks: List of planned track dicts from plan_trace_widening (empty list restores prior ECO tracks).
            cli_bin: Optional path to lceda-pro CLI binary.
            allow_existing_copy: Allow ECO update/rollback inside an existing managed copy directory.
        """
        return _writeback_trace_widening(
            source_project=source_project,
            output_dir=output_copy_dir,
            planned_tracks=planned_tracks,
            cli_bin=cli_bin,
            allow_existing_copy=allow_existing_copy,
        )

    @mcp.tool()
    def plan_and_writeback_emi_vias(
        input_path: str,
        sim_config: dict[str, Any] | None = None,
        return_net: str | None = None,
        b_threshold_ratio: float = 0.5,
        pitch_mm: float = 1.5,
        hole_diameter_mm: float = 0.30,
        via_diameter_mm: float = 0.60,
        clearance_mm: float = 0.25,
        board_edge_margin_mm: float = 0.5,
        max_vias: int = 32,
        evaluate_before_after: bool = True,
        execute_writeback: bool = False,
        output_copy_dir: str | None = None,
        cli_bin: str | None = None,
        verify_reopen: bool = True,
        allow_existing_copy: bool = False,
        temp_dependent_cu: bool = False,
        cu_alpha_per_k: float = 0.00393,
        nonlinear_convection: bool = False,
        emissivity: float = 0.85,
        auto_heat: bool = False,
    ) -> dict[str, Any]:
        """Plan obstacle-avoiding GND/return-net EMI stitching vias, quantify Before/After |B|_max drop, and optionally write back via CLI.

        Args:
            input_path: Path to an EasyEDA Pro project (.eprj3/.epcb2/.epro2) or board_physics.json.
            sim_config: Optional simulation configuration dict (merged onto default parameters).
            return_net: GND / return-path net for stitching vias (auto-detected if omitted).
            b_threshold_ratio: Magnetic hot-loop threshold ratio in (0, 1] (default 0.5 for >=50% |B|_max).
            pitch_mm: Center-to-center stitching via pitch (mm, default 1.5).
            hole_diameter_mm: Via drill diameter (mm, default 0.30).
            via_diameter_mm: Via pad outer diameter (mm, default 0.60).
            clearance_mm: Minimum clearance to all-layer foreign copper, keepouts, drills, and slots (mm).
            board_edge_margin_mm: Minimum clearance to board outline and internal cutouts (mm, default 0.5).
            max_vias: Maximum number of planned EMI stitching vias (default 32).
            evaluate_before_after: Re-run coupled solver to quantify |B|_max, split-gap |B|, T, and IR-Drop deltas.
            execute_writeback: If True, execute idempotent CLI writeback via `.eprj3-thermo-emi-vias.json`.
            output_copy_dir: Isolated output copy directory (required when execute_writeback=True).
            cli_bin: Optional path to lceda-pro CLI binary.
            verify_reopen: Re-open written copy in a fresh CLI session to verify persisted EMI vias.
            allow_existing_copy: Allow ECO update/clear inside an existing managed copy directory.
            temp_dependent_cu: Enable optional bidirectional electro-thermal sigma(T) iterations.
            cu_alpha_per_k: Copper temperature coefficient of resistance at 20 C (1/K, default 0.00393).
            nonlinear_convection: Enable temperature-dependent natural convection + Stefan-Boltzmann radiation.
            emissivity: Surface hemispherical emissivity in [0, 1] when nonlinear_convection is enabled.
            auto_heat: Heuristically infer 1-2 default heat sources when sim_config has no heat_sources.
        """
        from eprj3_thermo.cli import _compare_emi_results

        bp = load_board_physics(input_path)
        eff_cfg = _apply_coupling_overrides(
            sim_config,
            temp_dependent_cu=temp_dependent_cu,
            cu_alpha_per_k=cu_alpha_per_k,
            nonlinear_convection=nonlinear_convection,
            emissivity=emissivity,
            auto_heat=auto_heat,
            board_data=bp,
        )
        before = run_coupled_simulation(bp, eff_cfg)
        emi_plan = plan_emi_stitching_vias(
            bp,
            before,
            return_net=return_net,
            b_threshold_ratio=b_threshold_ratio,
            pitch_mm=pitch_mm,
            hole_diameter_mm=hole_diameter_mm,
            via_diameter_mm=via_diameter_mm,
            clearance_mm=clearance_mm,
            board_edge_margin_mm=board_edge_margin_mm,
            max_vias=max_vias,
        )

        should_emi_eco = bool(
            execute_writeback
            and output_copy_dir
            and allow_existing_copy
            and (Path(output_copy_dir) / EMI_MANIFEST_FILENAME).exists()
        )
        wb_result: dict[str, Any] | None = None
        if execute_writeback and (emi_plan["planned_count"] > 0 or should_emi_eco):
            if not output_copy_dir:
                raise ValueError("output_copy_dir is required when execute_writeback=True")
            wb_result = writeback_emi_vias(
                source_project=input_path,
                output_dir=output_copy_dir,
                planned_vias=emi_plan["planned_vias"],
                cli_bin=cli_bin,
                verify_reopen=verify_reopen,
                allow_existing_copy=allow_existing_copy,
            )

        comparison: dict[str, Any] | None = None
        if evaluate_before_after:
            if wb_result is not None and wb_result.get("status") in ("written", "cleared_empty"):
                bp_after = load_board_physics(output_copy_dir)  # type: ignore[arg-type]
                after = run_coupled_simulation(bp_after, eff_cfg)
                comparison = _compare_emi_results(before, after, int(wb_result.get("created_count", 0)))
            else:
                comparison = evaluate_emi_stitching_before_after(
                    bp, eff_cfg or {}, emi_plan, before_result=before
                )["comparison"]

        return {
            "source_name": bp.get("source_name"),
            "plan": emi_plan,
            "comparison": comparison,
            "writeback": wb_result,
        }

    @mcp.tool()
    def render_multiphysics_snapshots(
        input_path: str,
        output_dir: str,
        sim_config: dict[str, Any] | None = None,
        dpi: int = 160,
        temp_dependent_cu: bool = False,
        cu_alpha_per_k: float = 0.00393,
        nonlinear_convection: bool = False,
        emissivity: float = 0.85,
        auto_heat: bool = False,
    ) -> dict[str, Any]:
        """Export offline high-res PNG multiphysics snapshots (thermal, current density, near-field |B|) + JSON highlights.

        Designed for multimodal AI agents (Vision + 2.5D Solver + Deterministic ECO) to inspect visual field maps
        together with exact hotspot, bottleneck-track, and hot-loop coordinates before invoking ECO tools.

        Args:
            input_path: Path to an EasyEDA Pro project (.eprj3/.epcb2/.epro2) or board_physics.json.
            output_dir: Directory where thermal_top.png, current_density.png, magnetic_b_field.png, and manifest are saved.
            sim_config: Optional simulation configuration dict (merged onto default parameters).
            dpi: Output PNG resolution in DPI (default 160).
            temp_dependent_cu: Enable optional bidirectional electro-thermal sigma(T) iterations.
            cu_alpha_per_k: Copper temperature coefficient of resistance at 20 C (1/K, default 0.00393).
            nonlinear_convection: Enable temperature-dependent natural convection + Stefan-Boltzmann radiation.
            emissivity: Surface hemispherical emissivity in [0, 1] when nonlinear_convection is enabled.
            auto_heat: Heuristically infer 1-2 default heat sources when sim_config has no heat_sources.
        """
        bp = load_board_physics(input_path)
        eff_cfg = _apply_coupling_overrides(
            sim_config,
            temp_dependent_cu=temp_dependent_cu,
            cu_alpha_per_k=cu_alpha_per_k,
            nonlinear_convection=nonlinear_convection,
            emissivity=emissivity,
            auto_heat=auto_heat,
            board_data=bp,
        )
        res = run_coupled_simulation(bp, eff_cfg)
        return _render_multiphysics_snapshots(bp, res, output_dir, dpi=dpi)

    return mcp


def run_stdio_server() -> None:
    """Run the MCP server over stdio."""
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    run_stdio_server()
