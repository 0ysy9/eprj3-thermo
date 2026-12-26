"""Lightweight stdio MCP Server for eprj3-thermo (compatible with mcp 1.x and 2.x).

Exposes 4 deterministic tools:
  1. parse_board_physics
  2. solve_electro_thermal_emi
  3. plan_and_writeback_vias
  4. get_default_sim_config
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eprj3_thermo.optimizer import evaluate_before_after, plan_thermal_vias
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.report import generate_html_report, generate_markdown_report
from eprj3_thermo.solver import get_default_sim_config as _default_sim_config
from eprj3_thermo.solver import run_coupled_simulation
from eprj3_thermo.writeback import MANIFEST_FILENAME, writeback_thermal_vias

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass  # mcp >= 2.0
    _MCP_MAJOR = 2
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass  # mcp 1.x
    _MCP_MAJOR = 1


def _apply_coupling_overrides(
    sim_config: dict[str, Any] | None,
    temp_dependent_cu: bool,
    cu_alpha_per_k: float,
) -> dict[str, Any] | None:
    """Merge optional MCP bidirectional electro-thermal coupling kwargs onto sim_config."""
    alpha_customized = abs(float(cu_alpha_per_k) - 0.00393) >= 1e-12
    if sim_config is None and not temp_dependent_cu and not alpha_customized:
        return None
    merged = dict(sim_config) if sim_config else {}
    if temp_dependent_cu:
        merged["temp_dependent_cu"] = True
    elif "temp_dependent_cu" not in merged:
        merged["temp_dependent_cu"] = False
    if alpha_customized or "cu_alpha_per_k" not in merged:
        merged["cu_alpha_per_k"] = float(cu_alpha_per_k)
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
            out.write_text(json.dumps(bp, indent=2, ensure_ascii=False), encoding="utf-8")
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
    ) -> dict[str, Any]:
        """Run coupled 2.5D FVM DC IR-Drop, steady-state thermal, Biot-Savart near-field, and EMI split-plane check.

        Args:
            input_path: Path to an EasyEDA Pro project (.eprj3/.epcb2/.epro2) or board_physics.json.
            sim_config: Optional simulation configuration dict (merged onto default parameters).
            output_dir: Optional output directory to save summary.json, thermal_emi_report.html, and report.md.
            temp_dependent_cu: Enable optional bidirectional electro-thermal sigma(T) iterations.
            cu_alpha_per_k: Copper temperature coefficient of resistance at 20 C (1/K, default 0.00393).
        """
        bp = load_board_physics(input_path)
        eff_cfg = _apply_coupling_overrides(sim_config, temp_dependent_cu, cu_alpha_per_k)
        res = run_coupled_simulation(bp, eff_cfg)
        artifacts: list[str] = []
        if output_dir:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "summary.json").write_text(
                json.dumps(res.summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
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

    return mcp


def run_stdio_server() -> None:
    """Run the MCP server over stdio."""
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    run_stdio_server()
