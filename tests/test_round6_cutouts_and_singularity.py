"""Round-6 offline unit tests:
1. Layer-11 internal board cutouts (POLY + CIRCLE/LINE): board_mask exclusion, thermal isolation,
   via planner avoidance, and HTML cutout contour payload.
2. Biot-Savart z_mm=0 coincidence singularity softening (zero NaN/Inf) + strict RFC 8259 HTML JSON (allow_nan=False).
3. load_board_physics FileNotFoundError on missing .json + plan_thermal_vias geometric parameter validation.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eprj3_thermo.optimizer import plan_thermal_vias
from eprj3_thermo.parser import build_board_grid, load_board_physics, parse_board_physics
from eprj3_thermo.report import generate_html_report
from eprj3_thermo.solver import merge_sim_config, run_coupled_simulation

ROOT = Path(__file__).resolve().parent.parent
CASE1_DIR = ROOT / "fixtures" / "power_stage_2l"


def test_layer11_internal_board_cutouts_thermal_vias_and_html(tmp_path: Path) -> None:
    """Internal layer-11 cutouts are preserved in cutouts_mm, excluded from board_mask/thermal/vias, and rendered in HTML."""
    def rec(rtype: str, rid: str, tk: int, payload: dict[str, Any]) -> str:
        return json.dumps({"type": rtype, "id": rid, "ticket": tk}) + "||" + json.dumps(payload) + "|"

    epcb = tmp_path / "cutout_board.epcb2"
    # Outer board: [0..1000, 0..1000] mil = [0..25.4, 0..25.4] mm
    # Central square cutout (POLY on layer 11): [300..700, 300..700] mil = [7.62..17.78, 7.62..17.78] mm
    # Corner circular cutout (CIRCLE on layer 11): center (160, 160) mil, r=50 mil (~4.06 mm, r=1.27 mm)
    lines = [
        json.dumps({"type": "DOCHEAD", "ticket": 1}) + "||" + json.dumps({"docType": "PCB"}) + "|",
        rec("LAYER", '["LAYER",1]', 2, {"layerId": 1, "layerType": "TOP", "layerName": "Top Layer", "use": True}),
        rec("LAYER", '["LAYER",2]', 3, {"layerId": 2, "layerType": "BOTTOM", "layerName": "Bottom Layer", "use": True}),
        rec("LAYER_PHYS", '["LAYER_PHYS",1]', 4, {"thickness": 1.378, "zIndex": 1000}),
        rec("LAYER_PHYS", '["LAYER_PHYS",2]', 5, {"thickness": 1.378, "zIndex": 9000}),
        rec("POLY", "outer", 6, {"layerId": 11, "polyType": "BOARD_OUTLINE", "path": ["R", 0, 1000, 1000, 1000, 0, 0]}),
        rec("POLY", "slot_mid", 7, {"layerId": 11, "polyType": "BOARD_OUTLINE", "path": ["R", 300, 700, 400, 400, 0, 0]}),
        rec("CIRCLE", "hole_corner", 8, {"layerId": 11, "centerX": 160, "centerY": 160, "radius": 50}),
        rec("FILL", "cu_top", 9, {"layerId": 1, "netName": "GND", "path": [["R", 20, 980, 960, 960, 0, 0]]}),
        rec("FILL", "cu_bot", 10, {"layerId": 2, "netName": "GND", "path": [["R", 20, 980, 960, 960, 0, 0]]}),
    ]
    epcb.write_text("\n".join(lines), encoding="utf-8")

    bp = parse_board_physics(epcb)
    assert len(bp["board"]["cutouts_mm"]) == 2
    assert bp["parse_stats"]["board_cutout_count"] == 2
    assert abs(bp["board"]["bbox_mm"]["width"] - 25.4) < 1e-3

    grid = build_board_grid(bp, grid_mm=0.5)
    # Center of square cutout (12.7, 12.7 mm) must be strictly excluded from board_mask & copper_mask
    ix_mid = int(np.argmin(np.abs(grid.xs_mm - 12.7)))
    iy_mid = int(np.argmin(np.abs(grid.ys_mm - 12.7)))
    assert bool(grid.board_mask[iy_mid, ix_mid]) is False
    assert bool(grid.copper_mask[0, iy_mid, ix_mid]) is False

    # Center of corner circular cutout (~4.064, 4.064 mm) also excluded
    ix_cir = int(np.argmin(np.abs(grid.xs_mm - 4.064)))
    iy_cir = int(np.argmin(np.abs(grid.ys_mm - 4.064)))
    assert bool(grid.board_mask[iy_cir, ix_cir]) is False

    # Outer copper frame point (22.0, 12.7 mm) is active
    ix_frm = int(np.argmin(np.abs(grid.xs_mm - 22.0)))
    assert bool(grid.board_mask[iy_mid, ix_frm]) is True
    assert bool(grid.copper_mask[0, iy_mid, ix_frm]) is True

    # Coupled thermal solve: cutout cells remain NaN (non-conducting void), 100% power conserved on frame
    res = run_coupled_simulation(
        bp,
        {
            "substrate": "fr4",
            "grid_mm": 0.5,
            "b_field_grid_mm": 0.5,
            "heat_sources": [{"name": "FRAME_HEAT", "power_w": 2.0, "region_mm": [2.0, 2.0, 23.4, 23.4], "layer_id": 1}],
        },
    )
    assert np.isnan(res.T_grid[0, iy_mid, ix_mid])
    assert np.isnan(res.T_grid[-1, iy_mid, ix_mid])
    assert np.isfinite(res.T_grid[0, iy_mid, ix_frm])
    assert abs(res.summary["thermal"]["total_power_in_w"] - 2.0) < 1e-4
    assert res.summary["thermal"]["energy_balance_rel_err"] < 1e-10

    # Via planner avoids internal cutout and respects board_edge_margin around cutout rim
    plan = plan_thermal_vias(
        bp,
        res,
        target_net="GND",
        t_threshold_c=60.0,
        pitch_mm=1.2,
        via_diameter_mm=0.60,
        board_edge_margin_mm=0.80,
        max_vias=36,
    )
    assert plan["status"] == "planned"
    assert plan["planned_count"] >= 10
    assert plan["foreign_net_conflicts"] == 0
    for v in plan["planned_vias"]:
        vx, vy = v["center_mm"]
        # Must stay outside the [7.62..17.78, 7.62..17.78] central cutout
        assert not (7.62 <= vx <= 17.78 and 7.62 <= vy <= 17.78), f"Via {vx},{vy} placed inside central cutout"
        # Must stay outside the circular corner cutout (4.064, 4.064, r=1.27)
        assert math.hypot(vx - 4.064, vy - 4.064) > 1.27

    # HTML report embeds cutouts_mm and renders cutout contours
    html = generate_html_report(bp, res, plan=plan, output_path=tmp_path / "cutout_report.html")
    assert "DATA.board.cutouts_mm" in html
    m = re.search(r"const DATA = (\{.*?\});\n", html)
    assert m is not None
    data = json.loads(m.group(1))
    assert len(data["board"]["cutouts_mm"]) == 2


def test_biot_savart_z0_singularity_and_strict_json_no_nan(tmp_path: Path) -> None:
    """z_mm=0 coincident observation plane produces finite B-field and strictly RFC 8259 HTML JSON (no NaN)."""
    # Invalid non-finite z_mm rejected by merge_sim_config
    with pytest.raises(ValueError, match="z_mm"):
        merge_sim_config({"z_mm": float("nan")})
    with pytest.raises(ValueError, match="z_mm"):
        merge_sim_config({"z_mm": float("inf")})

    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    cfg["z_mm"] = 0.0  # Coincident with Top Layer (z = 0)
    res = run_coupled_simulation(bp, cfg)

    assert np.all(np.isfinite(res.Bx_uT))
    assert np.all(np.isfinite(res.By_uT))
    assert np.all(np.isfinite(res.Bz_uT))
    assert np.all(np.isfinite(res.Bmag_uT))
    peak_b = res.summary["magnetic_near_field"]["peak_B_uT"]
    assert math.isfinite(peak_b) and peak_b > 0.0

    # Even if a custom dict contains NaN/Inf, report.py sanitizes & serializes strictly with allow_nan=False
    html = generate_html_report(
        bp,
        res,
        plan={"status": "planned", "planned_count": 0, "debug_nan": float("nan"), "debug_inf": float("inf")},
        output_path=tmp_path / "z0_strict.html",
    )
    m = re.search(r"const DATA = (\{.*?\});\n", html)
    assert m is not None

    def _reject_constant(tok: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant found in HTML payload: {tok!r}")

    parsed = json.loads(m.group(1), parse_constant=_reject_constant)
    assert parsed["plan"]["debug_nan"] is None
    assert parsed["plan"]["debug_inf"] is None
    assert parsed["summary_before"]["magnetic_near_field"]["z_mm"] == 0.0
    assert parsed["summary_before"]["magnetic_near_field"]["peak_B_uT"] > 0.0


def test_load_board_physics_missing_file_and_optimizer_param_guards(tmp_path: Path) -> None:
    """Missing .json raises FileNotFoundError; invalid optimizer geometry parameters raise ValueError."""
    with pytest.raises(FileNotFoundError):
        load_board_physics(tmp_path / "nonexistent_contract.json")
    with pytest.raises(FileNotFoundError):
        load_board_physics(tmp_path / "nonexistent_project.eprj3")

    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    res = run_coupled_simulation(bp, cfg)

    bad_kwargs_list: list[dict[str, Any]] = [
        {"pitch_mm": 0.0},
        {"pitch_mm": -1.2},
        {"pitch_mm": float("nan")},
        {"hole_diameter_mm": 0.0},
        {"hole_diameter_mm": -0.3},
        {"hole_diameter_mm": 0.60, "via_diameter_mm": 0.60},
        {"hole_diameter_mm": 0.50, "via_diameter_mm": 0.40},
        {"clearance_mm": -0.1},
        {"board_edge_margin_mm": -0.2},
        {"max_vias": -1},
        {"max_vias": True},
    ]
    for bad_kw in bad_kwargs_list:
        with pytest.raises(ValueError):
            plan_thermal_vias(bp, res, **bad_kw)
