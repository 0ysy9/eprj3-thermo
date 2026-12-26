"""Round-5 offline unit tests:
1. Same-net round PTH pad drill-wall clearance & DFM avoidance (parser + optimizer).
2. Non-convex / central-cutout hollow board heat source nearest-in-board snapping & power conservation.
3. Simulation config validation guards (merge_sim_config) and Markdown/HTML PTH barrel reporting.
4. ECO round-2 zero-via idempotent cleanup in CLI/MCP and in-batch deduplication in _WRITE_JS.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

import eprj3_thermo.cli as cli_mod
from eprj3_thermo.optimizer import _vector_foreign_clearance_ok, evaluate_before_after, plan_thermal_vias
from eprj3_thermo.parser import build_board_grid, load_board_physics
from eprj3_thermo.report import generate_html_report, generate_markdown_report
from eprj3_thermo.solver import merge_sim_config, run_coupled_simulation
from eprj3_thermo.writeback import MANIFEST_FILENAME, _WRITE_JS

ROOT = Path(__file__).resolve().parent.parent
CASE1_DIR = ROOT / "fixtures" / "power_stage_2l"
CASE2_DERIVED = ROOT / "fixtures" / "derived"


def _make_2l_board(outline_mm: list[list[float]], width_mm: float, height_mm: float) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "source_name": "round5_synth_2l",
        "board": {
            "outline_mm": outline_mm,
            "bbox_mm": {
                "xmin": 0.0,
                "ymin": 0.0,
                "xmax": width_mm,
                "ymax": height_mm,
                "width": width_mm,
                "height": height_mm,
            },
        },
        "stackup": [
            {"layer_id": 1, "z_index": 1000, "layer_type": "TOP", "name": "Top Layer", "material": "1oz", "thickness_mm": 0.035},
            {"layer_id": 361, "z_index": 1001, "layer_type": "SUBSTRATE", "name": "Core", "material": "FR4", "thickness_mm": 1.6},
            {"layer_id": 2, "z_index": 9000, "layer_type": "BOTTOM", "name": "Bottom Layer", "material": "1oz", "thickness_mm": 0.035},
        ],
        "copper_layers": [
            {"layer_id": 1, "z_index": 1000, "layer_type": "TOP", "name": "Top Layer", "material": "1oz", "thickness_mm": 0.035},
            {"layer_id": 2, "z_index": 9000, "layer_type": "BOTTOM", "name": "Bottom Layer", "material": "1oz", "thickness_mm": 0.035},
        ],
        "nets": ["GND"],
        "components": [],
        "tracks": [],
        "pads": [],
        "pours": [],
        "vias": [],
        "keepouts": [],
        "npth_holes": [],
    }


def test_same_net_round_pth_pad_drill_avoidance() -> None:
    """Thermal vias on the same net must respect drill-wall clearance of round PTH pads (DFM protection)."""
    bp = _make_2l_board([[0.0, 0.0], [30.0, 0.0], [30.0, 20.0], [0.0, 20.0]], 30.0, 20.0)
    bp["pours"] = [
        {
            "id": "top_gnd",
            "source": "FILL",
            "layer_id": 1,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[2.0, 2.0], [28.0, 2.0], [28.0, 18.0], [2.0, 18.0]]],
        },
        {
            "id": "bot_gnd",
            "source": "FILL",
            "layer_id": 2,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[2.0, 2.0], [28.0, 2.0], [28.0, 18.0], [2.0, 18.0]]],
        },
    ]
    # Same-net round 1.2 mm PTH pad right in the center of the thermal hotspot
    pth_cx, pth_cy = 15.0, 10.0
    pth_dia = 1.2
    bp["pads"] = [
        {
            "id": "pth_round_1",
            "component": "Q1",
            "num": "2",
            "net": "GND",
            "layers": [1, 2],
            "center_mm": [pth_cx, pth_cy],
            "plated_hole_mm": pth_dia,
            "polygon_mm": [[13.8, 8.8], [16.2, 8.8], [16.2, 11.2], [13.8, 11.2]],
        }
    ]

    grid = build_board_grid(bp, grid_mm=0.5)
    ix_c = int(round((pth_cx - float(grid.xs_mm[0])) / grid.grid_mm))
    iy_c = int(round((pth_cy - float(grid.ys_mm[0])) / grid.grid_mm))
    assert bool(grid.keepout_via_mask[iy_c, ix_c]) is True

    via_d = 0.60
    via_r = 0.5 * via_d
    clr = 0.25
    min_center_dist = via_r + clr + 0.5 * pth_dia  # 0.30 + 0.25 + 0.60 = 1.15 mm

    # Exact vector double-check rejects inside hole & within drill-wall clearance, accepts outside
    assert not _vector_foreign_clearance_ok(pth_cx, pth_cy, bp, "GND", via_r, clr)
    assert not _vector_foreign_clearance_ok(pth_cx + 1.0, pth_cy, bp, "GND", via_r, clr)
    assert _vector_foreign_clearance_ok(pth_cx + 1.25, pth_cy, bp, "GND", via_r, clr)

    res = run_coupled_simulation(
        bp,
        {
            "substrate": "fr4",
            "grid_mm": 0.5,
            "b_field_grid_mm": 0.5,
            "heat_sources": [{"name": "Q1", "power_w": 2.5, "center_mm": [pth_cx, pth_cy], "size_mm": [8.0, 8.0], "layer_id": 1}],
        },
    )
    assert res.summary["thermal"]["pth_barrels_applied"] == 1
    assert res.summary["thermal"]["vias_applied"] == 0

    plan = plan_thermal_vias(
        bp,
        res,
        target_net="GND",
        t_threshold_c=60.0,
        pitch_mm=1.2,
        via_diameter_mm=via_d,
        clearance_mm=clr,
        max_vias=25,
    )
    assert plan["status"] == "planned"
    assert plan["planned_count"] >= 10
    assert plan["foreign_net_conflicts"] == 0
    for v in plan["planned_vias"]:
        dist = math.hypot(v["center_mm"][0] - pth_cx, v["center_mm"][1] - pth_cy)
        assert dist >= min_center_dist - 1e-5, f"Via at {v['center_mm']} violated round PTH drill clearance ({dist:.3f} mm)"


def test_nonconvex_hollow_ring_board_heat_source_nearest_inboard_conservation() -> None:
    """Heat source falling in the central cutout of a hollow ring snaps to nearest in-board cell with 100% power conserved."""
    # Single-ring bridged hollow square frame: outer [0..24, 0..24], empty center cutout [6..18, 6..18]
    hollow_outline = [
        [0.0, 0.0],
        [24.0, 0.0],
        [24.0, 24.0],
        [0.0, 24.0],
        [0.0, 12.0],
        [6.0, 12.0],
        [6.0, 18.0],
        [18.0, 18.0],
        [18.0, 6.0],
        [6.0, 6.0],
        [6.0, 12.0],
        [0.0, 12.0],
    ]
    bp = _make_2l_board(hollow_outline, 24.0, 24.0)
    grid = build_board_grid(bp, grid_mm=0.5)
    # Confirm board center cell is strictly OUTSIDE the board (empty central hole)
    assert bool(grid.board_mask[grid.ny // 2, grid.nx // 2]) is False
    assert int(grid.board_mask.sum()) > 500

    cfg = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "heat_sources": [
            # Completely inside the central hole, closer to right inner edge (x=18, y=10)
            {"name": "HS_RIGHT_HOLE", "power_w": 2.0, "center_mm": [15.5, 10.0], "size_mm": [2.0, 2.0], "layer_id": 1},
            # Completely inside the central hole with no explicit coords -> board_mask centroid fallback
            {"name": "HS_NO_COORD", "power_w": 1.5, "layer_id": 1},
        ],
    }
    res = run_coupled_simulation(bp, cfg)
    th = res.summary["thermal"]

    # 100% of 2.0 + 1.5 = 3.5 W must be conserved inside active board cells!
    assert abs(th["total_power_in_w"] - 3.5) < 1e-4
    assert th["energy_balance_rel_err"] < 1e-10
    assert th["T_top_max_c"] > 100.0

    # Verify HS_RIGHT_HOLE snapped to the nearest in-board cell on the right inner rim (~18.25, 10.25)
    hs0 = res.summary["heat_sources"][0]
    assert hs0["name"] == "HS_RIGHT_HOLE"
    assert hs0["cells"] == 1
    assert 17.8 <= hs0["center_mm"][0] <= 19.0
    assert 9.5 <= hs0["center_mm"][1] <= 10.5


def test_sim_config_validation_and_report_pth_barrels(tmp_path: Path) -> None:
    """Verify invalid config values raise ValueError and Markdown/HTML reports render pth_barrels_applied."""
    # 1. Invalid sim_config guards
    invalid_cases: list[dict[str, Any]] = [
        {"grid_mm": 0.0},
        {"grid_mm": -0.25},
        {"grid_mm": float("nan")},
        {"b_field_grid_mm": 0.0},
        {"b_field_grid_mm": -0.5},
        {"via_plating_um": 0.0},
        {"via_plating_um": -10.0},
        {"sigma_cu_s_m": 0.0},
        {"sigma_cu_s_m": -5.8e7},
        {"h_top": -1.0},
        {"h_bot": -0.1},
        {"copper_oz": 0.0},
        {"copper_oz": -2.0},
    ]
    for bad in invalid_cases:
        with pytest.raises(ValueError):
            merge_sim_config(bad)

    # Boundary-valid cases: h_bot=0 (adiabatic bottom) and copper_oz=2.0
    ok_cfg = merge_sim_config({"h_bot": 0.0, "copper_oz": 2.0})
    assert ok_cfg["h_bot"] == 0.0
    assert ok_cfg["copper_oz"] == 2.0

    # 2. Case 2 CH32H417 Markdown & HTML reports render pth_barrels_applied == 72
    bp2 = load_board_physics(CASE2_DERIVED / "ch32h417_board_physics.json")
    cfg2 = json.loads((CASE2_DERIVED / "ch32h417_sim_config.json").read_text(encoding="utf-8"))
    res2 = run_coupled_simulation(bp2, cfg2)

    md2 = generate_markdown_report(res2)
    assert "普通过孔 250 颗 / PTH 焊盘铜筒 72 颗" in md2

    html2 = generate_html_report(bp2, res2, output_path=tmp_path / "case2_report.html")
    assert "参与导热过孔 / PTH 铜筒" in html2
    assert "PTH 焊盘铜筒" in html2
    m = re.search(r"const DATA = (\{.*?\});\n", html2)
    assert m is not None
    data2 = json.loads(m.group(1))
    assert data2["summary_before"]["thermal"]["vias_applied"] == 250
    assert data2["summary_before"]["thermal"]["pth_barrels_applied"] == 72

    # 3. Before/After Markdown report renders both baseline and optimized counts
    bp1 = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg1 = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    before1 = run_coupled_simulation(bp1, cfg1)
    plan1 = plan_thermal_vias(bp1, before1, t_threshold_c=100.0, max_vias=25)
    ev1 = evaluate_before_after(bp1, cfg1, plan1, before_result=before1)
    md1 = generate_markdown_report(before1, after=ev1["after"], plan=plan1)
    assert "普通过孔 0 颗 / PTH 焊盘铜筒 0 颗" in md1
    assert "普通过孔 25 颗 / PTH 焊盘铜筒 0 颗" in md1


def test_eco_zero_via_cleanup_cli_mcp_and_write_js_inbatch_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CLI/MCP trigger zero-via ECO clear when managed manifest exists, and _WRITE_JS deduplicates in-batch."""
    # Prepare an isolated copy containing a Round-1 ECO manifest with 4 stale vias
    managed_copy = tmp_path / "managed_copy"
    shutil.copytree(CASE1_DIR, managed_copy)
    (managed_copy / MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "tool": "eprj3-thermo",
                "project_name": "power_stage_2l.eprj3",
                "eco_round": 1,
                "vias": [{"id": f"old_{i}", "net": "PWR_DRAIN"} for i in range(4)],
            }
        ),
        encoding="utf-8",
    )

    # 1. CLI `_cmd_run`: threshold=500 -> planned_count=0, allow_existing_copy=True + manifest -> triggers writeback([])
    cli_calls: list[dict[str, Any]] = []

    def _fake_wb_cli(**kwargs: Any) -> dict[str, Any]:
        cli_calls.append(kwargs)
        return {
            "status": "written",
            "eco_round": 2,
            "deleted_count": 4,
            "created_count": 0,
            "disk_via_count": 0,
            "verified_reopen": True,
            "residual_active_sessions": 0,
        }

    monkeypatch.setattr(cli_mod, "writeback_thermal_vias", _fake_wb_cli)
    rc = cli_mod.main(
        [
            "run",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--threshold",
            "500",
            "--writeback-dir",
            str(managed_copy),
            "--allow-existing-copy",
            "--out-dir",
            str(tmp_path / "cli_eco_out"),
        ]
    )
    assert rc == 0
    assert len(cli_calls) == 1
    assert cli_calls[0]["planned_vias"] == []
    assert cli_calls[0]["allow_existing_copy"] is True

    # Negative check: without --allow-existing-copy, zero planned vias must NOT invoke writeback
    cli_calls.clear()
    rc2 = cli_mod.main(
        [
            "run",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--threshold",
            "500",
            "--writeback-dir",
            str(managed_copy),
            "--out-dir",
            str(tmp_path / "cli_eco_out_no_flag"),
        ]
    )
    assert rc2 == 0
    assert len(cli_calls) == 0

    # 2. MCP `plan_and_writeback_vias` (lazy import so non-MCP minimal environments can run this module)
    try:
        import eprj3_thermo.mcp_server as mcp_mod
    except ImportError:
        mcp_mod = None

    if mcp_mod is not None:
        mcp_calls: list[dict[str, Any]] = []

        def _fake_wb_mcp(**kwargs: Any) -> dict[str, Any]:
            mcp_calls.append(kwargs)
            return {
                "status": "written",
                "eco_round": 2,
                "deleted_count": 4,
                "created_count": 0,
                "disk_via_count": 0,
                "verified_reopen": True,
                "residual_active_sessions": 0,
            }

        monkeypatch.setattr(mcp_mod, "writeback_thermal_vias", _fake_wb_mcp)
        server = mcp_mod.create_mcp_server()
        tool_fn = server._tool_manager._tools["plan_and_writeback_vias"].fn
        sim_cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
        mcp_res = tool_fn(
            input_path=str(CASE1_DIR / "power_stage_2l.eprj3"),
            sim_config=sim_cfg,
            t_threshold_c=500.0,
            execute_writeback=True,
            output_copy_dir=str(managed_copy),
            allow_existing_copy=True,
        )
        assert len(mcp_calls) == 1
        assert mcp_calls[0]["planned_vias"] == []
        assert mcp_res["writeback"]["deleted_count"] == 4
        assert mcp_res["writeback"]["created_count"] == 0

    # 3. Verify _WRITE_JS includes same-batch deduplication against newly created vias (< 1.0 mil)
    assert "const occupied = afterDelVias.map(" in _WRITE_JS
    assert "occupied.some(" in _WRITE_JS
    assert "Math.hypot(e.x - v.x, e.y - v.y) < 1.0" in _WRITE_JS
    assert "occupied.push({ net: entry.net, x: entry.x, y: entry.y });" in _WRITE_JS
