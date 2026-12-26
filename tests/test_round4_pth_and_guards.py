"""Round-4 offline unit tests:
1. Multi-layer PTH pad vertical electro-thermal copper barrels (without ordinary vias).
2. DC IR-Drop source/sink partial overlap current conservation & complete overlap ValueError.
3. Vectorized COO/CSR Dirichlet elimination exact numerical equivalence (< 1e-12 vs LIL reference).
4. Lowercase keepout prohibit normalization and slotted NPTH/PTH hole parsing & capsule avoidance.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from eprj3_thermo.optimizer import (
    _point_to_segment_dist_mm,
    _vector_foreign_clearance_ok,
    plan_thermal_vias,
)
from eprj3_thermo.parser import (
    build_board_grid,
    hole_capsule_mm,
    parse_board_physics,
    rasterize_net_mask,
)
from eprj3_thermo.solver import (
    SIGMA_CU,
    VIA_PLATING_M,
    run_coupled_simulation,
    solve_dc_ir_drop,
)


def _make_base_2l_board(width_mm: float = 30.0, height_mm: float = 16.0) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "source_name": "round4_synth_2l",
        "board": {
            "outline_mm": [[0.0, 0.0], [width_mm, 0.0], [width_mm, height_mm], [0.0, height_mm]],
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
        "nets": ["PWR"],
        "components": [],
        "tracks": [],
        "pads": [],
        "pours": [],
        "vias": [],
        "keepouts": [],
        "npth_holes": [],
    }


def test_pth_pad_vertical_electro_thermal_barrel_without_vias() -> None:
    """Top trace + Bottom trace bridged ONLY by one multi-layer PTH pad (0 vias) conducts electricity & heat."""
    bp = _make_base_2l_board(30.0, 16.0)
    bp["tracks"] = [
        {"id": "t_top", "layer_id": 1, "net": "PWR", "width_mm": 2.0, "points_mm": [[3.0, 8.0], [15.0, 8.0]]},
        {"id": "t_bot", "layer_id": 2, "net": "PWR", "width_mm": 2.0, "points_mm": [[15.0, 8.0], [27.0, 8.0]]},
    ]
    bp["pads"] = [
        {
            "id": "pth_bridge",
            "component": "J1",
            "num": "1",
            "net": "PWR",
            "layers": [1, 2],
            "center_mm": [15.0, 8.0],
            "plated_hole_mm": 1.0,
            "polygon_mm": [[14.0, 7.0], [16.0, 7.0], [16.0, 9.0], [14.0, 9.0]],
        }
    ]

    cfg = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "heat_sources": [
            {"name": "U_HEAT", "power_w": 1.0, "center_mm": [15.0, 8.0], "size_mm": [3.0, 3.0], "layer_id": 1}
        ],
        "power_nets": [
            {
                "net": "PWR",
                "current_a": 2.0,
                "source_mm": [3.5, 8.0],
                "source_layer_id": 1,
                "sink_mm": [26.5, 8.0],
                "sink_layer_id": 2,
            }
        ],
    }

    res = run_coupled_simulation(bp, cfg)
    pn = res.summary["power_nets"][0]
    th = res.summary["thermal"]

    # Electrical continuity across Top -> PTH barrel -> Bottom with zero ordinary vias
    assert pn["vias_applied"] == 0
    assert pn["pth_barrels_applied"] == 1
    assert 5.0 < pn["ir_drop_mv"] < 200.0
    assert abs(pn["joule_power_mw"] - pn["expected_iv_mw"]) / pn["expected_iv_mw"] < 1e-4

    # Thermal barrel accounting keeps vias_applied == 0 and reports pth_barrels_applied == 1
    assert th["vias_applied"] == 0
    assert th["pth_barrels_applied"] == 1
    assert th["energy_balance_rel_err"] < 1e-10

    # Verify vertical heat conduction benefit vs an identical board without PTH plating
    bp_no_pth = copy.deepcopy(bp)
    bp_no_pth["pads"][0]["plated_hole_mm"] = 0.0
    cfg_th_only = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "heat_sources": cfg["heat_sources"],
        "power_nets": [],
    }
    res_with_pth = run_coupled_simulation(bp, cfg_th_only)
    res_without_pth = run_coupled_simulation(bp_no_pth, cfg_th_only)
    assert res_with_pth.summary["thermal"]["pth_barrels_applied"] == 1
    assert res_without_pth.summary["thermal"]["pth_barrels_applied"] == 0
    assert res_with_pth.summary["thermal"]["T_top_max_c"] < res_without_pth.summary["thermal"]["T_top_max_c"]
    assert res_with_pth.summary["thermal"]["T_bot_max_c"] > res_without_pth.summary["thermal"]["T_bot_max_c"]


def test_dc_source_sink_overlap_conservation_and_full_overlap_error() -> None:
    """Partial source/sink overlap preserves exact I and P = I*V; full overlap raises ValueError."""
    bp = _make_base_2l_board(24.0, 12.0)
    bp["pours"] = [
        {
            "id": "strip",
            "source": "FILL",
            "layer_id": 1,
            "net": "PWR",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[2.0, 4.0], [22.0, 4.0], [22.0, 8.0], [2.0, 8.0]]],
        }
    ]

    # 1. Partial overlap: source x in [2..12], sink x in [10..22] -> overlap on [10..12]
    cfg_partial = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "power_nets": [
            {
                "net": "PWR",
                "current_a": 4.0,
                "layer_id": 1,
                "source_region_mm": [2.0, 4.0, 12.0, 8.0],
                "sink_region_mm": [10.0, 4.0, 22.0, 8.0],
            }
        ],
    }
    res = run_coupled_simulation(bp, cfg_partial)
    pn = res.summary["power_nets"][0]
    assert pn["overlap_cells_excluded"] > 0
    assert pn["ir_drop_mv"] > 0.0
    # Strict conservation P_Joule == I * V_src_mean (no injected current lost to sink Dirichlet cells)
    rel_err = abs(pn["joule_power_mw"] - pn["expected_iv_mw"]) / max(pn["expected_iv_mw"], 1e-9)
    assert rel_err < 1e-4

    # 2. Raw solve_dc_ir_drop conservation to machine precision (~1e-10)
    grid = build_board_grid(bp, grid_mm=0.5)
    net_mask, net_vias = rasterize_net_mask(bp, grid, "PWR", supercover=True)
    ys, xs = np.nonzero(net_mask[0])
    src_cells = [(0, int(y), int(x)) for y, x in zip(ys.tolist(), xs.tolist()) if grid.xs_mm[x] <= 12.0]
    snk_cells = [(0, int(y), int(x)) for y, x in zip(ys.tolist(), xs.tolist()) if grid.xs_mm[x] >= 10.0]
    ir = solve_dc_ir_drop(
        net_mask=net_mask,
        layer_cu_thick_m=grid.layer_cu_thick_m,
        layer_z_m=grid.layer_z_m,
        vias=net_vias,
        grid_m=grid.grid_m,
        source_cells=src_cells,
        sink_cells=snk_cells,
        current_a=4.0,
    )
    assert ir["overlap_cells_excluded"] > 0
    assert abs(ir["total_joule_w"] - ir["expected_iv_w"]) / ir["expected_iv_w"] < 1e-9

    # 3. Complete overlap: source subset of sink -> ValueError
    cfg_full = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "power_nets": [
            {
                "net": "PWR",
                "current_a": 4.0,
                "layer_id": 1,
                "source_region_mm": [8.0, 4.0, 14.0, 8.0],
                "sink_region_mm": [6.0, 3.0, 16.0, 9.0],
            }
        ],
    }
    with pytest.raises(ValueError, match="overlap"):
        run_coupled_simulation(bp, cfg_full)


def test_vectorized_csr_dirichlet_matches_lil_reference() -> None:
    """Verify vectorized COO->CSR sink elimination equals reference .tolil() row zeroing within 1e-12."""
    n_layers, ny, nx = 2, 6, 12
    net_mask = np.zeros((n_layers, ny, nx), dtype=bool)
    net_mask[0, 1:5, 1:11] = True
    net_mask[1, 1:5, 1:11] = True
    cu_thick = [35e-6, 35e-6]
    layer_z = [0.0, -1.6e-3]
    vias = [
        {"kind": "via", "ix": 5, "iy": 2, "hole_mm": 0.3, "layer_indices": [0, 1]},
        {"kind": "pth_pad", "ix": 6, "iy": 3, "hole_mm": 1.0, "layer_indices": [0, 1]},
    ]
    src_cells = [(0, 2, 1), (0, 3, 1)]
    snk_cells = [(1, 2, 10), (1, 3, 10)]
    current_a = 3.0

    ir_fast = solve_dc_ir_drop(
        net_mask=net_mask,
        layer_cu_thick_m=cu_thick,
        layer_z_m=layer_z,
        vias=vias,
        grid_m=0.5e-3,
        source_cells=src_cells,
        sink_cells=snk_cells,
        current_a=current_a,
    )

    # Independent classic LIL reference assembly
    node_id = np.full((n_layers, ny, nx), -1, dtype=np.int32)
    n_nodes = int(net_mask.sum())
    node_id[net_mask] = np.arange(n_nodes, dtype=np.int32)
    A_ref = sparse.lil_matrix((n_nodes, n_nodes), dtype=np.float64)
    for l in range(n_layers):
        g = SIGMA_CU * cu_thick[l]
        for iy in range(ny):
            for ix in range(nx):
                u = node_id[l, iy, ix]
                if u < 0:
                    continue
                for dy, dx in ((0, 1), (1, 0)):
                    ny2, nx2 = iy + dy, ix + dx
                    if ny2 < ny and nx2 < nx and node_id[l, ny2, nx2] >= 0:
                        v = node_id[l, ny2, nx2]
                        A_ref[u, u] += g
                        A_ref[v, v] += g
                        A_ref[u, v] -= g
                        A_ref[v, u] -= g
    for via in vias:
        d_m = via["hole_mm"] * 1e-3
        area = math.pi * (d_m + VIA_PLATING_M) * VIA_PLATING_M
        gv = SIGMA_CU * area / abs(layer_z[1] - layer_z[0])
        u = node_id[0, via["iy"], via["ix"]]
        v = node_id[1, via["iy"], via["ix"]]
        A_ref[u, u] += gv
        A_ref[v, v] += gv
        A_ref[u, v] -= gv
        A_ref[v, u] -= gv
    for i in range(n_nodes):
        A_ref[i, i] += 1e-12
    rhs_ref = np.zeros(n_nodes, dtype=np.float64)
    for c in src_cells:
        rhs_ref[node_id[c]] += current_a / len(src_cells)
    for c in snk_cells:
        k = int(node_id[c])
        A_ref.rows[k] = [k]
        A_ref.data[k] = [1.0]
        rhs_ref[k] = 0.0
    v_ref = spsolve(A_ref.tocsr(), rhs_ref)
    v_fast = ir_fast["V_grid"][net_mask]
    assert float(np.max(np.abs(v_fast - v_ref))) < 1e-12


def test_lowercase_keepout_and_slotted_hole_parsing_and_avoidance(tmp_path: Path) -> None:
    """Verify lowercase keepout 'via' and slotted NPTH/PTH holes (height > width) block vias along major axis."""
    # 1. Verify raw .epcb2 parser extracts width_mm, height_mm, is_slot, and equivalent barrel diameter
    def rec(rtype: str, rid: str, tk: int, payload: dict[str, Any]) -> str:
        return json.dumps({"type": rtype, "id": rid, "ticket": tk}) + "||" + json.dumps(payload) + "|"

    epcb = tmp_path / "slotted.epcb2"
    lines = [
        json.dumps({"type": "DOCHEAD", "ticket": 1}) + "||" + json.dumps({"docType": "PCB"}) + "|",
        rec("LAYER", '["LAYER",1]', 2, {"layerId": 1, "layerType": "TOP", "layerName": "Top", "use": True}),
        rec("LAYER", '["LAYER",2]', 3, {"layerId": 2, "layerType": "BOTTOM", "layerName": "Bottom", "use": True}),
        rec("LAYER_PHYS", '["LAYER_PHYS",1]', 4, {"thickness": 1.378, "zIndex": 1000}),
        rec("LAYER_PHYS", '["LAYER_PHYS",2]', 5, {"thickness": 1.378, "zIndex": 9000}),
        rec("POLY", "out1", 6, {"layerId": 11, "polyType": "BOARD_OUTLINE", "path": ["R", 0, 1000, 1000, 1000, 0, 0]}),
        # Slotted NPTH: 1.0 mm wide x 4.0 mm tall (39.37 x 157.48 mil)
        rec(
            "PAD",
            "slot_npth",
            7,
            {
                "layerId": 12,
                "netName": "",
                "centerX": 500,
                "centerY": 500,
                "plated": False,
                "defaultPad": {"padType": "ELLIPSE", "width": 40, "height": 160},
                "hole": {"holeType": "SLOT", "width": 39.37008, "height": 157.48031},
            },
        ),
        # Slotted PTH: 1.0 mm wide x 3.0 mm tall (39.37 x 118.11 mil)
        rec(
            "PAD",
            "slot_pth",
            8,
            {
                "layerId": 12,
                "netName": "GND",
                "centerX": 800,
                "centerY": 500,
                "plated": True,
                "defaultPad": {"padType": "OVAL", "width": 70, "height": 150},
                "hole": {"holeType": "SLOT", "width": 39.37008, "height": 118.11024},
            },
        ),
    ]
    epcb.write_text("\n".join(lines), encoding="utf-8")
    bp_parsed = parse_board_physics(epcb)
    assert len(bp_parsed["npth_holes"]) == 1
    nh = bp_parsed["npth_holes"][0]
    assert nh["is_slot"] is True
    assert abs(nh["width_mm"] - 1.0) < 0.01
    assert abs(nh["height_mm"] - 4.0) < 0.01
    assert abs(nh["diameter_mm"] - 4.0) < 0.01

    pth_pads = [p for p in bp_parsed["pads"] if p["id"] == "slot_pth"]
    assert len(pth_pads) == 1
    assert pth_pads[0]["hole_is_slot"] is True
    expected_eq_dia = 1.0 + 2.0 * (3.0 - 1.0) / math.pi
    assert abs(pth_pads[0]["plated_hole_mm"] - expected_eq_dia) < 0.01

    # 2. Verify lowercase prohibit=["via"] in keepout_via_mask and slotted hole major-axis avoidance
    bp = _make_base_2l_board(30.0, 20.0)
    bp["nets"] = ["GND"]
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
    bp["keepouts"] = [
        {
            "id": "ko_lower",
            "layer_id": 12,
            "prohibit": ["via"],  # lowercase!
            "rings_mm": [[[5.0, 5.0], [11.0, 5.0], [11.0, 15.0], [5.0, 15.0]]],
        }
    ]
    slot_hole = {
        "id": "slot_v",
        "center_mm": [18.0, 10.0],
        "diameter_mm": 6.0,
        "width_mm": 1.0,
        "height_mm": 6.0,
        "angle_deg": 0.0,
        "is_slot": True,
    }
    bp["npth_holes"] = [slot_hole]

    grid = build_board_grid(bp, grid_mm=0.5)
    # Check lowercase keepout center (8.0, 10.0) is marked in keepout_via_mask
    ix_ko = int(np.argmin(np.abs(grid.xs_mm - 8.0)))
    iy_ko = int(np.argmin(np.abs(grid.ys_mm - 10.0)))
    assert bool(grid.keepout_via_mask[iy_ko, ix_ko]) is True

    # Check vertical slot major-axis tips (18.0, 7.5) and (18.0, 12.5) are marked in keepout_via_mask
    ix_sl = int(np.argmin(np.abs(grid.xs_mm - 18.0)))
    iy_lo = int(np.argmin(np.abs(grid.ys_mm - 7.5)))
    iy_hi = int(np.argmin(np.abs(grid.ys_mm - 12.5)))
    assert bool(grid.keepout_via_mask[iy_lo, ix_sl]) is True
    assert bool(grid.keepout_via_mask[iy_hi, ix_sl]) is True

    # Vector check rejects along major axis (18.0, 12.6) and allows beyond minor axis (19.5, 10.0)
    assert not _vector_foreign_clearance_ok(18.0, 12.6, bp, "GND", 0.30, 0.25)
    assert _vector_foreign_clearance_ok(19.5, 10.0, bp, "GND", 0.30, 0.25)

    # Full thermal via planning over the whole board avoids both lowercase keepout and slot major axis
    res = run_coupled_simulation(
        bp,
        {
            "substrate": "fr4",
            "grid_mm": 0.5,
            "b_field_grid_mm": 0.5,
            "heat_sources": [{"name": "H1", "power_w": 3.0, "region_mm": [4.0, 4.0, 26.0, 16.0], "layer_id": 1}],
        },
    )
    plan = plan_thermal_vias(
        bp, res, target_net="GND", t_threshold_c=60.0, pitch_mm=1.2, clearance_mm=0.25, max_vias=36
    )
    assert plan["status"] == "planned"
    assert plan["planned_count"] >= 10
    assert plan["foreign_net_conflicts"] == 0

    x0, y0, x1, y1, slot_r = hole_capsule_mm(slot_hole)
    min_slot_dist = 0.30 + 0.25 + slot_r - 1e-5
    for v in plan["planned_vias"]:
        vx, vy = v["center_mm"]
        # Outside lowercase keepout [5..11, 5..15]
        assert not (4.45 < vx < 11.55 and 4.45 < vy < 15.55), f"Via {vx},{vy} entered lowercase keepout"
        # Outside vertical slot capsule
        assert _point_to_segment_dist_mm(vx, vy, x0, y0, x1, y1) >= min_slot_dist
