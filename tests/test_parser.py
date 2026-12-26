"""Unit tests for offline V3 parser, fallback components, POURED strokes, blind vias, and supercover."""

from __future__ import annotations

import json
from pathlib import Path

from eprj3_thermo.parser import (
    build_board_grid,
    find_connected_components_3d,
    load_board_physics,
    parse_board_physics,
    rasterize_net_mask,
)

ROOT = Path(__file__).resolve().parent.parent


def test_parse_power_stage_2l_eprj3() -> None:
    bp = parse_board_physics(ROOT / "fixtures" / "power_stage_2l" / "power_stage_2l.eprj3")
    assert bp["schema_version"] == "1.0.0"
    assert bp["board"]["bbox_mm"]["width"] == 50.0
    assert bp["board"]["bbox_mm"]["height"] == 40.0
    assert len(bp["copper_layers"]) == 2
    assert set(bp["nets"]) == {"PWR_DRAIN", "GATE_DRV", "SENSE_SIG"}
    assert bp["parse_stats"]["track_line_count"] == 5
    assert bp["parse_stats"]["copper_fill_count"] == 4
    assert bp["parse_stats"]["pad_count"] == 2


def test_ch32h417_derived_supercover_connectivity_at_05mm() -> None:
    bp = load_board_physics(ROOT / "fixtures" / "derived" / "ch32h417_board_physics.json")
    assert bp["parse_stats"]["copper_layer_count"] == 4
    assert bp["parse_stats"]["fallback_components"] == 1
    assert bp["parse_stats"]["orphan_poured_ignored"] == 25
    assert bp["parse_stats"]["via_count"] == 250

    grid = build_board_grid(bp, grid_mm=0.5)
    net_mask, net_vias = rasterize_net_mask(bp, grid, "3V3", supercover=True)
    comp_id, comp_sizes = find_connected_components_3d(net_mask, net_vias)
    largest = max(range(len(comp_sizes)), key=lambda i: comp_sizes[i])

    pads_3v3 = [p for p in bp["pads"] if p["net"] == "3V3"]
    connected = 0
    for p in pads_3v3:
        li = grid.layer_idx_map[p["layers"][0]]
        ix = int(round((p["center_mm"][0] - float(grid.xs_mm[0])) / grid.grid_mm))
        iy = int(round((p["center_mm"][1] - float(grid.ys_mm[0])) / grid.grid_mm))
        if comp_id[li, iy, ix] == largest:
            connected += 1
    assert connected >= 15, f"Expected >=15/16 connected 3V3 pads with supercover at 0.5mm, got {connected}"


def test_poured_stroke_and_blind_via_rule_parsing(tmp_path: Path) -> None:
    def rec(rtype: str, rid: str, tk: int, payload: dict) -> str:
        return json.dumps({"type": rtype, "id": rid, "ticket": tk}) + "||" + json.dumps(payload) + "|"

    epcb = tmp_path / "mini.epcb2"
    lines = [
        json.dumps({"type": "DOCHEAD", "ticket": 1}) + "||" + json.dumps({"docType": "PCB"}) + "|",
        rec("LAYER", '["LAYER",1]', 2, {"layerId": 1, "layerType": "TOP", "layerName": "Top", "use": True}),
        rec("LAYER", '["LAYER",15]', 3, {"layerId": 15, "layerType": "SIGNAL", "layerName": "Inner1", "use": True}),
        rec("LAYER", '["LAYER",2]', 4, {"layerId": 2, "layerType": "BOTTOM", "layerName": "Bottom", "use": True}),
        rec("LAYER_PHYS", '["LAYER_PHYS",1]', 5, {"thickness": 1.378, "zIndex": 1000}),
        rec("LAYER_PHYS", '["LAYER_PHYS",15]', 6, {"thickness": 0.6, "zIndex": 1002}),
        rec("LAYER_PHYS", '["LAYER_PHYS",2]', 7, {"thickness": 1.378, "zIndex": 9000}),
        rec("POLY", "out1", 8, {"layerId": 11, "polyType": "BOARD_OUTLINE", "path": ["R", 0, 400, 400, 400, 0, 0]}),
        rec("RULE", '["RULE","BLIND_VIA","L1_L2"]', 9, {"ruleContext": {"startLayer": 1, "endLayer": 15}}),
        rec("VIA", "v1", 10, {"netName": "GND", "viaType": "BLIND", "ruleName": "L1_L2", "centerX": 200, "centerY": 200, "holeDiameter": 8, "viaDiameter": 16}),
        rec("POUR", "p1", 11, {"layerId": 1, "netName": "GND", "path": [["R", 20, 380, 360, 360, 0, 0]]}),
        rec("POURED", '["POURED","p1"]', 12, {"pourFill": [{"fill": False, "strokeWidth": 10, "path": [[5, 5, "L", 35, 5, 35, 35]]}]}),
    ]
    epcb.write_text("\n".join(lines), encoding="utf-8")
    bp = parse_board_physics(epcb)
    assert bp["parse_stats"]["poured_stroke_count"] == 1
    assert bp["vias"][0]["layers"] == [1, 15]
    grid = build_board_grid(bp, grid_mm=0.5)
    assert int(grid.copper_mask[0].sum()) > 10


def test_board_outline_fallback_from_layer11_lines(tmp_path: Path) -> None:
    """When layer 11 has no POLY, reconstruct closed board outline by stitching layer-11 LINEs."""
    def rec(rtype: str, rid: str, tk: int, payload: dict) -> str:
        return json.dumps({"type": rtype, "id": rid, "ticket": tk}) + "||" + json.dumps(payload) + "|"

    epcb = tmp_path / "line_outline.epcb2"
    # 4 out-of-order, mixed-direction LINEs forming a 1000 x 500 mil (25.4 x 12.7 mm) rectangle
    lines = [
        json.dumps({"type": "DOCHEAD", "ticket": 1}) + "||" + json.dumps({"docType": "PCB"}) + "|",
        rec("LAYER", '["LAYER",1]', 2, {"layerId": 1, "layerType": "TOP", "layerName": "Top", "use": True}),
        rec("LAYER", '["LAYER",2]', 3, {"layerId": 2, "layerType": "BOTTOM", "layerName": "Bottom", "use": True}),
        rec("LAYER_PHYS", '["LAYER_PHYS",1]', 4, {"thickness": 1.378, "zIndex": 1000}),
        rec("LAYER_PHYS", '["LAYER_PHYS",2]', 5, {"thickness": 1.378, "zIndex": 9000}),
        rec("LINE", "e1", 6, {"layerId": 11, "netName": "", "startX": 0, "startY": 0, "endX": 1000, "endY": 0, "width": 10}),
        rec("LINE", "e3", 7, {"layerId": 11, "netName": "", "startX": 0, "startY": 500, "endX": 1000, "endY": 500, "width": 10}),
        rec("LINE", "e2", 8, {"layerId": 11, "netName": "", "startX": 1000, "startY": 500, "endX": 1000, "endY": 0, "width": 10}),
        rec("LINE", "e4", 9, {"layerId": 11, "netName": "", "startX": 0, "startY": 500, "endX": 0, "endY": 0, "width": 10}),
    ]
    epcb.write_text("\n".join(lines), encoding="utf-8")
    bp = parse_board_physics(epcb)
    assert abs(bp["board"]["bbox_mm"]["width"] - 25.4) < 1e-3
    assert abs(bp["board"]["bbox_mm"]["height"] - 12.7) < 1e-3
    assert len(bp["board"]["outline_mm"]) == 4
    grid = build_board_grid(bp, grid_mm=0.5)
    assert int(grid.board_mask.sum()) > 1000


def test_sample_arc_points_minor_and_major_arcs() -> None:
    """Verify +-90 deg (minor) and +-270 deg (major) arc endpoint accuracy and midpoint bulge side."""
    import math
    from eprj3_thermo.parser import _sample_arc_points

    r_exp = 5.0 * math.sqrt(2.0)
    cases = [
        (90.0, 5.0, 5.0, 5.0 - r_exp),     # CCW minor: center (5, +5), mid y = -2.071
        (-90.0, 5.0, -5.0, -5.0 + r_exp),  # CW minor:  center (5, -5), mid y = +2.071
        (270.0, 5.0, -5.0, -5.0 - r_exp),  # CCW major: center (5, -5), mid y = -12.071
        (-270.0, 5.0, 5.0, 5.0 + r_exp),   # CW major:  center (5, +5), mid y = +12.071
    ]
    for ang, cx_exp, cy_exp, y_mid_exp in cases:
        pts = _sample_arc_points(0.0, 0.0, 10.0, 0.0, ang, max_seg_deg=10.0)
        end_x, end_y = pts[-1]
        assert math.hypot(end_x - 10.0, end_y - 0.0) < 1e-6, f"Endpoint mismatch for angle={ang}"
        for px, py in pts:
            assert abs(math.hypot(px - cx_exp, py - cy_exp) - r_exp) < 1e-6
        # Check midpoint lies near expected (5.0, y_mid_exp)
        mid_pt = min(pts, key=lambda p: abs(p[0] - 5.0))
        assert abs(mid_pt[1] - y_mid_exp) < 0.05, f"Wrong side for angle={ang}: got {mid_pt}, exp y={y_mid_exp}"


def test_board_outline_fallback_from_layer11_circle_and_full_arc(tmp_path: Path) -> None:
    """Verify layer-11 CIRCLE and 360-degree full-circle ARC both reconstruct closed circular outlines."""
    def rec(rtype: str, rid: str, tk: int, payload: dict) -> str:
        return json.dumps({"type": rtype, "id": rid, "ticket": tk}) + "||" + json.dumps(payload) + "|"

    base = [
        json.dumps({"type": "DOCHEAD", "ticket": 1}) + "||" + json.dumps({"docType": "PCB"}) + "|",
        rec("LAYER", '["LAYER",1]', 2, {"layerId": 1, "layerType": "TOP", "layerName": "Top", "use": True}),
        rec("LAYER", '["LAYER",2]', 3, {"layerId": 2, "layerType": "BOTTOM", "layerName": "Bottom", "use": True}),
        rec("LAYER_PHYS", '["LAYER_PHYS",1]', 4, {"thickness": 1.378, "zIndex": 1000}),
        rec("LAYER_PHYS", '["LAYER_PHYS",2]', 5, {"thickness": 1.378, "zIndex": 9000}),
    ]

    # 1. CIRCLE record (radius 500 mil = 12.7 mm => diameter 25.4 mm)
    c_epcb = tmp_path / "circle.epcb2"
    c_epcb.write_text(
        "\n".join(base + [rec("CIRCLE", "c1", 6, {"layerId": 11, "centerX": 500, "centerY": 500, "radius": 500})]),
        encoding="utf-8",
    )
    bp_c = parse_board_physics(c_epcb)
    assert len(bp_c["board"]["outline_mm"]) == 36
    assert abs(bp_c["board"]["bbox_mm"]["width"] - 25.4) < 0.05
    assert abs(bp_c["board"]["bbox_mm"]["height"] - 25.4) < 0.05

    # 2. 360-degree ARC record with center & start point
    a_epcb = tmp_path / "full_arc.epcb2"
    a_epcb.write_text(
        "\n".join(
            base
            + [
                rec(
                    "ARC",
                    "a1",
                    6,
                    {"layerId": 11, "centerX": 500, "centerY": 500, "startX": 1000, "startY": 500, "endX": 1000, "endY": 500, "angle": 360},
                )
            ]
        ),
        encoding="utf-8",
    )
    bp_a = parse_board_physics(a_epcb)
    assert len(bp_a["board"]["outline_mm"]) == 36
    assert abs(bp_a["board"]["bbox_mm"]["width"] - 25.4) < 0.05
