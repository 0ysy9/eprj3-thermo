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
