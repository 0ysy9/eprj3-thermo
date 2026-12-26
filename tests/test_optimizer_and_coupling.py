"""Offline unit tests for P1 vector clearance (pours/fills/keepouts/fallback pads),
bottom-layer same-net copper prioritization, and P2 optional temp-dependent Cu coupling.
"""

from __future__ import annotations

import json
from pathlib import Path

from eprj3_thermo.optimizer import _vector_foreign_clearance_ok, plan_thermal_vias
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.solver import run_coupled_simulation

ROOT = Path(__file__).resolve().parent.parent
CASE1_DIR = ROOT / "fixtures" / "power_stage_2l"


def test_vector_clearance_checks_foreign_pour_fill_keepout_and_pad_size() -> None:
    """Verify exact vector check catches foreign solid pour/fill, holed pour, keepout, and large polygonless pad."""
    board = {
        "tracks": [],
        "vias": [],
        "npth_holes": [],
        "pads": [
            # Large foreign pad without polygon_mm -> circumradius from width_mm/height_mm (4x4 -> r=2.828 mm)
            {"id": "p_nop", "net": "VCC", "center_mm": [30.0, 30.0], "width_mm": 4.0, "height_mm": 4.0},
        ],
        "pours": [
            # Foreign solid FILL covering [5..10, 5..10]
            {
                "id": "f1",
                "source": "FILL",
                "layer_id": 2,
                "net": "VCC",
                "fill": True,
                "stroke_width_mm": 0.0,
                "rings_mm": [[[5.0, 5.0], [10.0, 5.0], [10.0, 10.0], [5.0, 10.0]]],
            },
            # Foreign POURED with cutout hole: outer [15..25, 5..15], inner hole [18..22, 8..12]
            {
                "id": "p1",
                "source": "POURED",
                "layer_id": 2,
                "net": "VCC",
                "fill": True,
                "stroke_width_mm": 0.0,
                "rings_mm": [
                    [[15.0, 5.0], [25.0, 5.0], [25.0, 15.0], [15.0, 15.0]],
                    [[18.0, 8.0], [22.0, 8.0], [22.0, 12.0], [18.0, 12.0]],
                ],
            },
        ],
        "keepouts": [
            {
                "id": "ko1",
                "layer_id": 12,
                "prohibit": ["VIA"],
                "rings_mm": [[[5.0, 20.0], [10.0, 20.0], [10.0, 25.0], [5.0, 25.0]]],
            }
        ],
    }

    via_r = 0.30
    clr = 0.25  # total req = 0.55 mm

    # Inside & near foreign FILL [5..10, 5..10] -> rejected
    assert not _vector_foreign_clearance_ok(7.5, 7.5, board, "GND", via_r, clr)
    assert not _vector_foreign_clearance_ok(10.4, 7.5, board, "GND", via_r, clr)
    assert _vector_foreign_clearance_ok(11.0, 7.5, board, "GND", via_r, clr)

    # Foreign holed POURED: inside copper wall -> rejected; center of 4x4 mm cutout hole (20, 10) -> allowed!
    assert not _vector_foreign_clearance_ok(16.5, 10.0, board, "GND", via_r, clr)
    assert not _vector_foreign_clearance_ok(18.3, 10.0, board, "GND", via_r, clr)  # too close to hole rim
    assert _vector_foreign_clearance_ok(20.0, 10.0, board, "GND", via_r, clr)

    # Keepout region [5..10, 20..25] -> rejected inside & within clearance
    assert not _vector_foreign_clearance_ok(7.5, 22.5, board, "GND", via_r, clr)
    assert not _vector_foreign_clearance_ok(10.3, 22.5, board, "GND", via_r, clr)
    assert _vector_foreign_clearance_ok(11.0, 22.5, board, "GND", via_r, clr)

    # Large polygonless foreign pad at (30, 30), width=4, height=4 -> circumradius ~2.828 + 0.55 = 3.378 mm
    assert not _vector_foreign_clearance_ok(32.5, 30.0, board, "GND", via_r, clr)
    assert _vector_foreign_clearance_ok(34.0, 30.0, board, "GND", via_r, clr)


def test_optimizer_prioritizes_bottom_same_net_copper() -> None:
    """When Top hotspot copper spans both bottom-copper and bare-FR4 regions, vias prioritize bottom copper."""
    bp = {
        "schema_version": "1.0.0",
        "source_name": "bot_priority_test",
        "board": {
            "outline_mm": [[0.0, 0.0], [30.0, 0.0], [30.0, 20.0], [0.0, 20.0]],
            "bbox_mm": {"xmin": 0.0, "ymin": 0.0, "xmax": 30.0, "ymax": 20.0, "width": 30.0, "height": 20.0},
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
        "pours": [
            # Top GND island covering [6..24, 6..14]
            {
                "id": "top_cu",
                "source": "FILL",
                "layer_id": 1,
                "net": "GND",
                "fill": True,
                "stroke_width_mm": 0.0,
                "rings_mm": [[[6.0, 6.0], [24.0, 6.0], [24.0, 14.0], [6.0, 14.0]]],
            },
            # Bottom GND copper ONLY on right half [16..28, 2..18]
            {
                "id": "bot_cu",
                "source": "FILL",
                "layer_id": 2,
                "net": "GND",
                "fill": True,
                "stroke_width_mm": 0.0,
                "rings_mm": [[[16.0, 2.0], [28.0, 2.0], [28.0, 18.0], [16.0, 18.0]]],
            },
        ],
        "vias": [],
        "keepouts": [],
        "npth_holes": [],
    }
    sim_cfg = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "heat_sources": [
            {"name": "HEAT_WIDE", "power_w": 2.0, "region_mm": [8.0, 7.0, 22.0, 13.0], "layer_id": 1}
        ],
    }
    res = run_coupled_simulation(bp, sim_cfg)
    # Limit to 6 vias -> ALL 6 should land on right half (x >= 16 mm) where bottom GND copper exists!
    plan = plan_thermal_vias(bp, res, target_net="GND", t_threshold_c=80.0, pitch_mm=1.5, max_vias=6)
    assert plan["status"] == "planned"
    assert plan["planned_count"] == 6
    assert plan["vias_on_bottom_copper"] == 6
    assert all(v["center_mm"][0] >= 16.0 for v in plan["planned_vias"])


def test_optional_temp_dependent_copper_conductivity_coupling() -> None:
    """Enabling temp_dependent_cu converges in <=3 iterations and yields physically higher dV & T."""
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg_const = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    cfg_coupled = dict(cfg_const, temp_dependent_cu=True, cu_alpha_per_k=0.00393)

    res_const = run_coupled_simulation(bp, cfg_const)
    res_coupled = run_coupled_simulation(bp, cfg_coupled)

    assert res_const.summary["electro_thermal_coupling"]["enabled"] is False
    cp = res_coupled.summary["electro_thermal_coupling"]
    assert cp["enabled"] is True
    assert 1 <= cp["iterations"] <= 3
    assert cp["converged"] is True
    assert cp["delta_ir_drop_mv"] > 5.0
    assert cp["delta_T_top_c"] > 1.0
    assert all("max_grid_delta_c" in h for h in cp["history"])
    assert cp["history"][-1]["max_grid_delta_c"] <= 0.2

    # Hotter copper => higher resistivity => higher IR-drop, Joule power, and peak temperature
    assert res_coupled.summary["power_nets"][0]["ir_drop_mv"] > res_const.summary["power_nets"][0]["ir_drop_mv"]
    assert res_coupled.summary["power_nets"][0]["joule_power_mw"] > res_const.summary["power_nets"][0]["joule_power_mw"]
    assert res_coupled.summary["thermal"]["T_top_max_c"] > res_const.summary["thermal"]["T_top_max_c"]
    assert res_coupled.summary["thermal"]["energy_balance_rel_err"] < 1e-10


def test_stroked_polygon_closing_edge_and_large_existing_via_clearance() -> None:
    """Verify stroked polygon closing edge (n-1 -> 0) and large existing same-net via radius avoidance."""
    # 1. Stroked foreign triangle where the closing edge (ring[2] -> ring[0]) runs along x=10, y in [0..10]
    board_stroke = {
        "tracks": [],
        "vias": [],
        "pads": [],
        "npth_holes": [],
        "keepouts": [],
        "pours": [
            {
                "id": "s1",
                "source": "POURED",
                "layer_id": 1,
                "net": "VCC",
                "fill": False,
                "stroke_width_mm": 0.4,  # hw = 0.2
                "rings_mm": [[[10.0, 0.0], [20.0, 5.0], [10.0, 10.0]]],  # closing edge: (10,10) -> (10,0)
            }
        ],
    }
    # req = via_r(0.30) + clr(0.25) + stroke_hw(0.20) = 0.75 mm -> x=9.5 (dist 0.50) must be rejected!
    assert not _vector_foreign_clearance_ok(9.5, 5.0, board_stroke, "GND", 0.30, 0.25)
    assert _vector_foreign_clearance_ok(9.0, 5.0, board_stroke, "GND", 0.30, 0.25)

    # 2. Large existing same-net via (via_diameter = 2.0 mm -> ex_r = 1.0 mm) inside hotspot
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    bp_big = json.loads(json.dumps(bp))
    big_vx, big_vy = 24.0, 21.0
    bp_big["vias"].append(
        {
            "id": "big_existing_via",
            "net": "PWR_DRAIN",
            "via_type": "NORMAL",
            "rule_name": "",
            "center_mm": [big_vx, big_vy],
            "hole_diameter_mm": 1.2,
            "via_diameter_mm": 2.0,
            "layers": [1, 2],
        }
    )
    cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    res = run_coupled_simulation(bp_big, cfg)
    plan = plan_thermal_vias(
        bp_big, res, target_net="PWR_DRAIN", t_threshold_c=100.0, pitch_mm=1.2, via_diameter_mm=0.60, max_vias=25
    )
    assert plan["status"] == "planned"
    assert plan["planned_count"] >= 10
    # Required center-to-center distance >= max(0.9*1.2*0.92, 0.30 + 1.00 + 0.15) = 1.45 mm
    for v in plan["planned_vias"]:
        dx = v["center_mm"][0] - big_vx
        dy = v["center_mm"][1] - big_vy
        assert (dx * dx + dy * dy) ** 0.5 >= 1.449
