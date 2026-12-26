"""Round-7 offline unit tests covering Stages 1, 2, and 3:
- Stage 1 (P0/P1): Padded board-edge EDT & vector edge/cutout margin, stroked pour closing edge,
  and same-batch new via minimum spacing guard.
- Stage 2 (UX): 4-variant design sweep (`eprj3-thermo sweep`) and heuristic `--auto-heat`.
- Stage 3 (Opt-in Multiphysics): Nonlinear natural convection + Stefan-Boltzmann radiation,
  Power + Return GND closed-loop magnetic cancellation vs split-plane B-field elevation,
  and 2.5D implicit Backward-Euler transient thermal solver (step asymptotic convergence & pulse mode).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eprj3_thermo.cli import main as cli_main
from eprj3_thermo.optimizer import (
    _point_to_segment_dist_mm,
    _vector_foreign_clearance_ok,
    plan_thermal_vias,
)
from eprj3_thermo.parser import build_board_grid, load_board_physics
from eprj3_thermo.report import generate_html_report, generate_markdown_report
from eprj3_thermo.solver import (
    infer_default_heat_sources,
    run_coupled_simulation,
    run_transient_thermal_simulation,
)

ROOT = Path(__file__).resolve().parent.parent
CASE1_DIR = ROOT / "fixtures" / "power_stage_2l"
CASE2_DERIVED = ROOT / "fixtures" / "derived"


def _make_2l_board(
    width_mm: float = 30.0,
    height_mm: float = 20.0,
    cutouts_mm: list[list[list[float]]] | None = None,
    diel_mm: float = 1.6,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "source_name": "round7_synth_2l",
        "board": {
            "outline_mm": [[0.0, 0.0], [width_mm, 0.0], [width_mm, height_mm], [0.0, height_mm]],
            "cutouts_mm": cutouts_mm or [],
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
            {"layer_id": 361, "z_index": 1001, "layer_type": "SUBSTRATE", "name": "Core", "material": "FR4", "thickness_mm": diel_mm},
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


def test_p0_board_edge_and_cutout_vector_margin() -> None:
    """Rectangular board outer edges (right/bottom) and cutout edges strictly obey via_r + board_edge_margin_mm."""
    cutout = [[10.0, 6.0], [20.0, 6.0], [20.0, 14.0], [10.0, 14.0]]
    bp = _make_2l_board(30.0, 20.0, cutouts_mm=[cutout])
    # Full GND copper right up to outer edges [0..30, 0..20]
    bp["pours"] = [
        {
            "id": "top_full",
            "source": "FILL",
            "layer_id": 1,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[0.0, 0.0], [30.0, 0.0], [30.0, 20.0], [0.0, 20.0]]],
        },
        {
            "id": "bot_full",
            "source": "FILL",
            "layer_id": 2,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[0.0, 0.0], [30.0, 0.0], [30.0, 20.0], [0.0, 20.0]]],
        },
    ]

    via_d = 0.60
    via_r = 0.5 * via_d
    edge_margin = 1.00
    min_req = via_r + edge_margin  # 1.30 mm

    # Direct vector check rejects points too close to right edge, bottom edge, and cutout rim
    assert not _vector_foreign_clearance_ok(29.0, 10.0, bp, "GND", via_r, 0.25, board_edge_margin_mm=edge_margin)
    assert not _vector_foreign_clearance_ok(5.0, 1.0, bp, "GND", via_r, 0.25, board_edge_margin_mm=edge_margin)
    assert not _vector_foreign_clearance_ok(9.0, 10.0, bp, "GND", via_r, 0.25, board_edge_margin_mm=edge_margin)
    assert _vector_foreign_clearance_ok(5.0, 10.0, bp, "GND", via_r, 0.25, board_edge_margin_mm=edge_margin)

    # Hotspots pressed directly against right edge, bottom edge, and cutout edge
    res = run_coupled_simulation(
        bp,
        {
            "substrate": "fr4",
            "grid_mm": 0.5,
            "b_field_grid_mm": 0.5,
            "heat_sources": [
                {"name": "RIGHT_HOT", "power_w": 1.5, "region_mm": [26.0, 6.0, 30.0, 14.0], "layer_id": 1},
                {"name": "BOT_HOT", "power_w": 1.5, "region_mm": [10.0, 0.0, 20.0, 4.0], "layer_id": 1},
                {"name": "CUT_HOT", "power_w": 1.5, "region_mm": [7.0, 6.0, 10.0, 14.0], "layer_id": 1},
            ],
        },
    )
    plan = plan_thermal_vias(
        bp,
        res,
        target_net="GND",
        t_threshold_c=60.0,
        pitch_mm=1.2,
        via_diameter_mm=via_d,
        board_edge_margin_mm=edge_margin,
        max_vias=36,
    )
    assert plan["status"] == "planned"
    assert plan["planned_count"] >= 10
    assert plan["foreign_net_conflicts"] == 0

    all_rings = [bp["board"]["outline_mm"], cutout]
    for v in plan["planned_vias"]:
        vx, vy = v["center_mm"]
        for ring in all_rings:
            n = len(ring)
            for i in range(n):
                d = _point_to_segment_dist_mm(
                    vx, vy, ring[i][0], ring[i][1], ring[(i + 1) % n][0], ring[(i + 1) % n][1]
                )
                assert d >= min_req - 1e-5, f"Via ({vx}, {vy}) violated board/cutout edge margin: d={d:.4f} mm"


def test_p1_stroked_pour_closing_edge_and_min_via_spacing() -> None:
    """Verify _rasterize_pour_item closes stroked rings and plan_thermal_vias enforces via_diameter + 0.15 mm spacing."""
    # 1. Stroked non-filled triangle: closing edge (10,16) -> (10,4) along x=10
    bp_stroke = _make_2l_board(30.0, 20.0)
    bp_stroke["pours"] = [
        {
            "id": "tri_stroke",
            "source": "POURED",
            "layer_id": 1,
            "net": "GND",
            "fill": False,
            "stroke_width_mm": 0.4,
            "rings_mm": [[[10.0, 4.0], [22.0, 10.0], [10.0, 16.0]]],
        }
    ]
    grid = build_board_grid(bp_stroke, grid_mm=0.5)
    ix_10 = int(np.argmin(np.abs(grid.xs_mm - 10.0)))
    iy_10 = int(np.argmin(np.abs(grid.ys_mm - 10.0)))
    assert bool(grid.copper_mask[0, iy_10, ix_10]) is True

    # 2. Small pitch_mm (0.40 mm) < via_diameter_mm (0.60 mm) must NOT allow overlapping thermal via pads
    bp_hot = _make_2l_board(30.0, 20.0)
    bp_hot["pours"] = [
        {
            "id": "top_g",
            "source": "FILL",
            "layer_id": 1,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[3.0, 3.0], [27.0, 3.0], [27.0, 17.0], [3.0, 17.0]]],
        },
        {
            "id": "bot_g",
            "source": "FILL",
            "layer_id": 2,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[3.0, 3.0], [27.0, 3.0], [27.0, 17.0], [3.0, 17.0]]],
        },
    ]
    res = run_coupled_simulation(
        bp_hot,
        {
            "substrate": "fr4",
            "grid_mm": 0.5,
            "b_field_grid_mm": 0.5,
            "heat_sources": [{"name": "H1", "power_w": 2.5, "center_mm": [15.0, 10.0], "size_mm": [8.0, 8.0], "layer_id": 1}],
        },
    )
    via_d = 0.60
    plan = plan_thermal_vias(
        bp_hot,
        res,
        target_net="GND",
        t_threshold_c=60.0,
        pitch_mm=0.40,  # deliberately smaller than via_diameter_mm!
        via_diameter_mm=via_d,
        hole_diameter_mm=0.30,
        max_vias=20,
    )
    assert plan["status"] == "planned"
    assert plan["planned_count"] >= 8
    vias = plan["planned_vias"]
    min_pair_req = via_d + 0.15  # 0.75 mm
    for i in range(len(vias)):
        for j in range(i + 1, len(vias)):
            d = math.hypot(
                vias[i]["center_mm"][0] - vias[j]["center_mm"][0],
                vias[i]["center_mm"][1] - vias[j]["center_mm"][1],
            )
            assert d >= min_pair_req - 1e-5, f"Overlapping newly planned vias: d={d:.4f} < {min_pair_req}"


def test_stage2_design_sweep_and_auto_heat_cli(tmp_path: Path) -> None:
    """Verify `eprj3-thermo sweep` produces 4-variant comparison and `--auto-heat` infers default heat sources."""
    # 1. Sweep on Case 1
    sweep_dir = tmp_path / "sweep_out"
    rc = cli_main(
        [
            "sweep",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--threshold",
            "100",
            "--max-vias",
            "25",
            "-o",
            str(sweep_dir),
        ]
    )
    assert rc == 0
    sweep_json = json.loads((sweep_dir / "sweep_summary.json").read_text(encoding="utf-8"))
    sweep_md = (sweep_dir / "sweep_report.md").read_text(encoding="utf-8")

    variants = {v["key"]: v for v in sweep_json["variants"]}
    assert set(variants.keys()) == {
        "fr4_1oz_baseline",
        "fr4_2oz",
        "fr4_1oz_thermal_vias",
        "aluminum_mcpcb",
    }
    assert variants["fr4_1oz_baseline"]["T_top_max_c"] == 194.01
    assert variants["fr4_2oz"]["T_top_max_c"] < variants["fr4_1oz_baseline"]["T_top_max_c"]
    assert variants["fr4_2oz"]["primary_ir_drop_mv"] < 0.55 * variants["fr4_1oz_baseline"]["primary_ir_drop_mv"]
    assert variants["fr4_1oz_thermal_vias"]["vias_added"] == 25
    assert variants["fr4_1oz_thermal_vias"]["T_top_max_c"] == 155.83
    assert variants["aluminum_mcpcb"]["T_top_max_c"] == 84.74
    assert variants["aluminum_mcpcb"]["plan_status"] == "skipped_mcpcb"
    assert "FR-4 2oz" in sweep_md and "单面铝基板" in sweep_md

    # 2. `--auto-heat` on real 4-layer board CH32H417 with ZERO sim_config file
    bp2 = load_board_physics(CASE2_DERIVED / "ch32h417_board_physics.json")
    inferred = infer_default_heat_sources(bp2, default_power_w=1.5)
    assert 1 <= len(inferred) <= 2
    assert abs(sum(h["power_w"] for h in inferred) - 1.5) < 1e-3
    assert any(h["designator"].upper().startswith(("U", "Q", "IC")) for h in inferred)

    auto_dir = tmp_path / "auto_heat_out"
    rc2 = cli_main(
        [
            "solve",
            str(CASE2_DERIVED / "ch32h417_board_physics.json"),
            "--auto-heat",
            "--auto-heat-w",
            "1.5",
            "-o",
            str(auto_dir),
        ]
    )
    assert rc2 == 0
    auto_sum = json.loads((auto_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(auto_sum["heat_sources"]) >= 1
    assert abs(auto_sum["thermal"]["total_power_in_w"] - 1.5) < 1e-3
    assert auto_sum["thermal"]["T_top_max_c"] > 60.0
    assert auto_sum["thermal"]["energy_balance_rel_err"] < 1e-10


def test_stage3_nonlinear_convection_radiation_and_reports(tmp_path: Path) -> None:
    """Opt-in nonlinear convection + Stefan-Boltzmann radiation converges, lowers peak T, and renders in reports."""
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg_lin = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    cfg_nl = dict(cfg_lin, nonlinear_convection=True, emissivity=0.85)

    res_lin = run_coupled_simulation(bp, cfg_lin)
    res_nl = run_coupled_simulation(bp, cfg_nl)

    assert res_lin.summary["thermal"]["nonlinear_convection"]["enabled"] is False
    nl = res_nl.summary["thermal"]["nonlinear_convection"]
    assert nl["enabled"] is True
    assert nl["converged"] is True
    assert 1 <= nl["iterations"] <= 8
    assert nl["h_rad_top_mean_w_m2k"] > 3.0
    assert nl["h_eff_top_mean_w_m2k"] > 12.0

    # High-temperature board radiates & convects strongly -> lower peak T than constant-h linear baseline
    assert res_nl.summary["thermal"]["T_top_max_c"] < res_lin.summary["thermal"]["T_top_max_c"] - 15.0
    assert res_nl.summary["thermal"]["energy_balance_rel_err"] < 1e-10

    # Verify CLI --nonlinear-convection flag + Markdown/HTML rendering
    out_dir = tmp_path / "nl_out"
    rc = cli_main(
        [
            "solve",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--nonlinear-convection",
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    md = (out_dir / "report.md").read_text(encoding="utf-8")
    html = (out_dir / "thermal_emi_report.html").read_text(encoding="utf-8")
    assert "非线性自然对流与热辐射耦合" in md
    assert "非线性对流+热辐射" in html


def test_stage3_power_plus_return_gnd_magnetic_cancellation_and_split_elevation() -> None:
    """Solid GND return plane cancels near-field |B|; adding a split slot elevates |B| above the slot."""
    # 2-layer 40x24 mm board, 0.8 mm dielectric so return-path proximity & split detour effect are crisp
    bp_solid = _make_2l_board(40.0, 24.0, diel_mm=0.8)
    bp_solid["nets"] = ["PWR", "GND"]
    bp_solid["tracks"] = [
        {"id": "t_pwr", "layer_id": 1, "net": "PWR", "width_mm": 1.5, "points_mm": [[4.0, 12.0], [36.0, 12.0]]}
    ]
    bp_solid["pours"] = [
        {
            "id": "gnd_solid",
            "source": "FILL",
            "layer_id": 2,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[2.0, 2.0], [38.0, 2.0], [38.0, 22.0], [2.0, 22.0]]],
        }
    ]

    # Split GND plane: vertical cut x in [18.5..21.5] from y=2 up to y=19, forcing return detour through y in [19..22]
    bp_split = _make_2l_board(40.0, 24.0, diel_mm=0.8)
    bp_split["nets"] = ["PWR", "GND"]
    bp_split["tracks"] = list(bp_solid["tracks"])
    bp_split["pours"] = [
        {
            "id": "gnd_left",
            "source": "FILL",
            "layer_id": 2,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[2.0, 2.0], [18.5, 2.0], [18.5, 22.0], [2.0, 22.0]]],
        },
        {
            "id": "gnd_right",
            "source": "FILL",
            "layer_id": 2,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[21.5, 2.0], [38.0, 2.0], [38.0, 22.0], [21.5, 22.0]]],
        },
        {
            "id": "gnd_bridge_top",
            "source": "FILL",
            "layer_id": 2,
            "net": "GND",
            "fill": True,
            "stroke_width_mm": 0.0,
            "rings_mm": [[[18.0, 19.0], [22.0, 19.0], [22.0, 22.0], [18.0, 22.0]]],
        },
    ]

    base = {"substrate": "fr4", "grid_mm": 0.5, "b_field_grid_mm": 0.5, "z_mm": 2.0}
    # A. Forward PWR only (no return plane current)
    cfg_single = {
        **base,
        "power_nets": [
            {"net": "PWR", "current_a": 5.0, "layer_id": 1, "source_mm": [4.5, 12.0], "sink_mm": [35.5, 12.0]}
        ],
    }
    # B. Forward PWR + paired solid GND return via `return_net`
    cfg_return = {
        **base,
        "power_nets": [
            {
                "net": "PWR",
                "current_a": 5.0,
                "layer_id": 1,
                "source_mm": [4.5, 12.0],
                "sink_mm": [35.5, 12.0],
                "return_net": "GND",
                "return_layer_id": 2,
            }
        ],
    }
    # B2. Explicit negative current_a entry in power_nets (must match return_net identically)
    cfg_neg_explicit = {
        **base,
        "power_nets": [
            {"net": "PWR", "current_a": 5.0, "layer_id": 1, "source_mm": [4.5, 12.0], "sink_mm": [35.5, 12.0]},
            {"net": "GND", "current_a": -5.0, "layer_id": 2, "source_mm": [4.5, 12.0], "sink_mm": [35.5, 12.0]},
        ],
    }

    r_single = run_coupled_simulation(bp_solid, cfg_single)
    r_solid = run_coupled_simulation(bp_solid, cfg_return)
    r_solid_explicit = run_coupled_simulation(bp_solid, cfg_neg_explicit)
    r_split = run_coupled_simulation(bp_split, cfg_return)

    # Verify return_net and explicit negative current_a are numerically identical
    assert float(np.max(np.abs(r_solid.Bmag_uT - r_solid_explicit.Bmag_uT))) < 1e-9
    assert len(r_solid.summary["power_nets"]) == 2
    assert r_solid.summary["power_nets"][1]["is_return_path"] is True

    # Probe |B| directly above trace center (20.0, 12.0) — right above the split slot in bp_split
    ix_mid = int(np.argmin(np.abs(r_solid.obs_xs_mm - 20.0)))
    iy_mid = int(np.argmin(np.abs(r_solid.obs_ys_mm - 12.0)))
    b_single_mid = float(r_single.Bmag_uT[iy_mid, ix_mid])
    b_solid_mid = float(r_solid.Bmag_uT[iy_mid, ix_mid])
    b_split_mid = float(r_split.Bmag_uT[iy_mid, ix_mid])

    # 1. Solid GND return significantly cancels |B| compared to single-conductor forward trace (~27.5% at z=2 mm)
    assert b_solid_mid < 0.78 * b_single_mid
    assert r_solid.summary["magnetic_near_field"]["peak_B_uT"] < 0.78 * r_single.summary["magnetic_near_field"]["peak_B_uT"]

    # 2. Introducing a split slot beneath the trace disrupts return cancellation and elevates |B| above the slot
    assert b_split_mid > 1.20 * b_solid_mid
    assert r_split.summary["magnetic_near_field"]["peak_B_uT"] > 1.35 * r_solid.summary["magnetic_near_field"]["peak_B_uT"]
    assert r_split.summary["emi_split_plane"]["crossing_count"] >= 1


def test_stage3_transient_step_convergence_and_pulse_cli(tmp_path: Path) -> None:
    """2.5D Backward-Euler transient step rises monotonically to <1% of steady-state; pulse CLI works cleanly."""
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))

    # 1. Step response long duration (600 s, dt=10 s) asymptotically converges to steady-state (< 1%)
    tr_step = run_transient_thermal_simulation(bp, cfg, duration_s=600.0, dt_s=10.0, load_mode="step")
    temps = tr_step["T_top_max_c"]
    assert len(temps) == 61
    # Strictly monotonic heating curve
    for i in range(1, len(temps)):
        assert temps[i] >= temps[i - 1] - 1e-6

    t_steady = tr_step["steady_T_top_max_c"]
    t_final = tr_step["T_top_final_c"]
    rel_err = abs(t_final - t_steady) / t_steady
    assert rel_err < 0.01, f"Transient final {t_final} C did not converge within 1% of steady {t_steady} C"
    assert tr_step["tau_63_top_s"] is not None and 5.0 < tr_step["tau_63_top_s"] < 120.0
    assert tr_step["total_thermal_mass_j_k"] > 1.0

    # 2. Pulsed duty-cycle via CLI `eprj3-thermo transient`
    out_json = tmp_path / "pulse_transient.json"
    rc = cli_main(
        [
            "transient",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--duration-s",
            "40",
            "--dt-s",
            "2",
            "--load-mode",
            "pulse",
            "--period-s",
            "10",
            "--duty",
            "0.5",
            "-o",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    tr_pulse = json.loads(out_json.read_text(encoding="utf-8"))
    assert tr_pulse["load_mode"] == "pulse"
    p_temps = tr_pulse["T_top_max_c"]
    # Confirm ON-heating and OFF-cooling ripple exists
    diffs = [p_temps[i] - p_temps[i - 1] for i in range(1, len(p_temps))]
    assert any(d > 1.0 for d in diffs) and any(d < -1.0 for d in diffs)
    assert tr_pulse["T_top_final_c"] < t_steady
