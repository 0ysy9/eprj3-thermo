"""Round-8 offline unit tests:
1. Exact analytical PWM interval average duty conservation & steady-state anchored tau_63.
2. Return-net non-negative ir_drop_mv & automatic source_pad/sink_pad centroid projection.
3. Emissivity bounds & fully adiabatic singular thermal matrix guards (plus pure radiative mode).
4. Zero-CDN transient HTML curve report (strict RFC 8259 allow_nan=False) & CLI directory output.
5. Read-only DC bottleneck trace-widening advisor (Case 1 & Case 2 + Markdown/HTML rendering).
6. MCP 6-tool schema & execution parity (run_design_sweep, run_transient_thermal, nonlinear/auto_heat).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eprj3_thermo.cli import main as cli_main
from eprj3_thermo.optimizer import analyze_dc_bottleneck_tracks
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.report import (
    generate_html_report,
    generate_markdown_report,
    generate_transient_html_report,
)
from eprj3_thermo.solver import (
    merge_sim_config,
    run_coupled_simulation,
    run_transient_thermal_simulation,
)

ROOT = Path(__file__).resolve().parent.parent
CASE1_DIR = ROOT / "fixtures" / "power_stage_2l"
CASE2_DERIVED = ROOT / "fixtures" / "derived"


def test_pwm_exact_interval_duty_and_steady_tau63() -> None:
    """Exact PWM interval average equals D even when D*P is not a multiple of dt_s; short runs don't underestimate tau_63."""
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))

    # 1. P=10 s, D=0.5, dt=2 s -> D*P=5 s straddles step [4, 6] => exact step scales [1, 1, 0.5, 0, 0]
    tr_pwm = run_transient_thermal_simulation(
        bp, cfg, duration_s=30.0, dt_s=2.0, load_mode="pulse", pulse_period_s=10.0, duty_cycle=0.5
    )
    step_scales = tr_pwm["power_scale"][1:]  # 15 intervals covering 3 full 10-second periods
    assert len(step_scales) == 15
    assert step_scales[:5] == [1.0, 1.0, 0.5, 0.0, 0.0]
    for p_idx in range(3):
        period_mean = sum(step_scales[p_idx * 5 : (p_idx + 1) * 5]) / 5.0
        assert abs(period_mean - 0.5) < 1e-12

    # 2. Odd non-divisible duty D=0.37, P=10 s, dt=2 s -> exact period average 0.37
    tr_pwm2 = run_transient_thermal_simulation(
        bp, cfg, duration_s=20.0, dt_s=2.0, load_mode="pulse", pulse_period_s=10.0, duty_cycle=0.37
    )
    scales2 = tr_pwm2["power_scale"][1:]
    assert abs(sum(scales2[:5]) / 5.0 - 0.37) < 1e-12
    assert abs(sum(scales2[5:10]) / 5.0 - 0.37) < 1e-12

    # 3. Short step simulation (10 s << true tau_63 ~ 30 s) must NOT falsely report a tiny tau_63
    tr_short = run_transient_thermal_simulation(bp, cfg, duration_s=10.0, dt_s=2.0, load_mode="step")
    assert tr_short["T_top_final_c"] < 25.0 + 0.632 * (tr_short["steady_T_top_max_c"] - 25.0)
    assert tr_short["tau_63_top_s"] is None

    # 4. Longer step simulation reaches 63.2% of true steady_T_top_max_c cleanly
    tr_long = run_transient_thermal_simulation(bp, cfg, duration_s=120.0, dt_s=5.0, load_mode="step")
    assert tr_long["tau_63_top_s"] is not None
    assert 20.0 < tr_long["tau_63_top_s"] < 45.0


def test_return_net_positive_ir_drop_and_pad_centroid_projection() -> None:
    """When primary net uses source_pad/sink_pad, return_net projects centroids anti-parallel with positive ir_drop_mv."""
    bp = {
        "schema_version": "1.0.0",
        "source_name": "return_pad_proj_2l",
        "board": {
            "outline_mm": [[0.0, 0.0], [40.0, 0.0], [40.0, 24.0], [0.0, 24.0]],
            "cutouts_mm": [],
            "bbox_mm": {"xmin": 0.0, "ymin": 0.0, "xmax": 40.0, "ymax": 24.0, "width": 40.0, "height": 24.0},
        },
        "stackup": [
            {"layer_id": 1, "z_index": 1000, "layer_type": "TOP", "name": "Top Layer", "material": "1oz", "thickness_mm": 0.035},
            {"layer_id": 361, "z_index": 1001, "layer_type": "SUBSTRATE", "name": "Core", "material": "FR4", "thickness_mm": 0.8},
            {"layer_id": 2, "z_index": 9000, "layer_type": "BOTTOM", "name": "Bottom Layer", "material": "1oz", "thickness_mm": 0.035},
        ],
        "copper_layers": [
            {"layer_id": 1, "z_index": 1000, "layer_type": "TOP", "name": "Top Layer", "material": "1oz", "thickness_mm": 0.035},
            {"layer_id": 2, "z_index": 9000, "layer_type": "BOTTOM", "name": "Bottom Layer", "material": "1oz", "thickness_mm": 0.035},
        ],
        "nets": ["PWR", "GND"],
        "components": [],
        "tracks": [
            {"id": "t_pwr", "layer_id": 1, "net": "PWR", "width_mm": 1.5, "points_mm": [[4.0, 12.0], [36.0, 12.0]]}
        ],
        "pads": [
            {
                "id": "p_src",
                "component": "J1",
                "num": "1",
                "net": "PWR",
                "layers": [1],
                "center_mm": [4.0, 12.0],
                "plated_hole_mm": 0.0,
                "polygon_mm": [[3.0, 11.0], [5.0, 11.0], [5.0, 13.0], [3.0, 13.0]],
            },
            {
                "id": "p_snk",
                "component": "J2",
                "num": "1",
                "net": "PWR",
                "layers": [1],
                "center_mm": [36.0, 12.0],
                "plated_hole_mm": 0.0,
                "polygon_mm": [[35.0, 11.0], [37.0, 11.0], [37.0, 13.0], [35.0, 13.0]],
            },
            # Off-axis decoy GND pads far from y=12 (must NOT be chosen by auto-select fallback)
            {
                "id": "gnd_decoy1",
                "component": "M1",
                "num": "1",
                "net": "GND",
                "layers": [2],
                "center_mm": [3.0, 3.0],
                "plated_hole_mm": 0.0,
                "polygon_mm": [[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0]],
            },
            {
                "id": "gnd_decoy2",
                "component": "M2",
                "num": "1",
                "net": "GND",
                "layers": [2],
                "center_mm": [37.0, 21.0],
                "plated_hole_mm": 0.0,
                "polygon_mm": [[36.0, 20.0], [38.0, 20.0], [38.0, 22.0], [36.0, 22.0]],
            },
        ],
        "pours": [
            {
                "id": "gnd_plane",
                "source": "FILL",
                "layer_id": 2,
                "net": "GND",
                "fill": True,
                "stroke_width_mm": 0.0,
                "rings_mm": [[[2.0, 2.0], [38.0, 2.0], [38.0, 22.0], [2.0, 22.0]]],
            }
        ],
        "vias": [],
        "keepouts": [],
        "npth_holes": [],
    }

    cfg_single = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "z_mm": 2.0,
        "power_nets": [{"net": "PWR", "current_a": 5.0, "layer_id": 1, "source_pad": "J1.1", "sink_pad": "J2.1"}],
    }
    cfg_return = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "z_mm": 2.0,
        "power_nets": [
            {
                "net": "PWR",
                "current_a": 5.0,
                "layer_id": 1,
                "source_pad": "J1.1",
                "sink_pad": "J2.1",
                "return_net": "GND",
                "return_layer_id": 2,
            }
        ],
    }

    r_single = run_coupled_simulation(bp, cfg_single)
    r_ret = run_coupled_simulation(bp, cfg_return)

    assert len(r_ret.summary["power_nets"]) == 2
    pn_ret = r_ret.summary["power_nets"][1]
    assert pn_ret["net"] == "GND"
    assert pn_ret["is_return_path"] is True
    assert pn_ret["current_a"] == -5.0
    assert pn_ret["ir_drop_mv"] > 0.0
    assert pn_ret["signed_v_src_mv"] < 0.0
    assert pn_ret["expected_iv_mw"] > 0.0
    assert abs(pn_ret["joule_power_mw"] - pn_ret["expected_iv_mw"]) / pn_ret["expected_iv_mw"] < 1e-3

    # Verify anti-parallel centroid projection cancelled near-field |B| above trace center (20, 12)
    ix_mid = int(np.argmin(np.abs(r_ret.obs_xs_mm - 20.0)))
    iy_mid = int(np.argmin(np.abs(r_ret.obs_ys_mm - 12.0)))
    assert float(r_ret.Bmag_uT[iy_mid, ix_mid]) < 0.78 * float(r_single.Bmag_uT[iy_mid, ix_mid])


def test_emissivity_and_adiabatic_singularity_guards() -> None:
    """Out-of-range emissivity and fully adiabatic zero-heat-sink configs raise ValueError."""
    for bad_eps in (-0.1, 1.2, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="emissivity"):
            merge_sim_config({"emissivity": bad_eps})

    # Fully adiabatic linear config -> singular thermal matrix -> ValueError
    with pytest.raises(ValueError, match="adiabatic"):
        merge_sim_config({"h_top": 0.0, "h_bot": 0.0})

    # Nonlinear enabled but emissivity == 0 with h_top == h_bot == 0 -> still adiabatic -> ValueError
    with pytest.raises(ValueError, match="adiabatic"):
        merge_sim_config({"h_top": 0.0, "h_bot": 0.0, "nonlinear_convection": True, "emissivity": 0.0})

    # Pure vacuum radiative cooling (h_top=0, h_bot=0, nonlinear_convection=True, emissivity=0.85) IS valid & solves!
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    cfg_rad = dict(cfg, h_top=0.0, h_bot=0.0, nonlinear_convection=True, emissivity=0.85)
    res_rad = run_coupled_simulation(bp, cfg_rad)
    assert res_rad.summary["thermal"]["nonlinear_convection"]["converged"] is True
    assert res_rad.summary["thermal"]["T_top_max_c"] > 180.0
    assert res_rad.summary["thermal"]["energy_balance_rel_err"] < 1e-10


def test_transient_html_report_zero_cdn_and_strict_json(tmp_path: Path) -> None:
    """CLI `transient -o <dir>` emits transient_summary.json & zero-CDN strict-JSON transient_report.html."""
    out_dir = tmp_path / "tr_dir"
    rc = cli_main(
        [
            "transient",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--duration-s",
            "60",
            "--dt-s",
            "5",
            "--load-mode",
            "pulse",
            "--period-s",
            "10",
            "--duty",
            "0.5",
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "transient_summary.json").exists()
    html_path = out_dir / "transient_report.html"
    assert html_path.exists()

    html = html_path.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "瞬态热响应" in html
    assert "稳态参考" in html
    assert "τ₆₃%" in html

    # Verify strict RFC 8259 JSON (zero NaN/Inf) even if caller injects NaN into transient dict
    tr_data = json.loads((out_dir / "transient_summary.json").read_text(encoding="utf-8"))
    tr_data["debug_nan"] = float("nan")
    html_clean = generate_transient_html_report(tr_data)
    m = re.search(r"const TR = (\{.*?\});\n", html_clean)
    assert m is not None

    def _reject(tok: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant {tok!r} found in transient HTML")

    parsed = json.loads(m.group(1), parse_constant=_reject)
    assert parsed["debug_nan"] is None
    assert parsed["load_mode"] == "pulse"


def test_dc_bottleneck_trace_widening_advisor_and_reports(tmp_path: Path) -> None:
    """Read-only DC bottleneck advisor pinpoints Case 1 & Case 2 narrow tracks and renders in MD/HTML reports."""
    # 1. Case 1: PWR_DRAIN 1.0 mm narrow neck (j_peak ~ 142.86 A/mm^2 > 35.0)
    bp1 = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg1 = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    res1 = run_coupled_simulation(bp1, cfg1)

    advs1 = res1.summary["dc_bottleneck_advisories"]
    assert len(advs1) == 1
    a1 = advs1[0]
    assert a1["net"] == "PWR_DRAIN"
    assert a1["layer"] == "Top Layer"
    assert a1["track_id"] == "0000000000003002"
    assert a1["current_width_mm"] == 1.0
    assert abs(a1["recommended_width_mm"] - 4.082) < 0.02
    assert a1["estimated_j_reduction_pct"] > 70.0
    assert a1["estimated_local_joule_reduction_pct"] > 70.0

    # Direct optimizer re-export + 6.0 mm upper cap check
    advs_capped = analyze_dc_bottleneck_tracks(
        bp1,
        [{"net": "PWR_DRAIN", "current_a": 10.0, "j_peak_amm2": 500.0, "bottleneck_mm": [15.75, 19.75], "bottleneck_layer": "Top Layer"}],
        res1.grid.layer_cu_thick_m,
        j_limit_amm2=35.0,
    )
    assert len(advs_capped) == 1 and advs_capped[0]["recommended_width_mm"] == 6.0

    # Verify Markdown & HTML reports include the trace-widening advisory
    md1 = generate_markdown_report(res1)
    html1 = generate_html_report(bp1, res1, output_path=tmp_path / "adv_report.html")
    assert "工程优化建议（DC 瓶颈走线加宽顾问）" in md1
    assert "0000000000003002" in md1
    assert "dc_bottleneck_advisories" in html1
    assert "工程优化建议（DC 瓶颈走线加宽）" in html1

    # 2. Case 2: CH32H417 3V3 on Inner2 (0.6096 mm -> ~2.89 mm)
    bp2 = load_board_physics(CASE2_DERIVED / "ch32h417_board_physics.json")
    cfg2 = json.loads((CASE2_DERIVED / "ch32h417_sim_config.json").read_text(encoding="utf-8"))
    res2 = run_coupled_simulation(bp2, cfg2)
    advs2 = res2.summary["dc_bottleneck_advisories"]
    assert len(advs2) == 1
    assert advs2[0]["net"] == "3V3"
    assert advs2[0]["layer"] == "Inner2"
    assert advs2[0]["recommended_width_mm"] > advs2[0]["current_width_mm"]


def test_mcp_round8_tools_schema_and_execution(tmp_path: Path) -> None:
    """Verify MCP exposes run_design_sweep & run_transient_thermal + new solve kwargs (skipped if mcp absent)."""
    try:
        import eprj3_thermo.mcp_server as mcp_mod
    except ImportError:
        pytest.skip("mcp package not installed in minimal offline environment")

    server = mcp_mod.create_mcp_server()
    tools = server._tool_manager._tools
    assert {"run_design_sweep", "run_transient_thermal", "solve_electro_thermal_emi"}.issubset(tools.keys())

    sim_cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))

    # 1. solve_electro_thermal_emi with nonlinear_convection=True & auto_heat=True on CH32H417
    solve_fn = tools["solve_electro_thermal_emi"].fn
    res_nl = solve_fn(
        input_path=str(CASE1_DIR / "power_stage_2l.eprj3"),
        sim_config=sim_cfg,
        nonlinear_convection=True,
        emissivity=0.85,
    )
    assert res_nl["summary"]["thermal"]["nonlinear_convection"]["enabled"] is True
    assert res_nl["summary"]["thermal"]["T_top_max_c"] < 170.0

    res_auto = solve_fn(
        input_path=str(CASE2_DERIVED / "ch32h417_board_physics.json"),
        auto_heat=True,
    )
    assert len(res_auto["summary"]["heat_sources"]) >= 1
    assert res_auto["summary"]["thermal"]["T_top_max_c"] > 60.0

    # 2. run_design_sweep with output_dir
    sweep_dir = tmp_path / "mcp_sweep"
    sweep_res = tools["run_design_sweep"].fn(
        input_path=str(CASE1_DIR / "power_stage_2l.eprj3"),
        sim_config=sim_cfg,
        t_threshold_c=100.0,
        max_vias=25,
        output_dir=str(sweep_dir),
    )
    assert len(sweep_res["variants"]) == 4
    assert (sweep_dir / "sweep_summary.json").exists()
    assert (sweep_dir / "sweep_report.md").exists()

    # 3. run_transient_thermal with output_dir
    tr_dir = tmp_path / "mcp_tr"
    tr_res = tools["run_transient_thermal"].fn(
        input_path=str(CASE1_DIR / "power_stage_2l.eprj3"),
        sim_config=sim_cfg,
        duration_s=40.0,
        dt_s=5.0,
        load_mode="step",
        output_dir=str(tr_dir),
    )
    assert (tr_dir / "transient_summary.json").exists()
    assert (tr_dir / "transient_report.html").exists()
    assert tr_res["tau_63_top_s"] is not None
