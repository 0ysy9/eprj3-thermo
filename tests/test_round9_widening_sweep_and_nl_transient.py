"""Round-9 offline unit tests:
1. DC bottleneck advisor: wide tracks (>=6 mm) never narrowed / zero negative reduction, and faraway/pour necks fall back cleanly.
2. Nonlinear transient thermal response monotonically converges to nonlinear steady-state without overshoot.
3. Complete sim_config validation guards and zero-CDN, XSS-safe, allow_nan=False sweep_report.html.
4. Obstacle-avoiding trace widening planner, before/after electro-thermal evaluation, and writeback_trace_widening safety guards.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from eprj3_thermo.cli import main as cli_main
from eprj3_thermo.optimizer import (
    analyze_dc_bottleneck_tracks,
    evaluate_trace_widening_before_after,
    plan_trace_widening,
)
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.report import (
    generate_html_report,
    generate_markdown_report,
    generate_sweep_html_report,
)
from eprj3_thermo.solver import (
    merge_sim_config,
    run_coupled_simulation,
    run_transient_thermal_simulation,
)
from eprj3_thermo.writeback import _WIDEN_TRACKS_JS, writeback_trace_widening

ROOT = Path(__file__).resolve().parent.parent
CASE1_DIR = ROOT / "fixtures" / "power_stage_2l"


def test_advisor_wide_track_no_narrowing_and_pour_neck_fallback(tmp_path: Path) -> None:
    """Wide tracks (>=6 mm) are never narrowed with negative reduction; bottlenecks far from tracks return pour_or_pad_neck."""
    board_wide = {
        "copper_layers": [{"layer_id": 1, "name": "Top Layer"}],
        "tracks": [
            {"id": "wide_bus", "layer_id": 1, "net": "VIN", "width_mm": 7.0, "points_mm": [[2.0, 10.0], [28.0, 10.0]]},
            {"id": "far_trk", "layer_id": 1, "net": "VOUT", "width_mm": 1.0, "points_mm": [[2.0, 2.0], [10.0, 2.0]]},
        ],
    }
    pn_reports = [
        {
            "net": "VIN",
            "current_a": 20.0,
            "is_return_path": False,
            "j_peak_amm2": 80.0,
            "bottleneck_mm": [15.0, 10.0],
            "bottleneck_layer": "Top Layer",
        },
        {
            "net": "VOUT",
            "current_a": 8.0,
            "is_return_path": False,
            "j_peak_amm2": 70.0,
            "bottleneck_mm": [20.0, 15.0],  # >10 mm away from far_trk -> pour/pad neck!
            "bottleneck_layer": "Top Layer",
        },
    ]

    advs = analyze_dc_bottleneck_tracks(board_wide, pn_reports, [35e-6], j_limit_amm2=35.0, max_track_dist_mm=2.0)
    assert len(advs) == 2

    a_wide = advs[0]
    assert a_wide["advisory_kind"] == "copper_thickness_or_parallel_layer"
    assert a_wide["track_id"] == "wide_bus"
    assert a_wide["current_width_mm"] == 7.0
    assert a_wide["recommended_width_mm"] == 7.0  # Never narrowed down to 6.0 mm!
    assert a_wide["estimated_j_reduction_pct"] == 0.0
    assert a_wide["estimated_local_joule_reduction_pct"] == 0.0

    a_pour = advs[1]
    assert a_pour["advisory_kind"] == "pour_or_pad_neck"
    assert a_pour["track_id"] is None
    assert a_pour["current_width_mm"] is None
    assert a_pour["recommended_width_mm"] is None
    assert a_pour["estimated_j_reduction_pct"] == 0.0

    # Verify Markdown and HTML report render non-track advisories cleanly without TypeError
    bp1 = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg1 = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    res1 = run_coupled_simulation(bp1, cfg1)
    res1.summary["dc_bottleneck_advisories"] = advs
    md = generate_markdown_report(res1)
    html = generate_html_report(bp1, res1, output_path=tmp_path / "non_track_adv.html")
    assert "升级 2oz 铜厚" in md
    assert "局部铺铜颈部" in md
    assert "pour_or_pad_neck" in html


def test_nonlinear_transient_monotonically_converges_to_nonlinear_steady() -> None:
    """With nonlinear_convection=True, step transient rises monotonically and converges to nonlinear steady without overshoot."""
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg_nl = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    cfg_nl["nonlinear_convection"] = True
    cfg_nl["emissivity"] = 0.85

    tr_nl = run_transient_thermal_simulation(bp, cfg_nl, duration_s=300.0, dt_s=10.0, load_mode="step")
    assert tr_nl["nonlinear_convection"] is True
    temps = tr_nl["T_top_max_c"]
    steady_nl = tr_nl["steady_T_top_max_c"]

    # Strictly monotonic heating curve
    for i in range(1, len(temps)):
        assert temps[i] >= temps[i - 1] - 1e-6

    # Must NOT overshoot the nonlinear steady-state asymptote, and must converge within < 2%
    assert max(temps) <= steady_nl + 0.05
    rel_err = abs(tr_nl["T_top_final_c"] - steady_nl) / steady_nl
    assert rel_err < 0.02, f"Nonlinear transient final {tr_nl['T_top_final_c']} vs steady {steady_nl} (err={rel_err:.4f})"
    assert tr_nl["tau_63_top_s"] is not None
    assert 10.0 < tr_nl["tau_63_top_s"] < 30.0


def test_config_validation_and_zero_cdn_sweep_html_report(tmp_path: Path) -> None:
    """Verify Round-9 config validation guards and zero-CDN, XSS-safe, allow_nan=False sweep_report.html."""
    for bad_cfg in (
        {"j_limit_amm2": 0.0},
        {"j_limit_amm2": -5.0},
        {"j_limit_amm2": float("nan")},
        {"j_limit_amm2": True},
        {"electro_thermal_max_iter": 0},
        {"electro_thermal_max_iter": -1},
        {"electro_thermal_max_iter": True},
        {"nonlinear_max_iter": 0},
        {"nonlinear_max_iter": -3},
        {"nonlinear_max_iter": False},
        {"electro_thermal_tol_c": 0.0},
        {"electro_thermal_tol_c": -0.2},
        {"electro_thermal_tol_c": float("inf")},
        {"nonlinear_tol_c": 0.0},
        {"nonlinear_tol_c": -0.1},
        {"nonlinear_tol_c": float("nan")},
    ):
        with pytest.raises(ValueError):
            merge_sim_config(bad_cfg)

    sweep_dir = tmp_path / "sweep_html_out"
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
    assert (sweep_dir / "sweep_summary.json").exists()
    assert (sweep_dir / "sweep_report.md").exists()
    html_path = sweep_dir / "sweep_report.html"
    assert html_path.exists()

    html = html_path.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "<svg viewBox=" in html
    assert "四方案工艺选型对比" in html

    # Strict RFC 8259 JSON (no NaN) & XSS escaping test
    sw_data = json.loads((sweep_dir / "sweep_summary.json").read_text(encoding="utf-8"))
    sw_data["source_name"] = 'board_<0>&<img src=x onerror=alert(1)>'
    sw_data["debug_nan"] = float("nan")
    html_sec = generate_sweep_html_report(sw_data)
    assert "<img src=x" not in html_sec
    assert "function escHtml(" in html_sec

    m = re.search(r"const SWEEP = (\{.*?\});\n", html_sec)
    assert m is not None

    def _reject(tok: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant {tok!r} in sweep HTML")

    parsed = json.loads(m.group(1), parse_constant=_reject)
    assert parsed["debug_nan"] is None


def test_trace_widening_obstacle_clearance_evaluation_and_writeback_guards(tmp_path: Path) -> None:
    """Verify obstacle-constrained trace widening, Before/After electro-thermal gains, and writeback safety guards."""
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    before = run_coupled_simulation(bp, cfg)

    # 1. Case 1 unobstructed widening + offline Before/After evaluation
    plan1 = plan_trace_widening(bp, before, clearance_mm=0.25, board_edge_margin_mm=0.5, max_width_mm=6.0)
    assert plan1["status"] == "planned"
    assert plan1["planned_count"] == 1
    pt = plan1["planned_tracks"][0]
    assert pt["track_id"] == "0000000000003002"
    assert abs(pt["target_width_mm"] - 4.082) < 0.02

    ev1 = evaluate_trace_widening_before_after(bp, cfg, plan1, before_result=before)
    comp = ev1["comparison"]
    assert comp["tracks_widened"] == 1
    assert comp["ir_drop_after_mv"] < comp["ir_drop_before_mv"] - 5.0
    assert comp["j_peak_after_amm2"] < comp["j_peak_before_amm2"] - 30.0
    assert comp["T_top_after_c"] < comp["T_top_before_c"] - 5.0

    # 2. Same-layer parallel foreign track constrains safe_max_width_mm cleanly (zero foreign short)
    bp_near = copy.deepcopy(bp)
    # Narrow neck runs along y=20, x in [12..18]; place foreign track at y=21.5, width=0.4 (edge dist = 1.30 mm)
    # => safe_max_width = 2 * (1.30 - 0.25) = 2.10 mm < recommended 4.082 mm
    bp_near["tracks"].append(
        {
            "id": "foreign_guard_trk",
            "kind": "LINE",
            "layer_id": 1,
            "net": "GATE_DRV",
            "width_mm": 0.4,
            "points_mm": [[12.0, 21.5], [18.0, 21.5]],
        }
    )
    plan_clamped = plan_trace_widening(bp_near, before, clearance_mm=0.25, board_edge_margin_mm=0.5, max_width_mm=6.0)
    assert plan_clamped["status"] == "planned"
    assert abs(plan_clamped["planned_tracks"][0]["target_width_mm"] - 2.10) < 0.02

    # 3. Tight foreign track leaves <= 0.05 mm widening headroom -> skipped_clearance (0 planned)
    bp_tight = copy.deepcopy(bp)
    bp_tight["tracks"].append(
        {
            "id": "foreign_tight_trk",
            "kind": "LINE",
            "layer_id": 1,
            "net": "GATE_DRV",
            "width_mm": 0.4,
            "points_mm": [[12.0, 20.95], [18.0, 20.95]],  # edge dist = 0.75 mm => safe_max = 1.00 mm
        }
    )
    plan_skip = plan_trace_widening(bp_tight, before, clearance_mm=0.25, board_edge_margin_mm=0.5, max_width_mm=6.0)
    assert plan_skip["status"] == "skipped_clearance"
    assert plan_skip["planned_count"] == 0
    assert len(plan_skip["skipped_tracks"]) == 1

    # 4. writeback_trace_widening path safety guards & official API script structure
    src_copy = tmp_path / "src_proj"
    import shutil

    shutil.copytree(CASE1_DIR, src_copy)
    src_eprj = src_copy / "power_stage_2l.eprj3"

    # In-place mutation without manifest -> ValueError
    with pytest.raises(ValueError, match="in-place"):
        writeback_trace_widening(src_eprj, src_copy, plan1["planned_tracks"], allow_existing_copy=True)
    # Parent directory containment -> ValueError
    with pytest.raises(ValueError, match="overlapping"):
        writeback_trace_widening(src_eprj, tmp_path, plan1["planned_tracks"])
    # Child directory containment -> ValueError
    with pytest.raises(ValueError, match="overlapping"):
        writeback_trace_widening(src_eprj, src_copy / "sub_out", plan1["planned_tracks"])
    # Regular file path -> ValueError
    not_a_dir = tmp_path / "plain_file.txt"
    not_a_dir.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        writeback_trace_widening(src_eprj, not_a_dir, plan1["planned_tracks"])
    # Non-empty unrelated directory without manifest -> ValueError & original file untouched
    unrelated = tmp_path / "unrelated_dir"
    unrelated.mkdir()
    sentinel = unrelated / "important.txt"
    sentinel.write_text("precious", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to overwrite non-empty directory"):
        writeback_trace_widening(src_eprj, unrelated, plan1["planned_tracks"])
    assert sentinel.read_text(encoding="utf-8") == "precious"

    # Empty planned_tracks on clean new copy -> skipped_empty without invoking CLI
    clean_out = tmp_path / "clean_empty_out"
    res_empty = writeback_trace_widening(src_eprj, clean_out, [])
    assert res_empty["status"] == "skipped_empty"
    assert res_empty["modified_count"] == 0

    # Verify _WIDEN_TRACKS_JS invokes official pcb_PrimitiveLine.modify + save API
    assert "eda.pcb_PrimitiveLine.get(" in _WIDEN_TRACKS_JS
    assert "eda.pcb_PrimitiveLine.modify(" in _WIDEN_TRACKS_JS
    assert "eda.pcb_Document.save()" in _WIDEN_TRACKS_JS
