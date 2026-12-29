"""Round-10 offline unit tests:
1. Cross-directory `allow_existing_copy=True` safety guard (rejects non-empty unmanaged dir, populates empty dir).
2. `writeback_trace_widening` multi-round ECO rollback (partial stale removal + full empty restoration via mock CLI).
3. `plan_trace_widening` skips `ARC` primitives, maintains mutual clearance for multi-track batch widening, and uses analytical via/NPTH clearance.
4. CLI `widen` subcommand, `run --widen-tracks --dfm-audit` joint ECO + DFM flow, strict RFC 8259 JSON, and 8-tool MCP schema.
5. `audit_electrical_thermal_dfm` IPC-2152 / IPC-2221B pass on clean board and exact multi-category violation detection on faulty HV/DFM board.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from eprj3_thermo import writeback as wb_mod
from eprj3_thermo.cli import main as cli_main
from eprj3_thermo.dfm import audit_electrical_thermal_dfm, ipc2221b_min_clearance_mm
from eprj3_thermo.optimizer import plan_trace_widening
from eprj3_thermo.parser import MM_TO_MIL, load_board_physics
from eprj3_thermo.report import dumps_strict_json
from eprj3_thermo.solver import run_coupled_simulation
from eprj3_thermo.writeback import (
    MANIFEST_FILENAME,
    TRACK_MANIFEST_FILENAME,
    _prepare_isolated_copy_dir,
    writeback_trace_widening,
)

ROOT = Path(__file__).resolve().parent.parent
CASE1_DIR = ROOT / "fixtures" / "power_stage_2l"


def _make_minimal_epcb2(track_widths_mil: dict[str, float]) -> str:
    lines = [
        '{"type":"DOCHEAD","id":"h1","ticket":1}||{"docType":"PCB"}|',
    ]
    tk = 10
    for tid, w_mil in track_widths_mil.items():
        tk += 1
        inner = json.dumps({"net": "PWR_DRAIN", "layerId": 1, "width": w_mil}, allow_nan=False)
        lines.append(f'{{"type":"LINE","id":"{tid}","ticket":{tk}}}||{inner}|')
    return "\n".join(lines) + "\n"


def test_cross_dir_allow_existing_copy_safety_guards(tmp_path: Path) -> None:
    """When out_dir != src_dir and allow_existing_copy=True, reject non-empty unmanaged dir and populate empty dir."""
    src = tmp_path / "src_proj"
    (src / "pcb").mkdir(parents=True)
    (src / "demo.eprj3").write_text("{}\n", encoding="utf-8")
    (src / "pcb" / "PCB1.epcb2").write_text(_make_minimal_epcb2({"t1": 39.37}), encoding="utf-8")

    # 1. Non-empty unmanaged directory (even containing another .eprj3!) must be rejected
    other_proj = tmp_path / "other_user_project"
    (other_proj / "pcb").mkdir(parents=True)
    sentinel = other_proj / "other.eprj3"
    sentinel.write_text('{"important": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty unmanaged directory"):
        _prepare_isolated_copy_dir(src, other_proj, TRACK_MANIFEST_FILENAME, allow_existing_copy=True)
    assert sentinel.read_text(encoding="utf-8") == '{"important": true}\n'

    # 2. Existing empty directory with allow_existing_copy=True is cleanly populated from src_dir
    empty_out = tmp_path / "empty_out"
    empty_out.mkdir()
    out_dir, manifest_path = _prepare_isolated_copy_dir(
        src, empty_out, TRACK_MANIFEST_FILENAME, allow_existing_copy=True
    )
    assert out_dir == empty_out.resolve()
    assert manifest_path == out_dir / TRACK_MANIFEST_FILENAME
    assert (out_dir / "demo.eprj3").exists()
    assert (out_dir / "pcb" / "PCB1.epcb2").exists()

    # 3. Managed directory (carrying .eprj3-thermo-vias.json) is allowed for joint track ECO
    (out_dir / MANIFEST_FILENAME).write_text('{"eco_round": 1, "vias": []}\n', encoding="utf-8")
    out_dir2, _ = _prepare_isolated_copy_dir(
        src, empty_out, TRACK_MANIFEST_FILENAME, allow_existing_copy=True
    )
    assert out_dir2 == out_dir
    assert (out_dir2 / MANIFEST_FILENAME).exists()


def test_writeback_trace_widening_eco_rollback_and_empty_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Round-1 widen -> Round-2 partial stale rollback -> Round-3 empty full restore -> Round-4 skip."""
    src = tmp_path / "src_proj"
    (src / "pcb").mkdir(parents=True)
    (src / "demo.eprj3").write_text("{}\n", encoding="utf-8")
    init_mil = round(1.0 * MM_TO_MIL, 3)
    (src / "pcb" / "PCB1.epcb2").write_text(
        _make_minimal_epcb2({"t1": init_mil, "t2": init_mil}), encoding="utf-8"
    )
    copy_dir = tmp_path / "eco_copy"

    # Stateful mock CLI that updates the real .epcb2 file on disk inside copy_dir
    live_widths: dict[str, float] = {"t1": init_mil, "t2": init_mil}
    cli_calls: list[list[str]] = []

    def fake_run_cli(cli_bin: str, args: list[str], timeout: int = 120) -> dict[str, Any]:
        cli_calls.append(list(args))
        cmd = args[0]
        if cmd == "open":
            return {"ok": True, "value": {"sessionId": "sess-mock-1", "mode": "headless"}}
        if cmd == "invoke":
            arg_idx = args.index("--args") + 1
            payload = json.loads(args[arg_idx])
            modified = []
            for item in payload["tracks"]:
                tid = item["id"]
                before_mil = live_widths[tid]
                target_mil = float(item["targetWidthMil"])
                live_widths[tid] = target_mil
                modified.append(
                    {
                        "id": tid,
                        "net": item.get("net", "PWR_DRAIN"),
                        "beforeWidthMil": before_mil,
                        "targetWidthMil": target_mil,
                        "afterWidthMil": target_mil,
                    }
                )
            (copy_dir / "pcb" / "PCB1.epcb2").write_text(
                _make_minimal_epcb2(live_widths), encoding="utf-8"
            )
            return {"ok": True, "value": {"modified": modified, "saved": True}}
        if cmd == "session" and args[1] == "close":
            return {"ok": True, "value": {"closed": True}}
        if cmd == "session" and args[1] == "list":
            return {"ok": True, "value": []}
        raise AssertionError(f"Unexpected CLI invocation: {args}")

    monkeypatch.setattr(wb_mod, "_run_cli", fake_run_cli)

    # Round 1: widen t1 -> 3.0 mm and t2 -> 2.5 mm
    r1 = writeback_trace_widening(
        src / "demo.eprj3",
        copy_dir,
        [
            {"track_id": "t1", "net": "PWR_DRAIN", "layer": "Top Layer", "current_width_mm": 1.0, "target_width_mm": 3.0},
            {"track_id": "t2", "net": "PWR_DRAIN", "layer": "Top Layer", "current_width_mm": 1.0, "target_width_mm": 2.5},
        ],
    )
    assert r1["status"] == "written"
    assert r1["eco_round"] == 1
    assert r1["modified_count"] == 2
    assert r1["restored_count"] == 0
    assert r1["disk_verified_count"] == 2
    manifest1 = json.loads((copy_dir / TRACK_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert len(manifest1["tracks"]) == 2
    assert all(abs(t["original_width_mm"] - 1.0) < 1e-3 for t in manifest1["tracks"])

    # Round 2: keep t1 (3.5 mm), remove t2 -> t2 MUST be rolled back to 1.0 mm on disk!
    r2 = writeback_trace_widening(
        src / "demo.eprj3",
        copy_dir,
        [
            {"track_id": "t1", "net": "PWR_DRAIN", "layer": "Top Layer", "current_width_mm": 3.0, "target_width_mm": 3.5},
        ],
        allow_existing_copy=True,
    )
    assert r2["status"] == "written"
    assert r2["eco_round"] == 2
    assert r2["modified_count"] == 1
    assert r2["restored_count"] == 1
    assert r2["disk_verified_count"] == 2
    assert abs(live_widths["t1"] - round(3.5 * MM_TO_MIL, 3)) < 0.05
    assert abs(live_widths["t2"] - init_mil) < 0.05
    manifest2 = json.loads((copy_dir / TRACK_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert len(manifest2["tracks"]) == 1
    assert manifest2["tracks"][0]["track_id"] == "t1"
    assert abs(manifest2["tracks"][0]["original_width_mm"] - 1.0) < 1e-3  # Preserved Round-1 original width!

    # Round 3: empty planned_tracks -> MUST restore remaining t1 back to 1.0 mm, empty manifest, status=restored_empty
    r3 = writeback_trace_widening(
        src / "demo.eprj3",
        copy_dir,
        [],
        allow_existing_copy=True,
    )
    assert r3["status"] == "restored_empty"
    assert r3["eco_round"] == 3
    assert r3["modified_count"] == 0
    assert r3["restored_count"] == 1
    assert r3["disk_verified_count"] == 1
    assert abs(live_widths["t1"] - init_mil) < 0.05
    manifest3 = json.loads((copy_dir / TRACK_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest3["eco_round"] == 3
    assert manifest3["tracks"] == []

    # Round 4: empty planned_tracks with already-empty manifest -> skipped_empty without invoking CLI
    calls_before_r4 = len(cli_calls)
    r4 = writeback_trace_widening(
        src / "demo.eprj3",
        copy_dir,
        [],
        allow_existing_copy=True,
    )
    assert r4["status"] == "skipped_empty"
    assert r4["eco_round"] == 3
    assert r4["restored_count"] == 0
    assert len(cli_calls) == calls_before_r4


def test_plan_trace_widening_skips_arc_and_preserves_batch_mutual_clearance() -> None:
    """ARC primitives are skipped safely; multi-track same-batch widening never violates mutual clearance_mm."""
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    sim_res = run_coupled_simulation(bp, cfg)

    # 1. ARC track must be skipped with status == skipped_unsupported_kind
    bp_arc = copy.deepcopy(bp)
    for t in bp_arc["tracks"]:
        if t["id"] == "0000000000003002":
            t["kind"] = "ARC"
    plan_arc = plan_trace_widening(bp_arc, sim_res, clearance_mm=0.25)
    assert plan_arc["planned_count"] == 0
    assert plan_arc["status"] == "skipped_unsupported_kind"
    assert len(plan_arc["skipped_tracks"]) == 1
    assert plan_arc["skipped_tracks"][0]["status"] == "skipped_unsupported_kind"
    assert plan_arc["skipped_tracks"][0]["kind"] == "ARC"

    # 2. Two parallel foreign-net LINE tracks widened in the SAME batch (center distance = 3.0 mm, clearance = 0.25 mm)
    bp_pair = {
        "board": {
            "outline_mm": [[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]],
            "cutouts_mm": [],
        },
        "copper_layers": [{"layer_id": 1, "name": "Top Layer"}],
        "tracks": [
            {
                "id": "trk_a",
                "kind": "LINE",
                "layer_id": 1,
                "net": "BUS_A",
                "width_mm": 1.0,
                "points_mm": [[5.0, 10.0], [35.0, 10.0]],
            },
            {
                "id": "trk_b",
                "kind": "LINE",
                "layer_id": 1,
                "net": "BUS_B",
                "width_mm": 1.0,
                "points_mm": [[5.0, 13.0], [35.0, 13.0]],
            },
        ],
        "vias": [],
        "pads": [],
        "pours": [],
        "keepouts": [],
        "npth_holes": [],
    }
    fake_sim = copy.deepcopy(sim_res)
    fake_sim.summary["dc_bottleneck_advisories"] = [
        {
            "advisory_kind": "track",
            "net": "BUS_A",
            "track_id": "trk_a",
            "layer": "Top Layer",
            "layer_id": 1,
            "current_width_mm": 1.0,
            "recommended_width_mm": 4.0,
        },
        {
            "advisory_kind": "track",
            "net": "BUS_B",
            "track_id": "trk_b",
            "layer": "Top Layer",
            "layer_id": 1,
            "current_width_mm": 1.0,
            "recommended_width_mm": 4.0,
        },
    ]
    plan_pair = plan_trace_widening(bp_pair, fake_sim, clearance_mm=0.25, board_edge_margin_mm=0.5, max_width_mm=6.0)
    assert plan_pair["planned_count"] == 2
    widths = {p["track_id"]: p["target_width_mm"] for p in plan_pair["planned_tracks"]}
    edge_gap = 3.0 - 0.5 * widths["trk_a"] - 0.5 * widths["trk_b"]
    assert edge_gap >= 0.25 - 1e-3, f"Batch widening violated clearance: widths={widths}, gap={edge_gap:.4f} mm"

    # 3. Analytical segment-to-circle via clearance catches a tiny foreign via at exact mid-segment (x=20.03, y=11.0)
    bp_via = copy.deepcopy(bp_pair)
    bp_via["tracks"] = [bp_via["tracks"][0]]
    bp_via["vias"] = [{"id": "tiny_v", "net": "GND", "center_mm": [20.03, 11.1], "via_diameter_mm": 0.4, "layers": [1]}]
    fake_sim.summary["dc_bottleneck_advisories"] = [fake_sim.summary["dc_bottleneck_advisories"][0]]
    plan_via = plan_trace_widening(bp_via, fake_sim, clearance_mm=0.25, board_edge_margin_mm=0.5, max_width_mm=6.0)
    # Distance from y=10.0 to via at y=11.1 (r=0.2) is 0.90 mm -> safe_max = 2 * (0.90 - 0.25) = 1.30 mm
    assert plan_via["planned_count"] == 1
    assert abs(plan_via["planned_tracks"][0]["target_width_mm"] - 1.30) < 0.01

    # 4. Strict RFC 8259 JSON helper replaces NaN/Inf with null
    raw = dumps_strict_json({"a": float("nan"), "b": float("inf"), "c": 1.25})
    assert "NaN" not in raw and "Infinity" not in raw
    parsed = json.loads(raw)
    assert parsed == {"a": None, "b": None, "c": 1.25}


def test_cli_widen_joint_run_dfm_and_8tool_mcp(tmp_path: Path) -> None:
    """Verify CLI `widen`, `run --widen-tracks --dfm-audit`, default opt-in parity, and 8-tool MCP schema."""
    # 1. CLI widen --eval-before-after
    widen_json = tmp_path / "widen_out.json"
    rc = cli_main(
        [
            "widen",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--eval-before-after",
            "-o",
            str(widen_json),
        ]
    )
    assert rc == 0
    wdata = json.loads(widen_json.read_text(encoding="utf-8"))
    assert wdata["plan"]["planned_count"] == 1
    assert wdata["comparison"]["ir_drop_after_mv"] < wdata["comparison"]["ir_drop_before_mv"] - 5.0
    assert wdata["comparison"]["T_top_after_c"] < wdata["comparison"]["T_top_before_c"] - 5.0

    # 2. CLI run --widen-tracks --dfm-audit (joint ECO + IPC-2152/2221B audit)
    joint_dir = tmp_path / "joint_run_out"
    rc_j = cli_main(
        [
            "run",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--threshold",
            "100",
            "--max-vias",
            "25",
            "--widen-tracks",
            "--dfm-audit",
            "-o",
            str(joint_dir),
        ]
    )
    assert rc_j == 0
    jsum = json.loads((joint_dir / "summary.json").read_text(encoding="utf-8"))
    stages = jsum["joint_eco"]["stages"]
    assert stages["before"]["T_top_max_c"] == 194.01
    assert stages["vias_only"]["T_top_max_c"] == 155.83
    assert stages["vias_and_widening"]["T_top_max_c"] < stages["vias_only"]["T_top_max_c"]
    assert stages["vias_and_widening"]["primary_ir_drop_mv"] < stages["before"]["primary_ir_drop_mv"]
    assert jsum["dfm_audit"]["pass"] is False
    assert jsum["dfm_audit"]["violation_counts"]["total"] >= 2

    html_j = (joint_dir / "thermal_emi_report.html").read_text(encoding="utf-8")
    md_j = (joint_dir / "report.md").read_text(encoding="utf-8")
    assert "http://" not in html_j and "https://" not in html_j
    assert "联合 ECO 闭环对比" in md_j
    assert "IPC-2152 / IPC-2221B" in md_j
    assert "dfm-section" in html_j

    # Strict RFC 8259 embedded JSON in HTML
    m = re.search(r"const DATA = (\{.*?\});\n", html_j)
    assert m is not None

    def _reject(tok: str) -> Any:
        raise AssertionError(f"Non-standard JSON token {tok!r}")

    json.loads(m.group(1), parse_constant=_reject)

    # 3. Default `run` WITHOUT opt-in flags keeps exact baseline schema & Case 1 parity
    base_dir = tmp_path / "base_run_out"
    rc_b = cli_main(
        [
            "run",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--threshold",
            "100",
            "--max-vias",
            "25",
            "-o",
            str(base_dir),
        ]
    )
    assert rc_b == 0
    bsum = json.loads((base_dir / "summary.json").read_text(encoding="utf-8"))
    assert "joint_eco" not in bsum
    assert "dfm_audit" not in bsum
    assert bsum["comparison"]["T_top_before_c"] == 194.01
    assert bsum["comparison"]["T_top_after_c"] == 155.83

    # 4. 8-tool MCP server schema & execution (skip gracefully if optional `mcp` package not installed)
    mcp_mod = pytest.importorskip("eprj3_thermo.mcp_server")
    srv = mcp_mod.create_mcp_server()
    tools = srv._tool_manager._tools
    expected_8 = {
        "parse_board_physics",
        "solve_electro_thermal_emi",
        "plan_and_writeback_vias",
        "get_default_sim_config",
        "run_design_sweep",
        "run_transient_thermal",
        "plan_trace_widening",
        "writeback_trace_widening",
    }
    assert expected_8.issubset(set(tools.keys()))
    w_mcp = tools["plan_trace_widening"].fn(
        input_path=str(CASE1_DIR / "power_stage_2l.eprj3"),
        sim_config=json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8")),
        evaluate_before_after=True,
    )
    assert w_mcp["plan"]["planned_count"] == 1
    assert w_mcp["comparison"]["delta_ir_drop_mv"] < -5.0


def test_audit_electrical_thermal_dfm_clean_vs_faulty_hv_board() -> None:
    """Verify IPC-2152 / IPC-2221B DFM audit passes clean board and catches all 5 violation categories on faulty HV board."""
    # Verify IPC-2221B Table 6-1 clearance stepping
    assert ipc2221b_min_clearance_mm(12.0, "B4", 0.20) == 0.20
    assert ipc2221b_min_clearance_mm(200.0, "B4", 0.20) == 0.40
    assert ipc2221b_min_clearance_mm(400.0, "B4", 0.20) == 0.80
    assert ipc2221b_min_clearance_mm(400.0, "B2", 0.20) == 2.50
    assert ipc2221b_min_clearance_mm(1000.0, "B4", 0.20) > 2.30

    # 1. Clean low-power, wide-trace, well-spaced 2-layer board -> PASS 100/100
    bp_clean: dict[str, Any] = {
        "source_name": "clean_demo.eprj3",
        "board": {
            "bbox_mm": {"xmin": 0.0, "ymin": 0.0, "xmax": 40.0, "ymax": 30.0, "width": 40.0, "height": 30.0},
            "outline_mm": [[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]],
            "cutouts_mm": [],
        },
        "copper_layers": [
            {"layer_id": 1, "name": "Top Layer", "thickness_mm": 0.035, "z_index": 0},
            {"layer_id": 2, "name": "Bottom Layer", "thickness_mm": 0.035, "z_index": 2},
        ],
        "stackup": [
            {"z_index": 0, "kind": "copper", "layer_id": 1, "thickness_mm": 0.035},
            {"z_index": 1, "kind": "dielectric", "thickness_mm": 1.53},
            {"z_index": 2, "kind": "copper", "layer_id": 2, "thickness_mm": 0.035},
        ],
        "nets": ["VIN", "GND"],
        "tracks": [
            {
                "id": "t_vin",
                "kind": "LINE",
                "layer_id": 1,
                "net": "VIN",
                "width_mm": 3.0,
                "points_mm": [[5.0, 15.0], [35.0, 15.0]],
            },
            {
                "id": "t_gnd",
                "kind": "LINE",
                "layer_id": 1,
                "net": "GND",
                "width_mm": 2.0,
                "points_mm": [[5.0, 22.0], [35.0, 22.0]],
            },
        ],
        "vias": [
            {"id": "v_ok1", "net": "GND", "center_mm": [10.0, 22.0], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.65, "layers": [1, 2]},
            {"id": "v_ok2", "net": "GND", "center_mm": [14.0, 22.0], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.65, "layers": [1, 2]},
        ],
        "pads": [],
        "pours": [],
        "keepouts": [],
        "npth_holes": [],
        "components": [],
    }
    cfg_clean = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 1.0,
        "heat_sources": [{"name": "U_LOW", "power_w": 0.3, "region_mm": [18.0, 13.0, 22.0, 17.0], "layer_id": 1}],
        "power_nets": [
            {
                "net": "VIN",
                "current_a": 1.0,
                "layer_id": 1,
                "source_region_mm": [4.5, 14.0, 6.0, 16.0],
                "sink_region_mm": [34.0, 14.0, 35.5, 16.0],
            }
        ],
    }
    res_clean = run_coupled_simulation(bp_clean, cfg_clean)
    audit_clean = audit_electrical_thermal_dfm(
        bp_clean, res_clean, max_temp_c=105.0, min_clearance_mm=0.20, min_edge_margin_mm=0.50, net_voltages={"VIN": 24.0, "GND": 0.0}
    )
    assert audit_clean["pass"] is True
    assert audit_clean["score_100"] == 100
    assert audit_clean["violation_counts"]["total"] == 0

    # 2. Faulty board injecting ALL 5 violation categories simultaneously:
    #    - Overtemp (high power > 105 C)
    #    - IPC-2152 overcurrent (narrow 0.5 mm track carrying 5 A -> ~285 A/mm2)
    #    - IPC-2221B HV clearance (400 V HV_BUS vs GND separated by only 0.45 mm < 0.80 mm B4!)
    #    - Board edge clearance (track at y=0.35 mm, edge gap = 0.10 mm < 0.50 mm)
    #    - Drill DFM (thin annular ring 0.05 mm < 0.125 mm + tight hole wall spacing 0.10 mm < 0.25 mm)
    bp_faulty = copy.deepcopy(bp_clean)
    bp_faulty["nets"] = ["HV_BUS", "GND"]
    bp_faulty["tracks"] = [
        {
            "id": "t_hv_narrow",
            "kind": "LINE",
            "layer_id": 1,
            "net": "HV_BUS",
            "width_mm": 0.5,
            "points_mm": [[5.0, 15.0], [35.0, 15.0]],
        },
        {
            "id": "t_gnd_too_close",
            "kind": "LINE",
            "layer_id": 1,
            "net": "GND",
            "width_mm": 0.5,
            "points_mm": [[5.0, 15.95], [35.0, 15.95]],  # edge gap = 0.45 mm (< 0.80 mm for 400V B4!)
        },
        {
            "id": "t_hv_edge",
            "kind": "LINE",
            "layer_id": 1,
            "net": "HV_BUS",
            "width_mm": 0.5,
            "points_mm": [[5.0, 0.35], [20.0, 0.35]],  # edge gap = 0.10 mm (< 0.50 mm!)
        },
    ]
    bp_faulty["vias"] = [
        {"id": "v_thin_ring", "net": "GND", "center_mm": [10.0, 24.0], "hole_diameter_mm": 0.40, "via_diameter_mm": 0.50, "layers": [1, 2]},
        {"id": "v_too_close", "net": "GND", "center_mm": [10.50, 24.0], "hole_diameter_mm": 0.40, "via_diameter_mm": 0.70, "layers": [1, 2]},
    ]
    cfg_faulty = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 1.0,
        "heat_sources": [{"name": "Q_HOT", "power_w": 3.5, "region_mm": [18.0, 13.0, 22.0, 17.0], "layer_id": 1}],
        "power_nets": [
            {
                "net": "HV_BUS",
                "current_a": 5.0,
                "layer_id": 1,
                "source_region_mm": [4.5, 14.5, 6.0, 15.5],
                "sink_region_mm": [34.0, 14.5, 35.5, 15.5],
            }
        ],
    }
    res_faulty = run_coupled_simulation(bp_faulty, cfg_faulty)
    audit_faulty = audit_electrical_thermal_dfm(
        bp_faulty,
        res_faulty,
        max_temp_c=105.0,
        min_clearance_mm=0.20,
        min_edge_margin_mm=0.50,
        net_voltages={"HV_BUS": 400.0, "GND": 0.0},
    )
    assert audit_faulty["pass"] is False
    assert audit_faulty["score_100"] < 50
    by_cat = audit_faulty["violation_counts"]["by_category"]
    assert by_cat["thermal_overtemp"] >= 1
    assert by_cat["ipc2152_overcurrent"] >= 1
    assert by_cat["ipc2221b_clearance"] >= 1
    assert by_cat["board_edge_clearance"] >= 1
    assert by_cat["drill_dfm"] >= 2  # both thin annular ring & hole-wall spacing!
    assert len(audit_faulty["recommendations"]) >= 4
