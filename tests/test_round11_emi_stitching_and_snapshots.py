"""Round-11 offline unit tests:
1. `plan_emi_stitching_vias` + `evaluate_emi_stitching_before_after`: split-plane 4-layer return-path board
   achieves 0 foreign-net conflicts, significant |B|_max & split-gap |B| drop, thermal & return IR-Drop gain,
   and `aluminum_mcpcb` auto-guard (`skipped_mcpcb`).
2. `writeback_emi_vias` (mock CLI on real `.eprj3` copy): independent `.eprj3-thermo-emi-vias.json` two-round
   idempotent update + empty-list clearing without disturbing `.eprj3-thermo-vias.json` or `.eprj3-thermo-tracks.json`.
3. `render_multiphysics_snapshots`: valid PNG magic headers & dimensions for 3 baseline images and 4 with `after_result`,
   strict RFC 8259 JSON manifest (zero NaN/Inf, zero absolute paths).
4. CLI `emi-fix`, `snapshots`, 3-field `run --widen-tracks --emi-stitching --export-snapshots`, and 10-tool MCP handshake.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from eprj3_thermo import writeback as wb_mod
from eprj3_thermo.cli import main as cli_main
from eprj3_thermo.optimizer import (
    evaluate_before_after,
    evaluate_emi_stitching_before_after,
    plan_emi_stitching_vias,
    plan_thermal_vias,
)
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.report import render_multiphysics_snapshots
from eprj3_thermo.solver import run_coupled_simulation
from eprj3_thermo.writeback import (
    EMI_MANIFEST_FILENAME,
    MANIFEST_FILENAME,
    TRACK_MANIFEST_FILENAME,
    _count_live_vias_on_disk,
    writeback_emi_vias,
)

ROOT = Path(__file__).resolve().parent.parent
CASE1_DIR = ROOT / "fixtures" / "power_stage_2l"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_4l_split_gnd_board() -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct a realistic 4-layer board with a split Inner1 GND plane above a solid Inner2 GND plane."""
    bp: dict[str, Any] = {
        "source_name": "emi_4l_split.eprj3",
        "board": {
            "bbox_mm": {"xmin": 0.0, "ymin": 0.0, "xmax": 40.0, "ymax": 24.0, "width": 40.0, "height": 24.0},
            "outline_mm": [[0.0, 0.0], [40.0, 0.0], [40.0, 24.0], [0.0, 24.0]],
            "cutouts_mm": [],
        },
        "copper_layers": [
            {"layer_id": 1, "name": "Top Layer", "thickness_mm": 0.035, "z_index": 0},
            {"layer_id": 15, "name": "Inner1 (GND Split)", "thickness_mm": 0.035, "z_index": 2},
            {"layer_id": 16, "name": "Inner2 (GND Solid)", "thickness_mm": 0.035, "z_index": 4},
            {"layer_id": 2, "name": "Bottom Layer", "thickness_mm": 0.035, "z_index": 6},
        ],
        "stackup": [
            {"z_index": 0, "kind": "copper", "layer_id": 1, "thickness_mm": 0.035},
            {"z_index": 1, "kind": "dielectric", "thickness_mm": 0.2},
            {"z_index": 2, "kind": "copper", "layer_id": 15, "thickness_mm": 0.035},
            {"z_index": 3, "kind": "dielectric", "thickness_mm": 0.4},
            {"z_index": 4, "kind": "copper", "layer_id": 16, "thickness_mm": 0.035},
            {"z_index": 5, "kind": "dielectric", "thickness_mm": 0.2},
            {"z_index": 6, "kind": "copper", "layer_id": 2, "thickness_mm": 0.035},
        ],
        "nets": ["PWR", "GND", "CLK_SIG"],
        "tracks": [
            {
                "id": "t_pwr",
                "kind": "LINE",
                "layer_id": 1,
                "net": "PWR",
                "width_mm": 1.5,
                "points_mm": [[4.0, 12.0], [36.0, 12.0]],
            },
            # Foreign-net signal track on Bottom Layer to verify all-layer zero-short obstacle avoidance
            {
                "id": "t_clk_bot",
                "kind": "LINE",
                "layer_id": 2,
                "net": "CLK_SIG",
                "width_mm": 0.4,
                "points_mm": [[8.0, 15.0], [32.0, 15.0]],
            },
        ],
        "pours": [
            # Inner1: split GND plane with vertical slot x in [18..22], detour only through y in [20..22]
            {
                "id": "in1_l",
                "source": "FILL",
                "layer_id": 15,
                "net": "GND",
                "fill": True,
                "stroke_width_mm": 0.0,
                "rings_mm": [[[2.0, 2.0], [18.0, 2.0], [18.0, 22.0], [2.0, 22.0]]],
            },
            {
                "id": "in1_r",
                "source": "FILL",
                "layer_id": 15,
                "net": "GND",
                "fill": True,
                "stroke_width_mm": 0.0,
                "rings_mm": [[[22.0, 2.0], [38.0, 2.0], [38.0, 22.0], [22.0, 22.0]]],
            },
            {
                "id": "in1_b",
                "source": "FILL",
                "layer_id": 15,
                "net": "GND",
                "fill": True,
                "stroke_width_mm": 0.0,
                "rings_mm": [[[17.5, 20.0], [22.5, 20.0], [22.5, 22.0], [17.5, 22.0]]],
            },
            # Inner2: solid continuous GND plane directly underneath (initially unstitched from Inner1)
            {
                "id": "in2_solid",
                "source": "FILL",
                "layer_id": 16,
                "net": "GND",
                "fill": True,
                "stroke_width_mm": 0.0,
                "rings_mm": [[[2.0, 2.0], [38.0, 2.0], [38.0, 22.0], [2.0, 22.0]]],
            },
        ],
        "vias": [],
        "pads": [],
        "keepouts": [],
        "npth_holes": [],
        "components": [],
    }
    cfg: dict[str, Any] = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "z_mm": 2.0,
        "heat_sources": [{"name": "Q1", "power_w": 1.5, "region_mm": [18.0, 10.0, 22.0, 14.0], "layer_id": 1}],
        "power_nets": [
            {
                "net": "PWR",
                "current_a": 5.0,
                "layer_id": 1,
                "source_mm": [4.5, 12.0],
                "sink_mm": [35.5, 12.0],
                "return_net": "GND",
                "return_source_layer_id": 15,
                "return_sink_layer_id": 15,
            }
        ],
    }
    return bp, cfg


def test_plan_emi_stitching_vias_split_plane_avoidance_mcpcb_guard_and_evaluation() -> None:
    """Verify obstacle-avoiding EMI stitching vias reduce |B|_max & split-gap |B| with 0 conflicts and MCPCB guard."""
    bp, cfg = _make_4l_split_gnd_board()
    before = run_coupled_simulation(bp, cfg)
    assert before.summary["emi_split_plane"]["crossing_count"] >= 1

    plan = plan_emi_stitching_vias(
        bp,
        before,
        return_net=None,  # auto-detect GND from return_net
        b_threshold_ratio=0.5,
        pitch_mm=1.5,
        clearance_mm=0.25,
        board_edge_margin_mm=0.5,
        max_vias=32,
    )
    assert plan["status"] == "planned"
    assert plan["target_net"] == "GND"
    assert plan["planned_count"] >= 12
    assert plan["foreign_net_conflicts"] == 0
    assert plan["skipped_reason"] is None
    cov = plan["hot_loop_coverage"]
    assert cov["vias_in_split_bridge_band"] >= 2
    assert cov["vias_on_multilayer_overlap"] >= 12
    assert cov["covered_hot_loop_ratio"] > 0.6

    # Confirm zero vias collide with Bottom Layer foreign track CLK_SIG at y=15.0 (width=0.4 -> hw=0.2, via_r=0.3, clr=0.25 => |y-15|>=0.75)
    for v in plan["planned_vias"]:
        vx, vy = v["center_mm"]
        if 8.0 <= vx <= 32.0:
            assert abs(vy - 15.0) >= 0.75 - 1e-3, f"EMI via ({vx}, {vy}) violated bottom CLK_SIG clearance!"

    ev = evaluate_emi_stitching_before_after(bp, cfg, plan, before_result=before)
    comp = ev["comparison"]
    assert comp["emi_vias_added"] == plan["planned_count"]
    assert comp["peak_B_reduction_pct"] > 15.0
    assert comp["peak_B_after_uT"] < comp["peak_B_before_uT"] - 80.0
    assert comp["split_B_reduction_pct"] is not None and comp["split_B_reduction_pct"] > 10.0
    assert comp["delta_return_ir_drop_mv"] is not None and comp["delta_return_ir_drop_mv"] < -4.0
    assert comp["delta_T_top_c"] < 0.0

    # Aluminum MCPCB safety guard must refuse through-via EMI stitching
    bp_mc = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg_mc = json.loads((CASE1_DIR / "sim_config_mcpcb.json").read_text(encoding="utf-8"))
    res_mc = run_coupled_simulation(bp_mc, cfg_mc)
    plan_mc = plan_emi_stitching_vias(bp_mc, res_mc, return_net="PWR_DRAIN")
    assert plan_mc["status"] == "skipped_mcpcb"
    assert plan_mc["planned_count"] == 0
    assert plan_mc["skipped_reason"] == "aluminum_mcpcb_no_through_via"
    assert plan_mc["foreign_net_conflicts"] == 0
    assert len(plan_mc["recommendations"]) >= 2


def test_writeback_emi_vias_independent_manifest_two_round_eco_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `.eprj3-thermo-emi-vias.json` runs two-round ECO + empty clearing without touching thermal/track manifests."""
    src_copy = tmp_path / "src_case1"
    import shutil

    shutil.copytree(CASE1_DIR, src_copy)
    src_eprj = src_copy / "power_stage_2l.eprj3"

    eco_copy = tmp_path / "joint_eco_copy"
    shutil.copytree(src_copy, eco_copy)
    epcb2_file = eco_copy / "pcb" / "PCB1.epcb2"

    # Pre-seed an existing thermal via in .epcb2 + thermal & track manifests to prove zero cross-manifest interference
    orig_epcb_text = epcb2_file.read_text(encoding="utf-8")
    thermal_via_id = "tv_existing_001"
    seed_line = (
        f'{{"type":"VIA","id":"{thermal_via_id}","ticket":9000}}||'
        '{"netName":"PWR_DRAIN","centerX":900,"centerY":780,"holeDiameter":11.811,"viaDiameter":23.622,"viaType":"NORMAL"}|\n'
    )
    epcb2_file.write_text(orig_epcb_text + seed_line, encoding="utf-8")
    (eco_copy / MANIFEST_FILENAME).write_text(
        json.dumps({"eco_round": 1, "vias": [{"id": thermal_via_id, "net": "PWR_DRAIN"}]}),
        encoding="utf-8",
    )
    (eco_copy / TRACK_MANIFEST_FILENAME).write_text(
        json.dumps({"eco_round": 1, "tracks": [{"track_id": "0000000000003002", "original_width_mm": 1.0}]}),
        encoding="utf-8",
    )

    # Stateful mock CLI mutating live VIA records in epcb2_file
    ticket_counter = [9100]
    via_id_counter = [0]
    cli_calls: list[list[str]] = []

    def _append_epcb_record(rid: str, payload: dict[str, Any] | None) -> None:
        ticket_counter[0] += 1
        inner = '""' if payload is None else json.dumps(payload, allow_nan=False)
        rec = f'{{"type":"VIA","id":"{rid}","ticket":{ticket_counter[0]}}}||{inner}|\n'
        with epcb2_file.open("a", encoding="utf-8") as f:
            f.write(rec)

    def fake_run_cli(cli_bin: str, args: list[str], timeout: int = 120) -> dict[str, Any]:
        cli_calls.append(list(args))
        cmd = args[0]
        if cmd == "open":
            return {"ok": True, "value": {"sessionId": "sess-emi-1", "mode": "headless"}}
        if cmd == "invoke":
            code = args[args.index("--code") + 1]
            payload = json.loads(args[args.index("--args") + 1])
            live_before = _count_live_vias_on_disk(epcb2_file)
            if "deleteIds" in payload:
                live_ids = {v["id"] for v in live_before}
                del_ids = [i for i in payload.get("deleteIds", []) if i in live_ids]
                for did in del_ids:
                    _append_epcb_record(did, None)
                created = []
                for v in payload.get("vias", []):
                    via_id_counter[0] += 1
                    vid = f"emi_via_{via_id_counter[0]:03d}"
                    _append_epcb_record(
                        vid,
                        {
                            "netName": v["net"],
                            "centerX": v["x"],
                            "centerY": v["y"],
                            "holeDiameter": v["holeDiameter"],
                            "viaDiameter": v["diameter"],
                            "viaType": "NORMAL",
                        },
                    )
                    created.append({"id": vid, **v})
                after_count = len(_count_live_vias_on_disk(epcb2_file))
                return {
                    "ok": True,
                    "value": {
                        "beforeCount": len(live_before),
                        "deletedCount": len(del_ids),
                        "skippedDup": 0,
                        "created": created,
                        "saved": True,
                        "afterCount": after_count,
                    },
                }
            # _VERIFY_JS reopen check
            exp_ids = set(payload.get("expectedIds", []))
            live_ids = {v["id"] for v in live_before}
            return {
                "ok": True,
                "value": {
                    "totalViaCount": len(live_before),
                    "expectedIdCount": len(exp_ids),
                    "matchedIdCount": len(exp_ids & live_ids),
                },
            }
        if cmd == "session" and args[1] == "close":
            return {"ok": True, "value": {"closed": True}}
        if cmd == "session" and args[1] == "list":
            return {"ok": True, "value": []}
        raise AssertionError(f"Unexpected CLI invocation: {args}")

    monkeypatch.setattr(wb_mod, "_run_cli", fake_run_cli)

    # Round 1: write 3 EMI vias into managed copy (allow_existing_copy=True)
    emi_r1 = [
        {"net": "PWR_DRAIN", "center_mm": [10.0, 18.0], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "PWR_DRAIN", "center_mm": [12.0, 18.0], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "PWR_DRAIN", "center_mm": [14.0, 18.0], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
    ]
    r1 = writeback_emi_vias(src_eprj, eco_copy, emi_r1, verify_reopen=True, allow_existing_copy=True)
    assert r1["status"] == "written"
    assert r1["manifest_file"] == EMI_MANIFEST_FILENAME
    assert r1["eco_round"] == 1
    assert r1["deleted_count"] == 0
    assert r1["created_count"] == 3
    assert r1["disk_via_count"] == 4  # 1 thermal via + 3 EMI vias
    assert r1["reopen_stats"]["matchedIdCount"] == 3
    assert r1["residual_active_sessions"] == 0

    # Round 2: replace old 3 EMI vias with 2 new EMI vias -> thermal via & track manifest MUST remain untouched!
    emi_r2 = [
        {"net": "PWR_DRAIN", "center_mm": [11.0, 18.0], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "PWR_DRAIN", "center_mm": [13.0, 18.0], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
    ]
    r2 = writeback_emi_vias(src_eprj, eco_copy, emi_r2, verify_reopen=True, allow_existing_copy=True)
    assert r2["status"] == "written"
    assert r2["eco_round"] == 2
    assert r2["deleted_count"] == 3
    assert r2["created_count"] == 2
    assert r2["disk_via_count"] == 3  # 1 thermal via + 2 EMI vias
    assert r2["residual_active_sessions"] == 0
    live_ids_r2 = {v["id"] for v in _count_live_vias_on_disk(epcb2_file)}
    assert thermal_via_id in live_ids_r2

    # Round 3: empty list clears ONLY EMI vias, leaving thermal via & other two manifests intact
    r3 = writeback_emi_vias(src_eprj, eco_copy, [], verify_reopen=True, allow_existing_copy=True)
    assert r3["status"] == "cleared_empty"
    assert r3["eco_round"] == 3
    assert r3["deleted_count"] == 2
    assert r3["created_count"] == 0
    assert r3["disk_via_count"] == 1  # thermal via still alive!
    assert r3["residual_active_sessions"] == 0
    assert {v["id"] for v in _count_live_vias_on_disk(epcb2_file)} == {thermal_via_id}
    assert json.loads((eco_copy / MANIFEST_FILENAME).read_text(encoding="utf-8"))["vias"][0]["id"] == thermal_via_id
    assert json.loads((eco_copy / TRACK_MANIFEST_FILENAME).read_text(encoding="utf-8"))["tracks"][0]["track_id"] == "0000000000003002"
    assert json.loads((eco_copy / EMI_MANIFEST_FILENAME).read_text(encoding="utf-8"))["vias"] == []

    # Round 4: empty list on already-empty EMI manifest -> skipped_empty without calling CLI
    calls_before_r4 = len(cli_calls)
    r4 = writeback_emi_vias(src_eprj, eco_copy, [], verify_reopen=True, allow_existing_copy=True)
    assert r4["status"] == "skipped_empty"
    assert len(cli_calls) == calls_before_r4


def test_render_multiphysics_snapshots_png_magic_headers_and_strict_json(tmp_path: Path) -> None:
    """Verify 3-image and 4-image PNG snapshot export, PNG magic headers, and strict RFC 8259 JSON manifest."""
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    before = run_coupled_simulation(bp, cfg)

    # 1. Baseline 3-image export
    out3 = tmp_path / "snap3"
    m3 = render_multiphysics_snapshots(bp, before, out3, dpi=110)
    assert [im["filename"] for im in m3["images"]] == [
        "thermal_top.png",
        "current_density.png",
        "magnetic_b_field.png",
    ]
    assert m3["physics_highlights"]["before_after_delta"] is None
    for im in m3["images"]:
        p = out3 / im["filename"]
        assert p.exists() and p.stat().st_size > 5000
        assert p.read_bytes()[:8] == PNG_MAGIC
        assert im["width_px"] >= 400 and im["height_px"] >= 300

    # 2. Before/After 4-image export with delta plot
    plan = plan_thermal_vias(bp, before, t_threshold_c=100.0, max_vias=25)
    ev = evaluate_before_after(bp, cfg, plan, before_result=before)
    out4 = tmp_path / "snap4"
    m4 = render_multiphysics_snapshots(
        bp, before, out4, after_result=ev["after"], planned_vias=plan["planned_vias"], dpi=110
    )
    assert [im["filename"] for im in m4["images"]] == [
        "thermal_top.png",
        "current_density.png",
        "magnetic_b_field.png",
        "before_after_delta.png",
    ]
    for im in m4["images"]:
        p = out4 / im["filename"]
        assert p.exists() and p.stat().st_size > 5000
        assert p.read_bytes()[:8] == PNG_MAGIC

    delta_hl = m4["physics_highlights"]["before_after_delta"]
    assert delta_hl["T_top_before_c"] == 194.01
    assert delta_hl["T_top_after_c"] == 155.83
    assert delta_hl["delta_T_top_c"] == -38.18

    # Strict RFC 8259 JSON verification on manifest file (no NaN/Infinity, no absolute path leakage)
    raw_manifest = (out4 / "snapshots_manifest.json").read_text(encoding="utf-8")

    def _reject(tok: str) -> Any:
        raise AssertionError(f"Invalid JSON token {tok!r}")

    parsed = json.loads(raw_manifest, parse_constant=_reject)
    assert parsed["manifest_file"] == "snapshots_manifest.json"
    assert str(tmp_path) not in raw_manifest


def test_cli_emi_fix_snapshots_three_field_run_and_10tool_mcp(tmp_path: Path) -> None:
    """Verify CLI `emi-fix`, `snapshots`, 3-field `run`, and 10-tool MCP handshake + execution."""
    bp4, cfg4 = _make_4l_split_gnd_board()
    bp4_path = tmp_path / "emi_4l_board.json"
    cfg4_path = tmp_path / "emi_4l_cfg.json"
    bp4_path.write_text(json.dumps(bp4), encoding="utf-8")
    cfg4_path.write_text(json.dumps(cfg4), encoding="utf-8")

    # 1. CLI `emi-fix --eval-before-after`
    emi_out = tmp_path / "emi_fix_out.json"
    rc_emi = cli_main(
        [
            "emi-fix",
            str(bp4_path),
            "--config",
            str(cfg4_path),
            "--eval-before-after",
            "-o",
            str(emi_out),
        ]
    )
    assert rc_emi == 0
    edata = json.loads(emi_out.read_text(encoding="utf-8"))
    assert edata["plan"]["status"] == "planned"
    assert edata["plan"]["foreign_net_conflicts"] == 0
    assert edata["comparison"]["peak_B_reduction_pct"] > 15.0

    # 2. CLI `snapshots`
    snap_out = tmp_path / "cli_snaps"
    rc_snap = cli_main(
        [
            "snapshots",
            str(CASE1_DIR / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1_DIR / "sim_config_fr4.json"),
            "--dpi",
            "100",
            "-o",
            str(snap_out),
        ]
    )
    assert rc_snap == 0
    for fn in ("thermal_top.png", "current_density.png", "magnetic_b_field.png", "snapshots_manifest.json"):
        assert (snap_out / fn).exists()
    assert (snap_out / "magnetic_b_field.png").read_bytes()[:8] == PNG_MAGIC

    # 3. CLI 3-field `run --widen-tracks --emi-stitching --export-snapshots`
    run3_dir = tmp_path / "run_3field"
    rc_r3 = cli_main(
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
            "--emi-stitching",
            "--export-snapshots",
            "--snapshots-dpi",
            "100",
            "-o",
            str(run3_dir),
        ]
    )
    assert rc_r3 == 0
    r3_sum = json.loads((run3_dir / "summary.json").read_text(encoding="utf-8"))
    assert r3_sum["joint_eco"]["enabled"] is True
    assert r3_sum["emi_stitching"]["enabled"] is True
    assert len(r3_sum["snapshots"]["images"]) == 4
    assert (run3_dir / "snapshots" / "before_after_delta.png").read_bytes()[:8] == PNG_MAGIC
    md_r3 = (run3_dir / "report.md").read_text(encoding="utf-8")
    html_r3 = (run3_dir / "thermal_emi_report.html").read_text(encoding="utf-8")
    assert "磁场 / EMI 避障缝合地孔闭环" in md_r3
    assert "磁场 / EMI 缝合地孔闭环" in html_r3
    assert "http://" not in html_r3 and "https://" not in html_r3

    # 4. 10-tool MCP stdio handshake & tool execution (skip gracefully if optional `mcp` absent)
    mcp_mod = pytest.importorskip("eprj3_thermo.mcp_server")
    proc = subprocess.Popen(
        [sys.executable, "-m", "eprj3_thermo.cli", "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "round11-test", "version": "1.0"},
                    },
                }
            )
            + "\n"
        )
        proc.stdin.flush()
        init_line = proc.stdout.readline()
        assert json.loads(init_line)["id"] == 1
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n")
        proc.stdin.flush()
        list_resp = json.loads(proc.stdout.readline())
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        assert len(tool_names) == 10
        assert {"plan_and_writeback_emi_vias", "render_multiphysics_snapshots"}.issubset(tool_names)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    # Direct in-process call to new MCP tools #9 & #10
    srv = mcp_mod.create_mcp_server()
    tools = srv._tool_manager._tools
    emi_mcp = tools["plan_and_writeback_emi_vias"].fn(
        input_path=str(bp4_path),
        sim_config=cfg4,
        evaluate_before_after=True,
    )
    assert emi_mcp["plan"]["status"] == "planned"
    assert emi_mcp["comparison"]["peak_B_reduction_pct"] > 15.0

    mcp_snap_dir = tmp_path / "mcp_snaps"
    snap_mcp = tools["render_multiphysics_snapshots"].fn(
        input_path=str(CASE1_DIR / "power_stage_2l.eprj3"),
        output_dir=str(mcp_snap_dir),
        sim_config=json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8")),
        dpi=100,
    )
    assert len(snap_mcp["images"]) == 3
    assert (mcp_snap_dir / "thermal_top.png").read_bytes()[:8] == PNG_MAGIC
