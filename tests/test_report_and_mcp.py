"""End-to-end tests for CLI, zero-CDN interactive HTML report, and live stdio MCP handshake."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from eprj3_thermo.cli import main as cli_main

ROOT = Path(__file__).resolve().parent.parent
CASE1 = ROOT / "fixtures" / "power_stage_2l"


def test_cli_run_generates_zero_cdn_chinese_html_and_markdown(tmp_path: Path) -> None:
    out_dir = tmp_path / "case1_out"
    rc = cli_main(
        [
            "run",
            str(CASE1 / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1 / "sim_config_fr4.json"),
            "--out-dir",
            str(out_dir),
            "--threshold",
            "100",
        ]
    )
    assert rc == 0
    html_path = out_dir / "thermal_emi_report.html"
    md_path = out_dir / "report.md"
    sum_path = out_dir / "summary.json"
    assert html_path.exists() and md_path.exists() and sum_path.exists()

    html = html_path.read_text(encoding="utf-8")
    # Zero external CDN links
    assert "http://" not in html and "https://" not in html
    # Simplified Chinese UI & Before/After slider & explicit scope disclaimer
    assert "优化前 / 优化后对比滑块" in html
    assert "顶层温度场" in html
    assert "近场磁通密度" in html
    assert "不替代三维 CFD" in html

    md = md_path.read_text(encoding="utf-8")
    assert "eprj3-thermo 2.5D 电—热—准静态近场磁物理场分析报告" in md
    assert "DC IR-Drop" in md


def test_cli_temp_dependent_cu_flag_and_report_rendering(tmp_path: Path) -> None:
    out_dir = tmp_path / "case1_td"
    rc = cli_main(
        [
            "solve",
            str(CASE1 / "power_stage_2l.eprj3"),
            "--config",
            str(CASE1 / "sim_config_fr4.json"),
            "--temp-dependent-cu",
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["electro_thermal_coupling"]["enabled"] is True
    assert summary["electro_thermal_coupling"]["iterations"] >= 1
    assert "max_grid_delta_c" in summary["electro_thermal_coupling"]["history"][-1]

    md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "双向电热耦合（铜电导率温度修正）" in md
    html = (out_dir / "thermal_emi_report.html").read_text(encoding="utf-8")
    assert "双向电热耦合" in html


def test_html_report_escapes_xss_and_special_net_names(tmp_path: Path) -> None:
    """Verify board/net names containing <0>, &, and XSS payloads are safely escaped in HTML output."""
    import copy
    from eprj3_thermo.parser import load_board_physics
    from eprj3_thermo.report import generate_html_report
    from eprj3_thermo.solver import run_coupled_simulation

    bp = copy.deepcopy(load_board_physics(CASE1 / "power_stage_2l.eprj3"))
    xss_name = 'board_<0>&<img src=x onerror=alert(1)>'
    xss_net = 'PWR<0>&<img src=x onerror=alert(1)>'
    bp["source_name"] = xss_name
    bp["nets"] = [xss_net if n == "PWR_DRAIN" else n for n in bp["nets"]]
    for coll in ("tracks", "pads", "pours", "vias"):
        for item in bp[coll]:
            if item.get("net") == "PWR_DRAIN":
                item["net"] = xss_net

    cfg = json.loads((CASE1 / "sim_config_fr4.json").read_text(encoding="utf-8"))
    cfg["emi_ref_net"] = xss_net
    cfg["power_nets"][0]["net"] = xss_net
    res = run_coupled_simulation(bp, cfg)
    out_html = tmp_path / "xss_safe.html"
    html = generate_html_report(
        bp,
        res,
        plan={"status": "planned", "planned_count": 0, "message": xss_name, "recommendations": [xss_net]},
        output_path=out_html,
    )

    # No raw unescaped <img> tag or script-breaking sequence anywhere in generated HTML
    assert "<img src=x" not in html
    assert "function escHtml(" in html
    assert "escHtml(DATA.board.source_name)" in html
    assert "escHtml(p.net)" in html
    assert "escHtml(c.net)" in html
    assert "escHtml(planMsg)" in html
    # Escaped JSON literal safely encodes < and > as \u003c / \u003e
    assert "\\u003cimg src=x onerror=alert(1)\\u003e" in html


def test_html_report_ir_layer_autoselect_bottom_net_and_canvas_features(tmp_path: Path) -> None:
    """Verify bottom-only power net selects Bottom Layer for IR_J view and renders arrowheads + via curtain."""
    import re
    from eprj3_thermo.parser import load_board_physics
    from eprj3_thermo.report import generate_html_report
    from eprj3_thermo.solver import run_coupled_simulation

    bp = load_board_physics(CASE1 / "power_stage_2l.eprj3")
    # Run DC IR-Drop purely on Bottom Layer (layer_id=2) GATE_DRV trace [12..30, y=16.5]
    cfg = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "heat_sources": [{"name": "Q1", "power_w": 1.0, "region_mm": [20.0, 16.0, 28.0, 24.0], "layer_id": 1}],
        "power_nets": [
            {
                "net": "GATE_DRV",
                "current_a": 1.0,
                "layer_id": 2,
                "source_mm": [12.5, 16.5],
                "sink_mm": [29.5, 16.5],
            }
        ],
    }
    res = run_coupled_simulation(bp, cfg)
    html = generate_html_report(bp, res, output_path=tmp_path / "bottom_ir.html")

    m = re.search(r"const DATA = (\{.*?\});\n", html)
    assert m is not None
    data = json.loads(m.group(1))
    assert data["fields"]["ir_layer_name"] == "Bottom Layer"
    assert any(v is not None for row in data["fields"]["V_ir_mv"] for v in row)
    assert len(data["quiver"]) > 0
    # Verify 25-degree arrowheads, active layer badge, and Before/After via curtain clipping
    assert "wingAngle" in html
    assert "显示层：" in html
    assert "if (spec.canCompare && px < splitX) continue;" in html


def test_mcp_stdio_live_handshake_and_tool_calls(tmp_path: Path) -> None:
    """Spawn the real stdio MCP server, perform initialize + tools/list + tools/call."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "eprj3_thermo.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send(msg: dict) -> None:
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    def recv() -> dict:
        line = proc.stdout.readline()
        assert line, f"MCP server closed unexpectedly; stderr={proc.stderr.read() if proc.stderr else ''}"
        return json.loads(line)

    try:
        # 1. Initialize handshake
        send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-client", "version": "0.1"},
                },
            }
        )
        init_resp = recv()
        assert init_resp.get("id") == 1
        assert "result" in init_resp
        assert init_resp["result"]["serverInfo"]["name"] == "eprj3-thermo"

        # Send initialized notification
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        # 2. List tools -> verify all 10 deterministic tools and key parameter parity exist
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        list_resp = recv()
        tools_by_name = {t["name"]: t for t in list_resp["result"]["tools"]}
        assert set(tools_by_name.keys()) == {
            "parse_board_physics",
            "solve_electro_thermal_emi",
            "plan_and_writeback_vias",
            "get_default_sim_config",
            "run_design_sweep",
            "run_transient_thermal",
            "plan_trace_widening",
            "writeback_trace_widening",
            "plan_and_writeback_emi_vias",
            "render_multiphysics_snapshots",
        }
        solve_props = tools_by_name["solve_electro_thermal_emi"]["inputSchema"]["properties"]
        assert {
            "temp_dependent_cu",
            "cu_alpha_per_k",
            "nonlinear_convection",
            "emissivity",
            "auto_heat",
        }.issubset(solve_props.keys())
        wb_props = tools_by_name["plan_and_writeback_vias"]["inputSchema"]["properties"]
        assert {
            "hole_diameter_mm",
            "via_diameter_mm",
            "force",
            "temp_dependent_cu",
            "cu_alpha_per_k",
        }.issubset(wb_props.keys())

        # 3. Call get_default_sim_config
        send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_default_sim_config", "arguments": {}},
            }
        )
        cfg_resp = recv()
        assert cfg_resp.get("id") == 3
        assert not cfg_resp["result"].get("isError", False)

        # 4. Call solve_electro_thermal_emi on Case 1 (with optional temp_dependent_cu passthrough)
        sim_cfg = json.loads((CASE1 / "sim_config_fr4.json").read_text(encoding="utf-8"))
        send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "solve_electro_thermal_emi",
                    "arguments": {
                        "input_path": str(CASE1 / "power_stage_2l.eprj3"),
                        "sim_config": sim_cfg,
                        "output_dir": str(tmp_path / "mcp_out"),
                        "temp_dependent_cu": True,
                        "cu_alpha_per_k": 0.00393,
                    },
                },
            }
        )
        solve_resp = recv()
        assert solve_resp.get("id") == 4
        assert not solve_resp["result"].get("isError", False)
        assert (tmp_path / "mcp_out" / "thermal_emi_report.html").exists()
        mcp_summary = json.loads((tmp_path / "mcp_out" / "summary.json").read_text(encoding="utf-8"))
        assert mcp_summary["electro_thermal_coupling"]["enabled"] is True
        assert mcp_summary["electro_thermal_coupling"]["iterations"] >= 1
    finally:
        proc.stdin.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
