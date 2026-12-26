"""Zero-dependency single-file Simplified Chinese HTML5 Canvas interactive report & Markdown report.

Opens directly via `file://` without any external CDN, JS libraries, or CORS requests.
Features:
  - View tabs: 顶层温度场 / 底层温度场 / DC 压降与电流密度 / 近场磁通密度 |B|
  - Interactive Before / After comparison curtain slider (优化前 / 优化后滑块对比)
  - Hover probe reading exact (x, y) coordinates and physical quantities
  - Planned thermal vias, hotspot markers, current quiver arrows, and 50% hot-loop bbox overlay
  - Explicit boundary conditions, material assumptions, and physics scope disclaimer
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from eprj3_thermo.solver import CoupledSimulationResult


def _sanitize_json_numbers(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_numbers(v) for v in obj]
    return obj


def _encode_grid_2d(arr: np.ndarray, decimals: int = 2) -> list[list[float | None]]:
    """Convert 2D numpy float array into compact JSON-safe list (NaN -> None)."""
    out: list[list[float | None]] = []
    for row in arr:
        r_out: list[float | None] = []
        for val in row:
            if np.isfinite(val):
                r_out.append(round(float(val), decimals))
            else:
                r_out.append(None)
        out.append(r_out)
    return out


def _select_ir_layer_index(sim: CoupledSimulationResult) -> int:
    """Pick the copper layer index with the most active V_grid cells (breaking ties via bottleneck layer)."""
    n_layers = sim.grid.n_layers
    bottleneck_idx = -1
    pns = sim.summary.get("power_nets") or []
    if pns:
        bname = pns[0].get("bottleneck_layer")
        for idx, c in enumerate(sim.grid.copper_layers):
            if c.get("name") == bname:
                bottleneck_idx = idx
                break

    if sim.V_grid is not None:
        counts = [int(np.isfinite(sim.V_grid[l]).sum()) for l in range(n_layers)]
        max_c = max(counts) if counts else 0
        if max_c > 0:
            if bottleneck_idx >= 0 and counts[bottleneck_idx] == max_c:
                return bottleneck_idx
            return int(np.argmax(counts))

    j_sums = [float(sim.J_vol_amm2[l].sum()) for l in range(n_layers)]
    if j_sums and max(j_sums) > 0:
        return int(np.argmax(j_sums))
    return 0


def _build_quiver_samples(
    sim: CoupledSimulationResult, layer_idx: int = 0, max_arrows: int = 260
) -> list[list[float]]:
    """Sample representative current density vectors [x_mm, y_mm, jx, jy, j_amm2] on `layer_idx`."""
    jx = sim.Jx[layer_idx]
    jy = sim.Jy[layer_idx]
    jvol = sim.J_vol_amm2[layer_idx]
    mag = np.hypot(jx, jy)
    max_m = float(mag.max())
    if max_m < 1e-9:
        return []
    ny, nx = mag.shape
    stride = max(1, int(np.ceil(np.sqrt((nx * ny) / max_arrows))))
    arrows: list[list[float]] = []
    for iy in range(stride // 2, ny, stride):
        for ix in range(stride // 2, nx, stride):
            m = float(mag[iy, ix])
            if m >= 0.08 * max_m:
                arrows.append(
                    [
                        round(float(sim.grid.xs_mm[ix]), 2),
                        round(float(sim.grid.ys_mm[iy]), 2),
                        round(float(jx[iy, ix] / max_m), 3),
                        round(float(jy[iy, ix] / max_m), 3),
                        round(float(jvol[iy, ix]), 1),
                    ]
                )
    return arrows


def generate_markdown_report(
    before: CoupledSimulationResult,
    after: CoupledSimulationResult | None = None,
    plan: dict[str, Any] | None = None,
    writeback_result: dict[str, Any] | None = None,
) -> str:
    """Generate a concise Simplified Chinese Markdown engineering summary report."""
    s = before.summary
    bc = s["boundary_conditions"]
    th = s["thermal"]
    mag = s["magnetic_near_field"]
    emi = s["emi_split_plane"]

    substrate_cn = "单面铝基板 (aluminum_mcpcb)" if s["substrate"] == "aluminum_mcpcb" else "FR-4 玻纤板"
    lines = [
        f"# eprj3-thermo 2.5D 电—热—准静态近场磁物理场分析报告",
        "",
        f"> **物理建模口径与免责声明**：{bc['scope_disclaimer']}",
        "",
        "## 1. 工程概览与边界条件",
        "",
        f"- **工程文件**：`{s['source_name']}`",
        f"- **基材类型**：{substrate_cn}",
        f"- **网格尺寸**：热/电求解 `{s['grid_mm']} mm`（`{s['grid_shape'][0]} × {s['grid_shape'][1]} × {s['grid_shape'][2]}` 节点），近场磁观测 `{s['b_field_grid_mm']} mm`（高度 `z = {mag['z_mm']} mm`）",
        f"- **环境与散热假设**：$T_{{\\text{{amb}}}} = {bc['t_amb_c']}^\\circ\\text{{C}}$，顶面自然对流+辐射 $h_{{\\text{{top}}}} = {bc['h_top_w_m2k']}\\ \\text{{W/(m}}^2\\cdot\\text{{K)}}$，底面 $h_{{\\text{{bot}}}} = {bc['h_bot_w_m2k']}\\ \\text{{W/(m}}^2\\cdot\\text{{K)}}$",
        f"- **材料参数**：铜 $\\sigma = {bc['sigma_cu_s_m']:.2e}\\ \\text{{S/m}}$、$k_{{\\text{{Cu}}}} = {bc['k_cu_w_mk']}\\ \\text{{W/(m}}\\cdot\\text{{K)}}$；FR-4 $k_{{xy}} = {bc['k_fr4_xy_w_mk']}$、$k_z = {bc['k_fr4_z_w_mk']}\\ \\text{{W/(m}}\\cdot\\text{{K)}}$；过孔孔壁镀铜 `{bc['via_plating_um']} μm`",
        "",
        "## 2. 核心物理场结果",
        "",
        "| 指标 | 优化前基线 | 优化后闭环复算 | 变化量 |",
        "| :--- | ---: | ---: | ---: |",
    ]
    pth_b = int(th.get("pth_barrels_applied", 0))
    if after is not None and after is not before:
        th_a = after.summary["thermal"]
        pth_a = int(th_a.get("pth_barrels_applied", 0))
        dt_top = th_a["T_top_max_c"] - th["T_top_max_c"]
        dt_bot = th_a["T_bot_max_c"] - th["T_bot_max_c"]
        lines.append(
            f"| 顶层峰值温度 | `{th['T_top_max_c']:.2f} °C` | `{th_a['T_top_max_c']:.2f} °C` | **`{dt_top:+.2f} °C`** |"
        )
        lines.append(
            f"| 底层峰值温度 | `{th['T_bot_max_c']:.2f} °C` | `{th_a['T_bot_max_c']:.2f} °C` | `{dt_bot:+.2f} °C` |"
        )
        lines.append(
            f"| 参与导热过孔 / PTH 铜筒 | `普通过孔 {th['vias_applied']} 颗 / PTH 焊盘铜筒 {pth_b} 颗` "
            f"| `普通过孔 {th_a['vias_applied']} 颗 / PTH 焊盘铜筒 {pth_a} 颗` "
            f"| `过孔 {th_a['vias_applied'] - th['vias_applied']:+d} 颗` |"
        )
    else:
        lines.append(f"| 顶层峰值温度 | `{th['T_top_max_c']:.2f} °C`（热点 `{th['top_hotspot_mm']}` mm） | — | — |")
        lines.append(f"| 底层峰值温度 | `{th['T_bot_max_c']:.2f} °C` | — | — |")
        lines.append(
            f"| 参与导热过孔 / PTH 铜筒 | `普通过孔 {th['vias_applied']} 颗 / PTH 焊盘铜筒 {pth_b} 颗` | — | — |"
        )

    lines.append(
        f"| 能量守恒相对误差 | `{th['energy_balance_rel_err']:.2e}` | — | 总功率 `{th['total_power_in_w']:.3f} W` |"
    )
    lines.append(
        f"| 近场峰值磁通密度 $|\\mathbf{{B}}|$ (`z={mag['z_mm']} mm`) | `{mag['peak_B_uT']:.2f} μT`（热点 `{mag['peak_B_mm']}` mm） | — | — |"
    )

    et = s.get("electro_thermal_coupling") or {}
    if et.get("enabled"):
        conv_cn = "已收敛" if et.get("converged") else "达到最大迭代次数"
        lines.extend(
            [
                "",
                "### 双向电热耦合（铜电导率温度修正）",
                "",
                f"- 温度系数 $\\alpha = {et.get('cu_alpha_per_k', 0.00393)}\\ \\text{{K}}^{{-1}}$，迭代 `{et.get('iterations', 0)}` 轮（**{conv_cn}**）",
                f"- 顶层峰值温度：`{et.get('initial_T_top_max_c', 0.0):.2f} °C` → `{et.get('final_T_top_max_c', 0.0):.2f} °C`（`{et.get('delta_T_top_c', 0.0):+.2f} °C`）",
                f"- 主电源网 DC 压降：`{et.get('initial_ir_drop_mv', 0.0):.3f} mV` → `{et.get('final_ir_drop_mv', 0.0):.3f} mV`（`{et.get('delta_ir_drop_mv', 0.0):+.3f} mV`）",
            ]
        )

    nl = th.get("nonlinear_convection") or {}
    if nl.get("enabled"):
        nl_conv_cn = "已收敛" if nl.get("converged") else "达到最大迭代次数"
        lines.extend(
            [
                "",
                "### 非线性自然对流与热辐射耦合",
                "",
                f"- 表面发射率 $\\varepsilon = {nl.get('emissivity', 0.85)}$，迭代 `{nl.get('iterations', 0)}` 轮（**{nl_conv_cn}**，末轮最大格点温差 `{nl.get('max_last_delta_c', 0.0):.4f} °C`）",
                f"- 顶面平均等效换热系数：对流 `{nl.get('h_conv_top_mean_w_m2k', 0.0):.2f}` + 辐射 `{nl.get('h_rad_top_mean_w_m2k', 0.0):.2f}` = **`{nl.get('h_eff_top_mean_w_m2k', 0.0):.2f} W/(m²·K)`**",
                f"- 底面平均等效换热系数：对流 `{nl.get('h_conv_bot_mean_w_m2k', 0.0):.2f}` + 辐射 `{nl.get('h_rad_bot_mean_w_m2k', 0.0):.2f}` = **`{nl.get('h_eff_bot_mean_w_m2k', 0.0):.2f} W/(m²·K)`**",
            ]
        )

    if s["power_nets"]:
        lines.extend(
            [
                "",
                "## 3. DC IR-Drop 与载流瓶颈",
                "",
                "| 电源网络 | 注入电流 | DC 压降 | 焦耳热 | 峰值电流密度 | 窄颈瓶颈位置 (mm) | 所在层 |",
                "| :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for pn in s["power_nets"]:
            lines.append(
                f"| `{pn['net']}` | `{pn['current_a']:.2f} A` | `{pn['ir_drop_mv']:.2f} mV` | "
                f"`{pn['joule_power_mw']:.2f} mW` | `{pn['j_peak_amm2']:.1f} A/mm²` | "
                f"`{pn['bottleneck_mm']}` | `{pn['bottleneck_layer']}` |"
            )

    lines.extend(["", "## 4. EMI 跨参考平面分割与热环路检查", ""])
    lines.append(
        f"- 参考平面网络：`{emi.get('reference_net') or '未检出'}`；检出跨分割走线段数：**`{emi.get('crossing_count', 0)}`**"
    )
    if mag.get("hot_loop_50pct_bbox_mm"):
        lines.append(f"- 高磁场热环路包络（≥50% 峰值 $|\\mathbf{{B}}|$）：`{mag['hot_loop_50pct_bbox_mm']}` mm")
    for cr in (emi.get("crossings") or [])[:10]:
        lines.append(
            f"  - 网络 `{cr['net']}`（`{cr['signal_layer']}` 跨 `{cr['ref_layer']}` 分割）"
            f"位于 `{cr['crossing_mm']}` mm，跨缝长度 `{cr['gap_length_mm']} mm`（风险：`{cr['severity']}`）"
        )

    if plan is not None:
        lines.extend(["", "## 5. 避障散热过孔规划与回写", ""])
        lines.append(f"- 规划状态：`{plan['status']}` — {plan.get('message', '')}")
        if plan.get("recommendations"):
            for rec in plan["recommendations"]:
                lines.append(f"  - 建议：{rec}")

    if writeback_result is not None:
        lines.append(
            f"- CLI 回写结果：`{writeback_result.get('status')}`（ECO 第 `{writeback_result.get('eco_round', 0)}` 轮，"
            f"删除旧过孔 `{writeback_result.get('deleted_count', 0)}`，新建 `{writeback_result.get('created_count', 0)}`，"
            f"磁盘校验 `{writeback_result.get('disk_via_count', 0)}`，重开核验 `{writeback_result.get('verified_reopen')}`，"
            f"残留活动会话 `{writeback_result.get('residual_active_sessions', 0)}`）"
        )

    lines.append("")
    return "\n".join(lines)


def generate_html_report(
    board_data: dict[str, Any],
    before: CoupledSimulationResult,
    after: CoupledSimulationResult | None = None,
    plan: dict[str, Any] | None = None,
    writeback_result: dict[str, Any] | None = None,
    output_path: Path | str | None = None,
) -> str:
    """Render a zero-CDN, self-contained Simplified Chinese interactive HTML5 Canvas report."""
    has_after = after is not None and after is not before
    after_eff = after if has_after else before

    ir_layer_idx = _select_ir_layer_index(before)
    ir_layer_name = before.grid.copper_layers[ir_layer_idx]["name"]
    v_ir_mv = None
    if before.V_grid is not None:
        v_ir_mv = _encode_grid_2d(before.V_grid[ir_layer_idx] * 1e3, decimals=2)

    payload = {
        "board": {
            "source_name": board_data.get("source_name", "unknown"),
            "bbox_mm": board_data["board"]["bbox_mm"],
            "outline_mm": board_data["board"]["outline_mm"],
            "cutouts_mm": board_data["board"].get("cutouts_mm", []),
        },
        "grid": {
            "nx": before.grid.nx,
            "ny": before.grid.ny,
            "grid_mm": before.grid.grid_mm,
            "xs_mm": [round(float(x), 3) for x in before.grid.xs_mm],
            "ys_mm": [round(float(y), 3) for y in before.grid.ys_mm],
            "copper_top": before.grid.copper_mask[0].astype(int).tolist(),
        },
        "obs_grid": {
            "nx": len(before.obs_xs_mm),
            "ny": len(before.obs_ys_mm),
            "xs_mm": [round(float(x), 3) for x in before.obs_xs_mm],
            "ys_mm": [round(float(y), 3) for y in before.obs_ys_mm],
        },
        "has_after": has_after,
        "summary_before": before.summary,
        "summary_after": after_eff.summary,
        "fields": {
            "T_top_before": _encode_grid_2d(before.T_grid[0], 2),
            "T_top_after": _encode_grid_2d(after_eff.T_grid[0], 2),
            "T_bot_before": _encode_grid_2d(before.T_grid[-1], 2),
            "T_bot_after": _encode_grid_2d(after_eff.T_grid[-1], 2),
            "V_ir_mv": v_ir_mv,
            "J_ir_amm2": _encode_grid_2d(before.J_vol_amm2[ir_layer_idx], 2),
            "ir_layer_name": ir_layer_name,
            "Bmag_uT": _encode_grid_2d(before.Bmag_uT, 2),
        },
        "quiver": _build_quiver_samples(before, layer_idx=ir_layer_idx),
        "plan": plan or {},
        "writeback": writeback_result or {},
    }

    payload_clean = _sanitize_json_numbers(payload)
    payload_json = (
        json.dumps(payload_clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>eprj3-thermo · 2.5D 电—热—磁物理场分析报告</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #162033;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
    line-height: 1.5;
  }}
  header {{
    padding: 16px 24px;
    background: linear-gradient(90deg, #0b1220, #16233b);
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.3px; }}
  .badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    background: #1d4ed8;
    color: #fff;
    margin-left: 8px;
  }}
  .badge.mcpcb {{ background: #0f766e; }}
  .disclaimer {{
    background: #1c1917;
    border-bottom: 1px solid #78350f;
    color: #fde68a;
    font-size: 12px;
    padding: 8px 24px;
  }}
  .container {{ padding: 18px 24px 32px; max-width: 1440px; margin: 0 auto; }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .delta-good {{ color: var(--ok); font-weight: 700; }}
  .delta-warn {{ color: var(--warn); font-weight: 700; }}
  .main-grid {{
    display: grid;
    grid-template-columns: minmax(0, 1.85fr) minmax(320px, 1fr);
    gap: 16px;
    align-items: start;
  }}
  @media (max-width: 980px) {{ .main-grid {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .tab-btn {{
    border: 1px solid var(--border);
    background: var(--panel2);
    color: var(--text);
    padding: 7px 13px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13px;
  }}
  .tab-btn.active {{
    background: var(--accent);
    color: #0b1220;
    font-weight: 700;
    border-color: var(--accent);
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    margin-bottom: 10px;
    font-size: 13px;
    color: var(--muted);
  }}
  .controls label {{ display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }}
  .slider-wrap {{
    display: flex;
    align-items: center;
    gap: 10px;
    background: var(--panel2);
    padding: 8px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    margin-bottom: 10px;
    font-size: 13px;
  }}
  .slider-wrap input[type=range] {{ flex: 1; accent-color: var(--accent); }}
  .canvas-box {{
    position: relative;
    background: #090e1a;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }}
  canvas {{ display: block; width: 100%; height: auto; cursor: crosshair; }}
  .probe-bar {{
    margin-top: 8px;
    padding: 8px 12px;
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 12.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    color: #cbd5e1;
  }}
  .colorbar-wrap {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 10px;
    font-size: 12px;
    color: var(--muted);
  }}
  #colorbar {{ height: 14px; flex: 1; border-radius: 4px; border: 1px solid var(--border); }}
  h3 {{ margin: 0 0 8px; font-size: 14px; color: var(--accent); }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    margin-bottom: 12px;
  }}
  th, td {{
    padding: 6px 8px;
    border-bottom: 1px solid #283548;
    text-align: left;
  }}
  th {{ color: var(--muted); font-weight: 600; }}
  .notice {{
    padding: 10px 12px;
    border-radius: 8px;
    background: #172554;
    border: 1px solid #1d4ed8;
    font-size: 12.5px;
    margin-bottom: 12px;
  }}
  .notice.warn {{ background: #451a03; border-color: #b45309; color: #fde68a; }}
</style>
</head>
<body>
<header>
  <div>
    <h1 id="title-hdr">eprj3-thermo · 2.5D 电—热—准静态近场磁物理场分析报告</h1>
  </div>
  <div id="meta-hdr" style="font-size:12.5px;color:#94a3b8;"></div>
</header>
<div class="disclaimer" id="disclaimer-bar"></div>

<div class="container">
  <div class="kpis" id="kpi-grid"></div>
  <div class="main-grid">
    <div class="card">
      <div class="tabs">
        <button class="tab-btn active" data-view="T_top">顶层温度场 (°C)</button>
        <button class="tab-btn" data-view="T_bot">底层温度场 (°C)</button>
        <button class="tab-btn" data-view="IR_J">DC 压降与电流密度</button>
        <button class="tab-btn" data-view="B_mag">近场磁通密度 |B| (μT)</button>
      </div>
      <div class="slider-wrap" id="slider-wrap" style="display:none;">
        <span>优化前 / 优化后对比滑块：</span>
        <strong style="color:#f59e0b;">优化前</strong>
        <input id="compare-slider" type="range" min="0" max="100" value="50" />
        <strong style="color:#22c55e;">优化后</strong>
        <span id="slider-pct" style="min-width:44px;text-align:right;">50%</span>
      </div>
      <div class="controls">
        <label><input type="checkbox" id="chk-copper" checked /> 叠加顶层铜皮轮廓</label>
        <label><input type="checkbox" id="chk-vias" checked /> 叠加规划散热过孔</label>
        <label><input type="checkbox" id="chk-markers" checked /> 叠加热点 / 窄颈 / 热环路标注</label>
      </div>
      <div class="canvas-box">
        <canvas id="field-canvas" width="840" height="560"></canvas>
      </div>
      <div class="colorbar-wrap">
        <span id="cb-min">0</span>
        <canvas id="colorbar" width="320" height="14"></canvas>
        <span id="cb-max">100</span>
        <span id="cb-unit">°C</span>
      </div>
      <div class="probe-bar" id="probe-bar">移动鼠标到板面上查看实时坐标与物理量数值...</div>
    </div>

    <div class="card">
      <h3>优化与安全提示</h3>
      <div id="plan-box"></div>

      <h3>DC 压降与窄颈瓶颈</h3>
      <div id="power-net-box"></div>

      <h3>EMI 跨参考平面分割检查</h3>
      <div id="emi-box"></div>

      <h3>显式边界条件与材料假设</h3>
      <table id="bc-table"></table>
    </div>
  </div>
</div>

<script>
const DATA = {payload_json};

function escHtml(v) {{
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}}

// Inferno-like perceptual color map [0..1] -> [r,g,b]
const LUT_THERMAL = [
  [0.00, 15, 23, 66],
  [0.20, 68, 15, 118],
  [0.40, 147, 38, 103],
  [0.60, 212, 72, 66],
  [0.80, 246, 146, 26],
  [1.00, 252, 255, 164]
];
const LUT_MAG = [
  [0.00, 10, 22, 48],
  [0.25, 22, 85, 140],
  [0.50, 29, 158, 148],
  [0.75, 148, 216, 64],
  [1.00, 253, 231, 37]
];
const LUT_ELEC = [
  [0.00, 17, 24, 39],
  [0.25, 37, 99, 235],
  [0.55, 14, 165, 233],
  [0.80, 245, 158, 11],
  [1.00, 239, 68, 68]
];

function sampleLut(lut, t) {{
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < lut.length - 1; i++) {{
    const [t0, r0, g0, b0] = lut[i];
    const [t1, r1, g1, b1] = lut[i + 1];
    if (t <= t1) {{
      const u = (t - t0) / Math.max(1e-9, t1 - t0);
      return [
        Math.round(r0 + u * (r1 - r0)),
        Math.round(g0 + u * (g1 - g0)),
        Math.round(b0 + u * (b1 - b0))
      ];
    }}
  }}
  const last = lut[lut.length - 1];
  return [last[1], last[2], last[3]];
}}

let currentView = "T_top";
let sliderRatio = 0.5;

const sb = DATA.summary_before;
const sa = DATA.summary_after;
const bc = sb.boundary_conditions;

// Header & disclaimer
const subLabel = sb.substrate === "aluminum_mcpcb" ? "单面铝基板 MCPCB" : "FR-4 玻纤板";
document.getElementById("title-hdr").innerHTML =
  `eprj3-thermo · ${{escHtml(DATA.board.source_name)}} <span class="badge ${{sb.substrate === "aluminum_mcpcb" ? "mcpcb" : ""}}">${{escHtml(subLabel)}}</span>`;
document.getElementById("meta-hdr").textContent =
  `尺寸 ${{DATA.board.bbox_mm.width.toFixed(1)}}×${{DATA.board.bbox_mm.height.toFixed(1)}} mm · 热/电网格 ${{sb.grid_mm}} mm · 磁观测 ${{sb.b_field_grid_mm}} mm`;
document.getElementById("disclaimer-bar").textContent = "物理建模口径声明：" + bc.scope_disclaimer;

// KPI cards
const dtTop = sa.thermal.T_top_max_c - sb.thermal.T_top_max_c;
const pn0 = sb.power_nets && sb.power_nets.length ? sb.power_nets[0] : null;
const kpis = [
  {{
    label: "顶层峰值温度",
    val: `${{sa.thermal.T_top_max_c.toFixed(2)}} °C`,
    subHtml: DATA.has_after
      ? `基线 ${{sb.thermal.T_top_max_c.toFixed(2)}} °C (<span class="delta-good">${{dtTop >= 0 ? "+" : ""}}${{dtTop.toFixed(2)}} °C</span>)`
      : `相对环境温升 +${{sb.thermal.delta_T_top_c.toFixed(2)}} °C`
  }},
  {{
    label: "底层峰值温度",
    val: `${{sa.thermal.T_bot_max_c.toFixed(2)}} °C`,
    subHtml: DATA.has_after ? `基线 ${{sb.thermal.T_bot_max_c.toFixed(2)}} °C` : `均值 ${{sb.thermal.T_bot_mean_c.toFixed(2)}} °C`
  }},
  {{
    label: "DC 压降 / 峰值电流密度",
    val: pn0 ? `${{pn0.ir_drop_mv.toFixed(2)}} mV` : "未配置电源网",
    subHtml: pn0 ? `${{escHtml(pn0.net)}} (${{pn0.current_a}} A) · 峰值 ${{pn0.j_peak_amm2.toFixed(1)}} A/mm²` : "—"
  }},
  {{
    label: `近场峰值 |B| (z=${{sb.magnetic_near_field.z_mm}} mm)`,
    val: `${{sb.magnetic_near_field.peak_B_uT.toFixed(2)}} μT`,
    subHtml: `热点 (${{sb.magnetic_near_field.peak_B_mm[0]}}, ${{sb.magnetic_near_field.peak_B_mm[1]}}) mm`
  }},
  {{
    label: "规划散热过孔 / EMI 跨分割",
    val: `${{(DATA.plan.planned_count || 0)}} 孔 / ${{sb.emi_split_plane.crossing_count || 0}} 处`,
    subHtml: DATA.plan.status ? `状态: ${{escHtml(DATA.plan.status)}}` : "只读求解模式"
  }}
];
document.getElementById("kpi-grid").innerHTML = kpis.map(k =>
  `<div class="kpi"><div class="label">${{escHtml(k.label)}}</div><div class="val">${{escHtml(k.val)}}</div><div class="sub">${{k.subHtml}}</div></div>`
).join("");

// Right panel info
const planMsg = DATA.plan.message || sb.thermal.via_notice || "当前为单次物理场求解模式（未执行自动打孔规划）。";
const isWarn = DATA.plan.status === "skipped_mcpcb" || DATA.plan.status === "skipped_no_safe_space";
let planHtml = `<div class="notice ${{isWarn ? "warn" : ""}}">${{escHtml(planMsg)}}</div>`;
if (DATA.plan.recommendations && DATA.plan.recommendations.length) {{
  planHtml += `<ul style="margin:0 0 10px 18px;padding:0;font-size:12.5px;color:#cbd5e1;">` +
    DATA.plan.recommendations.map(r => `<li>${{escHtml(r)}}</li>`).join("") + `</ul>`;
}}
const et = sb.electro_thermal_coupling;
if (et && et.enabled) {{
  const convTxt = et.converged ? "已收敛" : "达到最大迭代";
  planHtml += `<div class="notice">双向电热耦合（α=${{escHtml(et.cu_alpha_per_k)}} K⁻¹）：迭代 <b>${{escHtml(et.iterations)}}</b> 轮（${{escHtml(convTxt)}}），` +
    `峰值温度 ${{escHtml(et.initial_T_top_max_c)}} → ${{escHtml(et.final_T_top_max_c)}} °C（${{et.delta_T_top_c >= 0 ? "+" : ""}}${{escHtml(et.delta_T_top_c)}} °C），` +
    `主网压降 ${{escHtml(et.initial_ir_drop_mv)}} → ${{escHtml(et.final_ir_drop_mv)}} mV（${{et.delta_ir_drop_mv >= 0 ? "+" : ""}}${{escHtml(et.delta_ir_drop_mv)}} mV）</div>`;
}}
const nl = sb.thermal && sb.thermal.nonlinear_convection;
if (nl && nl.enabled) {{
  const nlTxt = nl.converged ? "已收敛" : "达到最大迭代";
  planHtml += `<div class="notice">非线性对流+热辐射（ε=${{escHtml(nl.emissivity)}}）：迭代 <b>${{escHtml(nl.iterations)}}</b> 轮（${{escHtml(nlTxt)}}），` +
    `顶面平均等效 h = ${{escHtml(nl.h_conv_top_mean_w_m2k)}} + ${{escHtml(nl.h_rad_top_mean_w_m2k)}} = <b>${{escHtml(nl.h_eff_top_mean_w_m2k)}} W/(m²·K)</b>，` +
    `底面平均等效 h = <b>${{escHtml(nl.h_eff_bot_mean_w_m2k)}} W/(m²·K)</b></div>`;
}}
if (DATA.writeback && DATA.writeback.status) {{
  planHtml += `<div class="notice">CLI 回写状态：<b>${{escHtml(DATA.writeback.status)}}</b>（ECO 第 ${{escHtml(DATA.writeback.eco_round || 1)}} 轮，删除 ${{escHtml(DATA.writeback.deleted_count || 0)}} / 新建 ${{escHtml(DATA.writeback.created_count || 0)}}，重开核验=${{escHtml(DATA.writeback.verified_reopen)}}，残留会话=${{escHtml(DATA.writeback.residual_active_sessions)}}）</div>`;
}}
document.getElementById("plan-box").innerHTML = planHtml;

if (sb.power_nets && sb.power_nets.length) {{
  document.getElementById("power-net-box").innerHTML = `<table>
    <tr><th>网络</th><th>电流</th><th>压降</th><th>焦耳热</th><th>峰值 J</th></tr>` +
    sb.power_nets.map(p => `<tr><td>${{escHtml(p.net)}}</td><td>${{escHtml(p.current_a)}} A</td><td>${{escHtml(p.ir_drop_mv)}} mV</td><td>${{escHtml(p.joule_power_mw)}} mW</td><td>${{escHtml(p.j_peak_amm2)}} A/mm²</td></tr>`).join("") +
    `</table>`;
}} else {{
  document.getElementById("power-net-box").innerHTML = `<p style="font-size:12.5px;color:#94a3b8;margin:0 0 10px;">无已配置的大电流电源网络。</p>`;
}}

const emi = sb.emi_split_plane;
if (emi.crossings && emi.crossings.length) {{
  document.getElementById("emi-box").innerHTML = `<table>
    <tr><th>网络</th><th>走线层</th><th>跨缝坐标 (mm)</th><th>缝长</th></tr>` +
    emi.crossings.slice(0, 8).map(c => `<tr><td>${{escHtml(c.net)}}</td><td>${{escHtml(c.signal_layer)}}</td><td>(${{escHtml(c.crossing_mm[0])}}, ${{escHtml(c.crossing_mm[1])}})</td><td>${{escHtml(c.gap_length_mm)}} mm</td></tr>`).join("") +
    `</table>`;
}} else {{
  document.getElementById("emi-box").innerHTML = `<p style="font-size:12.5px;color:#22c55e;margin:0 0 10px;">未检出跨参考平面（${{escHtml(emi.reference_net || "自动")}}）分割走线。</p>`;
}}

const pthBefore = sb.thermal.pth_barrels_applied ?? 0;
const pthAfter = sa.thermal.pth_barrels_applied ?? pthBefore;
const viaBarrelSummary = DATA.has_after
  ? `普通过孔 ${{sb.thermal.vias_applied}} → ${{sa.thermal.vias_applied}} 颗 / PTH 焊盘铜筒 ${{pthAfter}} 颗`
  : `普通过孔 ${{sb.thermal.vias_applied}} 颗 / PTH 焊盘铜筒 ${{pthBefore}} 颗`;
const bcRows = [
  ["环境温度", `${{bc.t_amb_c}} °C`],
  ["顶/底对流换热系数", `${{bc.h_top_w_m2k}} / ${{bc.h_bot_w_m2k}} W/(m²·K)`],
  ["铜电导率 / 导热率", `${{bc.sigma_cu_s_m.toExponential(2)}} S/m · ${{bc.k_cu_w_mk}} W/(m·K)`],
  ["铜电导率温度修正", bc.temp_dependent_cu ? `开启 (α=${{bc.cu_alpha_per_k}} K⁻¹)` : "关闭 (20 °C 恒定)"],
  ["非线性对流与热辐射", (nl && nl.enabled) ? `开启 (ε=${{nl.emissivity}}, h_top=${{nl.h_eff_top_mean_w_m2k}} W/m²·K)` : "关闭 (常数 h)"],
  ["FR-4 导热 (XY / Z)", `${{bc.k_fr4_xy_w_mk}} / ${{bc.k_fr4_z_w_mk}} W/(m·K)`],
  ["铝基板介质 / 铝基", `${{bc.mcpcb_diel_thick_mm}} mm (${{bc.mcpcb_diel_k_w_mk}} W/m·K) · ${{bc.mcpcb_al_thick_mm}} mm Al`],
  ["过孔镀铜壁厚", `${{bc.via_plating_um}} μm`],
  ["参与导热过孔 / PTH 铜筒", viaBarrelSummary],
  ["能量守恒误差", `${{sb.thermal.energy_balance_rel_err.toExponential(2)}}`]
];
document.getElementById("bc-table").innerHTML = bcRows.map(([k, v]) => `<tr><th>${{escHtml(k)}}</th><td>${{escHtml(v)}}</td></tr>`).join("");

// Canvas rendering
const canvas = document.getElementById("field-canvas");
const ctx = canvas.getContext("2d");
const padPx = 36;

function getViewSpec() {{
  if (currentView === "T_top") {{
    return {{ gridA: DATA.fields.T_top_before, gridB: DATA.fields.T_top_after, xs: DATA.grid.xs_mm, ys: DATA.grid.ys_mm, lut: LUT_THERMAL, unit: "°C", canCompare: DATA.has_after }};
  }}
  if (currentView === "T_bot") {{
    return {{ gridA: DATA.fields.T_bot_before, gridB: DATA.fields.T_bot_after, xs: DATA.grid.xs_mm, ys: DATA.grid.ys_mm, lut: LUT_THERMAL, unit: "°C", canCompare: DATA.has_after }};
  }}
  if (currentView === "IR_J") {{
    const g = DATA.fields.V_ir_mv || DATA.fields.J_ir_amm2;
    const u = DATA.fields.V_ir_mv ? "mV" : "A/mm²";
    return {{ gridA: g, gridB: g, xs: DATA.grid.xs_mm, ys: DATA.grid.ys_mm, lut: LUT_ELEC, unit: u, canCompare: false }};
  }}
  return {{ gridA: DATA.fields.Bmag_uT, gridB: DATA.fields.Bmag_uT, xs: DATA.obs_grid.xs_mm, ys: DATA.obs_grid.ys_mm, lut: LUT_MAG, unit: "μT", canCompare: false }};
}}

function fieldMinMax(g1, g2) {{
  let mn = Infinity, mx = -Infinity;
  for (const g of [g1, g2]) {{
    if (!g) continue;
    for (const row of g) for (const v of row) {{
      if (v !== null && Number.isFinite(v)) {{
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }}
    }}
  }}
  if (!Number.isFinite(mn)) return [0, 1];
  if (mx - mn < 1e-6) mx = mn + 1.0;
  return [mn, mx];
}}

function drawColorbar(lut, mn, mx, unit) {{
  const cb = document.getElementById("colorbar");
  const cctx = cb.getContext("2d");
  const img = cctx.createImageData(cb.width, cb.height);
  for (let x = 0; x < cb.width; x++) {{
    const [r, g, b] = sampleLut(lut, x / (cb.width - 1));
    for (let y = 0; y < cb.height; y++) {{
      const idx = (y * cb.width + x) * 4;
      img.data[idx] = r; img.data[idx+1] = g; img.data[idx+2] = b; img.data[idx+3] = 255;
    }}
  }}
  cctx.putImageData(img, 0, 0);
  document.getElementById("cb-min").textContent = mn.toFixed(2);
  document.getElementById("cb-max").textContent = mx.toFixed(2);
  document.getElementById("cb-unit").textContent = unit;
}}

let renderMeta = null;

function render() {{
  const spec = getViewSpec();
  const sliderWrap = document.getElementById("slider-wrap");
  sliderWrap.style.display = spec.canCompare ? "flex" : "none";

  const bbox = DATA.board.bbox_mm;
  const aspect = bbox.width / Math.max(1e-6, bbox.height);
  const availW = canvas.width - 2 * padPx;
  const availH = canvas.height - 2 * padPx;
  let drawW, drawH;
  if (availW / availH > aspect) {{
    drawH = availH;
    drawW = drawH * aspect;
  }} else {{
    drawW = availW;
    drawH = drawW / aspect;
  }}
  const ox = (canvas.width - drawW) / 2;
  const oy = (canvas.height - drawH) / 2;
  const toPx = (xmm, ymm) => [
    ox + ((xmm - bbox.xmin) / bbox.width) * drawW,
    oy + (1.0 - (ymm - bbox.ymin) / bbox.height) * drawH
  ];

  ctx.fillStyle = "#090e1a";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const [mn, mx] = fieldMinMax(spec.gridA, spec.canCompare ? spec.gridB : null);
  drawColorbar(spec.lut, mn, mx, spec.unit);

  const ny = spec.ys.length, nx = spec.xs.length;
  const cellW = drawW / nx;
  const cellH = drawH / ny;
  const splitX = ox + sliderRatio * drawW;

  for (let iy = 0; iy < ny; iy++) {{
    const py = oy + (ny - 1 - iy) * cellH;
    for (let ix = 0; ix < nx; ix++) {{
      const px = ox + ix * cellW;
      const useAfter = spec.canCompare && (px + 0.5 * cellW >= splitX);
      const val = (useAfter ? spec.gridB : spec.gridA)[iy][ix];
      if (val === null) continue;
      const [r, g, b] = sampleLut(spec.lut, (val - mn) / (mx - mn));
      ctx.fillStyle = `rgb(${{r}},${{g}},${{b}})`;
      ctx.fillRect(px, py, Math.ceil(cellW) + 0.5, Math.ceil(cellH) + 0.5);
    }}
  }}

  // Optional copper overlay
  if (document.getElementById("chk-copper").checked) {{
    const cny = DATA.grid.ny, cnx = DATA.grid.nx;
    const cw = drawW / cnx, ch = drawH / cny;
    ctx.fillStyle = "rgba(255,255,255,0.08)";
    for (let iy = 0; iy < cny; iy++) {{
      for (let ix = 0; ix < cnx; ix++) {{
        if (DATA.grid.copper_top[iy][ix]) {{
          ctx.fillRect(ox + ix * cw, oy + (cny - 1 - iy) * ch, cw, ch);
        }}
      }}
    }}
  }}

  // Board outline
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  DATA.board.outline_mm.forEach((pt, idx) => {{
    const [px, py] = toPx(pt[0], pt[1]);
    if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }});
  ctx.closePath();
  ctx.stroke();

  // Internal board cutouts (layer-11 slots / windows / mechanical openings)
  if (DATA.board.cutouts_mm && DATA.board.cutouts_mm.length) {{
    ctx.save();
    ctx.strokeStyle = "#f59e0b";
    ctx.fillStyle = "rgba(9,14,26,0.85)";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    for (const ring of DATA.board.cutouts_mm) {{
      if (!ring || ring.length < 3) continue;
      ctx.beginPath();
      ring.forEach((pt, idx) => {{
        const [px, py] = toPx(pt[0], pt[1]);
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }});
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }}
    ctx.restore();
  }}

  // Current quiver arrows with 25-degree arrowheads on IR_J view
  if (currentView === "IR_J" && DATA.quiver.length) {{
    ctx.strokeStyle = "rgba(255,255,255,0.88)";
    ctx.lineWidth = 1.25;
    const arrowLen = Math.max(8, Math.min(18, drawW * 0.03));
    const headLen = Math.max(3.5, arrowLen * 0.36);
    const wingAngle = (25 * Math.PI) / 180;
    for (const [x, y, ux, uy] of DATA.quiver) {{
      const [px, py] = toPx(x, y);
      const ex = px + ux * arrowLen;
      const ey = py - uy * arrowLen;
      const ang = Math.atan2(ey - py, ex - px);
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(ex, ey);
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - headLen * Math.cos(ang - wingAngle), ey - headLen * Math.sin(ang - wingAngle));
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - headLen * Math.cos(ang + wingAngle), ey - headLen * Math.sin(ang + wingAngle));
      ctx.stroke();
    }}
  }}

  // Active electrical layer corner badge on IR_J view
  if (currentView === "IR_J" && DATA.fields.ir_layer_name) {{
    const badgeTxt = `显示层：${{DATA.fields.ir_layer_name}}`;
    ctx.font = "bold 12px sans-serif";
    const tw = ctx.measureText(badgeTxt).width;
    ctx.fillStyle = "rgba(15,23,42,0.88)";
    ctx.fillRect(ox + 6, oy + 6, tw + 16, 22);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.strokeRect(ox + 6, oy + 6, tw + 16, 22);
    ctx.fillStyle = "#e0f2fe";
    ctx.fillText(badgeTxt, ox + 14, oy + 21);
  }}

  // Planned thermal vias overlay (clipped to After side when Before/After comparison curtain is active)
  if (document.getElementById("chk-vias").checked && DATA.plan.planned_vias) {{
    ctx.strokeStyle = "#22c55e";
    ctx.fillStyle = "rgba(34,197,94,0.35)";
    ctx.lineWidth = 1.5;
    for (const v of DATA.plan.planned_vias) {{
      const [px, py] = toPx(v.center_mm[0], v.center_mm[1]);
      if (spec.canCompare && px < splitX) continue;
      const rad = Math.max(3, (v.via_diameter_mm * 0.5 / bbox.width) * drawW);
      ctx.beginPath();
      ctx.arc(px, py, rad, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }}
  }}

  // Hotspot / bottleneck / hot-loop markers
  if (document.getElementById("chk-markers").checked) {{
    if (currentView === "T_top" || currentView === "T_bot") {{
      const pt = currentView === "T_top" ? sb.thermal.top_hotspot_mm : sb.thermal.bot_hotspot_mm;
      const [px, py] = toPx(pt[0], pt[1]);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px - 8, py); ctx.lineTo(px + 8, py);
      ctx.moveTo(px, py - 8); ctx.lineTo(px, py + 8);
      ctx.stroke();
    }} else if (currentView === "IR_J" && pn0) {{
      const [px, py] = toPx(pn0.bottleneck_mm[0], pn0.bottleneck_mm[1]);
      ctx.strokeStyle = "#fde047";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 9, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = "#fde047";
      ctx.font = "12px sans-serif";
      ctx.fillText(`窄颈瓶颈 ${{pn0.j_peak_amm2.toFixed(1)}} A/mm²`, px + 12, py - 6);
    }} else if (currentView === "B_mag") {{
      const hl = sb.magnetic_near_field.hot_loop_50pct_bbox_mm;
      if (hl) {{
        const [x0, y0] = toPx(hl[0], hl[3]);
        const [x1, y1] = toPx(hl[2], hl[1]);
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = "#f43f5e";
        ctx.lineWidth = 1.8;
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        ctx.setLineDash([]);
      }}
      const pk = sb.magnetic_near_field.peak_B_mm;
      const [px, py] = toPx(pk[0], pk[1]);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.stroke();
    }}
  }}

  // Before / After split curtain line
  if (spec.canCompare) {{
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(splitX, oy);
    ctx.lineTo(splitX, oy + drawH);
    ctx.stroke();
    ctx.fillStyle = "rgba(15,23,42,0.85)";
    ctx.fillRect(ox + 6, oy + 6, 86, 22);
    ctx.fillRect(ox + drawW - 92, oy + 6, 86, 22);
    ctx.fillStyle = "#f59e0b";
    ctx.font = "bold 12px sans-serif";
    ctx.fillText("优化前基线", ox + 14, oy + 21);
    ctx.fillStyle = "#22c55e";
    ctx.fillText("优化后复算", ox + drawW - 84, oy + 21);
  }}

  renderMeta = {{ ox, oy, drawW, drawH, bbox, spec }};
}}

canvas.addEventListener("mousemove", (e) => {{
  if (!renderMeta) return;
  const rect = canvas.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (canvas.width / rect.width);
  const cy = (e.clientY - rect.top) * (canvas.height / rect.height);
  const {{ ox, oy, drawW, drawH, bbox, spec }} = renderMeta;
  if (cx < ox || cx > ox + drawW || cy < oy || cy > oy + drawH) return;
  const xmm = bbox.xmin + ((cx - ox) / drawW) * bbox.width;
  const ymm = bbox.ymin + (1.0 - (cy - oy) / drawH) * bbox.height;
  const ix = Math.max(0, Math.min(spec.xs.length - 1, Math.floor(((cx - ox) / drawW) * spec.xs.length)));
  const iy = Math.max(0, Math.min(spec.ys.length - 1, Math.floor((1.0 - (cy - oy) / drawH) * spec.ys.length)));
  const va = spec.gridA[iy][ix];
  const vb = spec.gridB[iy][ix];
  let txt = `坐标 (${{xmm.toFixed(2)}}, ${{ymm.toFixed(2)}}) mm | `;
  if (va === null) {{
    txt += "板外 / 无铜区";
  }} else if (spec.canCompare) {{
    const dv = vb - va;
    txt += `优化前: ${{va.toFixed(2)}} ${{spec.unit}} → 优化后: ${{vb.toFixed(2)}} ${{spec.unit}} (Δ = ${{dv >= 0 ? "+" : ""}}${{dv.toFixed(2)}} ${{spec.unit}})`;
  }} else if (currentView === "IR_J") {{
    const jv = DATA.fields.J_ir_amm2[iy][ix];
    txt += `[${{DATA.fields.ir_layer_name || "Top"}}] 电势: ${{va.toFixed(2)}} ${{spec.unit}} · 电流密度: ${{jv !== null ? jv.toFixed(1) : "0.0"}} A/mm²`;
  }} else {{
    txt += `数值: ${{va.toFixed(2)}} ${{spec.unit}}`;
  }}
  document.getElementById("probe-bar").textContent = txt;
}});

document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentView = btn.dataset.view;
    document.querySelector('[data-view="IR_J"]').textContent = `DC 压降与电流密度 (${{DATA.fields.ir_layer_name || "Top"}})`;

render();
  }});
}});

const sliderEl = document.getElementById("compare-slider");
sliderEl.addEventListener("input", () => {{
  sliderRatio = Number(sliderEl.value) / 100.0;
  document.getElementById("slider-pct").textContent = `${{sliderEl.value}}%`;
  document.querySelector('[data-view="IR_J"]').textContent = `DC 压降与电流密度 (${{DATA.fields.ir_layer_name || "Top"}})`;

render();
}});

["chk-copper", "chk-vias", "chk-markers"].forEach(id => {{
  document.getElementById(id).addEventListener("change", render);
}});

document.querySelector('[data-view="IR_J"]').textContent = `DC 压降与电流密度 (${{DATA.fields.ir_layer_name || "Top"}})`;

render();
</script>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html
