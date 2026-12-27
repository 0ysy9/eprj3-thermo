---
name: eprj3-thermo
description: 面向嘉立创 EDA 专业版（.eprj3 / .epro2 / .epcb2）的 2.5D 稀疏矩阵有限体积（FVM）电—热耦合场求解、准静态 Biot–Savart 近场磁分布、IPC-2152/IPC-2221B 电气-热 DFM 审计，以及避障散热过孔与瓶颈走线加宽 CLI 幂等 ECO 回写工具。
---

# eprj3-thermo Agent Skill

**赛道标签**：`#嘉立创EDA AI生态热身赛`（工具生态赛道）

## 适用场景与物理口径

- 适用：PCB 布局早期 2.5D 直流压降（IR-Drop）与窄颈电流密度定位、稳态/瞬态温升评估、板面上方高度 `z` 准静态近场磁通密度 `|B|` 与 EMI 跨参考平面分割诊断、FR-4 vs 单面铝基板工艺选型对比、避障散热过孔阵列与瓶颈走线加宽联合 ECO 规划及隔离副本回写、IPC-2152 / IPC-2221B 电气-热 DFM 合规审计。
- 物理边界声明：定位为 **2.5D 快速近似物理场与准静态近场磁求解器**（稳态自然对流、正交各向异性 FR-4 与均匀等效材料假设），**不宣称取代 3D CFD 气流仿真或 GHz 全波电磁仿真，也不宣称实物热像仪或近场探头实测**。

## CLI 命令清单

所有对外与落盘 JSON 均严格遵循 RFC 8259（`allow_nan=False`），全部 HTML 报告均零外部 CDN、支持 `file://` 直接打开。

| 子命令 | 核心作用 | 常用参数 |
| :--- | :--- | :--- |
| `eprj3-thermo parse <input>` | 离线解析 `.eprj3/.epcb2/.epro2` 为解耦 `board_physics.json` | `-o board_physics.json` |
| `eprj3-thermo solve <input>` | 运行 2.5D 电—热—磁耦合求解并输出摘要/报告 | `--config`, `--substrate`, `--copper-oz`, `--grid-mm`, `--b-grid-mm`, `--z-mm`, `--temp-dependent-cu`, `--nonlinear-convection`, `--emissivity`, `--auto-heat`, `-o out_dir` |
| `eprj3-thermo optimize <input>` | 全层 EDT + 矢量级避障散热过孔规划与 Before/After 温降估算 | `--net`, `--threshold`, `--pitch`, `--hole-mm`, `--via-mm`, `--clearance`, `--max-vias`, `--force`, `-o plan.json` |
| `eprj3-thermo widen <input>` | 针对超载流瓶颈 `LINE` 走线规划同层避障加宽（跳过 `ARC`、同批多线互避让） | `--clearance`, `--board-edge-margin`, `--max-width`, `--eval-before-after`, `-o widen.json`, `--writeback-dir`, `--allow-existing-copy` |
| `eprj3-thermo writeback <src>` | 将过孔规划通过 `lceda-pro` CLI 幂等回写至独立副本并重开核验 | `--plan`, `--output-dir`, `--cli`, `--allow-existing-copy`, `--no-verify-reopen` |
| `eprj3-thermo run <input>` | 全闭环流水线；可选开启 `--widen-tracks`（三阶段联合 ECO）与 `--dfm-audit`（IPC-2152/2221B 合规审计） | `--widen-tracks`, `--dfm-audit`, `--dfm-max-temp`, `--dfm-min-clearance`, `--dfm-min-edge-margin`, `--net-voltages-json`, `--writeback-dir`, `-o out_dir` |
| `eprj3-thermo sweep <input>` | 一键对比 FR-4 1oz / 2oz / 1oz+散热过孔 / 单面铝基板 4 套方案，输出 JSON / MD / 零 CDN SVG HTML | `--config`, `--threshold`, `--max-vias`, `-o sweep_out` |
| `eprj3-thermo transient <input>` | 2.5D 隐式 Backward Euler 瞬态热响应（阶跃 `step` 或精确区间平均 `pulse` PWM，兼容 `--nonlinear-convection`） | `--duration-s`, `--dt-s`, `--load-mode`, `--period-s`, `--duty`, `-o tr_out` |
| `eprj3-thermo mcp` | 启动轻量 stdio MCP Server（兼容 `mcp 1.x / 2.x`） | 无 |

## 8 个确定性 MCP 工具

| # | 工具名 | 用途 |
| :--- | :--- | :--- |
| 1 | `parse_board_physics` | 离线解析 `.eprj3/.epcb2/.epro2` 输出 `board_physics.json` 摘要与可选落盘 |
| 2 | `solve_electro_thermal_emi` | 2.5D DC IR-Drop + 稳态热场 + Biot–Savart 近场磁 + EMI 跨分割 + DC 瓶颈顾问 |
| 3 | `plan_and_writeback_vias` | 全层避障散热过孔规划（铝基板自动拦截）、可选 CLI 独立副本回写与降温闭环复算 |
| 4 | `get_default_sim_config` | 返回完整默认边界条件、材料参数与可选高阶模式开关模板 |
| 5 | `run_design_sweep` | 4 方案工艺选型对比，输出 `sweep_summary.json` / `sweep_report.md` / `sweep_report.html` |
| 6 | `run_transient_thermal` | 2.5D 瞬态热响应求解（`step` / `pulse`），输出 `transient_summary.json` / `transient_report.html` |
| 7 | `plan_trace_widening` | 瓶颈 `LINE` 走线安全避障加宽规划与可选 Before/After 电热收益量化 |
| 8 | `writeback_trace_widening` | 隔离副本幂等走线加宽 ECO 写回，自动维护 `.eprj3-thermo-tracks.json` 并支持多轮删减/空清单回滚 |

## 安全守卫与 ECO 规范

1. **绝不原地破坏源工程**：`writeback_thermal_vias` 与 `writeback_trace_widening` 强制要求独立副本目录；禁止父子路径包含、禁止覆盖非空非受管目录（即使传入 `allow_existing_copy=True` 亦校验托管清单存在性）。
2. **双独立清单支持联合 ECO**：过孔清单 `.eprj3-thermo-vias.json` 与走线清单 `.eprj3-thermo-tracks.json` 彼此解耦，可在同一隔离副本目录内顺序执行「过孔 + 走线加宽」写回与多轮 ECO 替换/回滚（过孔零孔清空、走线删减还原至 `original_width_mm` 或 `restored_empty`）。
3. **单面铝基板防短路拦截**：当 `substrate == "aluminum_mcpcb"` 时，过孔规划器自动返回 `skipped_mcpcb` 并禁止打导通穿孔，输出铺铜/铜厚/介质优化建议。
4. **CLI 会话清理**：每次 CLI 写回后均关闭并销毁会话，并在返回值报告 `residual_active_sessions == 0`。

## 离线回归验证

```bash
# 全量 52 项离线验收测试（解析校准 + 案例 1/2/3A/3B + 联合 ECO + IPC-2152/2221B DFM 审计 + 8 工具 MCP）
pytest -v
```
