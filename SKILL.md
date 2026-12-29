---
name: eprj3-thermo
description: 面向嘉立创 EDA 专业版（.eprj3 / .epro2 / .epcb2）的 2.5D 稀疏矩阵有限体积（FVM）电—热耦合场求解、准静态 Biot–Savart 近场磁分布、多模态物理场高清 PNG 导出、IPC-2152/IPC-2221B 电气-热 DFM 审计，以及「散热过孔 + 走线加宽 + 磁场/EMI 缝合地孔」三场全闭环 CLI 幂等 ECO 回写技能。
---

# eprj3-thermo Agent Skill

**参赛赛道**：`AI Agent 赛道（Agent / Skill / Workflow）` · `#嘉立创EDA AI生态热身赛`

## 适用场景与物理口径

- 适用：PCB 布局早期 2.5D 直流压降（IR-Drop）与窄颈电流密度定位、稳态/瞬态温升评估、板面上方高度 `z` 准静态近场磁通密度 `|B|` 与 EMI 跨参考平面分割诊断、FR-4 vs 单面铝基板工艺选型对比、多模态 AI 代理「看物理场图 + 读精确数值」驱动「散热过孔 + 瓶颈走线加宽 + EMI 缝合地孔」三场全闭环自动改板与隔离副本回写、IPC-2152 / IPC-2221B 电气-热 DFM 合规审计。
- 物理边界声明：定位为 **2.5D 快速近似物理场与准静态近场磁求解器**（稳态自然对流、正交各向异性 FR-4 与均匀等效材料假设），**不宣称取代 3D CFD 气流仿真或 GHz 全波电磁仿真，也不宣称实物热像仪或近场探头实测**。

---

## 多模态物理场看图改板协议（Vision + 2.5D Solver + Deterministic ECO）

当 AI 代理辅助工程师执行多轮 PCB 电—热—磁迭代优化时，**必须严格遵循以下 5 步闭环决策协议**：

1. **视觉与数值双输入（Observe）**：先调用 `render_multiphysics_snapshots`（或 CLI `eprj3-thermo snapshots`）离线导出 `thermal_top.png`、`current_density.png`、`magnetic_b_field.png` 及严格 RFC 8259 JSON 摘要 `snapshots_manifest.json`；多模态大模型同时**阅读三张物理场图**（识别热点扩散形态、窄颈瓶颈走线、50% 磁热环路包络与跨参考平面分割缝）与精确物理坐标数据。
2. **由 AI 决策优化策略（Decide）**：综合视觉场图与物理指标（$T_{\max}$、IR-Drop、$J_{\text{peak}}$、$|\mathbf{B}|_{\max}$、跨分割缝长与基材类型），决定本轮 ECO 组合与工艺参数（例如：FR-4 局部超温启用散热过孔、载流瓶颈超过 35 A/mm² 启用走线加宽、高频/大电流热环路或跨参考面分割启用 GND 缝合地孔；单面铝基板则拒绝打穿孔并改为加宽顶层铜皮/升级 2oz 铜厚）。
3. **由确定性算法生成安全坐标（Plan — 严禁盲猜坐标）**：**严禁大模型凭视觉估计或手工编造 PCB 坐标直接写入工程**！所有过孔点位与目标线宽必须交由确定性避障算法（全层补零 EDT + 矢量级全图元避障复核的 `plan_and_writeback_vias` / `plan_trace_widening` / `plan_and_writeback_emi_vias`）计算，确保 0 异网短路与 DFM 安全间距。
4. **隔离副本三清单幂等落盘（Act）**：如需写回 `.eprj3`，强制在独立副本目录调用 `writeback_*`（借助三套独立清单 `.eprj3-thermo-vias.json`、`.eprj3-thermo-tracks.json`、`.eprj3-thermo-emi-vias.json` 顺序写入且互不覆盖），并校验磁盘 `.epcb2`、重开核验与 `residual_active_sessions == 0`。
5. **差值复算与合规收敛（Verify）**：执行 Before/After 耦合复算、查看 `before_after_delta.png`（ΔT 与 Δ|B| 双差值场图）及可选 `--dfm-audit`（IPC-2152 / IPC-2221B 评分），确认温升/压降/近场磁达标后收敛结束；若某轮需撤回，传空列表即可幂等清空旧过孔或将旧走线还原至 `original_width_mm`。

---

## CLI 命令清单

所有对外与落盘 JSON 均严格遵循 RFC 8259（`allow_nan=False`），全部 HTML 报告与 PNG 物理场快照均纯离线零外部 CDN。

| 子命令 | 核心作用 | 常用参数 |
| :--- | :--- | :--- |
| `eprj3-thermo parse <input>` | 离线解析 `.eprj3/.epcb2/.epro2` 为解耦 `board_physics.json` | `-o board_physics.json` |
| `eprj3-thermo solve <input>` | 运行 2.5D 电—热—磁耦合求解并输出摘要/报告 | `--config`, `--substrate`, `--copper-oz`, `--grid-mm`, `--b-grid-mm`, `--z-mm`, `--temp-dependent-cu`, `--nonlinear-convection`, `--emissivity`, `--auto-heat`, `-o out_dir` |
| `eprj3-thermo optimize <input>` | 全层 EDT + 矢量级避障散热过孔规划与 Before/After 温降估算 | `--net`, `--threshold`, `--pitch`, `--hole-mm`, `--via-mm`, `--clearance`, `--max-vias`, `--force`, `-o plan.json` |
| `eprj3-thermo widen <input>` | 针对超载流瓶颈 `LINE` 走线规划同层避障加宽（跳过 `ARC`、同批多线互避让） | `--clearance`, `--board-edge-margin`, `--max-width`, `--eval-before-after`, `-o widen.json`, `--writeback-dir`, `--allow-existing-copy` |
| `eprj3-thermo emi-fix <input>` | 沿 `>=50% |B|_max` 热环路与跨分割槽规划避障 GND 缝合地孔并量化磁场降幅 | `--return-net`, `--b-threshold-ratio`, `--pitch`, `--clearance`, `--board-edge-margin`, `--max-vias`, `--eval-before-after`, `-o emi.json`, `--writeback-dir`, `--allow-existing-copy` |
| `eprj3-thermo snapshots <input>` | 离线导出热、电、磁三张高清 PNG 物理场图与严格 JSON 摘要供多模态 AI 看图 | `--config`, `--dpi`, `-o snap_dir` |
| `eprj3-thermo writeback <src>` | 将过孔规划通过 `lceda-pro` CLI 幂等回写至独立副本并重开核验 | `--plan`, `--output-dir`, `--cli`, `--allow-existing-copy`, `--no-verify-reopen` |
| `eprj3-thermo run <input>` | 端到端闭环；可选串联 `--widen-tracks`、`--emi-stitching`（三场全闭环）、`--export-snapshots` 与 `--dfm-audit` | `--widen-tracks`, `--emi-stitching`, `--export-snapshots`, `--dfm-audit`, `--net-voltages-json`, `--writeback-dir`, `-o out_dir` |
| `eprj3-thermo sweep <input>` | 一键对比 FR-4 1oz / 2oz / 1oz+散热过孔 / 单面铝基板 4 套方案，输出 JSON / MD / 零 CDN SVG HTML | `--config`, `--threshold`, `--max-vias`, `-o sweep_out` |
| `eprj3-thermo transient <input>` | 2.5D 隐式 Backward Euler 瞬态热响应（阶跃 `step` 或精确区间平均 `pulse` PWM，兼容 `--nonlinear-convection`） | `--duration-s`, `--dt-s`, `--load-mode`, `--period-s`, `--duty`, `-o tr_out` |
| `eprj3-thermo mcp` | 启动轻量 stdio MCP Server（兼容 `mcp 1.x / 2.x`，暴露 10 个工具） | 无 |

## 10 个确定性 MCP 工具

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
| 9 | `plan_and_writeback_emi_vias` | 沿 `>=50% |B|_max` 热环路与跨分割槽规划避障 GND 缝合地孔、量化 `|B|_max` 降幅并支持独立清单 CLI 回写 |
| 10 | `render_multiphysics_snapshots` | 离线导出热/电/磁高清 PNG 物理场图与热点/瓶颈/热环路 JSON 摘要，供多模态 AI 看图决策 |

## 安全守卫与三清单独立 ECO 规范

1. **绝不原地破坏源工程**：`writeback_thermal_vias`、`writeback_trace_widening` 与 `writeback_emi_vias` 强制要求独立副本目录；禁止父子路径包含、禁止覆盖或修改非空非受管目录（即使传入 `allow_existing_copy=True` 亦严格校验受管清单）。
2. **三套独立清单支持电—热—磁全闭环联合 ECO**：
   - 散热过孔：`.eprj3-thermo-vias.json`
   - 瓶颈走线加宽：`.eprj3-thermo-tracks.json`
   - 磁场/EMI 缝合地孔：`.eprj3-thermo-emi-vias.json`
   三者在同一个隔离工程副本内独立幂等更新、删除与回滚，彼此零干扰。
3. **单面铝基板防短路拦截**：当 `substrate == "aluminum_mcpcb"` 时，散热过孔与 EMI 缝合地孔规划器均自动返回 `skipped_mcpcb` 禁止打穿孔，并给出共面铺铜/铜厚/介质建议。
4. **CLI 会话清理**：每次 CLI 写回后均关闭并销毁会话，确保 `residual_active_sessions == 0`。

## 离线回归验证

```bash
# 全量 56 项离线验收测试（解析校准 + 案例 1/2/3A/3B + 三场全闭环 ECO + 高清 PNG 快照 + DFM 审计 + 10 工具 MCP）
pytest -v
```
