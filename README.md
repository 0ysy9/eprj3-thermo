# eprj3-thermo

> 面向嘉立创 EDA 专业版（`.eprj3` / `.epro2` / `.epcb2`）的 **2.5D 稀疏矩阵有限体积（FVM）电—热耦合求解 + 准静态近场磁通密度（Biot–Savart）分布 + 多模态物理场高清快照 + 「散热过孔 / 走线加宽 / EMI 缝合地孔」三场全闭环 CLI 幂等回写工具**。

**参赛赛道**：**AI Agent 赛道（Agent / Skill / Workflow）** · `#嘉立创EDA AI生态热身赛`

![Case 1 多物理场仿真与优化预览](docs/images/case1_multiphysics_preview.png)

---

## 核心定位与差异化

相比仅做 1D IPC-2152 公式查表或只读静态检查的工具，`eprj3-thermo` 完整打通「**离线的全板 2.5D 物理场求解 → 准静态近场磁分布与 EMI 跨分割诊断 → 全层异网避障散热过孔规划 → 独立副本 CLI 幂等回写 → 降温和闭环复算 → 零依赖交互式 HTML 报告**」工程闭环：

| 对比维度 | 传统 1D IPC-2152 速算工具 | `eprj3-thermo`（本项目） |
| :--- | :--- | :--- |
| 求解维度与算法 | 1D 单段走线经验公式查表 | **2.5D 稀疏矩阵 FVM 求解**（`scipy.sparse.linalg.spsolve`），考虑实际铜皮形状、层间介质、过孔导热柱与邻近热耦合 |
| 直流压降与窄颈识别 | 仅估算单根线阻 | 求解二维薄铜连续方程 $-\nabla_{xy} \cdot (\sigma \cdot t_{\text{Cu}} \nabla_{xy} V) = i_s$（离散形式 $\mathbf{G}\mathbf{V} = \mathbf{I}$），输出全网电势分布、电流矢量 $\mathbf{J}(x,y)$、窄颈峰值电流密度（$\text{A/mm}^2$）与焦耳热源耦合（支持可选铜电导率温度修正双向迭代） |
| 近场磁与 EMI 检查 | 无近场磁通密度分布 | 基于 $\mathbf{J}(x,y)$ 向量化套用 **Biot–Savart 定律**输出板面上方高度 $z$ 的 3D 磁场与 $|\mathbf{B}|$（$\mu\text{T}$），叠加 50% 热环路包络与跨参考平面分割检查 |
| 基材适配与安全防呆 | 通常仅针对标准 FR-4 | 同时支持 **FR-4 双层/多层板** 与 **单面铝基板（`aluminum_mcpcb`）**；识别铝基板时自动禁止打穿孔防对铝基短路，并给出铺铜/铜厚/介质建议 |
| 过孔优化与写回闭环 | 只读报告或简单地孔缝合 | 基于全层异网欧氏距离场（EDT）+ 矢量级全图元（走线/焊盘/过孔/铜皮/填充/禁布区/金属化与非金属化圆孔及槽孔）双重安全间距复核规划同网散热过孔，并优先落点于底层同网铜皮；支持 `lceda-pro` CLI 独立副本多轮 ECO 幂等替换（含零孔清空）与 **Before / After $\Delta T$ 闭环复算** |
| 交互式可视化与 Agent 接入 | 文本/静态表格 | 单文件零 CDN 依赖交互式 HTML5 Canvas 报告（支持优化前/后滑块对比、`file://` 直接打开）+ 轻量 stdio MCP Server |

> **物理建模口径与免责声明**：`eprj3-thermo` 定位为 **2.5D 快速近似电—热—准静态近场磁求解器**，基于稳态均匀自然对流、正交各向异性 FR-4 与均匀等效材料假设，适用于 PCB 布局早期迭代、热/载流瓶颈定位与散热过孔方案对比；**不宣称取代三维 CFD 气流仿真或 GHz 全波电磁仿真，也不宣称实物热像仪或近场探头实测**。

---

## 双层解耦架构

1. **离线解析层（`eprj3_thermo.parser`）**：纯 Python + NumPy 离线解析 `.eprj3` / `.epcb2` / `.epro2`（遵循 V3 日志文档最大 `ticket` 最终一致性），提取板框（含 `POLY` 优先、层 11 `LINE`/`ARC`/`CIRCLE` 回退及板内开槽/挖空 `cutouts_mm`）、`LAYER_PHYS` 物理层叠、`LINE` / `ARC`、`PAD`（含底层封装局部 Y 镜像、无封装器件回退、跨多层金属化通孔焊盘铜筒及圆孔/腰形槽孔几何）、存活 `POUR` / `POURED`（自动滤除孤立 `POURED` 并处理 10 mil 像素缩放及描边）、`FILL` / `TEARDROP`、`REGION` 禁布区与 `VIA`（含盲埋孔起止层），输出标准解耦契约 `board_physics.json`；针对大电流网络提供**单网独立超覆盖栅格化（Supercover 4-连通保证）**。
2. **2.5D 物理场求解层（`eprj3_thermo.solver`）**：纯 NumPy / SciPy 稀疏求解器，吃 `board_physics.json` + `sim_config.json`：
   - **DC IR-Drop**：基于向量化 COO/CSR 边界装配求解跨层铜皮、镀铜过孔与多层 PTH 焊盘铜筒的电流分布与焦耳热（源/汇重叠防电流丢失，严格满足能量守恒 $P_{\text{Joule}} = I \cdot V$），并内置只读 **DC 瓶颈走线加宽顾问**（`dc_bottleneck_advisories`，自动定位超载流窄颈并输出建议线宽与降焦耳热预估）。
   - **2.5D 稳态热场**：叠加器件功耗与焦耳热，计入普通过孔（`vias_applied`）与跨层 PTH 焊盘铜筒（`pth_barrels_applied`）垂直导热，支持 `fr4` 与 `aluminum_mcpcb`，能量守恒相对误差 $< 10^{-11}$。
   - **解耦准静态 Biot–Savart 近场磁**：电流求解网格与磁场观测网格独立配置（如电流 `0.25 mm`、磁观测 `0.50 mm`），兼顾精度与速度。
   - **EMI 跨参考平面分割检查**：自动识别走线跨越相邻参考平面缝隙的坐标与缝长。
3. **避障规划与电—热—磁三场全闭环 CLI 幂等回写层（`optimizer` + `writeback` + `dfm`）**：
   - **散热过孔避障规划**：使用 `scipy.ndimage.distance_transform_edt`（四周补零）对全层异网铜皮、禁布区、金属化/非金属化圆孔及槽孔与板边/内孔计算安全距离，并做矢量级二次复核，确保零异网短路；空间不足时安全跳过并告警。
   - **瓶颈走线安全避障加宽（`widen` / `run --widen-tracks`）**：`plan_trace_widening()` 仅对 `LINE` 图元执行 `<= 0.10 mm` 加密采样 + 解析线段到过孔/槽孔/异网走线精确避障（支持同批多线互避让 working widths，自动跳过 `ARC`），支持离线前后电热量化对比（`evaluate_trace_widening_before_after()`，案例 1 单独加宽 `PWR_DRAIN` `1.00 → 4.08 mm` 压降 `47.06 → 36.17 mV`、顶层峰值 `194.01 → 180.82 °C`；联合 25 颗散热过孔 + 走线加宽三阶段闭环 `194.01 → 155.83 → 150.89 °C`，总温降 **`-43.12 °C`**、峰值电流密度 `142.86 → 75.23 A/mm²`）。
   - **磁场 / EMI 避障缝合地孔（`emi-fix` / `run --emi-stitching`）**：`plan_emi_stitching_vias()` 沿 `>= 50% |B|_max` 磁热环路包络与跨参考平面分割槽两侧 `1.0–2.5 mm` 桥接带优先在回流网多层铜皮重叠区布孔（复用全层 EDT + 矢量级避障及铝基板 `skipped_mcpcb` 自动拦截，保证 0 异网短路）；4 层跨分割测试板实测 `evaluate_emi_stitching_before_after()` 将全局峰值 $|\mathbf{B}|_{\max}$ 由 `492.44 → 348.03 μT`（**`-29.33%`**）、跨分割缝上方 $|\mathbf{B}|$ 由 `429.76 → 335.48 μT`（**`-21.94%`**），回流压降同步降低 `-58.9%`。
   - **三独立清单隔离副本幂等 ECO 写回与回滚**：`writeback_thermal_vias()`（`.eprj3-thermo-vias.json`）、`writeback_trace_widening()`（`.eprj3-thermo-tracks.json`，支持删减走线自动还原 `original_width_mm` 与空清单 `restored_empty`）与 `writeback_emi_vias()`（`.eprj3-thermo-emi-vias.json`，支持独立清空旧 EMI 地孔）可在同一隔离副本内顺序执行、互不覆盖，严格拦截跨目录非受管误改并确保残留活动会话为 `0`。
   - **可选 IPC-2152 / IPC-2221B 电气-热 DFM 合规审计（`--dfm-audit`）**：基于 `audit_electrical_thermal_dfm()` 纯离线检查超温热点、载流瓶颈、按异网压差动态查表（IPC-2221B Table 6-1 `B1`/`B2`/`B4`）的电气间隙与板边/开孔净距、以及过孔/PTH 最小焊环与孔壁间距，输出 `0–100` 评分与可执行修复建议。
4. **多模态高清 PNG 快照、单文件交互式 HTML 报告与 10 工具 MCP Server（`report` + `cli` + `mcp_server`）**：
   - **多模态物理场快照导出（`snapshots` / `run --export-snapshots`）**：`render_multiphysics_snapshots()` 纯离线（`matplotlib Agg`，零外网/CDN）导出 `thermal_top.png`、`current_density.png`、`magnetic_b_field.png` 及优化前后 `before_after_delta.png` 差值图 + 严格 RFC 8259 JSON 清单，支持多模态 AI 代理「看图 + 读数」决策并调用确定性避障算法安全改板（详见 [SKILL.md](SKILL.md)）。
   - `thermal_emi_report.html`、`transient_report.html` 与 `sweep_report.html` 及全部 CLI/MCP JSON 输出均严格遵循 RFC 8259（`allow_nan=False`，零外部 CDN），支持多物理场热力图、**优化前 / 优化后对比滑块**、联合 ECO 三阶段表、EMI 缝合闭环与 DFM 合规审计面板。
   - stdio MCP Server 同时兼容 `mcp 1.x` 与 `mcp 2.x`，暴露 **10 个确定性工具**。

---

## 显式边界条件与默认材料假设

所有求解均在报告与 `summary.json` 中显式记录完整参数，支持通过 `sim_config.json` 覆写：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| 环境温度 $T_{\text{amb}}$ | `25.0 °C` | 静止空气环境 |
| 顶/底表面自然对流+线性辐射 $h_{\text{top}} / h_{\text{bot}}$ | `12.0 / 8.0 W/(m²·K)` | 典型水平 PCB 自然对流近似 |
| 铜电导率 $\sigma_{\text{Cu}}$ / 导热率 $k_{\text{Cu}}$ | `5.8×10⁷ S/m` / `385 W/(m·K)` | 退火铜（20 °C）；默认铜厚取层叠或 `1 oz = 35 μm` |
| 可选铜电导率温度修正 `temp_dependent_cu` | `false`（`cu_alpha_per_k = 0.00393 K⁻¹`） | 默认关闭以保持基准确定性；开启后执行 2–3 轮电—热双向迭代 $\sigma(T) = \sigma_{20}/[1+\alpha(T-20)]$ 并记录收敛曲线 |
| FR-4 等效导热率 $k_{xy} / k_z$ | `0.35 / 0.30 W/(m·K)` | 标准 FR-4 玻纤基板（典型厚 `1.6 mm`） |
| 铝基板（`aluminum_mcpcb`）介质 / 铝基 | `0.10 mm, 1.5 W/(m·K)` / `1.5 mm, 167 W/(m·K)` | 单面铝基板导热绝缘层 + 5052/6061 铝基 |
| 过孔孔壁镀铜厚度 | `25 μm` | 标准 PTH 过孔壁镀铜厚度 |
| 近场磁观测高度 $z$ | `2.0 mm` | 位于顶层铜面上方 $z$ 处 |

---

## 实测验收数据汇总

以下全部数据均由本仓库自动化测试与实际求解脚本实测得到：

### 1. 解析解自动校准回归（直导线 $I=5.0\text{ A}$、有效中心距 $L_{\text{eff}}=200.0\text{ mm}$（`401` 格）、线宽 $w=0.5\text{ mm}$、`1 oz` 铜）
- **DC 压降**：计算值 `985.2217 mV` vs 理论值 `985.2217 mV`（相对误差 `2.40×10⁻⁹%`），焦耳热 `4.92611 W` 精确等于 $I \cdot V$，总电流偶极矩 $\sum J_x \, dA$ 与 $I \cdot L_{\text{eff}}$ 吻合至 `< 10⁻⁹`。
- **Biot–Savart 磁通密度**：
  - $z = 2.0\text{ mm}$：数值 $|\mathbf{B}| = 499.9000\ \mu\text{T}$（$B_y = -499.9000\ \mu\text{T}$，符合右手定则），对无限长公式 $B_\infty = \frac{\mu_0 I}{2\pi z} = 500.0000\ \mu\text{T}$ 误差 **`0.020%`**，对有限长（$L_{\text{eff}}=200.0\text{ mm}$）解析解误差 **`0.0000%`**。
  - $z = 5.0\text{ mm}$：数值 $|\mathbf{B}| = 199.7505\ \mu\text{T}$，对 $B_\infty = 200.0000\ \mu\text{T}$ 误差 **`0.125%`**，对有限长解析解误差 **`0.0000%`**。

### 2. 三大验收案例实测汇总

| 验收案例 | 配置 / 网格 | 实测核心指标 | 求解耗时 | 验收结论 |
| :--- | :--- | :--- | ---: | :--- |
| **案例 1：自建 MIT 双层功率基准板** (`power_stage_2l.eprj3`，`50×40 mm`，`2.0 W` MOSFET + `5.0 A` 含 `1.0 mm` 窄颈 + 底层 `GATE_DRV` 异网 + 参考面分割) | `FR-4 1oz` 基线 (`0.50 mm` / `0.25 mm`) | 顶层峰值 **`194.01 °C`** / **`192.09 °C`**；压降 `47.06` / `46.23 mV`；窄颈峰值 `142.9` / `150.8 A/mm²`；$z=2\text{ mm}$ $|\mathbf{B}|_{\max} = 478.76$ / `476.44 μT`；检出 `SENSE_SIG` 跨分割 `3.0 mm` | `167 ms` / `1.65 s`（磁观测 `108` / `512 ms`） | **PASS**（`format validate` 0 错误 0 警告） |
| 案例 1 闭环优化 | `FR-4 1oz` + 25 颗 EDT 避障过孔 (`0.50 mm` / `0.25 mm`) | 顶层峰值降至 **`155.83 °C`** / **`154.77 °C`**（**$\Delta T = -38.18^\circ\text{C}$ / $-37.32^\circ\text{C}$**）；`25/25` 颗直连底层同网铜皮，全层异网冲突 **`0`**（严格避开底层 `GATE_DRV`） | `~170 ms` / `~1.6 s` | **PASS** |
| 案例 1 铝基板对照 | `aluminum_mcpcb 1oz` (`0.50 mm` / `0.25 mm`) | 顶层峰值 **`84.74 °C`** / **`84.63 °C`**（板面 `80.23–84.74 °C`，较 FR-4 基线降 **`-109.27 °C`** / **`-107.46 °C`**）；自动触发 `skipped_mcpcb` 禁止穿孔并输出散热建议 | `~200 ms` / `~1.6 s` | **PASS** |
| **案例 2：真实 4 层开源板 `CH32H417`** (`33.38×33.38 mm`，1,086 直线、201 弧、250 过孔、376 焊盘含 72 颗多层 PTH、含 `TP1` 回退) | `3V3` `1.5 A` + `U1` `1.5 W` (`0.50 mm` / `0.25 mm`) | Supercover 保证 `0.50 mm` 跨层连通 **16/16 焊盘**（含 250 过孔 + 72 PTH 铜筒）；压降 `63.37` / `114.32 mV`；$|\mathbf{B}|_{\max} = 145.31$ / `148.26 μT`；4 层峰值温度 **`136.25 °C`** / **`143.30 °C`**（能量守恒误差 `< 1.4×10⁻¹²`） | `0.94 s` / `5.04 s`（磁观测 `14.9` / `52.0 ms`） | **PASS**（离线 `derived` 快照可免网复现） |
| **案例 3：官方 `eprj3-example` 两轮 ECO 幂等回写 + 异网占满防呆** | 离线防呆 + `JLCEDA Pro 4.1.140` CLI 实机两轮回写 | 异网占满场景安全返回 `skipped_no_safe_space`（0 冲突）；第 1 轮写入 `4` 孔、第 2 轮改间距删旧 `4` 建新 `6` 孔（磁盘/重开均精确匹配 `6/6`，无重复叠加），残留活动会话 **`0`** | 约 `56 s` / 轮（含重开核验） | **PASS** |

> **案例 1 电流路径与可选高阶物理模式说明**：`fixtures/power_stage_2l/sim_config_fr4.json` 中 `power_nets[0].layer_id = 1` 刻意固定顶层直流电流路径，以便在完全一致的焦耳热与磁场基线下，独立对照「FR-4 无孔 vs FR-4 加散热过孔 vs 单面铝基板」的纯导热降温收益（若移除 `layer_id: 1`，同网散热过孔将同时分流部分直流电流并进一步降低压降与焦耳热）。以下高阶物理模式均为 **Opt-in（默认关闭，不影响既有基准）**：
> - **铜电导率温度修正（`--temp-dependent-cu`）**：按全板所有热层最大格点温差迭代收敛（案例 1 在 `0.50 mm` 下经 3 轮收敛：峰值由 `194.01 °C` 升至 `199.77 °C`，压降由 `47.06 mV` 升至 `69.23 mV`）。
> - **非线性自然对流与热辐射（`--nonlinear-convection`，默认发射率 $\varepsilon=0.85$）**：逐单元迭代耦合 $h_{\text{conv}}(T) \propto \Delta T^{0.25}$ 与 Stefan–Boltzmann 辐射项（案例 1 经 4 轮收敛至 `161.53 °C`，顶面等效均值 `16.85 W/(m²·K)`，能量守恒误差 `2.7×10⁻¹³`）。
> - **Power + 回流地平面闭环磁场（`return_net` / 有符号 `current_a`）**：多网矢量叠加 3D 电流场计算近场 $|\mathbf{B}|$（测试板 $z=2\text{ mm}$ 下完整 `GND` 回流抵消近场 $|\mathbf{B}|$ 约 `27.5%`，加入平面分割槽后槽上方 $|\mathbf{B}|$ 抬升 `+26.1%`、全局峰值抬升 `+44.5%`）。
> - **2.5D 瞬态热响应（`eprj3-thermo transient`）**：基于隐式 Backward Euler 支持阶跃与精确区间平均 PWM 脉冲负载（兼容 `--nonlinear-convection` 与非线性稳态严格同源收敛；案例 1 线性阶跃 $\tau_{63\%} \approx 30.15\text{ s}$，非线性辐射阶跃 $\tau_{63\%} \approx 19.56\text{ s}$ 且 `400 s` 收敛至 `161.24 °C` vs 稳态 `161.53 °C`）。

---

## 快速开始

### 1. 环境安装（Python ≥ 3.10）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. 纯离线一键复现（无需联网、无需 `lceda-pro`）

```bash
# 运行全部 56 项离线自动化验收测试（解析校准 + 案例 1/2/3A/3B + HTML 报告 + 三场全闭环 ECO + PNG 快照 + DFM 审计 + 10 工具 stdio MCP 握手）
pytest -v

# 案例 1：FR-4 基准板一键闭环求解 + 避障过孔规划（25 颗，与上表及预览图严格一致）+ 交互式 HTML/Markdown 报告
eprj3-thermo run fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_fr4.json \
  --threshold 100 \
  --max-vias 25 \
  --out-dir out/case1_fr4

# 案例 1：切换单面铝基板对比（自动拦截打孔并输出建议）
eprj3-thermo run fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_mcpcb.json \
  --out-dir out/case1_mcpcb

# 案例 2：真实 4 层板 CH32H417 纯离线派生快照联算（IR-Drop + 4 层热场 + 近场 |B|）
eprj3-thermo solve fixtures/derived/ch32h417_board_physics.json \
  --config fixtures/derived/ch32h417_sim_config.json \
  -o out/case2_ch32h417

# 一键 4 方案工艺选型扫描（FR-4 1oz / 2oz / 1oz+自动散热过孔 / 单面铝基板，输出 JSON / Markdown / 零 CDN SVG HTML 报告）
eprj3-thermo sweep fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_fr4.json \
  --threshold 100 \
  --max-vias 25 \
  -o out/case1_sweep

# 零配置档快速体验：对任意陌生板开启 --auto-heat 自动推断核心发热器件（无需手写 sim_config.json）
eprj3-thermo solve fixtures/derived/ch32h417_board_physics.json --auto-heat -o out/ch32_auto

# 可选高阶物理模式：非线性自然对流+热辐射 / 2.5D 瞬态热响应（支持 step 与 pulse 脉冲占空比）
eprj3-thermo solve fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_fr4.json \
  --nonlinear-convection -o out/case1_nonlinear

eprj3-thermo transient fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_fr4.json \
  --duration-s 120 --dt-s 5 --load-mode step -o out/case1_transient

# 瓶颈走线避障加宽与 Before/After 电热收益评估（独立子命令 widen）
eprj3-thermo widen fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_fr4.json \
  --eval-before-after -o out/case1_widen.json

# 磁场 / EMI 避障缝合地孔规划与 Before/After 磁场降幅评估（独立子命令 emi-fix）
eprj3-thermo emi-fix fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_fr4.json \
  --eval-before-after -o out/case1_emi_fix.json

# 离线导出热/电/磁三张高清 PNG 物理场快照 + 严格 JSON 摘要（供多模态 AI 看图决策）
eprj3-thermo snapshots fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_fr4.json \
  -o out/case1_snapshots

# 电—热—磁三场全闭环 ECO + 高清 PNG 差值快照 + 可选 IPC-2152/IPC-2221B DFM 审计（Opt-in）
eprj3-thermo run fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_fr4.json \
  --threshold 100 --max-vias 25 \
  --widen-tracks --emi-stitching --export-snapshots --dfm-audit -o out/case1_3field_closed_loop
```

生成完成后，直接用浏览器以 `file://` 打开 `out/case1_fr4/thermal_emi_report.html`、`out/case1_sweep/sweep_report.html` 或 `out/case1_transient/transient_report.html`，即可交互查看多物理场热力图、**优化前 / 优化后对比滑块**、四方案选型对比图与瞬态温升曲线。

### 3. 可选：拉取外部开源原始工程并执行 CLI 实机回写复现

为严格尊重第三方开源工程许可证（`CH32H417` 为 GPL-3.0），本仓库不打包原始外部源文件，仅附带离线派生几何契约 `fixtures/derived/`。如需从上游固定 Commit 拉取原始工程（含 SHA-256 校验）并测试本机 `lceda-pro` CLI 两轮 ECO 回写：

```bash
# 按需拉取并校验外部示例（eprj3-example 与 ch32h417）
python3 scripts/fetch_fixtures.py all

# 执行含两轮 ECO 幂等回写与重开核验的完整 CLI 集成测试（需已安装 JLCEDA Pro >= 4.1.79）
EPRJ3_THERMO_RUN_CLI_TESTS=1 pytest -v tests/test_case3_writeback.py

# 或直接通过命令行将规划的散热过孔回写到独立副本并自动闭环复算
eprj3-thermo run fixtures/power_stage_2l/power_stage_2l.eprj3 \
  --config fixtures/power_stage_2l/sim_config_fr4.json \
  --threshold 100 \
  --max-vias 25 \
  --writeback-dir out/power_stage_2l_with_vias \
  --out-dir out/case1_closed_loop
```

> 可通过 `--cli` 参数或环境变量 `LCEDA_CLI_BIN` 指定 `lceda-pro` / `easyeda-pro` 可执行文件路径。

---

## MCP Server 配置（stdio，兼容 `mcp 1.x / 2.x`）

启动服务：

```bash
eprj3-thermo mcp
```

在支持 MCP 的 AI 客户端配置中加入：

```json
{
  "mcpServers": {
    "eprj3-thermo": {
      "command": "eprj3-thermo",
      "args": ["mcp"]
    }
  }
}
```

暴露的 **10 个确定性工具**（另见仓库根目录 [SKILL.md](SKILL.md) 多模态看图改板协议）：
1. `parse_board_physics`：离线解析 `.eprj3` / `.epcb2` / `.epro2` 输出解耦契约 `board_physics.json`。
2. `solve_electro_thermal_emi`：运行 2.5D DC IR-Drop、稳态热场、Biot–Savart 近场磁、EMI 跨分割检查与 DC 瓶颈走线加宽建议（支持 `temp_dependent_cu`、`cu_alpha_per_k`、`nonlinear_convection`、`emissivity`、`auto_heat` 参数），可选输出 HTML/Markdown 报告。
3. `plan_and_writeback_vias`：执行全层 EDT 避障散热过孔规划（铝基板自动拦截；支持 `hole_diameter_mm` / `via_diameter_mm` / `force` 与 `temp_dependent_cu` / `cu_alpha_per_k` 参数透传），支持可选 `lceda-pro` CLI 独立副本幂等回写（含零孔 ECO 清空）与 Before/After 降温复算。
4. `get_default_sim_config`：返回完整默认边界条件与材料配置模板。
5. `run_design_sweep`：一键运行 4 方案工艺选型对比（FR-4 1oz/2oz/散热过孔阵列 vs 单面铝基板），可选输出 `sweep_summary.json`、`sweep_report.md` 与零 CDN `sweep_report.html`。
6. `run_transient_thermal`：运行 2.5D 隐式 Backward Euler 瞬态热响应求解（支持 `step` 阶跃与 `pulse` 精确平均占空比 PWM 脉冲，兼容 `nonlinear_convection`），可选输出 `transient_summary.json` 与零 CDN `transient_report.html`。
7. `plan_trace_widening`：针对超载流瓶颈 `LINE` 走线执行加密采样 + 解析避障加宽规划（自动跳过 `ARC` 并维护同批多线安全间距），支持可选 Before/After 电热量化对比与严格 RFC 8259 JSON 导出。
8. `writeback_trace_widening`：将规划好的走线加宽安全幂等写回隔离 `.eprj3` 副本（维护 `.eprj3-thermo-tracks.json` 并支持多轮 ECO 删减走线自动还原 `original_width_mm` 与空清单完整回滚）。
9. `plan_and_writeback_emi_vias`：沿 `>= 50% |B|_max` 磁热环路与跨分割槽规划避障 GND/回流缝合地孔（铝基板自动拦截），量化 Before/After `|B|_max` 降幅并支持经独立 `.eprj3-thermo-emi-vias.json` 清单的 CLI 幂等回写。
10. `render_multiphysics_snapshots`：纯离线导出热/电/磁高清 PNG 物理场图（`thermal_top.png`、`current_density.png`、`magnetic_b_field.png`）及热点/瓶颈/热环路严格 JSON 摘要，供多模态 AI 代理“看图 + 读数”驱动安全 ECO 迭代。

---

## 许可证

本项目源代码与自建 `fixtures/power_stage_2l/` 基准工程采用 [MIT License](LICENSE)。外部参考测试工程按需通过 `scripts/fetch_fixtures.py` 拉取并遵循其上游许可证。
