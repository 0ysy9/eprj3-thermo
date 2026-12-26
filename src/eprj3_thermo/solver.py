"""2.5D FVM Electro-Thermal, Quasi-Static Biot-Savart, and EMI Split-Plane Solver.

Explicit modeling scope (approximate numerical physics solver):
  - DC IR-Drop: 2.5D FVM sparse solve of -div_xy(sigma * t_Cu * grad_xy(V)) = i_s
    (discrete form G * V = I) across copper layers + PTH via barrels.
  - Steady-State Thermal: 2.5D FVM sparse solve combining lateral copper/substrate conduction,
    through-thickness dielectric resistance (FR-4 or Aluminum MCPCB), plated via thermal barrels,
    and top/bottom natural convection + linearized radiation boundary conditions.
  - Near-Field Magnetic Flux Density: Vectorized quasi-static Biot-Savart integration from J(x,y)
    at observation height z_mm on a decoupled observation grid.
  - EMI Geometry Check: Hot-loop localization and adjacent reference-plane split crossing detection.

This solver does NOT claim to replace 3D CFD airflow solvers or GHz full-wave EM simulations.
"""

from __future__ import annotations

import copy
import math
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve

from eprj3_thermo.parser import (
    BoardGrid,
    build_board_grid,
    find_connected_components_3d,
    rasterize_net_mask,
)

MU0_OVER_4PI = 1e-7  # T*m/A
SIGMA_CU = 5.8e7  # S/m (annealed copper at 20 C)
K_CU = 385.0  # W/(m*K)
K_AL = 167.0  # W/(m*K) (5052/6061 aluminum)
K_FR4_XY = 0.35  # W/(m*K) in-plane FR-4
K_FR4_Z = 0.30  # W/(m*K) through-plane FR-4
VIA_PLATING_M = 25e-6  # 25 um standard PTH barrel wall thickness


def get_default_sim_config() -> dict[str, Any]:
    """Return a clean default sim_config dictionary with explicit boundary conditions."""
    return {
        "substrate": "fr4",  # "fr4" | "aluminum_mcpcb"
        "copper_oz": None,  # None uses stackup thickness; or float e.g. 1.0, 2.0
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "z_mm": 2.0,
        "t_amb_c": 25.0,
        "h_top": 12.0,  # W/(m^2*K) natural convection + linearized radiation
        "h_bot": 8.0,  # W/(m^2*K)
        "sigma_cu_s_m": SIGMA_CU,
        "temp_dependent_cu": False,  # Optional bidirectional electro-thermal coupling
        "cu_alpha_per_k": 0.00393,  # Copper TCR at 20 C (IEC standard)
        "electro_thermal_max_iter": 3,
        "electro_thermal_tol_c": 0.2,
        "k_cu_w_mk": K_CU,
        "k_fr4_xy_w_mk": K_FR4_XY,
        "k_fr4_z_w_mk": K_FR4_Z,
        "mcpcb_diel_thick_mm": 0.10,
        "mcpcb_diel_k_w_mk": 1.5,
        "mcpcb_al_thick_mm": 1.50,
        "k_al_w_mk": K_AL,
        "via_plating_um": 25.0,
        "heat_sources": [],
        "power_nets": [],
        "emi_ref_net": None,  # Auto-detect GND/largest plane if None
        "emi_check_nets": None,  # Check all non-reference nets if None
    }


def _validate_sim_config(cfg: dict[str, Any]) -> None:
    """Validate physical/numerical simulation parameters; raise ValueError on invalid inputs."""
    for key in ("grid_mm", "b_field_grid_mm", "via_plating_um", "sigma_cu_s_m"):
        raw = cfg.get(key)
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid sim_config parameter {key!r}: expected finite number > 0, got {raw!r}") from exc
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid sim_config parameter {key!r}: must be > 0, got {val!r}")

    for key in ("h_top", "h_bot"):
        raw = cfg.get(key)
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid sim_config parameter {key!r}: expected finite number >= 0, got {raw!r}") from exc
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid sim_config parameter {key!r}: must be >= 0, got {val!r}")

    if cfg.get("copper_oz") is not None:
        raw_oz = cfg["copper_oz"]
        try:
            oz = float(raw_oz)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid sim_config parameter 'copper_oz': expected finite number > 0, got {raw_oz!r}"
            ) from exc
        if not math.isfinite(oz) or oz <= 0.0:
            raise ValueError(f"Invalid sim_config parameter 'copper_oz': must be > 0, got {oz!r}")

    raw_z = cfg.get("z_mm")
    try:
        z_val = float(raw_z)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid sim_config parameter 'z_mm': expected finite real number, got {raw_z!r}") from exc
    if not math.isfinite(z_val):
        raise ValueError(f"Invalid sim_config parameter 'z_mm': must be finite, got {z_val!r}")


def merge_sim_config(user_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Merge partial user simulation config onto defaults and validate physical parameters."""
    cfg = copy.deepcopy(get_default_sim_config())
    if user_cfg:
        for k, v in user_cfg.items():
            if v is not None or k in ("copper_oz", "emi_ref_net", "emi_check_nets"):
                cfg[k] = copy.deepcopy(v)
    _validate_sim_config(cfg)
    return cfg


def infer_default_heat_sources(
    board_data: dict[str, Any],
    default_power_w: float = 1.5,
    max_sources: int = 2,
) -> list[dict[str, Any]]:
    """Heuristically infer 1-2 default heat sources when sim_config has no heat_sources.

    Prioritizes power/active designators (Q*, U*, IC*, D*, L*) and largest total pad footprint area.
    Only intended for explicit opt-in use (e.g. CLI `--auto-heat`).
    """
    if not math.isfinite(float(default_power_w)) or float(default_power_w) <= 0.0:
        raise ValueError(f"default_power_w must be > 0, got {default_power_w!r}")
    max_sources = max(1, int(max_sources))

    def _poly_area_mm2(poly: list[list[float]]) -> float:
        if len(poly) < 3:
            return 0.0
        a = 0.0
        for i in range(len(poly)):
            x0, y0 = float(poly[i][0]), float(poly[i][1])
            x1, y1 = float(poly[(i + 1) % len(poly)][0]), float(poly[(i + 1) % len(poly)][1])
            a += x0 * y1 - x1 * y0
        return abs(0.5 * a)

    pads_by_comp: dict[str, list[dict[str, Any]]] = {}
    for pad in board_data.get("pads", []):
        desig = pad.get("component")
        if desig:
            pads_by_comp.setdefault(str(desig), []).append(pad)

    copper_ids = [int(c["layer_id"]) for c in board_data.get("copper_layers", [])]
    top_lid = copper_ids[0] if copper_ids else 1

    candidates: list[dict[str, Any]] = []
    for comp in board_data.get("components", []):
        desig = str(comp.get("designator") or "").strip()
        du = desig.upper()
        if re.match(r"^(Q|U|IC)\d*", du):
            tier = 3
        elif re.match(r"^(D|L)\d*", du):
            tier = 2
        else:
            tier = 1
        cpads = pads_by_comp.get(desig, [])
        total_area = 0.0
        xs: list[float] = []
        ys: list[float] = []
        for p in cpads:
            poly = p.get("polygon_mm") or []
            area = _poly_area_mm2(poly)
            total_area += area if area > 0.0 else 0.8
            if poly:
                for pt in poly:
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
            elif p.get("center_mm"):
                xs.append(float(p["center_mm"][0]))
                ys.append(float(p["center_mm"][1]))
        if xs and ys:
            cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
            w_mm = max(4.0, min(14.0, (max(xs) - min(xs)) + 1.0))
            h_mm = max(4.0, min(14.0, (max(ys) - min(ys)) + 1.0))
        else:
            cx, cy = float(comp["center_mm"][0]), float(comp["center_mm"][1])
            w_mm, h_mm = 5.0, 5.0
        lid = int(comp.get("layer_id", top_lid))
        if lid not in copper_ids:
            lid = top_lid
        candidates.append(
            {
                "designator": desig or "COMP",
                "tier": tier,
                "area_mm2": total_area,
                "pad_count": len(cpads),
                "center_mm": [round(cx, 3), round(cy, 3)],
                "size_mm": [round(w_mm, 2), round(h_mm, 2)],
                "layer_id": lid,
            }
        )

    if candidates:
        candidates.sort(
            key=lambda c: (c["tier"], c["area_mm2"], c["pad_count"], c["designator"]),
            reverse=True,
        )
        chosen = [candidates[0]]
        if max_sources >= 2 and len(candidates) >= 2:
            c2 = candidates[1]
            if c2["tier"] >= 2 or c2["area_mm2"] >= 0.25 * max(candidates[0]["area_mm2"], 1e-6):
                chosen.append(c2)
        if len(chosen) == 1:
            weights = [1.0]
        else:
            w1 = max(chosen[0]["area_mm2"], 1.0) * (1.5 if chosen[0]["tier"] > chosen[1]["tier"] else 1.0)
            w2 = max(chosen[1]["area_mm2"], 1.0)
            s = w1 + w2
            weights = [w1 / s, w2 / s]
        out: list[dict[str, Any]] = []
        rem = float(default_power_w)
        for idx, (c, wt) in enumerate(zip(chosen, weights)):
            pwr = round(float(default_power_w) * wt, 4) if idx < len(chosen) - 1 else round(rem, 4)
            rem -= pwr
            out.append(
                {
                    "name": f"{c['designator']}_AUTO",
                    "designator": c["designator"],
                    "power_w": pwr,
                    "center_mm": c["center_mm"],
                    "size_mm": c["size_mm"],
                    "layer_id": c["layer_id"],
                    "auto_inferred": True,
                }
            )
        return out

    # Fallback when board has no component records: pick largest pad or board bbox center
    all_pads = board_data.get("pads", [])
    if all_pads:
        best_pad = max(all_pads, key=lambda p: _poly_area_mm2(p.get("polygon_mm") or []))
        cx, cy = float(best_pad["center_mm"][0]), float(best_pad["center_mm"][1])
        lid = int(best_pad["layers"][0]) if best_pad.get("layers") else top_lid
        return [
            {
                "name": "AUTO_PAD_HEAT",
                "power_w": round(float(default_power_w), 4),
                "center_mm": [round(cx, 3), round(cy, 3)],
                "size_mm": [5.0, 5.0],
                "layer_id": lid,
                "auto_inferred": True,
            }
        ]

    bbox = board_data["board"]["bbox_mm"]
    cx = 0.5 * (float(bbox["xmin"]) + float(bbox["xmax"]))
    cy = 0.5 * (float(bbox["ymin"]) + float(bbox["ymax"]))
    return [
        {
            "name": "AUTO_BOARD_HEAT",
            "power_w": round(float(default_power_w), 4),
            "center_mm": [round(cx, 3), round(cy, 3)],
            "size_mm": [round(min(6.0, 0.25 * float(bbox["width"])), 2), round(min(6.0, 0.25 * float(bbox["height"])), 2)],
            "layer_id": top_lid,
            "auto_inferred": True,
        }
    ]


@dataclass
class CoupledSimulationResult:
    """Full simulation output holding summary JSON data plus 2D/3D numerical arrays."""

    config: dict[str, Any]
    grid: BoardGrid
    summary: dict[str, Any]
    T_grid: np.ndarray  # (n_th_layers, ny, nx) deg C (NaN outside board)
    V_grid: np.ndarray | None  # (n_layers, ny, nx) V (primary power net)
    Jx: np.ndarray  # (n_layers, ny, nx) A/m (accumulated across power nets)
    Jy: np.ndarray  # (n_layers, ny, nx) A/m
    J_vol_amm2: np.ndarray  # (n_layers, ny, nx) A/mm^2
    joule_w: np.ndarray  # (n_layers, ny, nx) W
    obs_xs_mm: np.ndarray
    obs_ys_mm: np.ndarray
    Bmag_uT: np.ndarray  # (ny_obs, nx_obs) uT
    Bx_uT: np.ndarray
    By_uT: np.ndarray
    Bz_uT: np.ndarray


def solve_dc_ir_drop(
    net_mask: np.ndarray,
    layer_cu_thick_m: list[float],
    layer_z_m: list[float],
    vias: list[dict[str, Any]],
    grid_m: float,
    source_cells: list[tuple[int, int, int]],
    sink_cells: list[tuple[int, int, int]],
    current_a: float,
    sigma_cu: float = SIGMA_CU,
    via_plating_m: float = VIA_PLATING_M,
    sigma_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve 2.5D FVM DC IR-Drop: -div_xy(sigma * t_Cu * grad_xy(V)) = i_s (discrete G * V = I)."""
    t0 = time.perf_counter()
    n_layers, ny, nx = net_mask.shape
    node_id = np.full((n_layers, ny, nx), -1, dtype=np.int32)
    n_nodes = int(net_mask.sum())
    if n_nodes == 0:
        raise ValueError("Target net has zero active copper cells")
    node_id[net_mask] = np.arange(n_nodes, dtype=np.int32)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    diag = np.zeros(n_nodes, dtype=np.float64)

    def _add_edges(u: np.ndarray, v: np.ndarray, g: np.ndarray) -> None:
        if len(u) == 0:
            return
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([-g, -g])
        np.add.at(diag, u, g)
        np.add.at(diag, v, g)

    # In-plane edges (square cells => h/h cancels, G = sigma_eff * t_cu)
    for l in range(n_layers):
        t_l = layer_cu_thick_m[l]
        ids = node_id[l]
        mh = (ids[:, :-1] >= 0) & (ids[:, 1:] >= 0)
        uh, vh = ids[:, :-1][mh], ids[:, 1:][mh]
        mv = (ids[:-1, :] >= 0) & (ids[1:, :] >= 0)
        uv, vv = ids[:-1, :][mv], ids[1:, :][mv]
        if sigma_grid is None:
            g_sheet = sigma_cu * t_l
            _add_edges(uh, vh, np.full(len(uh), g_sheet, dtype=np.float64))
            _add_edges(uv, vv, np.full(len(uv), g_sheet, dtype=np.float64))
        else:
            sl = sigma_grid[l]
            s1h, s2h = sl[:, :-1][mh], sl[:, 1:][mh]
            gh = (2.0 * s1h * s2h / np.maximum(s1h + s2h, 1e-12)) * t_l
            _add_edges(uh, vh, gh)
            s1v, s2v = sl[:-1, :][mv], sl[1:, :][mv]
            gv = (2.0 * s1v * s2v / np.maximum(s1v + s2v, 1e-12)) * t_l
            _add_edges(uv, vv, gv)

    # Via and PTH pad barrel vertical edges spanning layer_indices
    vias_applied = 0
    pth_barrels_applied = 0
    for via in vias:
        ix, iy = via["ix"], via["iy"]
        if not (0 <= ix < nx and 0 <= iy < ny):
            continue
        d_hole_m = via["hole_mm"] * 1e-3
        area_barrel = math.pi * (d_hole_m + via_plating_m) * via_plating_m
        v_layers = sorted(set(via.get("layer_indices", list(range(n_layers)))))
        applied_any = False
        for idx in range(len(v_layers) - 1):
            l0, l1 = v_layers[idx], v_layers[idx + 1]
            if 0 <= l0 < n_layers and 0 <= l1 < n_layers:
                u = node_id[l0, iy, ix]
                v = node_id[l1, iy, ix]
                if u >= 0 and v >= 0:
                    dz = abs(layer_z_m[l1] - layer_z_m[l0])
                    if dz > 1e-9:
                        if sigma_grid is None:
                            s_eff = sigma_cu
                        else:
                            s0 = float(sigma_grid[l0, iy, ix])
                            s1 = float(sigma_grid[l1, iy, ix])
                            s_eff = 2.0 * s0 * s1 / max(s0 + s1, 1e-12)
                        g_via = s_eff * area_barrel / dz
                        _add_edges(
                            np.array([u], dtype=np.int32),
                            np.array([v], dtype=np.int32),
                            np.array([g_via], dtype=np.float64),
                        )
                        applied_any = True
        if applied_any:
            if via.get("kind") == "pth_pad":
                pth_barrels_applied += 1
            else:
                vias_applied += 1

    raw_src_ids = sorted({int(node_id[l, iy, ix]) for (l, iy, ix) in source_cells if node_id[l, iy, ix] >= 0})
    snk_ids = sorted({int(node_id[l, iy, ix]) for (l, iy, ix) in sink_cells if node_id[l, iy, ix] >= 0})
    if not raw_src_ids or not snk_ids:
        raise ValueError(f"Invalid source/sink mapping: src={len(raw_src_ids)}, snk={len(snk_ids)}")

    snk_set = set(snk_ids)
    src_ids = [sid for sid in raw_src_ids if sid not in snk_set]
    overlap_cells_excluded = len(raw_src_ids) - len(src_ids)
    if not src_ids:
        raise ValueError(
            f"Source and sink regions completely overlap on the active net grid "
            f"({overlap_cells_excluded} overlapping cell(s)); refine grid_mm or separate source/sink coordinates."
        )

    # Tiny leakage prevents singularity on disconnected copper islands of the same net
    diag += 1e-12
    rows.append(np.arange(n_nodes, dtype=np.int32))
    cols.append(np.arange(n_nodes, dtype=np.int32))
    vals.append(diag)

    # Vectorized Dirichlet row elimination directly in COO -> CSR (avoids .tolil() overhead)
    all_rows = np.concatenate(rows)
    all_cols = np.concatenate(cols)
    all_vals = np.concatenate(vals)

    snk_arr = np.asarray(snk_ids, dtype=np.int32)
    is_sink = np.zeros(n_nodes, dtype=bool)
    is_sink[snk_arr] = True

    keep = ~is_sink[all_rows]
    bc_rows = np.concatenate([all_rows[keep], snk_arr])
    bc_cols = np.concatenate([all_cols[keep], snk_arr])
    bc_vals = np.concatenate([all_vals[keep], np.ones(len(snk_arr), dtype=np.float64)])

    A = sparse.coo_matrix((bc_vals, (bc_rows, bc_cols)), shape=(n_nodes, n_nodes)).tocsr()

    rhs = np.zeros(n_nodes, dtype=np.float64)
    src_arr = np.asarray(src_ids, dtype=np.int32)
    rhs[src_arr] = current_a / len(src_ids)
    rhs[snk_arr] = 0.0

    V_vec = spsolve(A, rhs)
    V_grid = np.full((n_layers, ny, nx), np.nan, dtype=np.float64)
    V_grid[net_mask] = V_vec

    Jx = np.zeros((n_layers, ny, nx), dtype=np.float64)
    Jy = np.zeros((n_layers, ny, nx), dtype=np.float64)
    joule_w = np.zeros((n_layers, ny, nx), dtype=np.float64)

    for l in range(n_layers):
        t_l = layer_cu_thick_m[l]
        vl = V_grid[l]
        valid_h = net_mask[l, :, :-1] & net_mask[l, :, 1:]
        dvh = np.where(valid_h, vl[:, :-1] - vl[:, 1:], 0.0)
        if sigma_grid is None:
            gh_arr = sigma_cu * t_l
        else:
            sl = sigma_grid[l]
            gh_arr = (2.0 * sl[:, :-1] * sl[:, 1:] / np.maximum(sl[:, :-1] + sl[:, 1:], 1e-12)) * t_l
        ih = gh_arr * dvh
        ph = 0.5 * gh_arr * dvh * dvh
        joule_w[l, :, :-1] += ph
        joule_w[l, :, 1:] += ph

        valid_v = net_mask[l, :-1, :] & net_mask[l, 1:, :]
        dvv = np.where(valid_v, vl[:-1, :] - vl[1:, :], 0.0)
        if sigma_grid is None:
            gv_arr = sigma_cu * t_l
        else:
            sl = sigma_grid[l]
            gv_arr = (2.0 * sl[:-1, :] * sl[1:, :] / np.maximum(sl[:-1, :] + sl[1:, :], 1e-12)) * t_l
        iv = gv_arr * dvv
        pv = 0.5 * gv_arr * dvv * dvv
        joule_w[l, :-1, :] += pv
        joule_w[l, 1:, :] += pv

        # FVM flux-consistent cell-center current integral: J * dA = 0.5 * (I_in + I_out) * h
        ix_in = np.zeros((ny, nx), dtype=np.float64)
        ix_out = np.zeros((ny, nx), dtype=np.float64)
        ix_in[:, 1:] = ih
        ix_out[:, :-1] = ih
        Jx[l] = np.where(net_mask[l], 0.5 * (ix_in + ix_out) / grid_m, 0.0)

        iy_in = np.zeros((ny, nx), dtype=np.float64)
        iy_out = np.zeros((ny, nx), dtype=np.float64)
        iy_in[1:, :] = iv
        iy_out[:-1, :] = iv
        Jy[l] = np.where(net_mask[l], 0.5 * (iy_in + iy_out) / grid_m, 0.0)

    # Via barrel Joule heat
    for via in vias:
        ix, iy = via["ix"], via["iy"]
        if not (0 <= ix < nx and 0 <= iy < ny):
            continue
        d_hole_m = via["hole_mm"] * 1e-3
        area_barrel = math.pi * (d_hole_m + via_plating_m) * via_plating_m
        v_layers = sorted(set(via.get("layer_indices", list(range(n_layers)))))
        for idx in range(len(v_layers) - 1):
            l0, l1 = v_layers[idx], v_layers[idx + 1]
            if 0 <= l0 < n_layers and 0 <= l1 < n_layers and net_mask[l0, iy, ix] and net_mask[l1, iy, ix]:
                dz = abs(layer_z_m[l1] - layer_z_m[l0])
                if dz > 1e-9:
                    if sigma_grid is None:
                        s_eff = sigma_cu
                    else:
                        s0 = float(sigma_grid[l0, iy, ix])
                        s1 = float(sigma_grid[l1, iy, ix])
                        s_eff = 2.0 * s0 * s1 / max(s0 + s1, 1e-12)
                    g_via = s_eff * area_barrel / dz
                    dv = V_grid[l0, iy, ix] - V_grid[l1, iy, ix]
                    pv = 0.5 * g_via * dv * dv
                    joule_w[l0, iy, ix] += pv
                    joule_w[l1, iy, ix] += pv

    v_src_mean = float(np.mean([V_vec[sid] for sid in src_ids]))
    j_sheet_mag = np.hypot(Jx, Jy)
    j_vol_amm2 = np.zeros_like(j_sheet_mag)
    for l in range(n_layers):
        j_vol_amm2[l] = j_sheet_mag[l] / max(layer_cu_thick_m[l], 1e-9) * 1e-6

    peak_idx = np.unravel_index(int(np.argmax(j_vol_amm2)), j_vol_amm2.shape)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "V_grid": V_grid,
        "Jx": Jx,
        "Jy": Jy,
        "J_vol_amm2": j_vol_amm2,
        "joule_w": joule_w,
        "ir_drop_mv": v_src_mean * 1e3,
        "v_max_mv": float(np.nanmax(V_grid)) * 1e3,
        "v_min_mv": float(np.nanmin(V_grid)) * 1e3,
        "total_joule_w": float(joule_w.sum()),
        "expected_iv_w": float(current_a * v_src_mean),
        "j_peak_amm2": float(j_vol_amm2[peak_idx]),
        "j_peak_index": (int(peak_idx[0]), int(peak_idx[1]), int(peak_idx[2])),
        "vias_applied": vias_applied,
        "pth_barrels_applied": pth_barrels_applied,
        "overlap_cells_excluded": overlap_cells_excluded,
        "active_nodes": n_nodes,
        "solve_ms": dt_ms,
    }


def compute_biot_savart_plane(
    Jx: np.ndarray,
    Jy: np.ndarray,
    xs_m: np.ndarray,
    ys_m: np.ndarray,
    layer_z_m: list[float],
    grid_m: float,
    obs_xs_m: np.ndarray,
    obs_ys_m: np.ndarray,
    obs_z_m: float,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Vectorized quasi-static Biot-Savart magnetic field B(x, y, z_obs) in microtesla (uT)."""
    t0 = time.perf_counter()
    dA = grid_m * grid_m
    mag = np.hypot(Jx, Jy)
    nz = mag > 1e-9
    src_l, src_iy, src_ix = np.nonzero(nz)
    shape = (len(obs_ys_m), len(obs_xs_m))
    if len(src_l) == 0:
        z0 = np.zeros(shape, dtype=np.float64)
        return {
            "Bx_uT": z0,
            "By_uT": z0,
            "Bz_uT": z0,
            "Bmag_uT": z0,
            "peak_B_uT": 0.0,
            "peak_obs_index": (0, 0),
            "src_cells": 0,
            "obs_points": int(shape[0] * shape[1]),
            "solve_ms": 0.0,
        }

    sx = xs_m[src_ix]
    sy = ys_m[src_iy]
    sz = np.asarray(layer_z_m, dtype=np.float64)[src_l]
    mx = Jx[src_l, src_iy, src_ix] * dA
    my = Jy[src_l, src_iy, src_ix] * dA

    ox_grid, oy_grid = np.meshgrid(obs_xs_m, obs_ys_m)
    ox = ox_grid.ravel()
    oy = oy_grid.ravel()
    n_obs = len(ox)

    Bx = np.zeros(n_obs, dtype=np.float64)
    By = np.zeros(n_obs, dtype=np.float64)
    Bz = np.zeros(n_obs, dtype=np.float64)

    dz_vec = obs_z_m - sz
    dz2_vec = dz_vec * dz_vec
    # Finite-cell singularity softening ONLY for near-coincident points (r < 0.1 * grid_m)
    r2_thresh = (0.1 * grid_m) ** 2
    r2_soft = max((0.25 * grid_m) ** 2, 1e-18)
    for i0 in range(0, n_obs, batch_size):
        i1 = min(n_obs, i0 + batch_size)
        rx = ox[i0:i1, None] - sx[None, :]
        ry = oy[i0:i1, None] - sy[None, :]
        r2 = rx * rx + ry * ry + dz2_vec[None, :]
        r2 = np.where(r2 < r2_thresh, r2_soft, r2)
        inv_r3 = 1.0 / (r2 * np.sqrt(r2))
        Bx[i0:i1] = inv_r3 @ (my * dz_vec)
        By[i0:i1] = -(inv_r3 @ (mx * dz_vec))
        Bz[i0:i1] = (inv_r3 * ry) @ mx - (inv_r3 * rx) @ my

    scale_uT = MU0_OVER_4PI * 1e6
    Bx = (Bx * scale_uT).reshape(shape)
    By = (By * scale_uT).reshape(shape)
    Bz = (Bz * scale_uT).reshape(shape)
    Bmag = np.sqrt(Bx * Bx + By * By + Bz * Bz)
    peak_idx = np.unravel_index(int(np.argmax(Bmag)), shape)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "Bx_uT": Bx,
        "By_uT": By,
        "Bz_uT": Bz,
        "Bmag_uT": Bmag,
        "peak_B_uT": float(Bmag[peak_idx]),
        "peak_obs_index": (int(peak_idx[0]), int(peak_idx[1])),
        "src_cells": int(len(src_l)),
        "obs_points": int(n_obs),
        "solve_ms": dt_ms,
    }


def solve_thermal_2p5d(
    board_mask: np.ndarray,
    copper_mask: np.ndarray,
    power_w: np.ndarray,
    grid_m: float,
    substrate: str,
    copper_thick_m: list[float],
    diel_thick_m: list[float],
    vias: list[dict[str, Any]],
    t_amb_c: float = 25.0,
    h_top: float = 12.0,
    h_bot: float = 8.0,
    k_cu: float = K_CU,
    k_fr4_xy: float = K_FR4_XY,
    k_fr4_z: float = K_FR4_Z,
    mcpcb_diel_thick_m: float = 0.10e-3,
    mcpcb_diel_k: float = 1.5,
    mcpcb_al_thick_m: float = 1.50e-3,
    k_al: float = K_AL,
    via_plating_m: float = VIA_PLATING_M,
    pth_barrels: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Solve 2.5D steady-state thermal FVM for FR-4 (N-layer) or Aluminum MCPCB."""
    t0 = time.perf_counter()
    ny, nx = board_mask.shape
    vias_applied = 0
    pth_barrels_applied = 0
    via_notice = ""

    if substrate == "aluminum_mcpcb":
        n_layers = 2
        k_lat = np.zeros((2, ny, nx), dtype=np.float64)
        k_lat[0] = np.where(copper_mask[0], k_cu * copper_thick_m[0], 0.0) + mcpcb_diel_k * mcpcb_diel_thick_m
        k_lat[1] = k_al * mcpcb_al_thick_m
        g_vert_bg = [mcpcb_diel_k * (grid_m * grid_m) / mcpcb_diel_thick_m]
        eff_diel = [mcpcb_diel_thick_m]
        p_layers = np.zeros((2, ny, nx), dtype=np.float64)
        p_layers[0] = power_w.sum(axis=0)
        via_notice = (
            "检测到单面铝基板（aluminum_mcpcb）：为防止导通穿孔击穿绝缘层与铝基短路，"
            "求解与优化流程已自动禁止打穿孔散热过孔；建议优先增大顶层铺铜面积、提高铜厚（2oz）"
            "或选用更高导热系数绝缘介质（如 2.0-3.0 W/(m*K)）并加强背面铝基散热接触。"
        )
    elif substrate == "fr4":
        n_layers = copper_mask.shape[0]
        if n_layers == 1:
            # Single-layer FR-4 fallback: model top copper + bottom FR-4 face
            n_layers = 2
            d_single = diel_thick_m[0] if diel_thick_m else 1.6e-3
            k_lat = np.zeros((2, ny, nx), dtype=np.float64)
            k_lat[0] = np.where(copper_mask[0], k_cu * copper_thick_m[0], 0.0) + k_fr4_xy * (0.5 * d_single)
            k_lat[1] = k_fr4_xy * (0.5 * d_single)
            g_vert_bg = [k_fr4_z * (grid_m * grid_m) / d_single]
            eff_diel = [d_single]
            p_layers = np.zeros((2, ny, nx), dtype=np.float64)
            p_layers[0] = power_w[0]
        else:
            sub_share = np.zeros(n_layers, dtype=np.float64)
            for l in range(n_layers - 1):
                sub_share[l] += 0.5 * diel_thick_m[l]
                sub_share[l + 1] += 0.5 * diel_thick_m[l]
            k_lat = np.zeros((n_layers, ny, nx), dtype=np.float64)
            for l in range(n_layers):
                k_lat[l] = np.where(copper_mask[l], k_cu * copper_thick_m[l], 0.0) + k_fr4_xy * sub_share[l]
            g_vert_bg = [k_fr4_z * (grid_m * grid_m) / d for d in diel_thick_m]
            eff_diel = list(diel_thick_m)
            p_layers = power_w
    else:
        raise ValueError(f"Unsupported substrate: {substrate!r}. Expected 'fr4' or 'aluminum_mcpcb'.")

    active_3d = np.broadcast_to(board_mask[None, :, :], (n_layers, ny, nx))
    node_id = np.full((n_layers, ny, nx), -1, dtype=np.int32)
    n_nodes = int(active_3d.sum())
    node_id[active_3d] = np.arange(n_nodes, dtype=np.int32)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    diag = np.zeros(n_nodes, dtype=np.float64)
    rhs = np.zeros(n_nodes, dtype=np.float64)

    def _add_edges(u: np.ndarray, v: np.ndarray, g: np.ndarray) -> None:
        if len(u) == 0:
            return
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([-g, -g])
        np.add.at(diag, u, g)
        np.add.at(diag, v, g)

    # 1. In-plane harmonic-mean thermal conductance
    for l in range(n_layers):
        ids = node_id[l]
        kl = k_lat[l]
        mh = (ids[:, :-1] >= 0) & (ids[:, 1:] >= 0)
        k1, k2 = kl[:, :-1][mh], kl[:, 1:][mh]
        _add_edges(ids[:, :-1][mh], ids[:, 1:][mh], 2.0 * k1 * k2 / np.maximum(k1 + k2, 1e-18))

        mv = (ids[:-1, :] >= 0) & (ids[1:, :] >= 0)
        k1, k2 = kl[:-1, :][mv], kl[1:, :][mv]
        _add_edges(ids[:-1, :][mv], ids[1:, :][mv], 2.0 * k1 * k2 / np.maximum(k1 + k2, 1e-18))

    # 2. Through-thickness dielectric conductance
    for l in range(n_layers - 1):
        m = (node_id[l] >= 0) & (node_id[l + 1] >= 0)
        u, v = node_id[l][m], node_id[l + 1][m]
        _add_edges(u, v, np.full(len(u), g_vert_bg[l], dtype=np.float64))

    # 3. Plated via & PTH pad vertical thermal barrels (FR-4 only)
    if substrate == "fr4":
        def _assemble_vertical_barrels(items: list[dict[str, Any]], default_is_pth: bool) -> tuple[int, int]:
            n_via = 0
            n_pth = 0
            for barrel in items:
                ix, iy = barrel["ix"], barrel["iy"]
                if not (0 <= ix < nx and 0 <= iy < ny) or not board_mask[iy, ix]:
                    continue
                d_hole_m = barrel["hole_mm"] * 1e-3
                area_barrel = math.pi * (d_hole_m + via_plating_m) * via_plating_m
                v_layers = sorted(set(barrel.get("layer_indices", list(range(n_layers)))))
                applied_any = False
                for idx in range(len(v_layers) - 1):
                    l0, l1 = v_layers[idx], v_layers[idx + 1]
                    if 0 <= l0 < n_layers and 0 <= l1 < n_layers:
                        u = node_id[l0, iy, ix]
                        v = node_id[l1, iy, ix]
                        if u >= 0 and v >= 0:
                            dz = sum(eff_diel[l0:l1])
                            if dz > 1e-9:
                                g_via_th = k_cu * area_barrel / dz
                                _add_edges(
                                    np.array([u], dtype=np.int32),
                                    np.array([v], dtype=np.int32),
                                    np.array([g_via_th], dtype=np.float64),
                                )
                                applied_any = True
                if applied_any:
                    is_pth = default_is_pth or (barrel.get("kind") == "pth_pad")
                    if is_pth:
                        n_pth += 1
                    else:
                        n_via += 1
            return n_via, n_pth

        if vias:
            nv, npth = _assemble_vertical_barrels(vias, default_is_pth=False)
            vias_applied += nv
            pth_barrels_applied += npth
        if pth_barrels:
            nv, npth = _assemble_vertical_barrels(pth_barrels, default_is_pth=True)
            vias_applied += nv
            pth_barrels_applied += npth

    # 4. Top/bottom natural convection + linearized radiation
    dA = grid_m * grid_m
    top_ids = node_id[0][board_mask]
    bot_ids = node_id[n_layers - 1][board_mask]
    g_top = h_top * dA
    g_bot = h_bot * dA
    diag[top_ids] += g_top
    rhs[top_ids] += g_top * t_amb_c
    diag[bot_ids] += g_bot
    rhs[bot_ids] += g_bot * t_amb_c

    # 5. Heat sources (device dissipation + Joule heat)
    rhs += p_layers[active_3d]

    rows.append(np.arange(n_nodes, dtype=np.int32))
    cols.append(np.arange(n_nodes, dtype=np.int32))
    vals.append(diag)
    A = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_nodes, n_nodes),
    ).tocsr()

    T_vec = spsolve(A, rhs)
    T_grid = np.full((n_layers, ny, nx), np.nan, dtype=np.float64)
    T_grid[active_3d] = T_vec

    p_in_total = float(p_layers[active_3d].sum())
    q_out_top = float(np.sum(g_top * (T_grid[0][board_mask] - t_amb_c)))
    q_out_bot = float(np.sum(g_bot * (T_grid[-1][board_mask] - t_amb_c)))
    q_out_total = q_out_top + q_out_bot

    top_idx = np.unravel_index(int(np.nanargmax(T_grid[0])), (ny, nx))
    bot_idx = np.unravel_index(int(np.nanargmax(T_grid[-1])), (ny, nx))
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "T_grid": T_grid,
        "T_top_max_c": float(T_grid[0][top_idx]),
        "T_bot_max_c": float(T_grid[-1][bot_idx]),
        "T_top_mean_c": float(np.nanmean(T_grid[0])),
        "T_bot_mean_c": float(np.nanmean(T_grid[-1])),
        "top_hotspot_index": (int(top_idx[0]), int(top_idx[1])),
        "bot_hotspot_index": (int(bot_idx[0]), int(bot_idx[1])),
        "p_in_w": p_in_total,
        "q_out_w": q_out_total,
        "energy_balance_rel_err": abs(p_in_total - q_out_total) / max(p_in_total, 1e-12),
        "vias_applied": vias_applied,
        "pth_barrels_applied": pth_barrels_applied,
        "via_notice": via_notice,
        "nodes": n_nodes,
        "solve_ms": dt_ms,
    }


def check_emi_split_plane_crossings(
    board_data: dict[str, Any],
    grid: BoardGrid,
    ref_net: str | None = None,
    check_nets: list[str] | None = None,
    min_gap_mm: float = 0.5,
) -> dict[str, Any]:
    """Detect signal/power traces crossing splits/gaps in their adjacent reference copper plane."""
    if grid.n_layers < 2:
        return {"reference_net": None, "crossings": [], "note": "Single-layer board has no adjacent reference plane."}

    # Auto-detect reference plane net if not provided (prefer GND/PGND/AGND or net with largest inner/bottom pour)
    if ref_net is None:
        nets_set = set(board_data.get("nets", []))
        for candidate in ("GND", "PGND", "AGND", "VSS"):
            if candidate in nets_set:
                ref_net = candidate
                break
        if ref_net is None and board_data.get("pours"):
            # Pick the net with most pours on non-top layers
            counts: dict[str, int] = {}
            for p in board_data["pours"]:
                n = p.get("net", "")
                if n:
                    counts[n] = counts.get(n, 0) + 1
            if counts:
                ref_net = max(counts, key=lambda k: counts[k])

    if ref_net:
        ref_mask, _ = rasterize_net_mask(board_data, grid, ref_net, supercover=False)
    else:
        ref_mask = grid.copper_mask

    # Choose adjacent reference layer index for each copper layer index
    adj_ref: dict[int, int] = {}
    for li in range(grid.n_layers):
        if li == 0:
            adj_ref[li] = 1
        elif li == grid.n_layers - 1:
            adj_ref[li] = grid.n_layers - 2
        else:
            # Prefer neighbor layer with higher reference copper fill
            c_prev = int(ref_mask[li - 1].sum())
            c_next = int(ref_mask[li + 1].sum())
            adj_ref[li] = li - 1 if c_prev >= c_next else li + 1

    crossings: list[dict[str, Any]] = []
    step_mm = max(0.25, 0.5 * grid.grid_mm)
    allowed_nets = set(check_nets) if check_nets is not None else None

    for trk in board_data.get("tracks", []):
        tnet = trk.get("net", "")
        if not tnet or tnet == ref_net:
            continue
        if allowed_nets is not None and tnet not in allowed_nets:
            continue
        li = grid.layer_idx_map.get(int(trk["layer_id"]))
        if li is None:
            continue
        ref_li = adj_ref[li]
        plane = ref_mask[ref_li]
        # Skip if adjacent layer has almost no reference copper (<5% board) to avoid false positives on un-poured layers
        if float(plane.sum()) / max(1, int(grid.board_mask.sum())) < 0.05:
            continue

        pts = trk["points_mm"]
        # Sample along entire polyline
        samples: list[tuple[float, float, bool]] = []
        for k in range(len(pts) - 1):
            x0, y0 = pts[k]
            x1, y1 = pts[k + 1]
            seg_len = math.hypot(x1 - x0, y1 - y0)
            n_st = max(2, int(math.ceil(seg_len / step_mm)))
            for s in range(n_st + (1 if k == len(pts) - 2 else 0)):
                t = s / n_st
                sx = x0 + t * (x1 - x0)
                sy = y0 + t * (y1 - y0)
                ix = int(np.clip(round((sx - float(grid.xs_mm[0])) / grid.grid_mm), 0, grid.nx - 1))
                iy = int(np.clip(round((sy - float(grid.ys_mm[0])) / grid.grid_mm), 0, grid.ny - 1))
                samples.append((sx, sy, bool(plane[iy, ix])))

        # Detect TRUE -> FALSE+ -> TRUE transitions (true split-plane crossing)
        i = 0
        while i < len(samples):
            if samples[i][2]:
                j = i + 1
                while j < len(samples) and not samples[j][2]:
                    j += 1
                if j > i + 1 and j < len(samples) and samples[j][2]:
                    gx0, gy0, _ = samples[i + 1]
                    gx1, gy1, _ = samples[j - 1]
                    gap_len = math.hypot(gx1 - gx0, gy1 - gy0) + step_mm
                    if gap_len >= min_gap_mm:
                        mx, my = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
                        crossings.append(
                            {
                                "track_id": trk["id"],
                                "net": tnet,
                                "signal_layer": grid.copper_layers[li]["name"],
                                "ref_layer": grid.copper_layers[ref_li]["name"],
                                "crossing_mm": [round(mx, 3), round(my, 3)],
                                "gap_length_mm": round(gap_len, 3),
                                "severity": "high" if gap_len >= 2.0 else "medium",
                            }
                        )
                i = j
            else:
                i += 1

    return {
        "reference_net": ref_net,
        "crossing_count": len(crossings),
        "crossings": crossings[:50],
    }


def _resolve_pad_or_region_cells(
    board_data: dict[str, Any],
    grid: BoardGrid,
    net_mask: np.ndarray,
    net_name: str,
    spec_pad: str | None,
    spec_mm: list[float] | None,
    spec_region_mm: list[float] | None,
    spec_layer_id: int | None,
) -> list[tuple[int, int, int]]:
    """Map user pad/coordinate/region spec to active (layer_idx, iy, ix) cells on net_mask."""
    cells: list[tuple[int, int, int]] = []
    target_layers = (
        [grid.layer_idx_map[spec_layer_id]]
        if spec_layer_id is not None and spec_layer_id in grid.layer_idx_map
        else list(range(grid.n_layers))
    )

    if spec_region_mm and len(spec_region_mm) == 4:
        xmin, ymin, xmax, ymax = [float(v) for v in spec_region_mm]
        mx = (grid.xs_mm >= xmin) & (grid.xs_mm <= xmax)
        my = (grid.ys_mm >= ymin) & (grid.ys_mm <= ymax)
        for li in target_layers:
            sub = net_mask[li] & my[:, None] & mx[None, :]
            ys_i, xs_i = np.nonzero(sub)
            for iy, ix in zip(ys_i.tolist(), xs_i.tolist()):
                cells.append((li, iy, ix))
        if cells:
            return cells

    if spec_pad:
        # Match component designator ("J1") or "J1.1" or pad id
        desig, pnum = (spec_pad.split(".", 1) if "." in spec_pad else (spec_pad, None))
        for pad in board_data.get("pads", []):
            if pad.get("net") != net_name:
                continue
            if pad.get("component") == desig and (pnum is None or str(pad.get("num")) == pnum):
                px, py = pad["center_mm"]
                ix = int(np.clip(round((px - float(grid.xs_mm[0])) / grid.grid_mm), 0, grid.nx - 1))
                iy = int(np.clip(round((py - float(grid.ys_mm[0])) / grid.grid_mm), 0, grid.ny - 1))
                for lid in pad["layers"]:
                    li = grid.layer_idx_map.get(int(lid))
                    if li is not None and net_mask[li, iy, ix]:
                        cells.append((li, iy, ix))
        if cells:
            return cells

    if spec_mm and len(spec_mm) == 2:
        px, py = float(spec_mm[0]), float(spec_mm[1])
        ix = int(np.clip(round((px - float(grid.xs_mm[0])) / grid.grid_mm), 0, grid.nx - 1))
        iy = int(np.clip(round((py - float(grid.ys_mm[0])) / grid.grid_mm), 0, grid.ny - 1))
        for li in target_layers:
            if net_mask[li, iy, ix]:
                cells.append((li, iy, ix))
        if not cells:
            # Snap to nearest active cell on target_layers within 2 mm
            best = None
            best_d2 = 4.0
            for li in target_layers:
                ys_i, xs_i = np.nonzero(net_mask[li])
                if len(ys_i) == 0:
                    continue
                d2 = (grid.xs_mm[xs_i] - px) ** 2 + (grid.ys_mm[ys_i] - py) ** 2
                k = int(np.argmin(d2))
                if float(d2[k]) < best_d2:
                    best_d2 = float(d2[k])
                    best = (li, int(ys_i[k]), int(xs_i[k]))
            if best is not None:
                cells.append(best)
    return cells


def _auto_select_source_sink(
    board_data: dict[str, Any],
    grid: BoardGrid,
    net_mask: np.ndarray,
    net_vias: list[dict[str, Any]],
    net_name: str,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]], dict[str, Any]]:
    """Automatically select the two farthest connected pads in the largest 3D component of net_name."""
    comp_id, comp_sizes = find_connected_components_3d(net_mask, net_vias)
    if not comp_sizes:
        raise ValueError(f"Net {net_name!r} has no active copper cells on the grid.")
    largest_cid = int(np.argmax(comp_sizes))
    pads = [p for p in board_data.get("pads", []) if p.get("net") == net_name]
    conn_pads: list[tuple[dict[str, Any], int, int, int]] = []
    for p in pads:
        px, py = p["center_mm"]
        ix = int(np.clip(round((px - float(grid.xs_mm[0])) / grid.grid_mm), 0, grid.nx - 1))
        iy = int(np.clip(round((py - float(grid.ys_mm[0])) / grid.grid_mm), 0, grid.ny - 1))
        for lid in p["layers"]:
            li = grid.layer_idx_map.get(int(lid))
            if li is not None and comp_id[li, iy, ix] == largest_cid:
                conn_pads.append((p, li, iy, ix))
                break

    if len(conn_pads) >= 2:
        best_pair = (conn_pads[0], conn_pads[1])
        best_d = -1.0
        for i in range(len(conn_pads)):
            for j in range(i + 1, len(conn_pads)):
                p1, p2 = conn_pads[i][0], conn_pads[j][0]
                d = math.hypot(p1["center_mm"][0] - p2["center_mm"][0], p1["center_mm"][1] - p2["center_mm"][1])
                if d > best_d:
                    best_d = d
                    best_pair = (conn_pads[i], conn_pads[j])
        a, b = best_pair
        return (
            [(a[1], a[2], a[3])],
            [(b[1], b[2], b[3])],
            {
                "components": len(comp_sizes),
                "largest_component_cells": comp_sizes[largest_cid],
                "connected_pads": len(conn_pads),
                "total_pads": len(pads),
                "span_mm": round(best_d, 3),
            },
        )

    # Fallback: pick two farthest copper cells in the largest component
    coords = np.argwhere(comp_id == largest_cid)
    if len(coords) < 2:
        raise ValueError(f"Net {net_name!r} largest component has fewer than 2 cells.")
    c0 = coords[0]
    d2 = (coords[:, 2] - c0[2]) ** 2 + (coords[:, 1] - c0[1]) ** 2
    c1 = coords[int(np.argmax(d2))]
    d2b = (coords[:, 2] - c1[2]) ** 2 + (coords[:, 1] - c1[1]) ** 2
    c2 = coords[int(np.argmax(d2b))]
    span = math.hypot((c1[2] - c2[2]) * grid.grid_mm, (c1[1] - c2[1]) * grid.grid_mm)
    return (
        [(int(c1[0]), int(c1[1]), int(c1[2]))],
        [(int(c2[0]), int(c2[1]), int(c2[2]))],
        {
            "components": len(comp_sizes),
            "largest_component_cells": comp_sizes[largest_cid],
            "connected_pads": len(conn_pads),
            "total_pads": len(pads),
            "span_mm": round(span, 3),
        },
    )


def run_coupled_simulation(
    board_data: dict[str, Any],
    sim_config: dict[str, Any] | None = None,
    extra_vias: list[dict[str, Any]] | None = None,
) -> CoupledSimulationResult:
    """Run complete coupled 2.5D DC IR-Drop + Thermal + Decoupled Biot-Savart + EMI analysis."""
    t_total = time.perf_counter()
    cfg = merge_sim_config(sim_config)
    grid_mm = float(cfg["grid_mm"])
    b_grid_mm = float(cfg.get("b_field_grid_mm") or grid_mm)
    substrate = str(cfg["substrate"]).lower()
    copper_oz = float(cfg["copper_oz"]) if cfg.get("copper_oz") is not None else None
    via_plating_m = float(cfg["via_plating_um"]) * 1e-6

    grid = build_board_grid(
        board_data,
        grid_mm=grid_mm,
        copper_oz_override=copper_oz,
        extra_vias=extra_vias,
    )

    # 1. Pre-resolve configured power nets (reusable across optional electro-thermal iterations)
    resolved_power_nets: list[dict[str, Any]] = []
    for pn in cfg.get("power_nets", []):
        net_name = str(pn["net"])
        current_a = float(pn["current_a"])
        # For aluminum_mcpcb, electrical conduction is single-sided (Top layer only)
        net_mask, net_vias = rasterize_net_mask(
            board_data,
            grid,
            net_name,
            supercover=True,
            extra_vias=extra_vias if substrate == "fr4" else None,
        )
        if substrate == "aluminum_mcpcb" and grid.n_layers > 1:
            net_mask[1:] = False
            net_vias = []
        if pn.get("layer_id") is not None:
            only_li = grid.layer_idx_map.get(int(pn["layer_id"]))
            if only_li is not None:
                for l in range(grid.n_layers):
                    if l != only_li:
                        net_mask[l] = False
                net_vias = []

        src_cells = _resolve_pad_or_region_cells(
            board_data,
            grid,
            net_mask,
            net_name,
            pn.get("source_pad"),
            pn.get("source_mm"),
            pn.get("source_region_mm"),
            pn.get("source_layer_id"),
        )
        snk_cells = _resolve_pad_or_region_cells(
            board_data,
            grid,
            net_mask,
            net_name,
            pn.get("sink_pad"),
            pn.get("sink_mm"),
            pn.get("sink_region_mm"),
            pn.get("sink_layer_id"),
        )
        conn_info: dict[str, Any] = {}
        if not src_cells or not snk_cells:
            src_cells, snk_cells, conn_info = _auto_select_source_sink(
                board_data, grid, net_mask, net_vias, net_name
            )
        else:
            comp_id, comp_sizes = find_connected_components_3d(net_mask, net_vias)
            src_cids = {int(comp_id[c]) for c in src_cells if comp_id[c] >= 0}
            snk_cids = {int(comp_id[c]) for c in snk_cells if comp_id[c] >= 0}
            conn_info = {
                "components": len(comp_sizes),
                "source_sink_connected": bool(src_cids & snk_cids),
            }
            if not (src_cids & snk_cids):
                raise ValueError(
                    f"Power net {net_name!r}: source and sink are electrically disconnected on {grid_mm} mm grid."
                )

        resolved_power_nets.append(
            {
                "net": net_name,
                "current_a": current_a,
                "net_mask": net_mask,
                "net_vias": net_vias,
                "src_cells": src_cells,
                "snk_cells": snk_cells,
                "conn_info": conn_info,
            }
        )

    def _solve_all_power_nets(sigma_grid: np.ndarray | None) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list[dict[str, Any]]
    ]:
        t_jx = np.zeros((grid.n_layers, grid.ny, grid.nx), dtype=np.float64)
        t_jy = np.zeros((grid.n_layers, grid.ny, grid.nx), dtype=np.float64)
        t_jvol = np.zeros((grid.n_layers, grid.ny, grid.nx), dtype=np.float64)
        t_joule = np.zeros((grid.n_layers, grid.ny, grid.nx), dtype=np.float64)
        p_v: np.ndarray | None = None
        reports: list[dict[str, Any]] = []
        for item in resolved_power_nets:
            ir = solve_dc_ir_drop(
                net_mask=item["net_mask"],
                layer_cu_thick_m=grid.layer_cu_thick_m,
                layer_z_m=grid.layer_z_m,
                vias=item["net_vias"],
                grid_m=grid.grid_m,
                source_cells=item["src_cells"],
                sink_cells=item["snk_cells"],
                current_a=item["current_a"],
                sigma_cu=float(cfg["sigma_cu_s_m"]),
                via_plating_m=via_plating_m,
                sigma_grid=sigma_grid,
            )
            t_jx += ir["Jx"]
            t_jy += ir["Jy"]
            t_jvol = np.maximum(t_jvol, ir["J_vol_amm2"])
            t_joule += ir["joule_w"]
            if p_v is None:
                p_v = ir["V_grid"]
            pl, piy, pix = ir["j_peak_index"]
            reports.append(
                {
                    "net": item["net"],
                    "current_a": item["current_a"],
                    "ir_drop_mv": round(ir["ir_drop_mv"], 3),
                    "joule_power_mw": round(ir["total_joule_w"] * 1e3, 3),
                    "expected_iv_mw": round(ir["expected_iv_w"] * 1e3, 3),
                    "j_peak_amm2": round(ir["j_peak_amm2"], 2),
                    "bottleneck_mm": [round(float(grid.xs_mm[pix]), 3), round(float(grid.ys_mm[piy]), 3)],
                    "bottleneck_layer": grid.copper_layers[pl]["name"],
                    "vias_applied": ir["vias_applied"],
                    "pth_barrels_applied": ir["pth_barrels_applied"],
                    "overlap_cells_excluded": ir["overlap_cells_excluded"],
                    "active_nodes": ir["active_nodes"],
                    "solve_ms": round(ir["solve_ms"], 2),
                    "connectivity": item["conn_info"],
                }
            )
        return t_jx, t_jy, t_jvol, t_joule, p_v, reports

    # 2. Assemble device heat sources
    dev_power = np.zeros((grid.n_layers, grid.ny, grid.nx), dtype=np.float64)
    heat_source_reports: list[dict[str, Any]] = []
    comp_by_desig = {c["designator"]: c for c in board_data.get("components", [])}

    for hs in cfg.get("heat_sources", []):
        pwr = float(hs["power_w"])
        hname = str(hs.get("name") or hs.get("designator") or "HEAT_SRC")
        li = 0
        if hs.get("layer_id") is not None and int(hs["layer_id"]) in grid.layer_idx_map:
            li = grid.layer_idx_map[int(hs["layer_id"])]

        hmask = np.zeros((grid.ny, grid.nx), dtype=bool)
        target_xy: tuple[float, float] | None = None
        if hs.get("region_mm") and len(hs["region_mm"]) == 4:
            xmin, ymin, xmax, ymax = [float(v) for v in hs["region_mm"]]
            target_xy = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
            hmask = (
                (grid.xs_mm[None, :] >= xmin)
                & (grid.xs_mm[None, :] <= xmax)
                & (grid.ys_mm[:, None] >= ymin)
                & (grid.ys_mm[:, None] <= ymax)
                & grid.board_mask
            )
        elif hs.get("center_mm") and len(hs["center_mm"]) == 2:
            cx, cy = float(hs["center_mm"][0]), float(hs["center_mm"][1])
            target_xy = (cx, cy)
            sz = hs.get("size_mm") or [4.0, 4.0]
            hw, hh = 0.5 * float(sz[0]), 0.5 * float(sz[1])
            hmask = (
                (np.abs(grid.xs_mm[None, :] - cx) <= hw)
                & (np.abs(grid.ys_mm[:, None] - cy) <= hh)
                & grid.board_mask
            )
        elif hs.get("designator") and hs["designator"] in comp_by_desig:
            comp = comp_by_desig[hs["designator"]]
            li = grid.layer_idx_map.get(int(comp["layer_id"]), 0)
            cx, cy = float(comp["center_mm"][0]), float(comp["center_mm"][1])
            target_xy = (cx, cy)
            sz = hs.get("size_mm") or [6.0, 6.0]
            hw, hh = 0.5 * float(sz[0]), 0.5 * float(sz[1])
            hmask = (
                (np.abs(grid.xs_mm[None, :] - cx) <= hw)
                & (np.abs(grid.ys_mm[:, None] - cy) <= hh)
                & grid.board_mask
            )
        elif isinstance(hs.get("bbox_mm"), dict):
            hb = hs["bbox_mm"]
            if all(k in hb for k in ("xmin", "ymin", "xmax", "ymax")):
                target_xy = (
                    0.5 * (float(hb["xmin"]) + float(hb["xmax"])),
                    0.5 * (float(hb["ymin"]) + float(hb["ymax"])),
                )

        if not np.any(hmask):
            by, bx = np.nonzero(grid.board_mask)
            if len(by) == 0:
                raise ValueError("Board outline rasterized to zero in-board cells; cannot place heat source.")
            if target_xy is not None:
                tx, ty = target_xy
            else:
                tx = float(grid.xs_mm[bx].mean())
                ty = float(grid.ys_mm[by].mean())
            d2 = (grid.xs_mm[bx] - tx) ** 2 + (grid.ys_mm[by] - ty) ** 2
            k = int(np.argmin(d2))
            hmask[int(by[k]), int(bx[k])] = True
        cnt = int(hmask.sum())
        dev_power[li][hmask] += pwr / cnt
        ys_h, xs_h = np.nonzero(hmask)
        heat_source_reports.append(
            {
                "name": hname,
                "power_w": pwr,
                "layer": grid.copper_layers[li]["name"],
                "cells": cnt,
                "center_mm": [round(float(grid.xs_mm[xs_h].mean()), 2), round(float(grid.ys_mm[ys_h].mean()), 2)],
            }
        )

    def _solve_thermal(joule_arr: np.ndarray) -> dict[str, Any]:
        return solve_thermal_2p5d(
            board_mask=grid.board_mask,
            copper_mask=grid.copper_mask,
            power_w=dev_power + joule_arr,
            grid_m=grid.grid_m,
            substrate=substrate,
            copper_thick_m=grid.layer_cu_thick_m,
            diel_thick_m=grid.diel_thick_m,
            vias=grid.vias_grid,
            t_amb_c=float(cfg["t_amb_c"]),
            h_top=float(cfg["h_top"]),
            h_bot=float(cfg["h_bot"]),
            k_cu=float(cfg["k_cu_w_mk"]),
            k_fr4_xy=float(cfg["k_fr4_xy_w_mk"]),
            k_fr4_z=float(cfg["k_fr4_z_w_mk"]),
            mcpcb_diel_thick_m=float(cfg["mcpcb_diel_thick_mm"]) * 1e-3,
            mcpcb_diel_k=float(cfg["mcpcb_diel_k_w_mk"]),
            mcpcb_al_thick_m=float(cfg["mcpcb_al_thick_mm"]) * 1e-3,
            k_al=float(cfg["k_al_w_mk"]),
            via_plating_m=via_plating_m,
            pth_barrels=grid.pth_barrels_grid,
        )

    # 3. Initial electro-thermal solve (at nominal sigma_20) + optional bidirectional sigma(T) iterations
    total_Jx, total_Jy, total_J_vol, total_joule, primary_V, power_net_reports = _solve_all_power_nets(None)
    th = _solve_thermal(total_joule)

    temp_dep_enabled = bool(cfg.get("temp_dependent_cu", False))
    alpha_cu = float(cfg.get("cu_alpha_per_k", 0.00393))
    sigma_20 = float(cfg["sigma_cu_s_m"])
    coupling_info: dict[str, Any] = {
        "enabled": temp_dep_enabled,
        "cu_alpha_per_k": alpha_cu,
        "iterations": 0,
        "converged": True,
    }
    if temp_dep_enabled and resolved_power_nets:
        max_iter = max(1, int(cfg.get("electro_thermal_max_iter", 3)))
        tol_c = float(cfg.get("electro_thermal_tol_c", 0.2))
        init_t = float(th["T_top_max_c"])
        init_dv = float(power_net_reports[0]["ir_drop_mv"])
        history = [
            {
                "iter": 0,
                "T_top_max_c": round(init_t, 2),
                "max_grid_delta_c": 0.0,
                "primary_ir_drop_mv": round(init_dv, 3),
                "total_joule_mw": round(float(total_joule.sum()) * 1e3, 3),
            }
        ]
        prev_T_grid = th["T_grid"].copy()
        converged = False
        for it in range(1, max_iter + 1):
            # Map thermal layer temperatures onto electrical copper layers
            t_for_elec = np.full((grid.n_layers, grid.ny, grid.nx), float(cfg["t_amb_c"]), dtype=np.float64)
            t_th = th["T_grid"]
            for l in range(grid.n_layers):
                src_l = min(l, t_th.shape[0] - 1)
                t_for_elec[l] = np.where(np.isfinite(t_th[src_l]), t_th[src_l], float(cfg["t_amb_c"]))
            denom = np.maximum(1.0 + alpha_cu * (t_for_elec - 20.0), 0.2)
            sigma_grid = sigma_20 / denom
            total_Jx, total_Jy, total_J_vol, total_joule, primary_V, power_net_reports = _solve_all_power_nets(
                sigma_grid
            )
            th = _solve_thermal(total_joule)
            cur_t = float(th["T_top_max_c"])
            cur_dv = float(power_net_reports[0]["ir_drop_mv"])
            diff = np.abs(th["T_grid"] - prev_T_grid)
            max_grid_delta = float(np.nanmax(diff)) if np.any(np.isfinite(diff)) else 0.0
            history.append(
                {
                    "iter": it,
                    "T_top_max_c": round(cur_t, 2),
                    "max_grid_delta_c": round(max_grid_delta, 4),
                    "primary_ir_drop_mv": round(cur_dv, 3),
                    "total_joule_mw": round(float(total_joule.sum()) * 1e3, 3),
                }
            )
            if max_grid_delta <= tol_c:
                converged = True
                break
            prev_T_grid = th["T_grid"].copy()

        coupling_info = {
            "enabled": True,
            "cu_alpha_per_k": alpha_cu,
            "iterations": len(history) - 1,
            "converged": converged,
            "initial_T_top_max_c": round(init_t, 2),
            "final_T_top_max_c": round(float(th["T_top_max_c"]), 2),
            "delta_T_top_c": round(float(th["T_top_max_c"]) - init_t, 2),
            "initial_ir_drop_mv": round(init_dv, 3),
            "final_ir_drop_mv": round(float(power_net_reports[0]["ir_drop_mv"]), 3),
            "delta_ir_drop_mv": round(float(power_net_reports[0]["ir_drop_mv"]) - init_dv, 3),
            "history": history,
        }

    # 4. Decoupled Biot-Savart near-field magnetic flux density at z_mm (using converged J)
    bbox = board_data["board"]["bbox_mm"]
    obs_nx = max(2, int(math.ceil(bbox["width"] / b_grid_mm)))
    obs_ny = max(2, int(math.ceil(bbox["height"] / b_grid_mm)))
    obs_xs_mm = bbox["xmin"] + (np.arange(obs_nx) + 0.5) * b_grid_mm
    obs_ys_mm = bbox["ymin"] + (np.arange(obs_ny) + 0.5) * b_grid_mm
    z_mm = float(cfg["z_mm"])
    bs = compute_biot_savart_plane(
        Jx=total_Jx,
        Jy=total_Jy,
        xs_m=grid.xs_m,
        ys_m=grid.ys_m,
        layer_z_m=grid.layer_z_m,
        grid_m=grid.grid_m,
        obs_xs_m=obs_xs_mm * 1e-3,
        obs_ys_m=obs_ys_mm * 1e-3,
        obs_z_m=z_mm * 1e-3,
    )
    b_piy, b_pix = bs["peak_obs_index"]
    peak_b = bs["peak_B_uT"]
    hot_loop_bbox = None
    if peak_b > 1e-6:
        hl_mask = bs["Bmag_uT"] >= 0.5 * peak_b
        hy, hx = np.nonzero(hl_mask)
        if len(hx) > 0:
            hot_loop_bbox = [
                round(float(obs_xs_mm[hx.min()]), 2),
                round(float(obs_ys_mm[hy.min()]), 2),
                round(float(obs_xs_mm[hx.max()]), 2),
                round(float(obs_ys_mm[hy.max()]), 2),
            ]

    # 5. EMI split-plane crossing check
    emi_split = check_emi_split_plane_crossings(
        board_data=board_data,
        grid=grid,
        ref_net=cfg.get("emi_ref_net"),
        check_nets=cfg.get("emi_check_nets"),
    )

    top_iy, top_ix = th["top_hotspot_index"]
    bot_iy, bot_ix = th["bot_hotspot_index"]
    total_ms = (time.perf_counter() - t_total) * 1000.0

    summary = {
        "source_name": board_data.get("source_name", "unknown"),
        "substrate": substrate,
        "grid_mm": grid_mm,
        "b_field_grid_mm": b_grid_mm,
        "grid_shape": [grid.nx, grid.ny, grid.n_layers],
        "boundary_conditions": {
            "t_amb_c": float(cfg["t_amb_c"]),
            "h_top_w_m2k": float(cfg["h_top"]),
            "h_bot_w_m2k": float(cfg["h_bot"]),
            "sigma_cu_s_m": float(cfg["sigma_cu_s_m"]),
            "temp_dependent_cu": temp_dep_enabled,
            "cu_alpha_per_k": alpha_cu,
            "k_cu_w_mk": float(cfg["k_cu_w_mk"]),
            "k_fr4_xy_w_mk": float(cfg["k_fr4_xy_w_mk"]),
            "k_fr4_z_w_mk": float(cfg["k_fr4_z_w_mk"]),
            "mcpcb_diel_thick_mm": float(cfg["mcpcb_diel_thick_mm"]),
            "mcpcb_diel_k_w_mk": float(cfg["mcpcb_diel_k_w_mk"]),
            "mcpcb_al_thick_mm": float(cfg["mcpcb_al_thick_mm"]),
            "k_al_w_mk": float(cfg["k_al_w_mk"]),
            "via_plating_um": float(cfg["via_plating_um"]),
            "z_obs_mm": z_mm,
            "scope_disclaimer": (
                "本工具为 2.5D 快速近似电—热—准静态近场磁求解器（基于均匀自然对流、正交各向异性 FR-4 与均匀等效材料假设），"
                "适用于布局迭代与瓶颈定位，不替代三维 CFD 气流仿真、GHz 全波电磁仿真或实物热像仪/探头实测。"
            ),
        },
        "electro_thermal_coupling": coupling_info,
        "heat_sources": heat_source_reports,
        "power_nets": power_net_reports,
        "thermal": {
            "T_top_max_c": round(th["T_top_max_c"], 2),
            "T_bot_max_c": round(th["T_bot_max_c"], 2),
            "T_top_mean_c": round(th["T_top_mean_c"], 2),
            "T_bot_mean_c": round(th["T_bot_mean_c"], 2),
            "delta_T_top_c": round(th["T_top_max_c"] - float(cfg["t_amb_c"]), 2),
            "top_hotspot_mm": [round(float(grid.xs_mm[top_ix]), 2), round(float(grid.ys_mm[top_iy]), 2)],
            "bot_hotspot_mm": [round(float(grid.xs_mm[bot_ix]), 2), round(float(grid.ys_mm[bot_iy]), 2)],
            "total_power_in_w": round(th["p_in_w"], 4),
            "total_convection_out_w": round(th["q_out_w"], 4),
            "energy_balance_rel_err": th["energy_balance_rel_err"],
            "vias_applied": th["vias_applied"],
            "pth_barrels_applied": th["pth_barrels_applied"],
            "via_notice": th["via_notice"],
            "nodes": th["nodes"],
            "solve_ms": round(th["solve_ms"], 2),
        },
        "magnetic_near_field": {
            "z_mm": z_mm,
            "obs_grid_mm": b_grid_mm,
            "peak_B_uT": round(peak_b, 2),
            "peak_B_mm": [round(float(obs_xs_mm[b_pix]), 2), round(float(obs_ys_mm[b_piy]), 2)],
            "hot_loop_50pct_bbox_mm": hot_loop_bbox,
            "src_cells": bs["src_cells"],
            "obs_points": bs["obs_points"],
            "solve_ms": round(bs["solve_ms"], 2),
        },
        "emi_split_plane": emi_split,
        "total_solve_ms": round(total_ms, 2),
    }

    return CoupledSimulationResult(
        config=cfg,
        grid=grid,
        summary=summary,
        T_grid=th["T_grid"],
        V_grid=primary_V,
        Jx=total_Jx,
        Jy=total_Jy,
        J_vol_amm2=total_J_vol,
        joule_w=total_joule,
        obs_xs_mm=obs_xs_mm,
        obs_ys_mm=obs_ys_mm,
        Bmag_uT=bs["Bmag_uT"],
        Bx_uT=bs["Bx_uT"],
        By_uT=bs["By_uT"],
        Bz_uT=bs["Bz_uT"],
    )
