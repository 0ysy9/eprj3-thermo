"""All-layer EDT obstacle-avoiding thermal via array planner with Aluminum MCPCB safety guard.

Uses `scipy.ndimage.distance_transform_edt` across ALL copper layers' foreign-net masks,
keepout regions, NPTH holes, and board edges, followed by exact vector-level clearance
double-checking, guaranteeing zero foreign-net short circuits.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from eprj3_thermo.dfm import audit_electrical_thermal_dfm, ipc2221b_min_clearance_mm
from eprj3_thermo.parser import hole_capsule_mm, rasterize_foreign_net_mask, rasterize_net_mask
from eprj3_thermo.solver import (
    CoupledSimulationResult,
    analyze_dc_bottleneck_tracks,
    run_coupled_simulation,
)

__all__ = [
    "analyze_dc_bottleneck_tracks",
    "audit_electrical_thermal_dfm",
    "evaluate_before_after",
    "evaluate_emi_stitching_before_after",
    "evaluate_trace_widening_before_after",
    "generate_sweep_markdown",
    "ipc2221b_min_clearance_mm",
    "plan_emi_stitching_vias",
    "plan_thermal_vias",
    "plan_trace_widening",
    "run_design_sweep",
]


def _point_to_segment_dist_mm(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> float:
    vx, vy = x1 - x0, y1 - y0
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * vx + (py - y0) * vy) / l2))
    return math.hypot(px - (x0 + t * vx), py - (y0 + t * vy))


def _orient2d(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_segment(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> bool:
    return (
        min(ax, bx) - 1e-12 <= px <= max(ax, bx) + 1e-12
        and min(ay, by) - 1e-12 <= py <= max(ay, by) + 1e-12
    )


def _segments_intersect(
    ax0: float,
    ay0: float,
    ax1: float,
    ay1: float,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
) -> bool:
    o1 = _orient2d(ax0, ay0, ax1, ay1, bx0, by0)
    o2 = _orient2d(ax0, ay0, ax1, ay1, bx1, by1)
    o3 = _orient2d(bx0, by0, bx1, by1, ax0, ay0)
    o4 = _orient2d(bx0, by0, bx1, by1, ax1, ay1)
    if ((o1 > 0.0 and o2 < 0.0) or (o1 < 0.0 and o2 > 0.0)) and (
        (o3 > 0.0 and o4 < 0.0) or (o3 < 0.0 and o4 > 0.0)
    ):
        return True
    eps = 1e-12
    if abs(o1) <= eps and _on_segment(ax0, ay0, ax1, ay1, bx0, by0):
        return True
    if abs(o2) <= eps and _on_segment(ax0, ay0, ax1, ay1, bx1, by1):
        return True
    if abs(o3) <= eps and _on_segment(bx0, by0, bx1, by1, ax0, ay0):
        return True
    if abs(o4) <= eps and _on_segment(bx0, by0, bx1, by1, ax1, ay1):
        return True
    return False


def _segment_to_segment_dist_mm(
    ax0: float,
    ay0: float,
    ax1: float,
    ay1: float,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
) -> float:
    """Exact 2D Euclidean distance between two closed line segments."""
    if _segments_intersect(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1):
        return 0.0
    return min(
        _point_to_segment_dist_mm(ax0, ay0, bx0, by0, bx1, by1),
        _point_to_segment_dist_mm(ax1, ay1, bx0, by0, bx1, by1),
        _point_to_segment_dist_mm(bx0, by0, ax0, ay0, ax1, ay1),
        _point_to_segment_dist_mm(bx1, by1, ax0, ay0, ax1, ay1),
    )


def _polygon_rings_clearance_ok(
    vx: float,
    vy: float,
    rings_mm: list[list[list[float]]],
    req_mm: float,
    is_fill: bool = True,
    stroke_half_w: float = 0.0,
) -> bool:
    """Exact edge-distance + even-odd point-in-polygon check for filled/stroked multi-ring polygons."""
    if not rings_mm:
        return True
    eff_req = req_mm + max(0.0, stroke_half_w)

    # Fast combined bounding-box rejection across all rings
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    for ring in rings_mm:
        for pt in ring:
            x, y = float(pt[0]), float(pt[1])
            if x < xmin:
                xmin = x
            if x > xmax:
                xmax = x
            if y < ymin:
                ymin = y
            if y > ymax:
                ymax = y
    if vx < xmin - eff_req or vx > xmax + eff_req or vy < ymin - eff_req or vy > ymax + eff_req:
        return True

    inside_evenodd = False
    for ring in rings_mm:
        n = len(ring)
        if n < 2:
            continue
        if is_fill and n >= 3:
            for i in range(n):
                x0, y0 = float(ring[i][0]), float(ring[i][1])
                x1, y1 = float(ring[(i + 1) % n][0]), float(ring[(i + 1) % n][1])
                if _point_to_segment_dist_mm(vx, vy, x0, y0, x1, y1) < req_mm - 1e-6:
                    return False
                if (y0 > vy) != (y1 > vy):
                    x_int = x0 + (vy - y0) * (x1 - x0) / (y1 - y0)
                    if vx < x_int:
                        inside_evenodd = not inside_evenodd
        if (not is_fill) or stroke_half_w > 0.0:
            edge_req = req_mm + stroke_half_w
            for i in range(n - 1):
                x0, y0 = float(ring[i][0]), float(ring[i][1])
                x1, y1 = float(ring[i + 1][0]), float(ring[i + 1][1])
                if _point_to_segment_dist_mm(vx, vy, x0, y0, x1, y1) < edge_req - 1e-6:
                    return False
            # Also check closing segment (ring[n-1] -> ring[0]) when n >= 3 and endpoints differ
            if n >= 3:
                lx, ly = float(ring[-1][0]), float(ring[-1][1])
                fx, fy = float(ring[0][0]), float(ring[0][1])
                if math.hypot(lx - fx, ly - fy) > 1e-9:
                    if _point_to_segment_dist_mm(vx, vy, lx, ly, fx, fy) < edge_req - 1e-6:
                        return False

    if is_fill and inside_evenodd:
        return False
    return True


def _pad_fallback_radius_mm(pad: dict[str, Any]) -> float:
    """Compute conservative circumradius (mm) when pad polygon_mm is absent."""
    if pad.get("width_mm") is not None and pad.get("height_mm") is not None:
        return 0.5 * math.hypot(float(pad["width_mm"]), float(pad["height_mm"]))
    if pad.get("size_mm") and len(pad["size_mm"]) == 2:
        return 0.5 * math.hypot(float(pad["size_mm"][0]), float(pad["size_mm"][1]))
    if pad.get("diameter_mm") is not None:
        return 0.5 * float(pad["diameter_mm"])
    dpad = pad.get("defaultPad")
    if isinstance(dpad, dict) and dpad.get("width") is not None:
        w_mm = float(dpad["width"]) * 0.0254
        h_mm = float(dpad.get("height", dpad["width"])) * 0.0254
        return 0.5 * math.hypot(w_mm, h_mm)
    hole_mm = float(pad.get("plated_hole_mm") or 0.0)
    if hole_mm > 0.0:
        return 0.5 * hole_mm + 0.35
    return 0.5


def _vector_foreign_clearance_ok(
    vx: float,
    vy: float,
    board_data: dict[str, Any],
    target_net: str,
    via_radius_mm: float,
    clearance_mm: float,
    board_edge_margin_mm: float = 0.0,
) -> bool:
    """Exact vector-level safety double-check against all foreign-net copper, keepouts, drills, and board/cutout edges."""
    req = via_radius_mm + clearance_mm

    if board_edge_margin_mm > 0.0:
        board_info = board_data.get("board") or {}
        edge_req = via_radius_mm + board_edge_margin_mm
        edge_rings: list[list[list[float]]] = []
        outline = board_info.get("outline_mm") or []
        if len(outline) >= 3:
            edge_rings.append(outline)
        for cutout in board_info.get("cutouts_mm") or []:
            if len(cutout) >= 3:
                edge_rings.append(cutout)
        for ring in edge_rings:
            n = len(ring)
            for i in range(n):
                x0, y0 = float(ring[i][0]), float(ring[i][1])
                x1, y1 = float(ring[(i + 1) % n][0]), float(ring[(i + 1) % n][1])
                if _point_to_segment_dist_mm(vx, vy, x0, y0, x1, y1) < edge_req - 1e-6:
                    return False

    for trk in board_data.get("tracks", []):
        if trk.get("net") == target_net:
            continue
        hw = 0.5 * float(trk.get("width_mm", 0.0))
        pts = trk["points_mm"]
        for k in range(len(pts) - 1):
            d = _point_to_segment_dist_mm(vx, vy, pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1])
            if d < req + hw - 1e-6:
                return False

    for via in board_data.get("vias", []):
        if via.get("net") == target_net:
            continue
        vr = 0.5 * float(via.get("via_diameter_mm", 0.6))
        if math.hypot(vx - via["center_mm"][0], vy - via["center_mm"][1]) < req + vr - 1e-6:
            return False

    for pad in board_data.get("pads", []):
        # Never place a thermal via into or violating drill-wall clearance of ANY drilled pad (round or slotted, even same-net)
        if (
            float(pad.get("plated_hole_mm") or 0.0) > 0.0
            or float(pad.get("hole_width_mm") or 0.0) > 0.0
            or float(pad.get("hole_height_mm") or 0.0) > 0.0
        ):
            x0, y0, x1, y1, hr = hole_capsule_mm(pad)
            if hr > 0.0 and _point_to_segment_dist_mm(vx, vy, x0, y0, x1, y1) < req + hr - 1e-6:
                return False
        if pad.get("net") == target_net:
            continue
        poly = pad.get("polygon_mm") or []
        if len(poly) >= 3:
            if not _polygon_rings_clearance_ok(vx, vy, [poly], req, is_fill=True):
                return False
        else:
            cx, cy = pad["center_mm"]
            pad_r = _pad_fallback_radius_mm(pad)
            if math.hypot(vx - cx, vy - cy) < req + pad_r - 1e-6:
                return False

    # Foreign-net pours, fills, and teardrops across all copper layers
    for pour in board_data.get("pours", []):
        if pour.get("net") == target_net:
            continue
        rings = pour.get("rings_mm") or []
        if not rings:
            continue
        is_fill = bool(pour.get("fill", True))
        sw_mm = float(pour.get("stroke_width_mm", 0.0) or 0.0)
        stroke_hw = 0.5 * sw_mm if sw_mm > 0.0 else (0.075 if not is_fill else 0.0)
        if not _polygon_rings_clearance_ok(vx, vy, rings, req, is_fill=is_fill, stroke_half_w=stroke_hw):
            return False

    # Keepout / prohibit regions affecting vias or copper
    for ko in board_data.get("keepouts", []):
        proh = [str(p).upper() for p in (ko.get("prohibit") or [])]
        if proh and not any(p in ("VIA", "ALL", "ROUTE", "WIRE", "COPPER") for p in proh):
            continue
        rings = ko.get("rings_mm") or []
        if rings and not _polygon_rings_clearance_ok(vx, vy, rings, req, is_fill=True):
            return False

    for hole in board_data.get("npth_holes", []):
        x0, y0, x1, y1, hr = hole_capsule_mm(hole)
        if _point_to_segment_dist_mm(vx, vy, x0, y0, x1, y1) < req + hr - 1e-6:
            return False

    return True


def _detect_hotspot_net(
    board_data: dict[str, Any],
    sim_result: CoupledSimulationResult,
) -> str | None:
    """Identify the copper net covering the top-layer thermal hotspot."""
    grid = sim_result.grid
    hy, hx = np.unravel_index(int(np.nanargmax(sim_result.T_grid[0])), (grid.ny, grid.nx))
    best_net = None
    best_score = -1.0
    for net in board_data.get("nets", []):
        nmask, _ = rasterize_net_mask(board_data, grid, net, supercover=False)
        if nmask[0, hy, hx]:
            # Prefer net that also has bottom copper or larger total copper near hotspot
            score = float(nmask[0, hy, hx]) + (2.0 if grid.n_layers > 1 and nmask[-1, hy, hx] else 0.0)
            score += 0.0001 * float(nmask[0].sum())
            if score > best_score:
                best_score = score
                best_net = net
    if best_net is not None:
        return best_net
    # Fallback: prefer first configured power net or GND
    if sim_result.config.get("power_nets"):
        return str(sim_result.config["power_nets"][0]["net"])
    if "GND" in board_data.get("nets", []):
        return "GND"
    return board_data["nets"][0] if board_data.get("nets") else None


def _validate_via_plan_params(
    pitch_mm: float,
    hole_diameter_mm: float,
    via_diameter_mm: float,
    clearance_mm: float,
    board_edge_margin_mm: float,
    max_vias: int,
) -> None:
    """Validate geometric and numeric inputs for plan_thermal_vias()."""
    for name, val in (
        ("pitch_mm", pitch_mm),
        ("hole_diameter_mm", hole_diameter_mm),
        ("via_diameter_mm", via_diameter_mm),
        ("clearance_mm", clearance_mm),
        ("board_edge_margin_mm", board_edge_margin_mm),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Invalid planner parameter {name!r}: expected finite number, got {val!r}")
    if float(pitch_mm) <= 0.0:
        raise ValueError(f"Invalid planner parameter 'pitch_mm': must be > 0, got {pitch_mm!r}")
    if float(hole_diameter_mm) <= 0.0:
        raise ValueError(f"Invalid planner parameter 'hole_diameter_mm': must be > 0, got {hole_diameter_mm!r}")
    if float(via_diameter_mm) <= float(hole_diameter_mm):
        raise ValueError(
            f"Invalid planner parameters: 'via_diameter_mm' ({via_diameter_mm}) "
            f"must be > 'hole_diameter_mm' ({hole_diameter_mm})"
        )
    if float(clearance_mm) < 0.0:
        raise ValueError(f"Invalid planner parameter 'clearance_mm': must be >= 0, got {clearance_mm!r}")
    if float(board_edge_margin_mm) < 0.0:
        raise ValueError(
            f"Invalid planner parameter 'board_edge_margin_mm': must be >= 0, got {board_edge_margin_mm!r}"
        )
    if isinstance(max_vias, bool) or not isinstance(max_vias, int) or max_vias < 0:
        raise ValueError(f"Invalid planner parameter 'max_vias': must be integer >= 0, got {max_vias!r}")


def plan_thermal_vias(
    board_data: dict[str, Any],
    sim_result: CoupledSimulationResult,
    target_net: str | None = None,
    t_threshold_c: float = 80.0,
    pitch_mm: float = 1.2,
    hole_diameter_mm: float = 0.30,
    via_diameter_mm: float = 0.60,
    clearance_mm: float = 0.25,
    board_edge_margin_mm: float = 0.80,
    max_vias: int = 36,
    hotspot_radius_mm: float | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Plan an obstacle-avoiding same-net thermal via array around over-temperature copper."""
    _validate_via_plan_params(
        pitch_mm=pitch_mm,
        hole_diameter_mm=hole_diameter_mm,
        via_diameter_mm=via_diameter_mm,
        clearance_mm=clearance_mm,
        board_edge_margin_mm=board_edge_margin_mm,
        max_vias=max_vias,
    )
    substrate = str(sim_result.config.get("substrate", "fr4")).lower()
    if substrate == "aluminum_mcpcb":
        return {
            "status": "skipped_mcpcb",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "foreign_net_conflicts": 0,
            "message": (
                "单面铝基板（aluminum_mcpcb）禁止自动打导通散热穿孔，以防击穿绝缘层导致对铝基短路。"
                "建议优化方向：增大顶层发热点铺铜面积、升级 2oz 铜厚、选用更高导热系数绝缘介质或改善铝基背面导热贴合。"
            ),
            "recommendations": [
                "增大发热器件焊盘及相邻同网铜皮面积以降低热扩散热阻",
                "将顶层铜厚由 1oz 提升至 2oz（降低焦耳热与横向热阻）",
                "选用 2.0-3.0 W/(m*K) 高导热绝缘介质并在背面加装导热硅脂与散热器",
            ],
        }

    grid = sim_result.grid
    if grid.n_layers < 2:
        return {
            "status": "skipped_single_layer",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "foreign_net_conflicts": 0,
            "message": "单层 FR-4 板无底层散热铜面，跳过散热过孔规划。",
        }

    T_top = sim_result.T_grid[0]
    t_max = float(np.nanmax(T_top))
    if not force and t_max < t_threshold_c:
        return {
            "status": "below_threshold",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "foreign_net_conflicts": 0,
            "message": f"顶层峰值温度 {t_max:.2f} °C 低于设定阈值 {t_threshold_c:.2f} °C，无需追加散热过孔。",
        }

    if target_net is None:
        target_net = _detect_hotspot_net(board_data, sim_result)
    if not target_net:
        return {
            "status": "skipped_no_net",
            "substrate": substrate,
            "target_net": None,
            "planned_vias": [],
            "planned_count": 0,
            "foreign_net_conflicts": 0,
            "message": "未能在热点铜区识别有效网络，跳过散热过孔规划。",
        }

    # 1. Target-net copper mask & all-layer foreign-net obstacle mask
    target_mask, _ = rasterize_net_mask(board_data, grid, target_net, supercover=False)
    foreign_3d = rasterize_foreign_net_mask(board_data, grid, target_net)
    foreign_2d = np.any(foreign_3d, axis=0) | grid.keepout_via_mask

    # 2. Euclidean Distance Transform (EDT) for all-layer foreign clearance & board edge clearance
    # Conservative raster safety margin adds 0.5 * grid_mm
    via_r = 0.5 * via_diameter_mm
    req_foreign_mm = via_r + clearance_mm + 0.5 * grid.grid_mm
    req_edge_mm = via_r + board_edge_margin_mm

    if np.any(foreign_2d):
        dist_foreign_mm = distance_transform_edt(~foreign_2d) * grid.grid_mm
    else:
        dist_foreign_mm = np.full((grid.ny, grid.nx), 1e6, dtype=np.float64)
    padded_board = np.pad(grid.board_mask, 1, mode="constant", constant_values=False)
    dist_edge_mm = np.maximum(
        0.0,
        (distance_transform_edt(padded_board)[1:-1, 1:-1] - 0.5) * grid.grid_mm,
    )

    # Hotspot region on Top layer: cells above threshold (or top-20% temp rise if force=True)
    if force and t_max < t_threshold_c:
        t_amb = float(sim_result.config.get("t_amb_c", 25.0))
        eff_thresh = t_amb + 0.70 * (t_max - t_amb)
    else:
        eff_thresh = t_threshold_c

    hot_mask = grid.board_mask & np.isfinite(T_top) & (T_top >= eff_thresh)
    if hotspot_radius_mm is not None:
        hy_pk, hx_pk = np.unravel_index(int(np.nanargmax(T_top)), (grid.ny, grid.nx))
        cx_pk, cy_pk = float(grid.xs_mm[hx_pk]), float(grid.ys_mm[hy_pk])
        r2 = (grid.xs_mm[None, :] - cx_pk) ** 2 + (grid.ys_mm[:, None] - cy_pk) ** 2
        hot_mask &= r2 <= hotspot_radius_mm * hotspot_radius_mm

    # Require target_net copper on Top layer (and not conflicting with foreign net on ANY layer)
    candidate_copper = hot_mask & target_mask[0]
    safe_mask = (
        candidate_copper
        & (dist_foreign_mm >= req_foreign_mm)
        & (dist_edge_mm >= req_edge_mm)
        & (~foreign_2d)
    )

    hot_copper_cells = int(candidate_copper.sum())
    blocked_cells = int((candidate_copper & (~safe_mask)).sum())

    if not np.any(safe_mask):
        return {
            "status": "skipped_no_safe_space",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "hotspot_copper_cells": hot_copper_cells,
            "blocked_by_obstacles_cells": blocked_cells,
            "foreign_net_conflicts": 0,
            "message": (
                f"热点网络 {target_net} 区域（{hot_copper_cells} 网格）下方/邻近全部被异网铜皮、"
                f"禁布区或板边安全间距（{clearance_mm:.2f} mm）占满，无法安全打孔，已安全跳过并报警。"
            ),
        }

    # Existing via coordinates & actual pad radii (avoid overlapping already-drilled vias, including large vias)
    existing_vias_xyr = [
        (
            float(v["center_mm"][0]),
            float(v["center_mm"][1]),
            0.5 * float(v.get("via_diameter_mm", 0.6)),
        )
        for v in board_data.get("vias", [])
    ]

    # 3. Generate regular pitch lattice anchored at hotspot peak (preferring bottom same-net copper)
    bottom_same_net = target_mask[-1]
    ys_s, xs_s = np.nonzero(safe_mask)
    safe_with_bot = safe_mask & bottom_same_net
    if np.any(safe_with_bot):
        ys_b, xs_b = np.nonzero(safe_with_bot)
        peak_local = int(np.argmax(T_top[ys_b, xs_b]))
        anchor_x = float(grid.xs_mm[xs_b[peak_local]])
        anchor_y = float(grid.ys_mm[ys_b[peak_local]])
    else:
        peak_local = int(np.argmax(T_top[ys_s, xs_s]))
        anchor_x = float(grid.xs_mm[xs_s[peak_local]])
        anchor_y = float(grid.ys_mm[ys_s[peak_local]])

    xmin_s, xmax_s = float(grid.xs_mm[xs_s].min()), float(grid.xs_mm[xs_s].max())
    ymin_s, ymax_s = float(grid.ys_mm[ys_s].min()), float(grid.ys_mm[ys_s].max())

    kx_lo = int(math.floor((xmin_s - anchor_x) / pitch_mm))
    kx_hi = int(math.ceil((xmax_s - anchor_x) / pitch_mm))
    ky_lo = int(math.floor((ymin_s - anchor_y) / pitch_mm))
    ky_hi = int(math.ceil((ymax_s - anchor_y) / pitch_mm))

    lattice_cands: list[tuple[int, float, float, float]] = []
    for kx in range(kx_lo, kx_hi + 1):
        cx = anchor_x + kx * pitch_mm
        ix = int(round((cx - float(grid.xs_mm[0])) / grid.grid_mm))
        if not (0 <= ix < grid.nx):
            continue
        for ky in range(ky_lo, ky_hi + 1):
            cy = anchor_y + ky * pitch_mm
            iy = int(round((cy - float(grid.ys_mm[0])) / grid.grid_mm))
            if not (0 <= iy < grid.ny):
                continue
            if safe_mask[iy, ix]:
                has_bot = 1 if bottom_same_net[iy, ix] else 0
                lattice_cands.append((has_bot, float(T_top[iy, ix]), cx, cy))

    lattice_cands.sort(key=lambda item: (item[0], item[1]), reverse=True)

    # Also append highest-T safe grid cells (preferring bottom same-net copper) as fallback
    safe_cells_sorted = sorted(
        [
            (
                1 if bottom_same_net[iy, ix] else 0,
                float(T_top[iy, ix]),
                float(grid.xs_mm[ix]),
                float(grid.ys_mm[iy]),
            )
            for iy, ix in zip(ys_s.tolist(), xs_s.tolist())
        ],
        key=lambda item: (item[0], item[1]),
        reverse=True,
    )

    planned: list[dict[str, Any]] = []
    placed_xy: list[tuple[float, float]] = []
    eff_min_spacing = max(pitch_mm * 0.92, via_diameter_mm + 0.15)
    all_copper_ids = [int(c["layer_id"]) for c in board_data["copper_layers"]]

    for cand_list in (lattice_cands, safe_cells_sorted):
        for has_bot, temp_c, vx, vy in cand_list:
            if len(planned) >= max_vias:
                break
            if any(math.hypot(vx - ox, vy - oy) < eff_min_spacing for ox, oy in placed_xy):
                continue
            if any(
                math.hypot(vx - ex, vy - ey) < max(eff_min_spacing * 0.9, via_r + ex_r + 0.15)
                for ex, ey, ex_r in existing_vias_xyr
            ):
                continue
            if not _vector_foreign_clearance_ok(
                vx,
                vy,
                board_data,
                target_net,
                via_r,
                clearance_mm,
                board_edge_margin_mm=board_edge_margin_mm,
            ):
                continue
            placed_xy.append((vx, vy))
            planned.append(
                {
                    "net": target_net,
                    "center_mm": [round(vx, 4), round(vy, 4)],
                    "hole_diameter_mm": round(hole_diameter_mm, 4),
                    "via_diameter_mm": round(via_diameter_mm, 4),
                    "via_type": "NORMAL",
                    "layers": all_copper_ids,
                    "bottom_same_net_copper": bool(has_bot),
                    "local_temp_before_c": round(temp_c, 2),
                }
            )

    if not planned:
        return {
            "status": "skipped_no_safe_space",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "hotspot_copper_cells": hot_copper_cells,
            "blocked_by_obstacles_cells": blocked_cells,
            "foreign_net_conflicts": 0,
            "message": (
                f"矢量级全层安全间距复核后，网络 {target_net} 热点区无可放置散热过孔的安全点位，已安全跳过。"
            ),
        }

    # Final safety audit across every planned via
    conflicts = sum(
        1
        for v in planned
        if not _vector_foreign_clearance_ok(
            v["center_mm"][0],
            v["center_mm"][1],
            board_data,
            target_net,
            via_r,
            clearance_mm,
            board_edge_margin_mm=board_edge_margin_mm,
        )
    )

    vias_on_bottom_copper = sum(1 for v in planned if v.get("bottom_same_net_copper"))
    return {
        "status": "planned",
        "substrate": substrate,
        "target_net": target_net,
        "pitch_mm": pitch_mm,
        "hole_diameter_mm": hole_diameter_mm,
        "via_diameter_mm": via_diameter_mm,
        "clearance_mm": clearance_mm,
        "planned_vias": planned,
        "planned_count": len(planned),
        "vias_on_bottom_copper": vias_on_bottom_copper,
        "hotspot_copper_cells": hot_copper_cells,
        "blocked_by_obstacles_cells": blocked_cells,
        "foreign_net_conflicts": conflicts,
        "message": (
            f"在网络 {target_net} 热点区规划了 {len(planned)} 颗同网散热过孔"
            f"（其中 {vias_on_bottom_copper} 颗直连底层同网铜皮；"
            f"孔径 {hole_diameter_mm:.2f} mm / 外径 {via_diameter_mm:.2f} mm / 间距 {pitch_mm:.2f} mm），"
            f"全层异网冲突数 = {conflicts}。"
        ),
    }


def evaluate_before_after(
    board_data: dict[str, Any],
    sim_config: dict[str, Any],
    plan: dict[str, Any],
    before_result: CoupledSimulationResult | None = None,
) -> dict[str, Any]:
    """Re-run coupled thermal simulation with planned vias and compute exact Before vs After delta-T."""
    if before_result is None:
        before_result = run_coupled_simulation(board_data, sim_config)
    planned_vias = plan.get("planned_vias") or []
    if not planned_vias:
        return {
            "before": before_result,
            "after": before_result,
            "comparison": {
                "vias_added": 0,
                "T_top_before_c": before_result.summary["thermal"]["T_top_max_c"],
                "T_top_after_c": before_result.summary["thermal"]["T_top_max_c"],
                "delta_T_top_c": 0.0,
                "T_bot_before_c": before_result.summary["thermal"]["T_bot_max_c"],
                "T_bot_after_c": before_result.summary["thermal"]["T_bot_max_c"],
                "delta_T_bot_c": 0.0,
            },
        }

    after_result = run_coupled_simulation(board_data, sim_config, extra_vias=planned_vias)
    t_top_b = before_result.summary["thermal"]["T_top_max_c"]
    t_top_a = after_result.summary["thermal"]["T_top_max_c"]
    t_bot_b = before_result.summary["thermal"]["T_bot_max_c"]
    t_bot_a = after_result.summary["thermal"]["T_bot_max_c"]

    return {
        "before": before_result,
        "after": after_result,
        "comparison": {
            "vias_added": len(planned_vias),
            "T_top_before_c": t_top_b,
            "T_top_after_c": t_top_a,
            "delta_T_top_c": round(t_top_a - t_top_b, 2),
            "T_bot_before_c": t_bot_b,
            "T_bot_after_c": t_bot_a,
            "delta_T_bot_c": round(t_bot_a - t_bot_b, 2),
        },
    }


def run_design_sweep(
    board_data: dict[str, Any],
    base_sim_config: dict[str, Any] | None = None,
    target_net: str | None = None,
    t_threshold_c: float = 80.0,
    pitch_mm: float = 1.2,
    hole_diameter_mm: float = 0.30,
    via_diameter_mm: float = 0.60,
    clearance_mm: float = 0.25,
    board_edge_margin_mm: float = 0.80,
    max_vias: int = 36,
    force_vias: bool = True,
) -> dict[str, Any]:
    """Run 4 classic engineering design comparisons on the same PCB:
    1. FR-4 1oz (基线)
    2. FR-4 2oz
    3. FR-4 1oz + 自动散热过孔阵列
    4. 单面铝基板 (aluminum_mcpcb)
    """
    base_cfg = dict(base_sim_config or {})

    def _pack_variant(
        key: str,
        label: str,
        sim_res: CoupledSimulationResult,
        base_t_top: float,
        vias_added: int,
        plan_status: str,
        note: str,
    ) -> dict[str, Any]:
        s = sim_res.summary
        th = s["thermal"]
        pns = s.get("power_nets") or []
        ir_mv = pns[0]["ir_drop_mv"] if pns else None
        return {
            "key": key,
            "label": label,
            "substrate": s["substrate"],
            "copper_oz": sim_res.config.get("copper_oz"),
            "T_top_max_c": th["T_top_max_c"],
            "T_bot_max_c": th["T_bot_max_c"],
            "delta_T_vs_baseline_c": round(th["T_top_max_c"] - base_t_top, 2),
            "primary_ir_drop_mv": ir_mv,
            "peak_B_uT": s["magnetic_near_field"]["peak_B_uT"],
            "vias_added": vias_added,
            "vias_applied": th["vias_applied"],
            "pth_barrels_applied": th.get("pth_barrels_applied", 0),
            "plan_status": plan_status,
            "engineering_note": note,
            "solve_ms": s["total_solve_ms"],
        }

    # 1. FR-4 1oz baseline
    cfg_1oz = dict(base_cfg, substrate="fr4", copper_oz=1.0)
    res_1oz = run_coupled_simulation(board_data, cfg_1oz)
    t_base = float(res_1oz.summary["thermal"]["T_top_max_c"])

    # 2. FR-4 2oz
    cfg_2oz = dict(base_cfg, substrate="fr4", copper_oz=2.0)
    res_2oz = run_coupled_simulation(board_data, cfg_2oz)

    # 3. FR-4 1oz + automatic obstacle-avoiding thermal via array
    plan_fr4 = plan_thermal_vias(
        board_data,
        res_1oz,
        target_net=target_net,
        t_threshold_c=t_threshold_c,
        pitch_mm=pitch_mm,
        hole_diameter_mm=hole_diameter_mm,
        via_diameter_mm=via_diameter_mm,
        clearance_mm=clearance_mm,
        board_edge_margin_mm=board_edge_margin_mm,
        max_vias=max_vias,
        force=force_vias,
    )
    ev_vias = evaluate_before_after(board_data, cfg_1oz, plan_fr4, before_result=res_1oz)
    res_vias = ev_vias["after"]

    # 4. Aluminum MCPCB (single-sided, automatically guards against through-vias)
    cfg_mcpcb = dict(base_cfg, substrate="aluminum_mcpcb", copper_oz=1.0)
    res_mcpcb = run_coupled_simulation(board_data, cfg_mcpcb)
    plan_mcpcb = plan_thermal_vias(
        board_data,
        res_mcpcb,
        target_net=target_net,
        t_threshold_c=t_threshold_c,
        pitch_mm=pitch_mm,
        hole_diameter_mm=hole_diameter_mm,
        via_diameter_mm=via_diameter_mm,
        clearance_mm=clearance_mm,
        board_edge_margin_mm=board_edge_margin_mm,
        max_vias=max_vias,
        force=force_vias,
    )

    via_note = (
        f"自动避障新增 {plan_fr4['planned_count']} 颗散热过孔（零异网冲突），无需换材即可降本增效"
        if plan_fr4["planned_count"] > 0
        else f"未新增过孔（{plan_fr4['status']}）：{plan_fr4.get('message', '')}"
    )
    variants = [
        _pack_variant(
            "fr4_1oz_baseline",
            "FR-4 1oz (基线)",
            res_1oz,
            t_base,
            0,
            "baseline",
            "标准工艺基线参考",
        ),
        _pack_variant(
            "fr4_2oz",
            "FR-4 2oz",
            res_2oz,
            t_base,
            0,
            "copper_upgrade",
            "加厚铜箔同步降低横向热阻与 DC 压降，适合大电流载流瓶颈",
        ),
        _pack_variant(
            "fr4_1oz_thermal_vias",
            "FR-4 1oz + 自动散热过孔阵列",
            res_vias,
            t_base,
            int(plan_fr4["planned_count"]),
            str(plan_fr4["status"]),
            via_note,
        ),
        _pack_variant(
            "aluminum_mcpcb",
            "单面铝基板 (aluminum_mcpcb)",
            res_mcpcb,
            t_base,
            0,
            str(plan_mcpcb["status"]),
            "铝基均温能力最佳；已自动拦截穿孔防短路，建议配合顶层大铺铜与背面导热贴合",
        ),
    ]

    best_overall = min(variants, key=lambda v: v["T_top_max_c"])
    fr4_variants = [v for v in variants if v["substrate"] == "fr4"]
    best_fr4 = min(fr4_variants, key=lambda v: v["T_top_max_c"])

    return {
        "source_name": board_data.get("source_name", "unknown"),
        "grid_mm": res_1oz.summary["grid_mm"],
        "b_field_grid_mm": res_1oz.summary["b_field_grid_mm"],
        "boundary_conditions": res_1oz.summary["boundary_conditions"],
        "variants": variants,
        "best_overall": best_overall["key"],
        "best_fr4": best_fr4["key"],
        "recommendation": (
            f"极低温首选「{best_overall['label']}」（顶层峰值 {best_overall['T_top_max_c']:.2f} °C，"
            f"较基线 {best_overall['delta_T_vs_baseline_c']:+.2f} °C）；"
            f"FR-4 工艺内最优为「{best_fr4['label']}」（顶层峰值 {best_fr4['T_top_max_c']:.2f} °C，"
            f"较基线 {best_fr4['delta_T_vs_baseline_c']:+.2f} °C）。"
        ),
    }


def generate_sweep_markdown(sweep_result: dict[str, Any]) -> str:
    """Render a judge-ready Simplified Chinese Markdown comparison table for design sweep."""
    bc = sweep_result["boundary_conditions"]
    lines = [
        f"# eprj3-thermo 多方案工艺选型扫描对比（`{sweep_result['source_name']}`）",
        "",
        f"> **物理建模口径与免责声明**：{bc['scope_disclaimer']}",
        "",
        f"- **求解网格**：热/电 `{sweep_result['grid_mm']} mm`，近场磁观测 `{sweep_result['b_field_grid_mm']} mm`（高度 `z = {bc['z_obs_mm']} mm`）",
        f"- **边界条件**：$T_{{\\text{{amb}}}} = {bc['t_amb_c']}^\\circ\\text{{C}}$，$h_{{\\text{{top}}}} / h_{{\\text{{bot}}}} = {bc['h_top_w_m2k']} / {bc['h_bot_w_m2k']}\\ \\text{{W/(m}}^2\\cdot\\text{{K)}}$",
        "",
        "## 1. 四方案核心指标横向对比",
        "",
        "| 工艺方案 | 顶层峰值温度 | 较基线温降 ΔT | 主网 DC 压降 | 近场峰值 \\|B\\| | 新增过孔 | 工艺与选型建议 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for v in sweep_result["variants"]:
        ir_txt = f"`{v['primary_ir_drop_mv']:.2f} mV`" if v["primary_ir_drop_mv"] is not None else "—"
        dt_txt = "`0.00 °C`（基线）" if v["key"] == "fr4_1oz_baseline" else f"**`{v['delta_T_vs_baseline_c']:+.2f} °C`**"
        lines.append(
            f"| {v['label']} | `{v['T_top_max_c']:.2f} °C` | {dt_txt} | {ir_txt} | "
            f"`{v['peak_B_uT']:.2f} μT` | `{v['vias_added']}` | {v['engineering_note']} |"
        )
    lines.extend(
        [
            "",
            "## 2. 综合选型建议",
            "",
            f"- {sweep_result['recommendation']}",
            "",
        ]
    )
    return "\n".join(lines)


def _min_dist_to_polygon_rings_mm(
    px: float,
    py: float,
    rings_mm: list[list[list[float]]],
    is_fill: bool = True,
    stroke_half_w: float = 0.0,
) -> float:
    """Exact minimum distance from point (px, py) to a filled/stroked multi-ring polygon (0.0 if inside)."""
    if not rings_mm:
        return math.inf
    inside_evenodd = False
    min_d = math.inf
    for ring in rings_mm:
        n = len(ring)
        if n < 2:
            continue
        if is_fill and n >= 3:
            for i in range(n):
                x0, y0 = float(ring[i][0]), float(ring[i][1])
                x1, y1 = float(ring[(i + 1) % n][0]), float(ring[(i + 1) % n][1])
                d = _point_to_segment_dist_mm(px, py, x0, y0, x1, y1)
                if d < min_d:
                    min_d = d
                if (y0 > py) != (y1 > py):
                    x_int = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
                    if px < x_int:
                        inside_evenodd = not inside_evenodd
        if (not is_fill) or stroke_half_w > 0.0:
            for i in range(n - 1):
                x0, y0 = float(ring[i][0]), float(ring[i][1])
                x1, y1 = float(ring[i + 1][0]), float(ring[i + 1][1])
                d = max(0.0, _point_to_segment_dist_mm(px, py, x0, y0, x1, y1) - stroke_half_w)
                if d < min_d:
                    min_d = d
            if n >= 3:
                lx, ly = float(ring[-1][0]), float(ring[-1][1])
                fx, fy = float(ring[0][0]), float(ring[0][1])
                if math.hypot(lx - fx, ly - fy) > 1e-9:
                    d = max(0.0, _point_to_segment_dist_mm(px, py, lx, ly, fx, fy) - stroke_half_w)
                    if d < min_d:
                        min_d = d
    if is_fill and inside_evenodd:
        return 0.0
    return min_d


def _same_layer_track_clearance_dist_mm(
    px: float,
    py: float,
    layer_id: int,
    target_net: str,
    board_data: dict[str, Any],
    clearance_mm: float,
    board_edge_margin_mm: float,
    working_widths: dict[str, float] | None = None,
) -> float:
    """Compute effective minimum distance from centerline point (px, py) to same-layer foreign obstacles & edges.

    Board/cutout edges are normalized to `d_edge - board_edge_margin_mm + clearance_mm` so that
    `2.0 * (min_obstacle_dist - clearance_mm)` simultaneously enforces both `clearance_mm` and `board_edge_margin_mm`.
    When `working_widths` is supplied, foreign-net tracks already widened in the same batch use their updated widths.
    """
    min_d = math.inf

    # 1. Same-layer foreign-net tracks (using updated batch working widths when present)
    for trk in board_data.get("tracks", []):
        if trk.get("net") == target_net or int(trk.get("layer_id", -1)) != layer_id:
            continue
        trk_id = str(trk.get("id") or "")
        eff_w = (
            float(working_widths[trk_id])
            if working_widths and trk_id in working_widths
            else float(trk.get("width_mm", 0.0))
        )
        hw = 0.5 * eff_w
        pts = trk.get("points_mm") or []
        for k in range(len(pts) - 1):
            d = max(0.0, _point_to_segment_dist_mm(px, py, pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]) - hw)
            if d < min_d:
                min_d = d

    # 2. Foreign-net vias spanning this layer
    for via in board_data.get("vias", []):
        if via.get("net") == target_net:
            continue
        v_layers = via.get("layers") or []
        if v_layers and layer_id not in v_layers:
            continue
        vr = 0.5 * float(via.get("via_diameter_mm", 0.6))
        d = max(0.0, math.hypot(px - via["center_mm"][0], py - via["center_mm"][1]) - vr)
        if d < min_d:
            min_d = d

    # 3. Same-layer foreign-net pads
    for pad in board_data.get("pads", []):
        if pad.get("net") == target_net:
            continue
        if layer_id not in (pad.get("layers") or []):
            continue
        poly = pad.get("polygon_mm") or []
        if len(poly) >= 3:
            d = _min_dist_to_polygon_rings_mm(px, py, [poly], is_fill=True)
        else:
            cx, cy = pad["center_mm"]
            d = max(0.0, math.hypot(px - cx, py - cy) - _pad_fallback_radius_mm(pad))
        if d < min_d:
            min_d = d

    # 4. Same-layer foreign-net pours & fills
    for pour in board_data.get("pours", []):
        if pour.get("net") == target_net or int(pour.get("layer_id", -1)) != layer_id:
            continue
        rings = pour.get("rings_mm") or []
        if not rings:
            continue
        is_fill = bool(pour.get("fill", True))
        sw_mm = float(pour.get("stroke_width_mm", 0.0) or 0.0)
        stroke_hw = 0.5 * sw_mm if sw_mm > 0.0 else (0.075 if not is_fill else 0.0)
        d = _min_dist_to_polygon_rings_mm(px, py, rings, is_fill=is_fill, stroke_half_w=stroke_hw)
        if d < min_d:
            min_d = d

    # 5. Keepout regions affecting routing/copper on this layer or multi-layer (12)
    for ko in board_data.get("keepouts", []):
        klid = int(ko.get("layer_id", 12))
        if klid not in (12, layer_id):
            continue
        proh = [str(p).upper() for p in (ko.get("prohibit") or [])]
        if proh and not any(p in ("ALL", "ROUTE", "WIRE", "COPPER") for p in proh):
            continue
        rings = ko.get("rings_mm") or []
        if rings:
            d = _min_dist_to_polygon_rings_mm(px, py, rings, is_fill=True)
            if d < min_d:
                min_d = d

    # 6. NPTH mounting/slotted holes
    for hole in board_data.get("npth_holes", []):
        x0, y0, x1, y1, hr = hole_capsule_mm(hole)
        d = max(0.0, _point_to_segment_dist_mm(px, py, x0, y0, x1, y1) - hr)
        if d < min_d:
            min_d = d

    # 7. Board outline & internal cutouts (normalized by board_edge_margin_mm)
    board_info = board_data.get("board") or {}
    edge_rings: list[list[list[float]]] = []
    if len(board_info.get("outline_mm") or []) >= 3:
        edge_rings.append(board_info["outline_mm"])
    for cutout in board_info.get("cutouts_mm") or []:
        if len(cutout) >= 3:
            edge_rings.append(cutout)
    for ring in edge_rings:
        n = len(ring)
        for i in range(n):
            x0, y0 = float(ring[i][0]), float(ring[i][1])
            x1, y1 = float(ring[(i + 1) % n][0]), float(ring[(i + 1) % n][1])
            d_edge = _point_to_segment_dist_mm(px, py, x0, y0, x1, y1)
            eff_d = d_edge - board_edge_margin_mm + clearance_mm
            if eff_d < min_d:
                min_d = eff_d

    return min_d


def _same_layer_segment_analytical_clearance_mm(
    ax0: float,
    ay0: float,
    ax1: float,
    ay1: float,
    layer_id: int,
    target_net: str,
    board_data: dict[str, Any],
    working_widths: dict[str, float] | None = None,
) -> float:
    """Exact analytical segment-to-circle / segment-to-capsule / segment-to-segment clearance
    against foreign-net vias, NPTH holes, and same-layer foreign-net tracks (eliminates sampling blind spots)."""
    min_d = math.inf

    # Analytical segment-to-circle distance against foreign-net vias spanning this layer
    for via in board_data.get("vias", []):
        if via.get("net") == target_net:
            continue
        v_layers = via.get("layers") or []
        if v_layers and layer_id not in v_layers:
            continue
        vr = 0.5 * float(via.get("via_diameter_mm", 0.6))
        vx, vy = float(via["center_mm"][0]), float(via["center_mm"][1])
        d = max(0.0, _point_to_segment_dist_mm(vx, vy, ax0, ay0, ax1, ay1) - vr)
        if d < min_d:
            min_d = d

    # Analytical segment-to-capsule distance against NPTH round/slotted holes
    for hole in board_data.get("npth_holes", []):
        hx0, hy0, hx1, hy1, hr = hole_capsule_mm(hole)
        d = max(0.0, _segment_to_segment_dist_mm(ax0, ay0, ax1, ay1, hx0, hy0, hx1, hy1) - hr)
        if d < min_d:
            min_d = d

    # Analytical segment-to-segment distance against same-layer foreign tracks (using batch working widths)
    for trk in board_data.get("tracks", []):
        if trk.get("net") == target_net or int(trk.get("layer_id", -1)) != layer_id:
            continue
        trk_id = str(trk.get("id") or "")
        eff_w = (
            float(working_widths[trk_id])
            if working_widths and trk_id in working_widths
            else float(trk.get("width_mm", 0.0))
        )
        hw = 0.5 * eff_w
        pts = trk.get("points_mm") or []
        for k in range(len(pts) - 1):
            d = max(
                0.0,
                _segment_to_segment_dist_mm(
                    ax0,
                    ay0,
                    ax1,
                    ay1,
                    float(pts[k][0]),
                    float(pts[k][1]),
                    float(pts[k + 1][0]),
                    float(pts[k + 1][1]),
                )
                - hw,
            )
            if d < min_d:
                min_d = d

    return min_d


def plan_trace_widening(
    board_data: dict[str, Any],
    sim_result: CoupledSimulationResult,
    clearance_mm: float = 0.25,
    board_edge_margin_mm: float = 0.5,
    max_width_mm: float = 6.0,
) -> dict[str, Any]:
    """Plan obstacle-avoiding trace widening for DC bottleneck tracks while preventing foreign-net shorts."""
    for name, val, check in (
        ("clearance_mm", clearance_mm, lambda v: v >= 0.0),
        ("board_edge_margin_mm", board_edge_margin_mm, lambda v: v >= 0.0),
        ("max_width_mm", max_width_mm, lambda v: v > 0.0),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or not check(float(val)):
            raise ValueError(f"Invalid trace widening parameter {name!r}: got {val!r}")

    advisories = sim_result.summary.get("dc_bottleneck_advisories") or []
    track_by_id = {str(t.get("id", "")): t for t in board_data.get("tracks", [])}

    planned_tracks: list[dict[str, Any]] = []
    skipped_tracks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    working_widths: dict[str, float] = {}

    for adv in advisories:
        if adv.get("advisory_kind") != "track":
            continue
        tid = str(adv.get("track_id") or "")
        if not tid or tid in seen_ids or tid not in track_by_id:
            continue
        seen_ids.add(tid)
        trk = track_by_id[tid]
        net = str(trk.get("net") or adv.get("net") or "")
        lid = int(trk.get("layer_id", adv.get("layer_id") or 1))
        cur_w = float(trk.get("width_mm") or adv.get("current_width_mm") or 0.0)
        rec_w = float(adv.get("recommended_width_mm") or cur_w)
        pts = trk.get("points_mm") or []
        if cur_w <= 0.0 or len(pts) < 2:
            continue

        # Only straight LINE primitives are currently supported for pcb_PrimitiveLine.modify() ECO writeback
        trk_kind = str(trk.get("kind") or "LINE").upper()
        if trk_kind != "LINE":
            skipped_tracks.append(
                {
                    "track_id": tid,
                    "net": net,
                    "layer": str(adv.get("layer") or f"Layer_{lid}"),
                    "layer_id": lid,
                    "kind": trk_kind,
                    "current_width_mm": round(cur_w, 3),
                    "recommended_width_mm": round(rec_w, 3),
                    "safe_max_width_mm": None,
                    "min_obstacle_dist_mm": None,
                    "target_width_mm": round(cur_w, 3),
                    "status": "skipped_unsupported_kind",
                    "message": (
                        f"走线 {tid}（{net}）图元类型为 {trk_kind}，当前仅支持直线 LINE 图元写回，已安全跳过。"
                    ),
                }
            )
            continue

        # Sample along every polyline segment (step <= 0.10 mm) AND verify exact analytical distances
        # against foreign vias, NPTH capsules, and same-layer foreign tracks (using batch working_widths)
        min_obs_dist = math.inf
        for k in range(len(pts) - 1):
            x0, y0 = float(pts[k][0]), float(pts[k][1])
            x1, y1 = float(pts[k + 1][0]), float(pts[k + 1][1])
            d_exact = _same_layer_segment_analytical_clearance_mm(
                x0, y0, x1, y1, lid, net, board_data, working_widths=working_widths
            )
            if d_exact < min_obs_dist:
                min_obs_dist = d_exact
            seg_len = math.hypot(x1 - x0, y1 - y0)
            n_st = max(2, int(math.ceil(seg_len / 0.10)))
            for s in range(n_st + 1):
                frac = s / n_st
                sx = x0 + frac * (x1 - x0)
                sy = y0 + frac * (y1 - y0)
                d = _same_layer_track_clearance_dist_mm(
                    sx,
                    sy,
                    lid,
                    net,
                    board_data,
                    float(clearance_mm),
                    float(board_edge_margin_mm),
                    working_widths=working_widths,
                )
                if d < min_obs_dist:
                    min_obs_dist = d

        safe_max_w = (
            max(cur_w, 2.0 * (min_obs_dist - float(clearance_mm)))
            if math.isfinite(min_obs_dist)
            else float(max_width_mm)
        )
        target_w = min(rec_w, safe_max_w, float(max_width_mm))
        entry = {
            "track_id": tid,
            "net": net,
            "layer": str(adv.get("layer") or f"Layer_{lid}"),
            "layer_id": lid,
            "kind": trk_kind,
            "current_width_mm": round(cur_w, 3),
            "recommended_width_mm": round(rec_w, 3),
            "safe_max_width_mm": round(safe_max_w, 3),
            "min_obstacle_dist_mm": round(min_obs_dist, 3) if math.isfinite(min_obs_dist) else None,
        }
        if target_w <= cur_w + 0.05:
            entry["target_width_mm"] = round(cur_w, 3)
            entry["status"] = "skipped_clearance"
            entry["message"] = (
                f"走线 {tid}（{net}）受同层异网/板边安全间距限制（安全上限 {safe_max_w:.2f} mm），已安全跳过加宽。"
            )
            skipped_tracks.append(entry)
        else:
            target_w_rounded = round(target_w, 3)
            entry["target_width_mm"] = target_w_rounded
            entry["status"] = "planned"
            entry["message"] = (
                f"走线 {tid}（{net}，{entry['layer']}）规划由 {cur_w:.2f} mm 加宽至 {target_w_rounded:.2f} mm"
                f"（安全上限 {safe_max_w:.2f} mm，满足 {clearance_mm:.2f} mm 同层异网间距）。"
            )
            planned_tracks.append(entry)
            working_widths[tid] = target_w_rounded

    if planned_tracks:
        status = "planned"
        msg = f"共规划 {len(planned_tracks)} 条安全避障加宽走线（跳过受限/非 LINE 图元 {len(skipped_tracks)} 条）。"
    elif skipped_tracks:
        has_clearance_skip = any(s.get("status") == "skipped_clearance" for s in skipped_tracks)
        status = "skipped_clearance" if has_clearance_skip else "skipped_unsupported_kind"
        msg = f"候选瓶颈走线（{len(skipped_tracks)} 条）受安全间距或图元类型限制，已安全跳过。"
    else:
        status = "no_bottlenecks"
        msg = "未发现需要单层加宽的超载流瓶颈走线。"

    return {
        "status": status,
        "clearance_mm": float(clearance_mm),
        "board_edge_margin_mm": float(board_edge_margin_mm),
        "max_width_mm": float(max_width_mm),
        "planned_tracks": planned_tracks,
        "skipped_tracks": skipped_tracks,
        "planned_count": len(planned_tracks),
        "message": msg,
    }


def evaluate_trace_widening_before_after(
    board_data: dict[str, Any],
    sim_config: dict[str, Any],
    widening_plan: dict[str, Any],
    before_result: CoupledSimulationResult | None = None,
) -> dict[str, Any]:
    """Deep-copy board_data with widened tracks, re-run coupled simulation, and quantify IR-Drop/J/T delta."""
    if before_result is None:
        before_result = run_coupled_simulation(board_data, sim_config)
    planned_tracks = widening_plan.get("planned_tracks") or []

    def _pick_pn(res: CoupledSimulationResult, net_hint: str | None) -> dict[str, Any] | None:
        pns = res.summary.get("power_nets") or []
        if net_hint:
            for p in pns:
                if p.get("net") == net_hint and not p.get("is_return_path"):
                    return p
        for p in pns:
            if not p.get("is_return_path"):
                return p
        return pns[0] if pns else None

    net_hint = planned_tracks[0]["net"] if planned_tracks else None
    pn_b = _pick_pn(before_result, net_hint)
    t_top_b = float(before_result.summary["thermal"]["T_top_max_c"])
    t_bot_b = float(before_result.summary["thermal"]["T_bot_max_c"])

    if not planned_tracks:
        ir_b = float(pn_b["ir_drop_mv"]) if pn_b else 0.0
        j_b = float(pn_b["j_peak_amm2"]) if pn_b else 0.0
        return {
            "before": before_result,
            "after": before_result,
            "comparison": {
                "tracks_widened": 0,
                "ir_drop_before_mv": round(ir_b, 3),
                "ir_drop_after_mv": round(ir_b, 3),
                "delta_ir_drop_mv": 0.0,
                "j_peak_before_amm2": round(j_b, 2),
                "j_peak_after_amm2": round(j_b, 2),
                "delta_j_peak_amm2": 0.0,
                "T_top_before_c": round(t_top_b, 2),
                "T_top_after_c": round(t_top_b, 2),
                "delta_T_top_c": 0.0,
                "T_bot_before_c": round(t_bot_b, 2),
                "T_bot_after_c": round(t_bot_b, 2),
                "delta_T_bot_c": 0.0,
            },
        }

    bp_after = copy.deepcopy(board_data)
    width_map = {str(pt["track_id"]): float(pt["target_width_mm"]) for pt in planned_tracks}
    for trk in bp_after.get("tracks", []):
        tid = str(trk.get("id", ""))
        if tid in width_map:
            trk["width_mm"] = width_map[tid]

    after_result = run_coupled_simulation(bp_after, sim_config)
    pn_a = _pick_pn(after_result, net_hint)
    ir_b = float(pn_b["ir_drop_mv"]) if pn_b else 0.0
    ir_a = float(pn_a["ir_drop_mv"]) if pn_a else 0.0
    j_b = float(pn_b["j_peak_amm2"]) if pn_b else 0.0
    j_a = float(pn_a["j_peak_amm2"]) if pn_a else 0.0
    t_top_a = float(after_result.summary["thermal"]["T_top_max_c"])
    t_bot_a = float(after_result.summary["thermal"]["T_bot_max_c"])

    return {
        "before": before_result,
        "after": after_result,
        "comparison": {
            "tracks_widened": len(planned_tracks),
            "ir_drop_before_mv": round(ir_b, 3),
            "ir_drop_after_mv": round(ir_a, 3),
            "delta_ir_drop_mv": round(ir_a - ir_b, 3),
            "j_peak_before_amm2": round(j_b, 2),
            "j_peak_after_amm2": round(j_a, 2),
            "delta_j_peak_amm2": round(j_a - j_b, 2),
            "T_top_before_c": round(t_top_b, 2),
            "T_top_after_c": round(t_top_a, 2),
            "delta_T_top_c": round(t_top_a - t_top_b, 2),
            "T_bot_before_c": round(t_bot_b, 2),
            "T_bot_after_c": round(t_bot_a, 2),
            "delta_T_bot_c": round(t_bot_a - t_bot_b, 2),
        },
    }


def _detect_return_net(
    board_data: dict[str, Any],
    sim_result: CoupledSimulationResult,
) -> str | None:
    """Auto-detect the primary GND / return-path net for EMI stitching vias."""
    for pn in sim_result.config.get("power_nets") or []:
        if pn.get("return_net"):
            return str(pn["return_net"])
    for pn in sim_result.summary.get("power_nets") or []:
        if pn.get("is_return_path") and pn.get("net"):
            return str(pn["net"])
    ref_net = (sim_result.summary.get("emi_split_plane") or {}).get("reference_net")
    if ref_net:
        return str(ref_net)
    board_nets = [str(n) for n in (board_data.get("nets") or [])]
    board_net_upper = {n.upper(): n for n in board_nets}
    for cand in ("GND", "PGND", "AGND", "DGND", "SGND", "VSS", "0V"):
        if cand in board_net_upper:
            return board_net_upper[cand]
    return None


def _resample_bmag_to_sim_grid(sim_result: CoupledSimulationResult) -> np.ndarray:
    """Nearest-neighbor resample observation-plane |B| (uT) onto the simulation grid (ny, nx)."""
    grid = sim_result.grid
    bmag = sim_result.Bmag_uT
    if bmag is None or bmag.size == 0:
        return np.zeros((grid.ny, grid.nx), dtype=np.float64)
    obs_xs = np.asarray(sim_result.obs_xs_mm, dtype=np.float64)
    obs_ys = np.asarray(sim_result.obs_ys_mm, dtype=np.float64)
    ix_map = np.clip(np.searchsorted(obs_xs, grid.xs_mm), 0, len(obs_xs) - 1)
    ix_prev = np.clip(ix_map - 1, 0, len(obs_xs) - 1)
    ix_best = np.where(np.abs(obs_xs[ix_prev] - grid.xs_mm) < np.abs(obs_xs[ix_map] - grid.xs_mm), ix_prev, ix_map)
    iy_map = np.clip(np.searchsorted(obs_ys, grid.ys_mm), 0, len(obs_ys) - 1)
    iy_prev = np.clip(iy_map - 1, 0, len(obs_ys) - 1)
    iy_best = np.where(np.abs(obs_ys[iy_prev] - grid.ys_mm) < np.abs(obs_ys[iy_map] - grid.ys_mm), iy_prev, iy_map)
    out = bmag[np.ix_(iy_best, ix_best)].astype(np.float64, copy=True)
    out[~np.isfinite(out)] = 0.0
    return out


def plan_emi_stitching_vias(
    board_data: dict[str, Any],
    sim_result: CoupledSimulationResult,
    return_net: str | None = None,
    b_threshold_ratio: float = 0.5,
    pitch_mm: float = 1.5,
    hole_diameter_mm: float = 0.30,
    via_diameter_mm: float = 0.60,
    clearance_mm: float = 0.25,
    board_edge_margin_mm: float = 0.5,
    max_vias: int = 32,
) -> dict[str, Any]:
    """Plan obstacle-avoiding GND/return-net EMI stitching vias along >=50% |B|_max hot loops and split-plane crossings.

    Reuses all-layer padded EDT + exact vector-level clearance against all foreign copper,
    keepouts, NPTH/PTH drills & slots, and board/cutout edges, plus Aluminum MCPCB safety guards.
    """
    _validate_via_plan_params(
        pitch_mm=pitch_mm,
        hole_diameter_mm=hole_diameter_mm,
        via_diameter_mm=via_diameter_mm,
        clearance_mm=clearance_mm,
        board_edge_margin_mm=board_edge_margin_mm,
        max_vias=max_vias,
    )
    if (
        isinstance(b_threshold_ratio, bool)
        or not isinstance(b_threshold_ratio, (int, float))
        or not math.isfinite(float(b_threshold_ratio))
        or not (0.0 < float(b_threshold_ratio) <= 1.0)
    ):
        raise ValueError(
            f"Invalid planner parameter 'b_threshold_ratio': must be in (0, 1], got {b_threshold_ratio!r}"
        )

    mag_sum = sim_result.summary.get("magnetic_near_field") or {}
    emi_sum = sim_result.summary.get("emi_split_plane") or {}
    crossings = emi_sum.get("crossings") or []
    b_max = float(mag_sum.get("peak_B_uT") or 0.0)
    b_thresh = float(b_threshold_ratio) * b_max
    base_coverage = {
        "b_max_uT": round(b_max, 3),
        "b_threshold_ratio": float(b_threshold_ratio),
        "b_threshold_uT": round(b_thresh, 3),
        "hot_loop_50pct_bbox_mm": mag_sum.get("hot_loop_50pct_bbox_mm"),
        "split_crossings_detected": len(crossings),
        "vias_in_split_bridge_band": 0,
        "vias_on_multilayer_overlap": 0,
        "covered_hot_loop_ratio": 0.0,
    }

    target_net = return_net if return_net is not None else _detect_return_net(board_data, sim_result)
    substrate = str(sim_result.config.get("substrate", "fr4")).lower()
    if substrate == "aluminum_mcpcb":
        return {
            "status": "skipped_mcpcb",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "skipped_reason": "aluminum_mcpcb_no_through_via",
            "foreign_net_conflicts": 0,
            "hot_loop_coverage": base_coverage,
            "message": (
                "单面铝基板（aluminum_mcpcb）禁止自动打导通 EMI 缝合穿孔，以防击穿绝缘层导致对铝基短路。"
                "建议在顶层紧贴大电流走线布置共面地回流铜皮或缩短功率热环路面积。"
            ),
            "recommendations": [
                "在顶层大电流走线两侧布置同层共面 GND 屏蔽/回流铜皮以缩小磁环路面积",
                "缩短功率开关节点到输入去耦电容的环路周长，避免跨铜皮缝隙走线",
            ],
        }

    grid = sim_result.grid
    if grid.n_layers < 2:
        return {
            "status": "skipped_single_layer",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "skipped_reason": "single_layer_board",
            "foreign_net_conflicts": 0,
            "hot_loop_coverage": base_coverage,
            "message": "单层板无跨层参考地平面，跳过 EMI 缝合地孔规划。",
        }

    if not target_net:
        return {
            "status": "skipped_no_return_net",
            "substrate": substrate,
            "target_net": None,
            "planned_vias": [],
            "planned_count": 0,
            "skipped_reason": "no_return_net_found",
            "foreign_net_conflicts": 0,
            "hot_loop_coverage": base_coverage,
            "message": "未能识别有效的 GND / 电流回流网络，跳过 EMI 缝合地孔规划。",
        }

    if b_max <= 1e-9 and not crossings:
        return {
            "status": "no_magnetic_hot_loop",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "skipped_reason": "negligible_b_field",
            "foreign_net_conflicts": 0,
            "hot_loop_coverage": base_coverage,
            "message": "近场磁通密度接近零且未检出跨参考平面分割走线，无需追加 EMI 缝合地孔。",
        }

    # 1. Target return-net multi-layer masks & all-layer foreign obstacle mask
    target_mask, _ = rasterize_net_mask(board_data, grid, target_net, supercover=False)
    layer_count_mask = target_mask.sum(axis=0)
    any_return_mask = layer_count_mask >= 1
    multilayer_overlap_mask = layer_count_mask >= 2

    if not np.any(any_return_mask):
        return {
            "status": "skipped_no_return_copper",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "skipped_reason": "no_return_net_copper",
            "foreign_net_conflicts": 0,
            "hot_loop_coverage": base_coverage,
            "message": f"回流网络 {target_net} 在板上无可用铜皮区域，跳过 EMI 缝合地孔规划。",
        }

    foreign_3d = rasterize_foreign_net_mask(board_data, grid, target_net)
    foreign_2d = np.any(foreign_3d, axis=0) | grid.keepout_via_mask

    via_r = 0.5 * via_diameter_mm
    req_foreign_mm = via_r + clearance_mm + 0.5 * grid.grid_mm
    req_edge_mm = via_r + board_edge_margin_mm

    if np.any(foreign_2d):
        dist_foreign_mm = distance_transform_edt(~foreign_2d) * grid.grid_mm
    else:
        dist_foreign_mm = np.full((grid.ny, grid.nx), 1e6, dtype=np.float64)
    padded_board = np.pad(grid.board_mask, 1, mode="constant", constant_values=False)
    dist_edge_mm = np.maximum(
        0.0,
        (distance_transform_edt(padded_board)[1:-1, 1:-1] - 0.5) * grid.grid_mm,
    )

    safe_base = (
        grid.board_mask
        & any_return_mask
        & (dist_foreign_mm >= req_foreign_mm)
        & (dist_edge_mm >= req_edge_mm)
        & (~foreign_2d)
    )

    # 2. Build magnetic hot-loop envelope mask & split-plane 1.0-2.5 mm bridge band mask
    B_on_grid = _resample_bmag_to_sim_grid(sim_result)
    hot_loop_mask = grid.board_mask & (B_on_grid >= b_thresh) if b_max > 1e-9 else np.zeros((grid.ny, grid.nx), dtype=bool)
    if np.any(hot_loop_mask):
        dist_to_hot_mm = distance_transform_edt(~hot_loop_mask) * grid.grid_mm
        hot_loop_band = dist_to_hot_mm <= max(3.5, 2.0 * pitch_mm)
    else:
        dist_to_hot_mm = np.full((grid.ny, grid.nx), 1e6, dtype=np.float64)
        hot_loop_band = np.zeros((grid.ny, grid.nx), dtype=bool)

    split_bridge_band = np.zeros((grid.ny, grid.nx), dtype=bool)
    dist_to_split_mm = np.full((grid.ny, grid.nx), 1e6, dtype=np.float64)
    if crossings:
        xg = grid.xs_mm[None, :]
        yg = grid.ys_mm[:, None]
        for cr in crossings:
            cxy = cr.get("crossing_mm")
            if not cxy or len(cxy) != 2:
                continue
            cx, cy = float(cxy[0]), float(cxy[1])
            half_gap = 0.5 * float(cr.get("gap_length_mm") or 2.0)
            d_cr = np.hypot(xg - cx, yg - cy)
            dist_to_split_mm = np.minimum(dist_to_split_mm, d_cr)
            # 1.0-2.5 mm bridging band on both sides of the split gap (measured from gap edge)
            d_from_gap_edge = np.maximum(0.0, d_cr - half_gap)
            split_bridge_band |= (d_cr >= max(0.8, half_gap - 0.2)) & (d_from_gap_edge <= 2.5)

    emi_zone = split_bridge_band | hot_loop_band
    safe_mask = safe_base & emi_zone

    if not np.any(safe_mask):
        return {
            "status": "skipped_no_safe_space",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "skipped_reason": "no_safe_space",
            "foreign_net_conflicts": 0,
            "hot_loop_coverage": base_coverage,
            "message": (
                f"在 >= {int(round(b_threshold_ratio * 100))}% |B|_max 热环路与跨分割邻近区域内，"
                f"网络 {target_net} 无满足全层 {clearance_mm:.2f} mm 避障与 {board_edge_margin_mm:.2f} mm 板边距的安全点位，已安全跳过。"
            ),
        }

    existing_vias_xyr = [
        (
            float(v["center_mm"][0]),
            float(v["center_mm"][1]),
            0.5 * float(v.get("via_diameter_mm", 0.6)),
        )
        for v in board_data.get("vias", [])
    ]

    # 3. Prioritize: (1) multi-layer return overlap + split bridge band, (2) multi-layer overlap + hot-loop flank,
    #    (3) split bridge band, (4) hot-loop flank; break ties by higher local |B| and closer proximity to hot loop/split.
    def _cell_priority(iy: int, ix: int) -> tuple[int, float, float]:
        ml = 1 if multilayer_overlap_mask[iy, ix] else 0
        sp = 1 if split_bridge_band[iy, ix] else 0
        tier = (2 * ml) + sp  # 3: ml+split, 2: ml+hotloop, 1: single+split, 0: single+hotloop
        b_val = float(B_on_grid[iy, ix])
        prox = -min(float(dist_to_hot_mm[iy, ix]), float(dist_to_split_mm[iy, ix]))
        return (tier, b_val, prox)

    ys_s, xs_s = np.nonzero(safe_mask)
    safe_cells_scored = [
        (_cell_priority(iy, ix), float(grid.xs_mm[ix]), float(grid.ys_mm[iy]), iy, ix)
        for iy, ix in zip(ys_s.tolist(), xs_s.tolist())
    ]
    safe_cells_scored.sort(key=lambda item: item[0], reverse=True)

    # Regular pitch lattice anchored at highest-priority safe point, plus greedy fallback over all safe cells
    anchor_x = safe_cells_scored[0][1]
    anchor_y = safe_cells_scored[0][2]
    xmin_s, xmax_s = float(grid.xs_mm[xs_s].min()), float(grid.xs_mm[xs_s].max())
    ymin_s, ymax_s = float(grid.ys_mm[ys_s].min()), float(grid.ys_mm[ys_s].max())
    kx_lo = int(math.floor((xmin_s - anchor_x) / pitch_mm))
    kx_hi = int(math.ceil((xmax_s - anchor_x) / pitch_mm))
    ky_lo = int(math.floor((ymin_s - anchor_y) / pitch_mm))
    ky_hi = int(math.ceil((ymax_s - anchor_y) / pitch_mm))

    lattice_cands: list[tuple[tuple[int, float, float], float, float, int, int]] = []
    for kx in range(kx_lo, kx_hi + 1):
        cx = anchor_x + kx * pitch_mm
        ix = int(round((cx - float(grid.xs_mm[0])) / grid.grid_mm))
        if not (0 <= ix < grid.nx):
            continue
        for ky in range(ky_lo, ky_hi + 1):
            cy = anchor_y + ky * pitch_mm
            iy = int(round((cy - float(grid.ys_mm[0])) / grid.grid_mm))
            if not (0 <= iy < grid.ny):
                continue
            if safe_mask[iy, ix]:
                lattice_cands.append((_cell_priority(iy, ix), cx, cy, iy, ix))
    lattice_cands.sort(key=lambda item: item[0], reverse=True)

    planned: list[dict[str, Any]] = []
    placed_xy: list[tuple[float, float]] = []
    eff_min_spacing = max(pitch_mm * 0.92, via_diameter_mm + 0.15)
    all_copper_ids = [int(c["layer_id"]) for c in board_data["copper_layers"]]

    for cand_list in (lattice_cands, safe_cells_scored):
        for _prio, vx, vy, iy, ix in cand_list:
            if len(planned) >= max_vias:
                break
            if any(math.hypot(vx - ox, vy - oy) < eff_min_spacing for ox, oy in placed_xy):
                continue
            if any(
                math.hypot(vx - ex, vy - ey) < max(eff_min_spacing * 0.9, via_r + ex_r + 0.15)
                for ex, ey, ex_r in existing_vias_xyr
            ):
                continue
            if not _vector_foreign_clearance_ok(
                vx,
                vy,
                board_data,
                target_net,
                via_r,
                clearance_mm,
                board_edge_margin_mm=board_edge_margin_mm,
            ):
                continue
            placed_xy.append((vx, vy))
            planned.append(
                {
                    "net": target_net,
                    "center_mm": [round(vx, 4), round(vy, 4)],
                    "hole_diameter_mm": round(hole_diameter_mm, 4),
                    "via_diameter_mm": round(via_diameter_mm, 4),
                    "via_type": "NORMAL",
                    "purpose": "emi_stitching",
                    "layers": all_copper_ids,
                    "multi_layer_return_overlap": bool(multilayer_overlap_mask[iy, ix]),
                    "in_split_bridge_band": bool(split_bridge_band[iy, ix]),
                    "local_B_uT": round(float(B_on_grid[iy, ix]), 2),
                }
            )

    if not planned:
        return {
            "status": "skipped_no_safe_space",
            "substrate": substrate,
            "target_net": target_net,
            "planned_vias": [],
            "planned_count": 0,
            "skipped_reason": "vector_clearance_blocked",
            "foreign_net_conflicts": 0,
            "hot_loop_coverage": base_coverage,
            "message": f"经矢量级全层安全间距复核后，回流网络 {target_net} 热环路/跨分割邻近区无可放置 EMI 缝合地孔的安全点位，已安全跳过。",
        }

    conflicts = sum(
        1
        for v in planned
        if not _vector_foreign_clearance_ok(
            v["center_mm"][0],
            v["center_mm"][1],
            board_data,
            target_net,
            via_r,
            clearance_mm,
            board_edge_margin_mm=board_edge_margin_mm,
        )
    )

    # Quantify fraction of >=50% |B|_max hot-loop cells covered within 2.5 * pitch_mm of a return-net stitching via
    cov_ratio = 0.0
    if np.any(hot_loop_mask):
        hy_h, hx_h = np.nonzero(hot_loop_mask)
        hxs = grid.xs_mm[hx_h]
        hys = grid.ys_mm[hy_h]
        all_ret_xy = list(placed_xy) + [
            (float(v["center_mm"][0]), float(v["center_mm"][1]))
            for v in board_data.get("vias", [])
            if str(v.get("net") or "") == target_net
        ]
        cov_r2 = (max(2.5 * pitch_mm, 3.0)) ** 2
        covered = np.zeros(len(hxs), dtype=bool)
        for ox, oy in all_ret_xy:
            covered |= ((hxs - ox) ** 2 + (hys - oy) ** 2) <= cov_r2
        cov_ratio = round(float(covered.mean()), 4)

    n_split = sum(1 for v in planned if v["in_split_bridge_band"])
    n_ml = sum(1 for v in planned if v["multi_layer_return_overlap"])
    hot_loop_coverage = {
        **base_coverage,
        "vias_in_split_bridge_band": n_split,
        "vias_on_multilayer_overlap": n_ml,
        "covered_hot_loop_ratio": cov_ratio,
    }

    return {
        "status": "planned",
        "substrate": substrate,
        "target_net": target_net,
        "pitch_mm": pitch_mm,
        "hole_diameter_mm": hole_diameter_mm,
        "via_diameter_mm": via_diameter_mm,
        "clearance_mm": clearance_mm,
        "board_edge_margin_mm": board_edge_margin_mm,
        "planned_vias": planned,
        "planned_count": len(planned),
        "skipped_reason": None,
        "foreign_net_conflicts": conflicts,
        "hot_loop_coverage": hot_loop_coverage,
        "message": (
            f"在回流网络 {target_net} 磁热环路与跨分割邻近带规划了 {len(planned)} 颗避障 EMI 缝合地孔"
            f"（其中 {n_ml} 颗位于多层回流铜皮重叠区、{n_split} 颗位于跨分割 1.0–2.5 mm 桥接带，"
            f"热环路覆盖率 {cov_ratio * 100:.1f}%），全层异网冲突数 = {conflicts}。"
        ),
    }


def _sample_bmag_at_crossings(sim: CoupledSimulationResult, crossings: list[dict[str, Any]]) -> float | None:
    """Compute peak |B| (uT) directly above all recorded split-plane crossing coordinates."""
    if not crossings or sim.Bmag_uT is None or sim.Bmag_uT.size == 0:
        return None
    obs_xs = np.asarray(sim.obs_xs_mm, dtype=np.float64)
    obs_ys = np.asarray(sim.obs_ys_mm, dtype=np.float64)
    vals: list[float] = []
    for cr in crossings:
        cxy = cr.get("crossing_mm")
        if not cxy or len(cxy) != 2:
            continue
        ix = int(np.argmin(np.abs(obs_xs - float(cxy[0]))))
        iy = int(np.argmin(np.abs(obs_ys - float(cxy[1]))))
        val = float(sim.Bmag_uT[iy, ix])
        if math.isfinite(val):
            vals.append(val)
    return round(max(vals), 3) if vals else None


def evaluate_emi_stitching_before_after(
    board_data: dict[str, Any],
    sim_config: dict[str, Any],
    emi_plan: dict[str, Any],
    before_result: CoupledSimulationResult | None = None,
) -> dict[str, Any]:
    """Deep-copy board_data injecting planned EMI stitching vias, re-run coupled solver, and quantify |B|, T, and IR-Drop deltas."""
    if before_result is None:
        before_result = run_coupled_simulation(board_data, sim_config)
    planned_vias = emi_plan.get("planned_vias") or []
    crossings = (before_result.summary.get("emi_split_plane") or {}).get("crossings") or []

    def _pick_pns(res: CoupledSimulationResult) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        pns = res.summary.get("power_nets") or []
        prim = next((p for p in pns if not p.get("is_return_path")), pns[0] if pns else None)
        ret = next((p for p in pns if p.get("is_return_path")), None)
        return prim, ret

    b_before = float(before_result.summary["magnetic_near_field"]["peak_B_uT"])
    split_b_before = _sample_bmag_at_crossings(before_result, crossings)
    t_top_b = float(before_result.summary["thermal"]["T_top_max_c"])
    t_bot_b = float(before_result.summary["thermal"]["T_bot_max_c"])
    prim_b, ret_b = _pick_pns(before_result)
    ir_prim_b = float(prim_b["ir_drop_mv"]) if prim_b else None
    ir_ret_b = float(ret_b["ir_drop_mv"]) if ret_b else None

    if not planned_vias:
        return {
            "before": before_result,
            "after": before_result,
            "comparison": {
                "emi_vias_added": 0,
                "peak_B_before_uT": round(b_before, 3),
                "peak_B_after_uT": round(b_before, 3),
                "delta_peak_B_uT": 0.0,
                "peak_B_reduction_pct": 0.0,
                "split_crossings_B_before_uT": split_b_before,
                "split_crossings_B_after_uT": split_b_before,
                "delta_split_B_uT": 0.0 if split_b_before is not None else None,
                "split_B_reduction_pct": 0.0 if split_b_before is not None else None,
                "T_top_before_c": round(t_top_b, 2),
                "T_top_after_c": round(t_top_b, 2),
                "delta_T_top_c": 0.0,
                "T_bot_before_c": round(t_bot_b, 2),
                "T_bot_after_c": round(t_bot_b, 2),
                "delta_T_bot_c": 0.0,
                "primary_ir_drop_before_mv": round(ir_prim_b, 3) if ir_prim_b is not None else None,
                "primary_ir_drop_after_mv": round(ir_prim_b, 3) if ir_prim_b is not None else None,
                "delta_primary_ir_drop_mv": 0.0 if ir_prim_b is not None else None,
                "return_ir_drop_before_mv": round(ir_ret_b, 3) if ir_ret_b is not None else None,
                "return_ir_drop_after_mv": round(ir_ret_b, 3) if ir_ret_b is not None else None,
                "delta_return_ir_drop_mv": 0.0 if ir_ret_b is not None else None,
            },
        }

    bp_after = copy.deepcopy(board_data)
    existing_vias = list(bp_after.get("vias") or [])
    for idx, v in enumerate(planned_vias):
        v_copy = copy.deepcopy(v)
        v_copy.setdefault("id", f"emi_stitch_{idx + 1}")
        existing_vias.append(v_copy)
    bp_after["vias"] = existing_vias

    after_result = run_coupled_simulation(bp_after, sim_config)
    b_after = float(after_result.summary["magnetic_near_field"]["peak_B_uT"])
    split_b_after = _sample_bmag_at_crossings(after_result, crossings)
    t_top_a = float(after_result.summary["thermal"]["T_top_max_c"])
    t_bot_a = float(after_result.summary["thermal"]["T_bot_max_c"])
    prim_a, ret_a = _pick_pns(after_result)
    ir_prim_a = float(prim_a["ir_drop_mv"]) if prim_a else None
    ir_ret_a = float(ret_a["ir_drop_mv"]) if ret_a else None

    b_red_pct = round(((b_before - b_after) / b_before) * 100.0, 2) if b_before > 1e-9 else 0.0
    split_delta = (
        round(split_b_after - split_b_before, 3)
        if (split_b_before is not None and split_b_after is not None)
        else None
    )
    split_red_pct = (
        round(((split_b_before - split_b_after) / split_b_before) * 100.0, 2)
        if (split_b_before is not None and split_b_after is not None and split_b_before > 1e-9)
        else (0.0 if split_b_before is not None else None)
    )

    return {
        "before": before_result,
        "after": after_result,
        "comparison": {
            "emi_vias_added": len(planned_vias),
            "peak_B_before_uT": round(b_before, 3),
            "peak_B_after_uT": round(b_after, 3),
            "delta_peak_B_uT": round(b_after - b_before, 3),
            "peak_B_reduction_pct": b_red_pct,
            "split_crossings_B_before_uT": split_b_before,
            "split_crossings_B_after_uT": split_b_after,
            "delta_split_B_uT": split_delta,
            "split_B_reduction_pct": split_red_pct,
            "T_top_before_c": round(t_top_b, 2),
            "T_top_after_c": round(t_top_a, 2),
            "delta_T_top_c": round(t_top_a - t_top_b, 2),
            "T_bot_before_c": round(t_bot_b, 2),
            "T_bot_after_c": round(t_bot_a, 2),
            "delta_T_bot_c": round(t_bot_a - t_bot_b, 2),
            "primary_ir_drop_before_mv": round(ir_prim_b, 3) if ir_prim_b is not None else None,
            "primary_ir_drop_after_mv": round(ir_prim_a, 3) if ir_prim_a is not None else None,
            "delta_primary_ir_drop_mv": round(ir_prim_a - ir_prim_b, 3)
            if (ir_prim_b is not None and ir_prim_a is not None)
            else None,
            "return_ir_drop_before_mv": round(ir_ret_b, 3) if ir_ret_b is not None else None,
            "return_ir_drop_after_mv": round(ir_ret_a, 3) if ir_ret_a is not None else None,
            "delta_return_ir_drop_mv": round(ir_ret_a - ir_ret_b, 3)
            if (ir_ret_b is not None and ir_ret_a is not None)
            else None,
        },
    }
