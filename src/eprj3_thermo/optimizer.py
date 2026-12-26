"""All-layer EDT obstacle-avoiding thermal via array planner with Aluminum MCPCB safety guard.

Uses `scipy.ndimage.distance_transform_edt` across ALL copper layers' foreign-net masks,
keepout regions, NPTH holes, and board edges, followed by exact vector-level clearance
double-checking, guaranteeing zero foreign-net short circuits.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from eprj3_thermo.parser import hole_capsule_mm, rasterize_foreign_net_mask, rasterize_net_mask
from eprj3_thermo.solver import CoupledSimulationResult, run_coupled_simulation


def _point_to_segment_dist_mm(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> float:
    vx, vy = x1 - x0, y1 - y0
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * vx + (py - y0) * vy) / l2))
    return math.hypot(px - (x0 + t * vx), py - (y0 + t * vy))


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
