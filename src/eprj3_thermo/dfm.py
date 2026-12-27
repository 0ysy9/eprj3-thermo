"""Opt-in IPC-2152 / IPC-2221B electrical-thermal & drill DFM compliance auditor.

Purely offline, read-only audit module checking:
  1. Thermal hotspot & heat-source temperature limits (max_temp_c).
  2. IPC-2152 high-current bottleneck tracks (consuming dc_bottleneck_advisories).
  3. IPC-2221B Table 6-1 voltage-dependent electrical clearance (B1/B2/B4) & board/cutout edge margins.
  4. Via / PTH minimum annular ring & hole-wall-to-hole-wall drill spacing DFM risks.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from eprj3_thermo.parser import hole_capsule_mm
from eprj3_thermo.solver import CoupledSimulationResult

_GROUND_NET_NAMES = frozenset({"GND", "PGND", "AGND", "DGND", "SGND", "VSS", "0V", "COM"})

_SEVERITY_RANK = {"critical": 0, "error": 1, "warning": 2}
_SEVERITY_PENALTY = {"critical": 25, "error": 12, "warning": 4}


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
    if _segments_intersect(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1):
        return 0.0
    return min(
        _point_to_segment_dist_mm(ax0, ay0, bx0, by0, bx1, by1),
        _point_to_segment_dist_mm(ax1, ay1, bx0, by0, bx1, by1),
        _point_to_segment_dist_mm(bx0, by0, ax0, ay0, ax1, ay1),
        _point_to_segment_dist_mm(bx1, by1, ax0, ay0, ax1, ay1),
    )


def _min_dist_to_polygon_rings_mm(
    px: float,
    py: float,
    rings_mm: list[list[list[float]]],
    is_fill: bool = True,
    stroke_half_w: float = 0.0,
) -> float:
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


def _pad_fallback_radius_mm(pad: dict[str, Any]) -> float:
    if pad.get("width_mm") is not None and pad.get("height_mm") is not None:
        return 0.5 * math.hypot(float(pad["width_mm"]), float(pad["height_mm"]))
    if pad.get("size_mm") and len(pad["size_mm"]) == 2:
        return 0.5 * math.hypot(float(pad["size_mm"][0]), float(pad["size_mm"][1]))
    if pad.get("diameter_mm") is not None:
        return 0.5 * float(pad["diameter_mm"])
    hole_mm = float(pad.get("plated_hole_mm") or 0.0)
    if hole_mm > 0.0:
        return 0.5 * hole_mm + 0.35
    return 0.5


def _pad_min_span_mm(pad: dict[str, Any]) -> float | None:
    """Return conservative minimum outer copper diameter/width of a PTH pad (mm) for annular ring check."""
    if pad.get("width_mm") is not None and pad.get("height_mm") is not None:
        return min(float(pad["width_mm"]), float(pad["height_mm"]))
    if pad.get("size_mm") and len(pad["size_mm"]) == 2:
        return min(float(pad["size_mm"][0]), float(pad["size_mm"][1]))
    if pad.get("diameter_mm") is not None:
        return float(pad["diameter_mm"])
    poly = pad.get("polygon_mm") or []
    if len(poly) >= 3:
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        return min(max(xs) - min(xs), max(ys) - min(ys))
    return None


def ipc2221b_min_clearance_mm(
    delta_v: float,
    conductor_class: str = "B4",
    base_clearance_mm: float = 0.20,
) -> float:
    """Compute minimum electrical clearance (mm) per IPC-2221B Table 6-1, floored at `base_clearance_mm`.

    Supported classes:
      - `B1`: Internal conductors
      - `B2`: External conductors, uncoated, sea level to 3050 m (exposed pads/vias)
      - `B4`: External conductors with permanent polymer coating / soldermask (tracks/pours)
    """
    dv = abs(float(delta_v))
    cls = str(conductor_class).upper()
    if dv <= 0.0:
        ipc = 0.0
    elif cls == "B1":
        if dv <= 30.0:
            ipc = 0.05
        elif dv <= 100.0:
            ipc = 0.10
        elif dv <= 300.0:
            ipc = 0.20
        elif dv <= 500.0:
            ipc = 0.25
        else:
            ipc = 0.25 + 0.0025 * (dv - 500.0)
    elif cls == "B2":
        if dv <= 30.0:
            ipc = 0.10
        elif dv <= 150.0:
            ipc = 0.60
        elif dv <= 300.0:
            ipc = 1.25
        elif dv <= 500.0:
            ipc = 2.50
        else:
            ipc = 2.50 + 0.0050 * (dv - 500.0)
    else:  # B4 (External polymer-coated / soldermask)
        if dv <= 30.0:
            ipc = 0.05
        elif dv <= 100.0:
            ipc = 0.13
        elif dv <= 300.0:
            ipc = 0.40
        elif dv <= 500.0:
            ipc = 0.80
        else:
            ipc = 0.80 + 0.00305 * (dv - 500.0)
    return round(max(float(base_clearance_mm), ipc), 4)


def _pair_delta_voltage(net_a: str, net_b: str, net_voltages: dict[str, float] | None) -> float:
    if not net_voltages or not net_a or not net_b or net_a == net_b:
        return 0.0
    va = net_voltages.get(net_a)
    vb = net_voltages.get(net_b)
    if va is None and net_a.upper() in _GROUND_NET_NAMES:
        va = 0.0
    if vb is None and net_b.upper() in _GROUND_NET_NAMES:
        vb = 0.0
    if va is None or vb is None:
        return 0.0
    return abs(float(va) - float(vb))


def _validate_dfm_params(
    max_temp_c: float,
    min_clearance_mm: float,
    min_edge_margin_mm: float,
    min_annular_ring_mm: float,
    min_hole_wall_spacing_mm: float,
    net_voltages: dict[str, float] | None,
) -> dict[str, float] | None:
    for name, val, ok in (
        ("max_temp_c", max_temp_c, lambda v: v > -50.0),
        ("min_clearance_mm", min_clearance_mm, lambda v: v >= 0.0),
        ("min_edge_margin_mm", min_edge_margin_mm, lambda v: v >= 0.0),
        ("min_annular_ring_mm", min_annular_ring_mm, lambda v: v >= 0.0),
        ("min_hole_wall_spacing_mm", min_hole_wall_spacing_mm, lambda v: v >= 0.0),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or not ok(float(val)):
            raise ValueError(f"Invalid DFM audit parameter {name!r}: got {val!r}")
    if net_voltages is None:
        return None
    if not isinstance(net_voltages, dict):
        raise ValueError("Invalid 'net_voltages': expected dict mapping net names to numeric voltages")
    cleaned: dict[str, float] = {}
    for k, v in net_voltages.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"Invalid voltage for net {k!r}: got {v!r}")
        cleaned[str(k)] = float(v)
    return cleaned


def _bbox_of_points(pts: list[list[float]], pad: float = 0.0) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def _bboxes_disjoint(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]


def audit_electrical_thermal_dfm(
    board_data: dict[str, Any],
    sim_result: CoupledSimulationResult,
    max_temp_c: float = 105.0,
    min_clearance_mm: float = 0.20,
    min_edge_margin_mm: float = 0.50,
    net_voltages: dict[str, float] | None = None,
    min_annular_ring_mm: float = 0.125,
    min_hole_wall_spacing_mm: float = 0.25,
) -> dict[str, Any]:
    """Run an offline IPC-2152 / IPC-2221B electrical-thermal & drill DFM compliance audit.

    Returns a structured JSON-safe report with `pass`, `score_100`, `violation_counts`,
    `violations`, and actionable `recommendations`.
    """
    volt_map = _validate_dfm_params(
        max_temp_c=max_temp_c,
        min_clearance_mm=min_clearance_mm,
        min_edge_margin_mm=min_edge_margin_mm,
        min_annular_ring_mm=min_annular_ring_mm,
        min_hole_wall_spacing_mm=min_hole_wall_spacing_mm,
        net_voltages=net_voltages,
    )

    violations: list[dict[str, Any]] = []
    rec_set: list[str] = []

    def _add_rec(text: str) -> None:
        if text not in rec_set:
            rec_set.append(text)

    summary = sim_result.summary
    th = summary["thermal"]
    copper_layers = board_data.get("copper_layers") or []
    outer_layer_ids = (
        {int(copper_layers[0]["layer_id"]), int(copper_layers[-1]["layer_id"])}
        if copper_layers
        else {1, 2}
    )
    layer_name_map = {int(c["layer_id"]): str(c["name"]) for c in copper_layers}

    # ------------------------------------------------------------------
    # 1. Thermal hotspot & configured heat-source temperature audit
    # ------------------------------------------------------------------
    t_top_max = float(th["T_top_max_c"])
    t_bot_max = float(th["T_bot_max_c"])
    if t_top_max > max_temp_c:
        sev = "critical" if t_top_max > max_temp_c + 20.0 else "error"
        fix = (
            "在顶层热点同网铜区部署避障散热过孔阵列、增大铺铜面积、升级 2oz 铜厚或评估改用单面铝基板。"
            if summary.get("substrate") != "aluminum_mcpcb"
            else "单面铝基板禁止穿孔；请增大顶层热扩散铜皮、升级 2oz 铜厚或改善背面导热贴合。"
        )
        violations.append(
            {
                "category": "thermal_overtemp",
                "severity": sev,
                "rule": "IPC-2152 / 器件板面温升上限",
                "target": "Top Layer",
                "actual_value": round(t_top_max, 2),
                "limit_value": round(float(max_temp_c), 2),
                "unit": "°C",
                "location_mm": list(th.get("top_hotspot_mm") or [0.0, 0.0]),
                "message": (
                    f"顶层峰值温度 {t_top_max:.2f} °C 超过上限 {max_temp_c:.1f} °C"
                    f"（超标 +{t_top_max - max_temp_c:.2f} °C）。"
                ),
                "fix": fix,
            }
        )
        _add_rec(fix)

    if t_bot_max > max_temp_c:
        sev = "critical" if t_bot_max > max_temp_c + 20.0 else "error"
        fix = "改善底面自然对流/导热垫接触面积或扩大底层散热铺铜。"
        violations.append(
            {
                "category": "thermal_overtemp",
                "severity": sev,
                "rule": "IPC-2152 / 器件板面温升上限",
                "target": "Bottom Layer",
                "actual_value": round(t_bot_max, 2),
                "limit_value": round(float(max_temp_c), 2),
                "unit": "°C",
                "location_mm": list(th.get("bot_hotspot_mm") or [0.0, 0.0]),
                "message": (
                    f"底层峰值温度 {t_bot_max:.2f} °C 超过上限 {max_temp_c:.1f} °C"
                    f"（超标 +{t_bot_max - max_temp_c:.2f} °C）。"
                ),
                "fix": fix,
            }
        )
        _add_rec(fix)

    # Check per-heat-source local temperature on its assigned layer when region/component bbox is known
    comp_by_des = {
        str(c.get("designator", "")): c for c in (board_data.get("components") or []) if c.get("designator")
    }
    grid = sim_result.grid
    for hs in sim_result.config.get("heat_sources") or []:
        hs_name = str(hs.get("name") or hs.get("component") or "HEAT_SRC")
        hs_lid = int(hs.get("layer_id", 1))
        lidx = 0
        for idx, c in enumerate(grid.copper_layers):
            if int(c["layer_id"]) == hs_lid:
                lidx = idx
                break
        reg = hs.get("region_mm")
        if not reg and hs.get("component") and str(hs["component"]) in comp_by_des:
            comp = comp_by_des[str(hs["component"])]
            bb = comp.get("bbox_mm")
            if bb and len(bb) == 4:
                reg = bb
        if reg and len(reg) == 4:
            x0, y0, x1, y1 = [float(v) for v in reg]
            xm = (grid.xs_mm >= min(x0, x1) - grid.grid_mm) & (grid.xs_mm <= max(x0, x1) + grid.grid_mm)
            ym = (grid.ys_mm >= min(y0, y1) - grid.grid_mm) & (grid.ys_mm <= max(y0, y1) + grid.grid_mm)
            sub = sim_result.T_grid[lidx][np.ix_(ym, xm)]
            finite = sub[np.isfinite(sub)]
            if finite.size > 0:
                t_loc = float(finite.max())
                if t_loc > max_temp_c:
                    fix = f"针对发热源 {hs_name} 增强局部导热路径（过孔阵列/铺铜/散热片）以压低结温。"
                    violations.append(
                        {
                            "category": "thermal_overtemp",
                            "severity": "error" if t_loc <= max_temp_c + 20.0 else "critical",
                            "rule": "器件局部热源温升上限",
                            "target": hs_name,
                            "actual_value": round(t_loc, 2),
                            "limit_value": round(float(max_temp_c), 2),
                            "unit": "°C",
                            "location_mm": [round(0.5 * (x0 + x1), 2), round(0.5 * (y0 + y1), 2)],
                            "message": (
                                f"发热源 {hs_name}（{float(hs.get('power_w', 0.0)):.2f} W）局部最高温 "
                                f"{t_loc:.2f} °C 超出上限 {max_temp_c:.1f} °C。"
                            ),
                            "fix": fix,
                        }
                    )
                    _add_rec(fix)

    # ------------------------------------------------------------------
    # 2. IPC-2152 high-current bottleneck tracks (dc_bottleneck_advisories)
    # ------------------------------------------------------------------
    for adv in summary.get("dc_bottleneck_advisories") or []:
        j_pk = float(adv.get("j_peak_amm2") or 0.0)
        j_lim = float(adv.get("j_limit_amm2") or 35.0)
        ratio = j_pk / max(j_lim, 1e-6)
        sev = "critical" if ratio >= 2.0 else ("error" if ratio >= 1.3 else "warning")
        tid = adv.get("track_id")
        fix = str(adv.get("recommendation") or "加宽瓶颈走线、升级铜厚或并联多层铜皮。")
        violations.append(
            {
                "category": "ipc2152_overcurrent",
                "severity": sev,
                "rule": "IPC-2152 导体载流密度阈值",
                "target": f"{adv.get('net')} ({tid or adv.get('advisory_kind')})",
                "net": adv.get("net"),
                "track_id": tid,
                "layer": adv.get("layer"),
                "actual_value": round(j_pk, 2),
                "limit_value": round(j_lim, 2),
                "unit": "A/mm²",
                "location_mm": list(adv.get("bottleneck_mm") or [0.0, 0.0]),
                "message": (
                    f"网络 {adv.get('net')} 局部峰值电流密度 {j_pk:.1f} A/mm² 超过阈值 {j_lim:.1f} A/mm²。"
                ),
                "fix": fix,
            }
        )
        _add_rec(fix)

    # ------------------------------------------------------------------
    # 3. IPC-2221B clearance & board/cutout edge margin on power/HV tracks
    # ------------------------------------------------------------------
    power_net_names = {
        str(p["net"]) for p in (summary.get("power_nets") or []) if p.get("net")
    }
    hv_net_names = set(volt_map.keys()) if volt_map else set()
    audit_nets = power_net_names | hv_net_names

    all_tracks = board_data.get("tracks") or []
    if audit_nets:
        target_tracks = [t for t in all_tracks if str(t.get("net") or "") in audit_nets]
    else:
        target_tracks = sorted(all_tracks, key=lambda t: float(t.get("width_mm", 0.0)), reverse=True)[:250]

    board_info = board_data.get("board") or {}
    edge_rings: list[tuple[str, list[list[float]]]] = []
    if len(board_info.get("outline_mm") or []) >= 3:
        edge_rings.append(("板边外框", board_info["outline_mm"]))
    for c_idx, cutout in enumerate(board_info.get("cutouts_mm") or []):
        if len(cutout) >= 3:
            edge_rings.append((f"板内开孔#{c_idx + 1}", cutout))

    # Index obstacles by layer for fast lookup
    tracks_by_layer: dict[int, list[tuple[dict[str, Any], tuple[float, float, float, float]]]] = {}
    for t in all_tracks:
        pts = t.get("points_mm") or []
        if len(pts) < 2:
            continue
        lid = int(t.get("layer_id", -1))
        hw = 0.5 * float(t.get("width_mm", 0.0))
        tracks_by_layer.setdefault(lid, []).append((t, _bbox_of_points(pts, pad=hw)))

    pads_by_layer: dict[int, list[tuple[dict[str, Any], tuple[float, float, float, float]]]] = {}
    for p in board_data.get("pads") or []:
        poly = p.get("polygon_mm") or []
        if len(poly) >= 3:
            bb = _bbox_of_points(poly, pad=0.0)
        else:
            cx, cy = float(p["center_mm"][0]), float(p["center_mm"][1])
            pr = _pad_fallback_radius_mm(p)
            bb = (cx - pr, cy - pr, cx + pr, cy + pr)
        for lid in p.get("layers") or []:
            pads_by_layer.setdefault(int(lid), []).append((p, bb))

    pours_by_layer: dict[int, list[tuple[dict[str, Any], tuple[float, float, float, float]]]] = {}
    for pr in board_data.get("pours") or []:
        rings = pr.get("rings_mm") or []
        if not rings:
            continue
        lid = int(pr.get("layer_id", -1))
        all_pts = [pt for r in rings for pt in r]
        if not all_pts:
            continue
        sw = float(pr.get("stroke_width_mm", 0.0) or 0.0)
        pours_by_layer.setdefault(lid, []).append((pr, _bbox_of_points(all_pts, pad=0.5 * sw)))

    all_vias = board_data.get("vias") or []
    seen_clearance_pairs: set[tuple[str, str, int, str]] = set()
    max_req_margin_bound = max(min_clearance_mm, 5.0 if volt_map else min_clearance_mm)

    for trk in target_tracks:
        pts = trk.get("points_mm") or []
        if len(pts) < 2:
            continue
        tid = str(trk.get("id") or "")
        net_a = str(trk.get("net") or "")
        lid = int(trk.get("layer_id", -1))
        lname = layer_name_map.get(lid, f"Layer_{lid}")
        wa = float(trk.get("width_mm", 0.0))
        hwa = 0.5 * wa
        is_outer = lid in outer_layer_ids
        trk_bb = _bbox_of_points(pts, pad=hwa + max_req_margin_bound)

        # 3A. Board outline & internal cutout edge clearance
        if min_edge_margin_mm > 0.0 and edge_rings:
            best_edge_gap = math.inf
            best_edge_kind = ""
            best_edge_loc = [float(pts[0][0]), float(pts[0][1])]
            for ekind, ring in edge_rings:
                n = len(ring)
                for k in range(len(pts) - 1):
                    ax0, ay0 = float(pts[k][0]), float(pts[k][1])
                    ax1, ay1 = float(pts[k + 1][0]), float(pts[k + 1][1])
                    for i in range(n):
                        bx0, by0 = float(ring[i][0]), float(ring[i][1])
                        bx1, by1 = float(ring[(i + 1) % n][0]), float(ring[(i + 1) % n][1])
                        gap = _segment_to_segment_dist_mm(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1) - hwa
                        if gap < best_edge_gap:
                            best_edge_gap = gap
                            best_edge_kind = ekind
                            best_edge_loc = [round(0.5 * (ax0 + ax1), 2), round(0.5 * (ay0 + ay1), 2)]
            if best_edge_gap < min_edge_margin_mm - 1e-4:
                sev = "error" if best_edge_gap < 0.5 * min_edge_margin_mm else "warning"
                fix = f"将网络 {net_a} 走线 {tid} 向板内回缩，确保距{best_edge_kind}边缘 >= {min_edge_margin_mm:.2f} mm。"
                violations.append(
                    {
                        "category": "board_edge_clearance",
                        "severity": sev,
                        "rule": "板边 / 板内开孔安全边距",
                        "target": f"{net_a} ({tid})",
                        "net": net_a,
                        "track_id": tid,
                        "layer": lname,
                        "actual_value": round(best_edge_gap, 3),
                        "limit_value": round(float(min_edge_margin_mm), 3),
                        "unit": "mm",
                        "location_mm": best_edge_loc,
                        "message": (
                            f"走线 {tid}（{net_a}，{lname}）距{best_edge_kind}净距仅 {best_edge_gap:.3f} mm，"
                            f"小于要求 {min_edge_margin_mm:.2f} mm。"
                        ),
                        "fix": fix,
                    }
                )
                _add_rec(fix)

        # 3B. Same-layer foreign-net tracks
        cls_track = "B4" if is_outer else "B1"
        for ftrk, fbb in tracks_by_layer.get(lid, []):
            net_b = str(ftrk.get("net") or "")
            if not net_b or net_b == net_a:
                continue
            if _bboxes_disjoint(trk_bb, fbb):
                continue
            ftid = str(ftrk.get("id") or "")
            pair_key = (min(tid, ftid), max(tid, ftid), lid, "track")
            if pair_key in seen_clearance_pairs:
                continue
            dv = _pair_delta_voltage(net_a, net_b, volt_map)
            req_mm = ipc2221b_min_clearance_mm(dv, conductor_class=cls_track, base_clearance_mm=min_clearance_mm)
            hwb = 0.5 * float(ftrk.get("width_mm", 0.0))
            fpts = ftrk.get("points_mm") or []
            min_gap = math.inf
            loc = [float(pts[0][0]), float(pts[0][1])]
            for k in range(len(pts) - 1):
                ax0, ay0 = float(pts[k][0]), float(pts[k][1])
                ax1, ay1 = float(pts[k + 1][0]), float(pts[k + 1][1])
                for m in range(len(fpts) - 1):
                    bx0, by0 = float(fpts[m][0]), float(fpts[m][1])
                    bx1, by1 = float(fpts[m + 1][0]), float(fpts[m + 1][1])
                    g = _segment_to_segment_dist_mm(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1) - hwa - hwb
                    if g < min_gap:
                        min_gap = g
                        loc = [round(0.5 * (ax0 + ax1), 2), round(0.5 * (ay0 + ay1), 2)]
            if min_gap < req_mm - 1e-4:
                seen_clearance_pairs.add(pair_key)
                sev = "critical" if (min_gap <= 0.0 or dv >= 100.0) else "error"
                fix = (
                    f"拉大 {net_a} 与 {net_b} 在 {lname} 的走线净距至 >= {req_mm:.2f} mm"
                    + (f"（满足 IPC-2221B {cls_track} ΔV={dv:.0f} V 要求）" if dv > 0.0 else "")
                    + "。"
                )
                violations.append(
                    {
                        "category": "ipc2221b_clearance",
                        "severity": sev,
                        "rule": f"IPC-2221B ({cls_track}) 同层异网走线间隙",
                        "target": f"{net_a} ({tid}) vs {net_b} ({ftid})",
                        "net": net_a,
                        "foreign_net": net_b,
                        "foreign_kind": "track",
                        "layer": lname,
                        "delta_v": round(dv, 2),
                        "ipc_class": cls_track,
                        "actual_value": round(min_gap, 3),
                        "limit_value": round(req_mm, 3),
                        "unit": "mm",
                        "location_mm": loc,
                        "message": (
                            f"{lname} 走线 {tid}（{net_a}）与异网走线 {ftid}（{net_b}）净距 {min_gap:.3f} mm "
                            f"< 要求 {req_mm:.3f} mm（ΔV={dv:.1f} V，{cls_track}）。"
                        ),
                        "fix": fix,
                    }
                )
                _add_rec(fix)

        # 3C. Foreign-net vias spanning this layer (exposed metal on outer layers -> B2)
        cls_metal = "B2" if is_outer else "B1"
        for v_idx, via in enumerate(all_vias):
            net_b = str(via.get("net") or "")
            if not net_b or net_b == net_a:
                continue
            v_layers = via.get("layers") or []
            if v_layers and lid not in v_layers:
                continue
            vx, vy = float(via["center_mm"][0]), float(via["center_mm"][1])
            vr = 0.5 * float(via.get("via_diameter_mm", 0.6))
            if _bboxes_disjoint(trk_bb, (vx - vr, vy - vr, vx + vr, vy + vr)):
                continue
            dv = _pair_delta_voltage(net_a, net_b, volt_map)
            req_mm = ipc2221b_min_clearance_mm(dv, conductor_class=cls_metal, base_clearance_mm=min_clearance_mm)
            min_gap = math.inf
            for k in range(len(pts) - 1):
                g = _point_to_segment_dist_mm(
                    vx, vy, float(pts[k][0]), float(pts[k][1]), float(pts[k + 1][0]), float(pts[k + 1][1])
                ) - hwa - vr
                if g < min_gap:
                    min_gap = g
            if min_gap < req_mm - 1e-4:
                vid = str(via.get("id") or f"via_{v_idx}")
                sev = "critical" if (min_gap <= 0.0 or dv >= 100.0) else "error"
                fix = f"移动异网过孔 {vid}（{net_b}）或避让走线 {tid}（{net_a}），确保净距 >= {req_mm:.2f} mm。"
                violations.append(
                    {
                        "category": "ipc2221b_clearance",
                        "severity": sev,
                        "rule": f"IPC-2221B ({cls_metal}) 走线-异网过孔间隙",
                        "target": f"{net_a} ({tid}) vs {net_b} ({vid})",
                        "net": net_a,
                        "foreign_net": net_b,
                        "foreign_kind": "via",
                        "layer": lname,
                        "delta_v": round(dv, 2),
                        "ipc_class": cls_metal,
                        "actual_value": round(min_gap, 3),
                        "limit_value": round(req_mm, 3),
                        "unit": "mm",
                        "location_mm": [round(vx, 2), round(vy, 2)],
                        "message": (
                            f"{lname} 走线 {tid}（{net_a}）距异网过孔 {vid}（{net_b}）仅 {min_gap:.3f} mm "
                            f"< 要求 {req_mm:.3f} mm（ΔV={dv:.1f} V，{cls_metal}）。"
                        ),
                        "fix": fix,
                    }
                )
                _add_rec(fix)

        # 3D. Same-layer foreign-net pads (exposed metal on outer layers -> B2)
        for p_idx, (pad, pbb) in enumerate(pads_by_layer.get(lid, [])):
            net_b = str(pad.get("net") or "")
            if not net_b or net_b == net_a:
                continue
            if _bboxes_disjoint(trk_bb, pbb):
                continue
            dv = _pair_delta_voltage(net_a, net_b, volt_map)
            req_mm = ipc2221b_min_clearance_mm(dv, conductor_class=cls_metal, base_clearance_mm=min_clearance_mm)
            poly = pad.get("polygon_mm") or []
            cx, cy = float(pad["center_mm"][0]), float(pad["center_mm"][1])
            min_gap = math.inf
            for k in range(len(pts) - 1):
                ax0, ay0 = float(pts[k][0]), float(pts[k][1])
                ax1, ay1 = float(pts[k + 1][0]), float(pts[k + 1][1])
                if len(poly) >= 3:
                    seg_len = math.hypot(ax1 - ax0, ay1 - ay0)
                    n_st = max(2, int(math.ceil(seg_len / 0.15)))
                    for s in range(n_st + 1):
                        frac = s / n_st
                        sx = ax0 + frac * (ax1 - ax0)
                        sy = ay0 + frac * (ay1 - ay0)
                        g = _min_dist_to_polygon_rings_mm(sx, sy, [poly], is_fill=True) - hwa
                        if g < min_gap:
                            min_gap = g
                else:
                    pr = _pad_fallback_radius_mm(pad)
                    g = _point_to_segment_dist_mm(cx, cy, ax0, ay0, ax1, ay1) - hwa - pr
                    if g < min_gap:
                        min_gap = g
            if min_gap < req_mm - 1e-4:
                pid = str(pad.get("id") or f"pad_{p_idx}")
                sev = "critical" if (min_gap <= 0.0 or dv >= 100.0) else "error"
                fix = f"调整走线 {tid}（{net_a}）绕避异网焊盘 {pid}（{net_b}），确保间隙 >= {req_mm:.2f} mm。"
                violations.append(
                    {
                        "category": "ipc2221b_clearance",
                        "severity": sev,
                        "rule": f"IPC-2221B ({cls_metal}) 走线-异网焊盘间隙",
                        "target": f"{net_a} ({tid}) vs {net_b} ({pid})",
                        "net": net_a,
                        "foreign_net": net_b,
                        "foreign_kind": "pad",
                        "layer": lname,
                        "delta_v": round(dv, 2),
                        "ipc_class": cls_metal,
                        "actual_value": round(min_gap, 3),
                        "limit_value": round(req_mm, 3),
                        "unit": "mm",
                        "location_mm": [round(cx, 2), round(cy, 2)],
                        "message": (
                            f"{lname} 走线 {tid}（{net_a}）距异网焊盘 {pid}（{net_b}）仅 {min_gap:.3f} mm "
                            f"< 要求 {req_mm:.3f} mm（ΔV={dv:.1f} V，{cls_metal}）。"
                        ),
                        "fix": fix,
                    }
                )
                _add_rec(fix)

        # 3E. Same-layer foreign-net pours
        for pr_idx, (pour, prbb) in enumerate(pours_by_layer.get(lid, [])):
            net_b = str(pour.get("net") or "")
            if not net_b or net_b == net_a:
                continue
            if _bboxes_disjoint(trk_bb, prbb):
                continue
            dv = _pair_delta_voltage(net_a, net_b, volt_map)
            req_mm = ipc2221b_min_clearance_mm(dv, conductor_class=cls_track, base_clearance_mm=min_clearance_mm)
            rings = pour.get("rings_mm") or []
            is_fill = bool(pour.get("fill", True))
            sw_mm = float(pour.get("stroke_width_mm", 0.0) or 0.0)
            stroke_hw = 0.5 * sw_mm if sw_mm > 0.0 else (0.075 if not is_fill else 0.0)
            min_gap = math.inf
            loc = [float(pts[0][0]), float(pts[0][1])]
            for k in range(len(pts) - 1):
                ax0, ay0 = float(pts[k][0]), float(pts[k][1])
                ax1, ay1 = float(pts[k + 1][0]), float(pts[k + 1][1])
                seg_len = math.hypot(ax1 - ax0, ay1 - ay0)
                n_st = max(2, int(math.ceil(seg_len / 0.25)))
                for s in range(n_st + 1):
                    frac = s / n_st
                    sx = ax0 + frac * (ax1 - ax0)
                    sy = ay0 + frac * (ay1 - ay0)
                    g = _min_dist_to_polygon_rings_mm(sx, sy, rings, is_fill=is_fill, stroke_half_w=stroke_hw) - hwa
                    if g < min_gap:
                        min_gap = g
                        loc = [round(sx, 2), round(sy, 2)]
            if min_gap < req_mm - 1e-4:
                prid = str(pour.get("id") or f"pour_{pr_idx}")
                sev = "critical" if (min_gap <= 0.0 or dv >= 100.0) else "error"
                fix = f"提高 {lname} 异网铺铜 {prid}（{net_b}）对 {net_a} 的避让间距规则至 >= {req_mm:.2f} mm 并重新灌铜。"
                violations.append(
                    {
                        "category": "ipc2221b_clearance",
                        "severity": sev,
                        "rule": f"IPC-2221B ({cls_track}) 走线-异网铺铜间隙",
                        "target": f"{net_a} ({tid}) vs {net_b} ({prid})",
                        "net": net_a,
                        "foreign_net": net_b,
                        "foreign_kind": "pour",
                        "layer": lname,
                        "delta_v": round(dv, 2),
                        "ipc_class": cls_track,
                        "actual_value": round(min_gap, 3),
                        "limit_value": round(req_mm, 3),
                        "unit": "mm",
                        "location_mm": loc,
                        "message": (
                            f"{lname} 走线 {tid}（{net_a}）距异网铺铜 {prid}（{net_b}）仅 {min_gap:.3f} mm "
                            f"< 要求 {req_mm:.3f} mm（ΔV={dv:.1f} V，{cls_track}）。"
                        ),
                        "fix": fix,
                    }
                )
                _add_rec(fix)

    # ------------------------------------------------------------------
    # 4. Via / PTH minimum annular ring & pairwise drill hole-wall spacing
    # ------------------------------------------------------------------
    drills: list[dict[str, Any]] = []
    for v_idx, via in enumerate(all_vias):
        vid = str(via.get("id") or f"via_{v_idx}")
        hd = float(via.get("hole_diameter_mm", 0.30))
        vd = float(via.get("via_diameter_mm", 0.60))
        ring_w = 0.5 * (vd - hd)
        vx, vy = float(via["center_mm"][0]), float(via["center_mm"][1])
        if ring_w < min_annular_ring_mm - 1e-4:
            sev = "critical" if ring_w <= 0.0 else "error"
            fix = f"增大过孔 {vid} 焊盘外径（当前 {vd:.2f} mm / 孔径 {hd:.2f} mm），保证最小环宽 >= {min_annular_ring_mm:.3f} mm。"
            violations.append(
                {
                    "category": "drill_dfm",
                    "severity": sev,
                    "rule": "过孔最小焊环宽度 (Annular Ring)",
                    "target": vid,
                    "net": via.get("net"),
                    "actual_value": round(ring_w, 4),
                    "limit_value": round(float(min_annular_ring_mm), 4),
                    "unit": "mm",
                    "location_mm": [round(vx, 2), round(vy, 2)],
                    "message": f"过孔 {vid} 环宽仅 {ring_w:.3f} mm < 最小工艺要求 {min_annular_ring_mm:.3f} mm。",
                    "fix": fix,
                }
            )
            _add_rec(fix)
        if hd > 0.0:
            drills.append(
                {
                    "id": vid,
                    "kind": "via",
                    "net": str(via.get("net") or ""),
                    "capsule": (vx, vy, vx, vy, 0.5 * hd),
                }
            )

    for p_idx, pad in enumerate(board_data.get("pads") or []):
        ph = float(pad.get("plated_hole_mm") or 0.0)
        if ph <= 0.0 and float(pad.get("hole_width_mm") or 0.0) <= 0.0 and float(pad.get("hole_height_mm") or 0.0) <= 0.0:
            continue
        pid = str(pad.get("id") or f"pth_{p_idx}")
        x0, y0, x1, y1, hr = hole_capsule_mm(pad)
        if hr <= 0.0:
            continue
        span = _pad_min_span_mm(pad)
        if span is not None:
            ring_w = 0.5 * (span - 2.0 * hr)
            if ring_w < min_annular_ring_mm - 1e-4:
                sev = "critical" if ring_w <= 0.0 else "error"
                fix = f"增大 PTH 焊盘 {pid} 外径尺寸，保证孔周最小环宽 >= {min_annular_ring_mm:.3f} mm。"
                violations.append(
                    {
                        "category": "drill_dfm",
                        "severity": sev,
                        "rule": "PTH 焊盘最小焊环宽度 (Annular Ring)",
                        "target": pid,
                        "net": pad.get("net"),
                        "actual_value": round(ring_w, 4),
                        "limit_value": round(float(min_annular_ring_mm), 4),
                        "unit": "mm",
                        "location_mm": [round(0.5 * (x0 + x1), 2), round(0.5 * (y0 + y1), 2)],
                        "message": f"PTH 焊盘 {pid} 最小环宽仅 {ring_w:.3f} mm < {min_annular_ring_mm:.3f} mm。",
                        "fix": fix,
                    }
                )
                _add_rec(fix)
        drills.append(
            {
                "id": pid,
                "kind": "pth_pad",
                "net": str(pad.get("net") or ""),
                "capsule": (x0, y0, x1, y1, hr),
            }
        )

    for h_idx, hole in enumerate(board_data.get("npth_holes") or []):
        x0, y0, x1, y1, hr = hole_capsule_mm(hole)
        if hr > 0.0:
            drills.append(
                {
                    "id": str(hole.get("id") or f"npth_{h_idx}"),
                    "kind": "npth",
                    "net": "",
                    "capsule": (x0, y0, x1, y1, hr),
                }
            )

    # Sweep-line along min-x to check pairwise hole-wall-to-hole-wall spacing efficiently
    if min_hole_wall_spacing_mm > 0.0 and len(drills) >= 2:
        drills_sorted = sorted(drills, key=lambda d: min(d["capsule"][0], d["capsule"][2]) - d["capsule"][4])
        n_d = len(drills_sorted)
        for i in range(n_d):
            di = drills_sorted[i]
            ax0, ay0, ax1, ay1, hra = di["capsule"]
            max_xi = max(ax0, ax1) + hra + min_hole_wall_spacing_mm
            for j in range(i + 1, n_d):
                dj = drills_sorted[j]
                bx0, by0, bx1, by1, hrb = dj["capsule"]
                if min(bx0, bx1) - hrb > max_xi:
                    break
                if max(ay0, ay1) + hra + min_hole_wall_spacing_mm < min(by0, by1) - hrb:
                    continue
                if max(by0, by1) + hrb + min_hole_wall_spacing_mm < min(ay0, ay1) - hra:
                    continue
                wall_gap = _segment_to_segment_dist_mm(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1) - hra - hrb
                if wall_gap < min_hole_wall_spacing_mm - 1e-4:
                    same_net = bool(di["net"] and di["net"] == dj["net"])
                    sev = "critical" if wall_gap <= 0.0 else ("warning" if same_net else "error")
                    fix = (
                        f"拉大钻孔 {di['id']} 与 {dj['id']} 中心距，确保孔壁净距 >= {min_hole_wall_spacing_mm:.2f} mm 防破孔/断钻。"
                    )
                    violations.append(
                        {
                            "category": "drill_dfm",
                            "severity": sev,
                            "rule": "钻孔孔壁最小间距 (Hole-to-Hole Wall)",
                            "target": f"{di['id']} vs {dj['id']}",
                            "net": di["net"],
                            "foreign_net": dj["net"],
                            "actual_value": round(wall_gap, 3),
                            "limit_value": round(float(min_hole_wall_spacing_mm), 3),
                            "unit": "mm",
                            "location_mm": [
                                round(0.25 * (ax0 + ax1 + bx0 + bx1), 2),
                                round(0.25 * (ay0 + ay1 + by0 + by1), 2),
                            ],
                            "message": (
                                f"钻孔 {di['id']}（{di['kind']}）与 {dj['id']}（{dj['kind']}）孔壁净距仅 "
                                f"{wall_gap:.3f} mm < 要求 {min_hole_wall_spacing_mm:.2f} mm。"
                            ),
                            "fix": fix,
                        }
                    )
                    _add_rec(fix)

    violations.sort(key=lambda v: (_SEVERITY_RANK.get(v["severity"], 9), v["category"], str(v.get("target", ""))))

    by_sev = {"critical": 0, "error": 0, "warning": 0}
    by_cat = {
        "thermal_overtemp": 0,
        "ipc2152_overcurrent": 0,
        "ipc2221b_clearance": 0,
        "board_edge_clearance": 0,
        "drill_dfm": 0,
    }
    penalty = 0
    for v in violations:
        s_key = v["severity"]
        by_sev[s_key] = by_sev.get(s_key, 0) + 1
        c_key = v["category"]
        by_cat[c_key] = by_cat.get(c_key, 0) + 1
        penalty += _SEVERITY_PENALTY.get(s_key, 4)

    score_100 = max(0, 100 - penalty)
    passed = by_sev["critical"] == 0 and by_sev["error"] == 0
    if passed and by_sev["warning"] == 0:
        summary_msg = f"电气-热 DFM 审计通过（满分 {score_100}/100，未检出超温、载流或间距违例）。"
    elif passed:
        summary_msg = f"电气-热 DFM 基本通过（{score_100}/100，含 {by_sev['warning']} 项工艺告警，建议核查）。"
    else:
        summary_msg = (
            f"电气-热 DFM 审计未通过（{score_100}/100：严重 {by_sev['critical']} / "
            f"错误 {by_sev['error']} / 告警 {by_sev['warning']}，共 {len(violations)} 项违例）。"
        )

    return {
        "schema_version": "1.0.0",
        "standards": ["IPC-2152", "IPC-2221B Table 6-1"],
        "pass": passed,
        "score_100": score_100,
        "thresholds": {
            "max_temp_c": round(float(max_temp_c), 2),
            "min_clearance_mm": round(float(min_clearance_mm), 3),
            "min_edge_margin_mm": round(float(min_edge_margin_mm), 3),
            "min_annular_ring_mm": round(float(min_annular_ring_mm), 4),
            "min_hole_wall_spacing_mm": round(float(min_hole_wall_spacing_mm), 3),
            "net_voltages_configured": bool(volt_map),
        },
        "violation_counts": {
            "total": len(violations),
            "critical": by_sev["critical"],
            "error": by_sev["error"],
            "warning": by_sev["warning"],
            "by_category": by_cat,
        },
        "violations": violations,
        "recommendations": rec_set,
        "summary_message": summary_msg,
    }
