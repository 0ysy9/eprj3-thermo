"""Offline EasyEDA Pro V3 (.eprj3 / .epcb2 / .epro2) parser and 2.5D grid rasterizer.

Outputs the decoupled `board_physics.json` contract (zero hardcoded paths/hostnames).
Provides:
  - Eventual-consistency V3 log-document reconstruction (max ticket per (type, id)).
  - Physical stackup extraction via LAYER + LAYER_PHYS sorted by zIndex.
  - Footprint pad world transforms (verified bottom-layer local-Y mirror + CCW rotation)
    plus fallback handling for footprint-less components (e.g. standalone test points).
  - Live POUR + matched POURED (filtering orphan POUREDs, 10-mil pixel scaling,
    both filled polygons and strokeWidth > 0 thermal spokes/hatches), FILL, TEARDROP,
    REGION (prohibit keepouts), and VIA (including blind/buried rule start/end layers).
  - Single-net independent rasterization with supercover 4-connectivity guarantee
    and dedicated foreign-net obstacle rasterization across all copper layers.
"""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MIL_TO_MM = 0.0254
MM_TO_MIL = 1.0 / MIL_TO_MM
COPPER_LAYER_TYPES = {"TOP", "BOTTOM", "SIGNAL", "PLANE"}
CONTRACT_SCHEMA_VERSION = "1.0.0"


@dataclass
class BoardGrid:
    """2.5D structured finite-volume grid derived from board_physics.json."""

    grid_mm: float
    grid_m: float
    nx: int
    ny: int
    n_layers: int
    xs_mm: np.ndarray
    ys_mm: np.ndarray
    xs_m: np.ndarray
    ys_m: np.ndarray
    board_mask: np.ndarray  # (ny, nx) bool
    copper_mask: np.ndarray  # (n_layers, ny, nx) bool
    keepout_via_mask: np.ndarray  # (ny, nx) bool (prohibit via/all regions & NPTH holes)
    copper_layers: list[dict[str, Any]]
    layer_idx_map: dict[int, int]
    layer_cu_thick_m: list[float]
    diel_thick_m: list[float]
    layer_z_m: list[float]
    vias_grid: list[dict[str, Any]]
    pth_barrels_grid: list[dict[str, Any]]


def _parse_log_sections(text: str) -> list[dict[str, Any]]:
    """Parse V3 log-document lines into DOCHEAD sections with eventual consistency."""
    docs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        if "||" not in raw_line:
            continue
        outer_str, inner_str = raw_line.split("||", 1)
        inner_str = inner_str.rstrip("|")
        try:
            outer = json.loads(outer_str)
        except json.JSONDecodeError:
            continue
        rtype = outer.get("type")
        if rtype == "DOCHEAD":
            head = json.loads(inner_str) if inner_str and inner_str != '""' else {}
            cur = {"head": head, "records": {}}
            docs.append(cur)
            continue
        if cur is None:
            continue
        rid = outer.get("id")
        ticket = int(outer.get("ticket", 0) or 0)
        key = (rtype, rid)
        prev = cur["records"].get(key)
        if prev is None or ticket >= prev[0]:
            if inner_str in ("", '""'):
                cur["records"][key] = (ticket, None)
            else:
                try:
                    cur["records"][key] = (ticket, json.loads(inner_str))
                except json.JSONDecodeError:
                    pass
    return docs


def _load_v3_documents(input_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Load V3 DOCHEAD sections from .eprj3 dir/file, .epcb2 file, or .epro2 zip."""
    if input_path.is_dir():
        epcb_files = sorted(input_path.rglob("*.epcb2"))
        if not epcb_files:
            raise FileNotFoundError(f"No .epcb2 found in project directory: {input_path.name}")
        text = epcb_files[0].read_text(encoding="utf-8", errors="replace")
        return epcb_files[0].name, _parse_log_sections(text)

    suffix = input_path.suffix.lower()
    if suffix == ".eprj3":
        epcb_files = sorted(input_path.parent.rglob("*.epcb2"))
        if not epcb_files:
            raise FileNotFoundError(f"No .epcb2 found alongside {input_path.name}")
        text = epcb_files[0].read_text(encoding="utf-8", errors="replace")
        return input_path.name, _parse_log_sections(text)

    if suffix == ".epcb2":
        text = input_path.read_text(encoding="utf-8", errors="replace")
        return input_path.name, _parse_log_sections(text)

    if suffix == ".epro2":
        with zipfile.ZipFile(input_path, "r") as zf:
            epru_names = [n for n in zf.namelist() if n.lower().endswith(".epru")]
            epcb_names = [n for n in zf.namelist() if n.lower().endswith(".epcb2")]
            if epru_names:
                text = zf.read(epru_names[0]).decode("utf-8", errors="replace")
                return input_path.name, _parse_log_sections(text)
            if epcb_names:
                text = zf.read(epcb_names[0]).decode("utf-8", errors="replace")
                return input_path.name, _parse_log_sections(text)
        raise FileNotFoundError(f"No .epru or .epcb2 inside archive: {input_path.name}")

    raise ValueError(f"Unsupported input format: {input_path.suffix}")


def _sample_arc_points(
    x0: float, y0: float, x1: float, y1: float, angle_deg: float, max_seg_deg: float = 10.0
) -> list[tuple[float, float]]:
    """Sample a 2-point arc (EasyEDA DOT convention: CCW positive angle in degrees)."""
    if abs(angle_deg) < 1e-6 or abs(angle_deg) >= 360.0:
        return [(x1, y1)]
    dx, dy = x1 - x0, y1 - y0
    chord = math.hypot(dx, dy)
    if chord < 1e-9:
        return [(x1, y1)]
    theta = math.radians(angle_deg)
    sin_half = math.sin(abs(theta) / 2.0)
    if sin_half < 1e-9:
        return [(x1, y1)]
    radius = chord / (2.0 * sin_half)
    # Note: cos(|theta|/2) is already negative for major arcs (180 < |angle| < 360),
    # so sign * h naturally places the center on the correct side without an extra flip.
    h = radius * math.cos(abs(theta) / 2.0)
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    nx, ny = -dy / chord, dx / chord
    sign = 1.0 if angle_deg > 0 else -1.0
    cx = mx + sign * h * nx
    cy = my + sign * h * ny
    start_a = math.atan2(y0 - cy, x0 - cx)
    n_seg = max(2, int(math.ceil(abs(angle_deg) / max_seg_deg)))
    return [
        (cx + radius * math.cos(start_a + theta * (k / n_seg)), cy + radius * math.sin(start_a + theta * (k / n_seg)))
        for k in range(1, n_seg + 1)
    ]


def _decode_single_path(path: list[Any], scale_to_mm: float) -> list[tuple[float, float]]:
    """Decode EasyEDA TPcbSinglePolygon / TPcbPath into a list of (x_mm, y_mm) vertices."""
    if not path:
        return []
    first = path[0]
    if first == "R" and len(path) >= 5:
        x, y, w, h = float(path[1]), float(path[2]), float(path[3]), float(path[4])
        rot = float(path[5]) if len(path) > 5 and path[5] is not None else 0.0
        # Top-left (x, y) extending +w in X and -h in Y (PCB Y points upward)
        corners = [(x, y), (x + w, y), (x + w, y - h), (x, y - h)]
        if abs(rot) > 1e-6:
            cx, cy = x + 0.5 * w, y - 0.5 * h
            rad = math.radians(rot)
            ca, sa = math.cos(rad), math.sin(rad)
            corners = [
                (cx + (px - cx) * ca - (py - cy) * sa, cy + (px - cx) * sa + (py - cy) * ca)
                for px, py in corners
            ]
        return [(px * scale_to_mm, py * scale_to_mm) for px, py in corners]

    if first == "CIRCLE" and len(path) >= 4:
        cx, cy, r = float(path[1]), float(path[2]), float(path[3])
        n = 36
        return [
            (
                (cx + r * math.cos(2.0 * math.pi * k / n)) * scale_to_mm,
                (cy + r * math.sin(2.0 * math.pi * k / n)) * scale_to_mm,
            )
            for k in range(n)
        ]

    if not isinstance(first, (int, float)) or len(path) < 2:
        return []
    pts: list[tuple[float, float]] = [(float(path[0]), float(path[1]))]
    i = 2
    cmd = "L"
    while i < len(path):
        tok = path[i]
        if isinstance(tok, str):
            cmd = tok
            i += 1
            continue
        if cmd == "L":
            if i + 1 < len(path):
                pts.append((float(path[i]), float(path[i + 1])))
                i += 2
            else:
                break
        elif cmd in ("ARC", "CARC"):
            if i + 2 < len(path):
                ang = float(path[i])
                xe, ye = float(path[i + 1]), float(path[i + 2])
                x0, y0 = pts[-1]
                pts.extend(_sample_arc_points(x0, y0, xe, ye, ang))
                i += 3
            else:
                break
        else:
            i += 1
    return [(px * scale_to_mm, py * scale_to_mm) for px, py in pts]


def _parse_hole_spec_mm(
    hole: dict[str, Any] | None,
    pad_angle_deg: float = 0.0,
    rel_angle_deg: float = 0.0,
    is_bottom: bool = False,
) -> dict[str, Any] | None:
    """Parse EasyEDA pad hole (round or slotted) into normalized mm dimensions & world axis angle."""
    if not isinstance(hole, dict):
        return None
    w_raw = hole.get("width")
    h_raw = hole.get("height", hole.get("length", hole.get("slotLength")))
    w_mm = float(w_raw) * MIL_TO_MM if w_raw is not None else 0.0
    h_mm = float(h_raw) * MIL_TO_MM if h_raw is not None else w_mm
    if w_mm <= 0.0 and h_mm <= 0.0:
        return None
    if w_mm <= 0.0:
        w_mm = h_mm
    if h_mm <= 0.0:
        h_mm = w_mm
    minor_mm = min(w_mm, h_mm)
    major_mm = max(w_mm, h_mm)
    is_slot = (major_mm - minor_mm) > 1e-3 or str(hole.get("holeType", "")).upper() == "SLOT"
    # Equivalent circular diameter preserving barrel perimeter: P = pi*W + 2*(L-W) => d_eq = W + 2*(L-W)/pi
    eq_dia_mm = minor_mm + (2.0 * (major_mm - minor_mm) / math.pi) if is_slot else minor_mm
    local_ang = float(hole.get("angle", hole.get("rotation", 0.0)) or 0.0)
    if is_bottom:
        local_ang = -local_ang
    hole_angle = pad_angle_deg + rel_angle_deg + local_ang
    return {
        "width_mm": round(w_mm, 5),
        "height_mm": round(h_mm, 5),
        "minor_mm": round(minor_mm, 5),
        "major_mm": round(major_mm, 5),
        "eq_barrel_dia_mm": round(eq_dia_mm, 5),
        "angle_deg": round(hole_angle, 3),
        "is_slot": is_slot,
    }


def hole_capsule_mm(hole: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Return capsule endpoints (x0, y0, x1, y1) and radius (mm) for a round or slotted hole."""
    cx, cy = float(hole["center_mm"][0]), float(hole["center_mm"][1])
    w_mm = float(hole.get("width_mm") or hole.get("hole_width_mm") or 0.0)
    h_mm = float(hole.get("height_mm") or hole.get("hole_height_mm") or 0.0)
    if w_mm <= 0.0 and h_mm <= 0.0:
        d = float(hole.get("diameter_mm") or hole.get("plated_hole_mm") or 0.0)
        return cx, cy, cx, cy, 0.5 * d
    if w_mm <= 0.0:
        w_mm = h_mm
    if h_mm <= 0.0:
        h_mm = w_mm
    minor_mm = min(w_mm, h_mm)
    major_mm = max(w_mm, h_mm)
    r = 0.5 * minor_mm
    half_span = 0.5 * max(0.0, major_mm - minor_mm)
    if half_span <= 1e-4:
        return cx, cy, cx, cy, r
    base_ang = float(hole.get("angle_deg", hole.get("hole_angle_deg", 0.0)) or 0.0)
    axis_ang = base_ang + (90.0 if h_mm > w_mm else 0.0)
    rad = math.radians(axis_ang)
    dx = half_span * math.cos(rad)
    dy = half_span * math.sin(rad)
    return cx - dx, cy - dy, cx + dx, cy + dy, r


def _pad_polygon_mm(
    cx_mm: float, cy_mm: float, pad_def: dict[str, Any], angle_deg: float
) -> list[tuple[float, float]]:
    """Convert EasyEDA pad definition into world-space polygon vertices in mm."""
    ptype = (pad_def or {}).get("padType", "ELLIPSE")
    w = float((pad_def or {}).get("width", 20.0)) * MIL_TO_MM
    h = float((pad_def or {}).get("height", w / MIL_TO_MM)) * MIL_TO_MM
    rx, ry = 0.5 * w, 0.5 * h
    if ptype == "RECT":
        local = [(-rx, -ry), (rx, -ry), (rx, ry), (-rx, ry)]
    elif ptype == "OVAL":
        local = []
        if rx >= ry:
            r = ry
            dx = rx - r
            for k in range(9):
                a = -math.pi / 2 + math.pi * k / 8
                local.append((dx + r * math.cos(a), r * math.sin(a)))
            for k in range(9):
                a = math.pi / 2 + math.pi * k / 8
                local.append((-dx + r * math.cos(a), r * math.sin(a)))
        else:
            r = rx
            dy = ry - r
            for k in range(9):
                a = math.pi * k / 8
                local.append((r * math.cos(a), dy + r * math.sin(a)))
            for k in range(9):
                a = math.pi + math.pi * k / 8
                local.append((r * math.cos(a), -dy + r * math.sin(a)))
    elif ptype == "POLYGON" and pad_def.get("path"):
        pts = _decode_single_path(pad_def["path"], MIL_TO_MM)
        local = pts if len(pts) >= 3 else [(-rx, -ry), (rx, -ry), (rx, ry), (-rx, ry)]
    else:
        n = 16
        local = [
            (rx * math.cos(2 * math.pi * k / n), ry * math.sin(2 * math.pi * k / n))
            for k in range(n)
        ]

    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return [(cx_mm + x * ca - y * sa, cy_mm + x * sa + y * ca) for x, y in local]


def _extract_blind_via_spans(
    live_rules: dict[str, Any], copper_layer_ids: list[int]
) -> dict[str, list[int]]:
    """Extract blind/buried via ruleName -> spanned copper layer_id list from RULE records."""
    spans: dict[str, list[int]] = {}
    idx_of = {lid: i for i, lid in enumerate(copper_layer_ids)}
    for rid, rv in live_rules.items():
        try:
            key_arr = json.loads(rid)
        except Exception:
            continue
        if not (isinstance(key_arr, list) and len(key_arr) >= 3):
            continue
        rule_type, rule_name = str(key_arr[1]), str(key_arr[2])
        if "VIA" not in rule_type.upper() and "BLIND" not in rule_type.upper():
            continue
        ctx = rv.get("ruleContext") or {}
        start_l = ctx.get("startLayer") or ctx.get("startLayerId")
        end_l = ctx.get("endLayer") or ctx.get("endLayerId")
        if start_l in idx_of and end_l in idx_of:
            i0, i1 = sorted((idx_of[start_l], idx_of[end_l]))
            spans[rule_name] = copper_layer_ids[i0 : i1 + 1]
    return spans


def _sample_full_circle_mm(cx_mm: float, cy_mm: float, r_mm: float, n_seg: int = 36) -> list[tuple[float, float]]:
    """Sample a closed circular outline polygon in mm."""
    return [
        (
            cx_mm + r_mm * math.cos(2.0 * math.pi * k / n_seg),
            cy_mm + r_mm * math.sin(2.0 * math.pi * k / n_seg),
        )
        for k in range(n_seg)
    ]


def _stitch_outline_segments(
    live: dict[str, dict[str, Any]], tol_mm: float = 0.05
) -> list[list[tuple[float, float]]]:
    """Fallback board-outline reconstruction from layer-11 CIRCLE, full-circle ARC, and stitched LINE/ARC segments."""
    loops: list[list[tuple[float, float]]] = []
    segs: list[list[tuple[float, float]]] = []

    # 1. Direct layer-11 CIRCLE primitives
    for v in live.get("CIRCLE", {}).values():
        if int(v.get("layerId", -1)) != 11:
            continue
        cx = v.get("centerX", v.get("cx"))
        cy = v.get("centerY", v.get("cy"))
        r = v.get("radius", v.get("r"))
        if r is None and v.get("diameter") is not None:
            r = 0.5 * float(v["diameter"])
        if cx is not None and cy is not None and r is not None and float(r) > 1e-6:
            loops.append(_sample_full_circle_mm(float(cx) * MIL_TO_MM, float(cy) * MIL_TO_MM, float(r) * MIL_TO_MM))

    # 2. Layer-11 LINE primitives
    for v in live.get("LINE", {}).values():
        if int(v.get("layerId", -1)) != 11:
            continue
        p0 = (float(v["startX"]) * MIL_TO_MM, float(v["startY"]) * MIL_TO_MM)
        p1 = (float(v["endX"]) * MIL_TO_MM, float(v["endY"]) * MIL_TO_MM)
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-6:
            segs.append([p0, p1])

    # 3. Layer-11 ARC primitives (including 360-degree full-circle ARCs with center/radius)
    for v in live.get("ARC", {}).values():
        if int(v.get("layerId", -1)) != 11:
            continue
        ang = float(v.get("angle", 0.0))
        if abs(ang) >= 359.9:
            cx = v.get("centerX", v.get("cx"))
            cy = v.get("centerY", v.get("cy"))
            r = v.get("radius", v.get("r"))
            if cx is not None and cy is not None:
                cx_f, cy_f = float(cx), float(cy)
                if r is None and v.get("startX") is not None and v.get("startY") is not None:
                    r = math.hypot(float(v["startX"]) - cx_f, float(v["startY"]) - cy_f)
                if r is not None and float(r) > 1e-6:
                    loops.append(_sample_full_circle_mm(cx_f * MIL_TO_MM, cy_f * MIL_TO_MM, float(r) * MIL_TO_MM))
            continue
        x0, y0 = float(v["startX"]), float(v["startY"])
        x1, y1 = float(v["endX"]), float(v["endY"])
        pts = [(x0 * MIL_TO_MM, y0 * MIL_TO_MM)] + [
            (px * MIL_TO_MM, py * MIL_TO_MM)
            for px, py in _sample_arc_points(x0, y0, x1, y1, ang, max_seg_deg=10.0)
        ]
        if len(pts) >= 2:
            segs.append(pts)

    if not segs:
        return loops

    used = [False] * len(segs)

    for start_idx in range(len(segs)):
        if used[start_idx]:
            continue
        used[start_idx] = True
        chain = list(segs[start_idx])
        while True:
            tail = chain[-1]
            # Check if chain has closed back onto start
            if len(chain) >= 4 and math.hypot(tail[0] - chain[0][0], tail[1] - chain[0][1]) <= tol_mm:
                chain.pop()  # remove duplicated closing endpoint
                loops.append(chain)
                break
            best_i = -1
            best_rev = False
            best_d = tol_mm
            for i, s in enumerate(segs):
                if used[i]:
                    continue
                d_head = math.hypot(tail[0] - s[0][0], tail[1] - s[0][1])
                if d_head <= best_d:
                    best_d = d_head
                    best_i = i
                    best_rev = False
                d_tail = math.hypot(tail[0] - s[-1][0], tail[1] - s[-1][1])
                if d_tail <= best_d:
                    best_d = d_tail
                    best_i = i
                    best_rev = True
            if best_i < 0:
                # Check if nearly closed within relaxed tolerance
                if len(chain) >= 3 and math.hypot(tail[0] - chain[0][0], tail[1] - chain[0][1]) <= 2.0 * tol_mm:
                    loops.append(chain)
                break
            used[best_i] = True
            nxt = list(reversed(segs[best_i])) if best_rev else list(segs[best_i])
            chain.extend(nxt[1:])
    return [lp for lp in loops if len(lp) >= 3]


def parse_board_physics(input_path: Path | str) -> dict[str, Any]:
    """Parse an EasyEDA Pro V3 project into the decoupled board_physics contract."""
    path = Path(input_path)
    source_name, docs = _load_v3_documents(path)

    footprints: dict[str, dict[str, Any]] = {}
    pcb_doc: dict[str, Any] | None = None
    for d in docs:
        dt = d["head"].get("docType")
        if dt == "FOOTPRINT":
            uuid = d["head"].get("uuid", "")
            if uuid:
                footprints[uuid] = d
                if "_" in uuid:
                    footprints[uuid.split("_")[-1]] = d
        elif dt == "PCB" and pcb_doc is None:
            pcb_doc = d

    if pcb_doc is None:
        raise ValueError(f"No PCB document found in {source_name}")

    live: dict[str, dict[str, Any]] = {}
    for (rtype, rid), (_tk, val) in pcb_doc["records"].items():
        if val is not None:
            live.setdefault(rtype, {})[rid] = val

    # 1. Physical stackup & copper layers (sorted by zIndex)
    layers_by_id: dict[int, dict[str, Any]] = {}
    for v in live.get("LAYER", {}).values():
        lid = v.get("layerId")
        if lid is not None:
            layers_by_id[int(lid)] = v

    stackup_raw: list[dict[str, Any]] = []
    for rid, v in live.get("LAYER_PHYS", {}).items():
        try:
            lid = int(json.loads(rid)[1])
        except Exception:
            continue
        linfo = layers_by_id.get(lid, {})
        ltype = linfo.get("layerType", "UNKNOWN")
        stackup_raw.append(
            {
                "layer_id": lid,
                "z_index": int(v.get("zIndex", 0) or 0),
                "layer_type": ltype,
                "name": linfo.get("layerName", f"Layer_{lid}"),
                "material": v.get("material") or "",
                "thickness_mm": round(float(v.get("thickness") or 0.0) * MIL_TO_MM, 5),
            }
        )
    stackup_raw.sort(key=lambda x: x["z_index"])
    copper_layers = [s for s in stackup_raw if s["layer_type"] in COPPER_LAYER_TYPES]
    if not copper_layers:
        copper_layers = [
            {
                "layer_id": lid,
                "z_index": lid,
                "layer_type": linfo.get("layerType", ""),
                "name": linfo.get("layerName", ""),
                "material": "1oz_default",
                "thickness_mm": 0.035,
            }
            for lid, linfo in sorted(layers_by_id.items())
            if linfo.get("layerType") in COPPER_LAYER_TYPES and linfo.get("use", True)
        ]
    copper_layer_ids = [c["layer_id"] for c in copper_layers]
    copper_layer_set = set(copper_layer_ids)

    # 2. Board outline & internal cutouts (POLY on layer 11 / BOARD_OUTLINE + stitched layer-11 LINE/ARC/CIRCLE)
    outline_polys: list[list[tuple[float, float]]] = []
    for v in live.get("POLY", {}).values():
        if v.get("polyType") == "BOARD_OUTLINE" or v.get("layerId") == 11:
            raw_path = v.get("path", [])
            if raw_path and isinstance(raw_path[0], list):
                for sub_ring in raw_path:
                    pts = _decode_single_path(sub_ring, MIL_TO_MM)
                    if len(pts) >= 3:
                        outline_polys.append(pts)
            else:
                pts = _decode_single_path(raw_path, MIL_TO_MM)
                if len(pts) >= 3:
                    outline_polys.append(pts)
    stitched_polys = _stitch_outline_segments(live)
    if stitched_polys:
        outline_polys.extend(stitched_polys)
    if not outline_polys:
        raise ValueError("Board outline not found on layer 11 / BOARD_OUTLINE")

    def _poly_area(pts: list[tuple[float, float]]) -> float:
        a = 0.0
        for i in range(len(pts)):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % len(pts)]
            a += x0 * y1 - x1 * y0
        return abs(0.5 * a)

    def _point_in_poly_evenodd(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
        inside = False
        n = len(poly)
        for i in range(n):
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % n]
            if (y0 > py) != (y1 > py):
                x_int = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
                if px < x_int:
                    inside = not inside
        return inside

    outline_polys.sort(key=_poly_area, reverse=True)
    board_outline = outline_polys[0]
    main_area = _poly_area(board_outline)
    xs = [p[0] for p in board_outline]
    ys = [p[1] for p in board_outline]
    xmin_b, xmax_b = min(xs), max(xs)
    ymin_b, ymax_b = min(ys), max(ys)

    board_cutouts: list[list[tuple[float, float]]] = []
    seen_cutout_sigs: list[tuple[float, float, float]] = []
    for cand in outline_polys[1:]:
        area = _poly_area(cand)
        if area <= 1e-4 or area >= 0.99 * main_area:
            continue
        cx = sum(p[0] for p in cand) / len(cand)
        cy = sum(p[1] for p in cand) / len(cand)
        # Candidate must lie inside the outer board bounding box and inside board_outline
        if not (xmin_b - 1e-3 <= cx <= xmax_b + 1e-3 and ymin_b - 1e-3 <= cy <= ymax_b + 1e-3):
            continue
        inside_center = _point_in_poly_evenodd(cx, cy, board_outline)
        inside_verts = sum(1 for vx, vy in cand if _point_in_poly_evenodd(vx, vy, board_outline))
        if not (inside_center or inside_verts >= max(1, (len(cand) + 1) // 2)):
            continue
        # Deduplicate identical cutouts when both POLY and LINE/ARC represent the same hole
        if any(
            math.hypot(cx - sx, cy - sy) < 0.05 and abs(area - sa) <= 0.02 * max(area, sa)
            for sx, sy, sa in seen_cutout_sigs
        ):
            continue
        seen_cutout_sigs.append((cx, cy, area))
        board_cutouts.append(cand)

    bbox_mm = {
        "xmin": round(xmin_b, 4),
        "ymin": round(ymin_b, 4),
        "xmax": round(xmax_b, 4),
        "ymax": round(ymax_b, 4),
        "width": round(xmax_b - xmin_b, 4),
        "height": round(ymax_b - ymin_b, 4),
    }

    # 3. Tracks (LINE + ARC on copper layers)
    tracks: list[dict[str, Any]] = []
    for rid, v in live.get("LINE", {}).items():
        lid = int(v.get("layerId", -1))
        if lid not in copper_layer_set:
            continue
        tracks.append(
            {
                "id": rid,
                "kind": "LINE",
                "layer_id": lid,
                "net": v.get("netName", ""),
                "width_mm": round(float(v.get("width", 0.0)) * MIL_TO_MM, 5),
                "points_mm": [
                    [round(float(v["startX"]) * MIL_TO_MM, 5), round(float(v["startY"]) * MIL_TO_MM, 5)],
                    [round(float(v["endX"]) * MIL_TO_MM, 5), round(float(v["endY"]) * MIL_TO_MM, 5)],
                ],
            }
        )
    for rid, v in live.get("ARC", {}).items():
        lid = int(v.get("layerId", -1))
        if lid not in copper_layer_set:
            continue
        x0, y0 = float(v["startX"]), float(v["startY"])
        x1, y1 = float(v["endX"]), float(v["endY"])
        ang = float(v.get("angle", 0.0))
        pts = [(x0, y0)] + _sample_arc_points(x0, y0, x1, y1, ang, max_seg_deg=10.0)
        tracks.append(
            {
                "id": rid,
                "kind": "ARC",
                "layer_id": lid,
                "net": v.get("netName", ""),
                "width_mm": round(float(v.get("width", 0.0)) * MIL_TO_MM, 5),
                "points_mm": [[round(px * MIL_TO_MM, 5), round(py * MIL_TO_MM, 5)] for px, py in pts],
            }
        )

    # 4. Pads & Components (including fallback for footprint-less components such as TP1)
    pads: list[dict[str, Any]] = []
    components_out: list[dict[str, Any]] = []
    npth_holes: list[dict[str, Any]] = []
    fallback_components = 0

    for rid, v in live.get("PAD", {}).items():
        lid = int(v.get("layerId", 1))
        cx = float(v["centerX"]) * MIL_TO_MM
        cy = float(v["centerY"]) * MIL_TO_MM
        ang = float(v.get("padAngle", 0.0))
        rel_ang = float(v.get("relativeAngle", 0.0))
        plated = bool(v.get("plated", True))
        hspec = _parse_hole_spec_mm(v.get("hole"), pad_angle_deg=ang, rel_angle_deg=rel_ang)
        if hspec and not plated:
            npth_holes.append(
                {
                    "id": rid,
                    "center_mm": [round(cx, 5), round(cy, 5)],
                    "diameter_mm": hspec["major_mm"],
                    "width_mm": hspec["width_mm"],
                    "height_mm": hspec["height_mm"],
                    "angle_deg": hspec["angle_deg"],
                    "is_slot": hspec["is_slot"],
                }
            )
        layers = copper_layer_ids if lid == 12 else ([lid] if lid in copper_layer_set else [])
        if not layers:
            continue
        poly = _pad_polygon_mm(cx, cy, v.get("defaultPad", {}), ang)
        pad_entry: dict[str, Any] = {
            "id": rid,
            "component": None,
            "num": str(v.get("num", "")),
            "net": v.get("netName", ""),
            "layers": layers,
            "center_mm": [round(cx, 5), round(cy, 5)],
            "plated_hole_mm": hspec["eq_barrel_dia_mm"] if (hspec and plated) else 0.0,
            "polygon_mm": [[round(x, 5), round(y, 5)] for x, y in poly],
        }
        if hspec:
            pad_entry["hole_width_mm"] = hspec["width_mm"]
            pad_entry["hole_height_mm"] = hspec["height_mm"]
            pad_entry["hole_angle_deg"] = hspec["angle_deg"]
            pad_entry["hole_is_slot"] = hspec["is_slot"]
        pads.append(pad_entry)

    comp_attrs: dict[str, dict[str, str]] = {}
    for v in live.get("ATTR", {}).values():
        pid = v.get("parentId")
        if pid:
            comp_attrs.setdefault(pid, {})[v.get("key", "")] = str(v.get("value", ""))

    comp_pad_nets: dict[str, dict[str, tuple[str, str]]] = {}
    for rid, v in live.get("PAD_NET", {}).items():
        try:
            arr = json.loads(rid)
            cid, pnum, pad_local_id = arr[1], arr[2], arr[3]
            comp_pad_nets.setdefault(cid, {})[pad_local_id] = (str(pnum), str(v.get("padNet", "")))
        except Exception:
            continue

    for cid, cv in live.get("COMPONENT", {}).items():
        attrs = comp_attrs.get(cid, {})
        desig = attrs.get("Designator", cid[:8])
        clayer = int(cv.get("layerId", 1))
        cx0 = float(cv.get("x", 0.0))
        cy0 = float(cv.get("y", 0.0))
        cang = float(cv.get("angle", 0.0))
        fp_ref = attrs.get("Footprint", "")
        fp_doc = footprints.get(fp_ref)
        pad_net_map = comp_pad_nets.get(cid, {})

        comp_entry = {
            "id": cid,
            "designator": desig,
            "layer_id": clayer,
            "center_mm": [round(cx0 * MIL_TO_MM, 5), round(cy0 * MIL_TO_MM, 5)],
            "angle_deg": cang,
            "footprint_resolved": fp_doc is not None,
        }

        if fp_doc is None:
            fallback_components += 1
            # Fallback: create nominal pad(s) at component origin if PAD_NET maps any net to this component
            wx, wy = cx0 * MIL_TO_MM, cy0 * MIL_TO_MM
            fallback_layers = [clayer] if clayer in copper_layer_set else [copper_layer_ids[0]]
            for local_id, (pnum, pnet) in pad_net_map.items():
                poly = _pad_polygon_mm(wx, wy, {"padType": "ELLIPSE", "width": 30.0, "height": 30.0}, 0.0)
                pads.append(
                    {
                        "id": f"{cid}:{local_id}:fallback",
                        "component": desig,
                        "num": pnum,
                        "net": pnet,
                        "layers": fallback_layers,
                        "center_mm": [round(wx, 5), round(wy, 5)],
                        "plated_hole_mm": 0.0,
                        "polygon_mm": [[round(x, 5), round(y, 5)] for x, y in poly],
                        "fallback": True,
                    }
                )
            components_out.append(comp_entry)
            continue

        components_out.append(comp_entry)
        rad = math.radians(cang)
        ca, sa = math.cos(rad), math.sin(rad)
        is_bottom = clayer == 2
        for (rtype, pid), (_tk, pv) in fp_doc["records"].items():
            if rtype != "PAD" or pv is None:
                continue
            plid = int(pv.get("layerId", 1))
            if plid == 12:
                layers = copper_layer_ids
            elif is_bottom:
                mapped = 2 if plid == 1 else (1 if plid == 2 else plid)
                layers = [mapped] if mapped in copper_layer_set else []
            else:
                layers = [plid] if plid in copper_layer_set else []
            lx = float(pv.get("centerX", 0.0))
            ly = float(pv.get("centerY", 0.0))
            pang = float(pv.get("padAngle", 0.0))
            if is_bottom:
                ly = -ly
                pang = -pang
            wx = (cx0 + lx * ca - ly * sa) * MIL_TO_MM
            wy = (cy0 + lx * sa + ly * ca) * MIL_TO_MM
            pnum, pnet = pad_net_map.get(pid, (str(pv.get("num", "")), str(pv.get("netName", ""))))
            rel_ang = float(pv.get("relativeAngle", 0.0))
            if is_bottom:
                rel_ang = -rel_ang
            plated = bool(pv.get("plated", True))
            hspec = _parse_hole_spec_mm(
                pv.get("hole"),
                pad_angle_deg=cang + pang,
                rel_angle_deg=rel_ang,
                is_bottom=is_bottom,
            )
            if hspec and not plated:
                npth_holes.append(
                    {
                        "id": f"{cid}:{pid}",
                        "center_mm": [round(wx, 5), round(wy, 5)],
                        "diameter_mm": hspec["major_mm"],
                        "width_mm": hspec["width_mm"],
                        "height_mm": hspec["height_mm"],
                        "angle_deg": hspec["angle_deg"],
                        "is_slot": hspec["is_slot"],
                    }
                )
            if not layers:
                continue
            poly = _pad_polygon_mm(wx, wy, pv.get("defaultPad", {}), cang + pang)
            pad_entry = {
                "id": f"{cid}:{pid}",
                "component": desig,
                "num": pnum,
                "net": pnet,
                "layers": layers,
                "center_mm": [round(wx, 5), round(wy, 5)],
                "plated_hole_mm": hspec["eq_barrel_dia_mm"] if (hspec and plated) else 0.0,
                "polygon_mm": [[round(x, 5), round(y, 5)] for x, y in poly],
            }
            if hspec:
                pad_entry["hole_width_mm"] = hspec["width_mm"]
                pad_entry["hole_height_mm"] = hspec["height_mm"]
                pad_entry["hole_angle_deg"] = hspec["angle_deg"]
                pad_entry["hole_is_slot"] = hspec["is_slot"]
            pads.append(pad_entry)

    # 5. Pours (POUR + matched POURED with fill & stroke support), Copper FILL, TEARDROP, Keepout REGION
    pours: list[dict[str, Any]] = []
    live_pours = live.get("POUR", {})
    live_poured = live.get("POURED", {})
    poured_matched = 0
    poured_fallback = 0
    orphan_poured = 0
    poured_strokes = 0

    for pk in live_poured:
        try:
            parent_id = json.loads(pk)[1]
            if parent_id not in live_pours:
                orphan_poured += 1
        except Exception:
            pass

    for pid, pv in live_pours.items():
        lid = int(pv.get("layerId", -1))
        if lid not in copper_layer_set:
            continue
        net = pv.get("netName", "")
        pr = live_poured.get(json.dumps(["POURED", pid], separators=(",", ":"), allow_nan=False))
        if pr and pr.get("pourFill"):
            poured_matched += 1
            for pf in pr["pourFill"]:
                # POURED coordinates are stored in 10-mil (editor pixel) units
                rings = []
                for ring in pf.get("path", []):
                    pts = _decode_single_path(ring, scale_to_mm=10.0 * MIL_TO_MM)
                    if len(pts) >= 2:
                        rings.append([[round(x, 5), round(y, 5)] for x, y in pts])
                sw_mm = round(float(pf.get("strokeWidth", 0.0)) * MIL_TO_MM, 5)
                is_fill = bool(pf.get("fill", True))
                if not is_fill and sw_mm > 0:
                    poured_strokes += 1
                if rings:
                    pours.append(
                        {
                            "id": pid,
                            "source": "POURED",
                            "layer_id": lid,
                            "net": net,
                            "fill": is_fill,
                            "stroke_width_mm": sw_mm,
                            "rings_mm": rings,
                        }
                    )
        else:
            poured_fallback += 1
            rings = []
            for ring in pv.get("path", []):
                pts = _decode_single_path(ring, scale_to_mm=MIL_TO_MM)
                if len(pts) >= 3:
                    rings.append([[round(x, 5), round(y, 5)] for x, y in pts])
            if rings:
                pours.append(
                    {
                        "id": pid,
                        "source": "POUR_OUTLINE",
                        "layer_id": lid,
                        "net": net,
                        "fill": True,
                        "stroke_width_mm": 0.0,
                        "rings_mm": rings,
                    }
                )

    fills_count = 0
    for fid, fv in live.get("FILL", {}).items():
        lid = int(fv.get("layerId", -1))
        if lid not in copper_layer_set:
            continue
        rings = []
        for ring in fv.get("path", []):
            pts = _decode_single_path(ring, scale_to_mm=MIL_TO_MM)
            if len(pts) >= 3:
                rings.append([[round(x, 5), round(y, 5)] for x, y in pts])
        if rings:
            fills_count += 1
            pours.append(
                {
                    "id": fid,
                    "source": "FILL",
                    "layer_id": lid,
                    "net": fv.get("netName", ""),
                    "fill": True,
                    "stroke_width_mm": 0.0,
                    "rings_mm": rings,
                }
            )

    teardrops_count = 0
    for tid, tv in live.get("TEARDROP", {}).items():
        lid = int(tv.get("layerId", -1))
        if lid not in copper_layer_set:
            continue
        pts = _decode_single_path(tv.get("path", []), scale_to_mm=MIL_TO_MM)
        if len(pts) >= 3:
            teardrops_count += 1
            pours.append(
                {
                    "id": tid,
                    "source": "TEARDROP",
                    "layer_id": lid,
                    "net": tv.get("netName", ""),
                    "fill": True,
                    "stroke_width_mm": 0.0,
                    "rings_mm": [[[round(x, 5), round(y, 5)] for x, y in pts]],
                }
            )

    keepouts: list[dict[str, Any]] = []
    for rid, rv in live.get("REGION", {}).items():
        if rv.get("regionType") != "PROHIBIT":
            continue
        prohibit = [str(p).upper() for p in (rv.get("prohibitType") or [])]
        rings = []
        for ring in rv.get("path", []):
            pts = _decode_single_path(ring, scale_to_mm=MIL_TO_MM)
            if len(pts) >= 3:
                rings.append([[round(x, 5), round(y, 5)] for x, y in pts])
        if rings:
            keepouts.append(
                {
                    "id": rid,
                    "layer_id": int(rv.get("layerId", 12)),
                    "prohibit": prohibit,
                    "rings_mm": rings,
                }
            )

    # 6. Vias (supporting blind/buried rule start/end layer spans)
    blind_spans = _extract_blind_via_spans(live.get("RULE", {}), copper_layer_ids)
    vias: list[dict[str, Any]] = []
    for vid, vv in live.get("VIA", {}).items():
        rname = str(vv.get("ruleName", "") or "")
        vtype = str(vv.get("viaType", "NORMAL") or "NORMAL")
        v_layers = blind_spans.get(rname, copper_layer_ids) if vtype == "BLIND" else copper_layer_ids
        vias.append(
            {
                "id": vid,
                "net": vv.get("netName", ""),
                "via_type": vtype,
                "rule_name": rname,
                "center_mm": [
                    round(float(vv["centerX"]) * MIL_TO_MM, 5),
                    round(float(vv["centerY"]) * MIL_TO_MM, 5),
                ],
                "hole_diameter_mm": round(float(vv.get("holeDiameter", 12.0)) * MIL_TO_MM, 5),
                "via_diameter_mm": round(float(vv.get("viaDiameter", 24.0)) * MIL_TO_MM, 5),
                "layers": v_layers,
            }
        )

    nets = sorted(
        {
            n
            for n in (
                [t["net"] for t in tracks]
                + [p["net"] for p in pads]
                + [p["net"] for p in pours]
                + [v["net"] for v in vias]
            )
            if n
        }
    )

    return {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "source_name": source_name,
        "board": {
            "outline_mm": [[round(x, 5), round(y, 5)] for x, y in board_outline],
            "cutouts_mm": [[[round(x, 5), round(y, 5)] for x, y in c] for c in board_cutouts],
            "bbox_mm": bbox_mm,
        },
        "stackup": stackup_raw,
        "copper_layers": copper_layers,
        "nets": nets,
        "components": components_out,
        "tracks": tracks,
        "pads": pads,
        "pours": pours,
        "vias": vias,
        "keepouts": keepouts,
        "npth_holes": npth_holes,
        "parse_stats": {
            "copper_layer_count": len(copper_layers),
            "component_count": len(components_out),
            "fallback_components": fallback_components,
            "track_line_count": sum(1 for t in tracks if t["kind"] == "LINE"),
            "track_arc_count": sum(1 for t in tracks if t["kind"] == "ARC"),
            "pad_count": len(pads),
            "pour_live_count": len(live_pours),
            "poured_matched": poured_matched,
            "poured_fallback": poured_fallback,
            "poured_stroke_count": poured_strokes,
            "orphan_poured_ignored": orphan_poured,
            "copper_fill_count": fills_count,
            "teardrop_count": teardrops_count,
            "keepout_count": len(keepouts),
            "npth_hole_count": len(npth_holes),
            "board_cutout_count": len(board_cutouts),
            "via_count": len(vias),
            "net_count": len(nets),
        },
    }


def load_board_physics(input_path: Path | str) -> dict[str, Any]:
    """Load either a pre-parsed board_physics.json contract or parse a V3 project."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if path.is_file() and path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return parse_board_physics(path)


def rasterize_polygon_evenodd(
    rings_mm: list[list[list[float]]],
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """Fast vectorized scanline even-odd polygon rasterizer (pure NumPy)."""
    ny, nx = len(ys), len(xs)
    mask = np.zeros((ny, nx), dtype=bool)
    x0_grid = float(xs[0])
    dx = float(xs[1] - xs[0]) if nx > 1 else 1.0
    y0_grid = float(ys[0])
    dy = float(ys[1] - ys[0]) if ny > 1 else 1.0

    for ring in rings_mm:
        if len(ring) < 3:
            continue
        pts = np.asarray(ring, dtype=np.float64)
        p1 = pts
        p2 = np.roll(pts, -1, axis=0)
        y1, y2 = p1[:, 1], p2[:, 1]
        x1, x2 = p1[:, 0], p2[:, 0]
        ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
        iy_lo = max(0, int(math.floor((ymin - y0_grid) / dy)))
        iy_hi = min(ny - 1, int(math.ceil((ymax - y0_grid) / dy)))
        if iy_lo > iy_hi:
            continue
        non_horiz = np.abs(y2 - y1) > 1e-12
        if not np.any(non_horiz):
            continue
        y1, y2, x1, x2 = y1[non_horiz], y2[non_horiz], x1[non_horiz], x2[non_horiz]
        inv_dy = (x2 - x1) / (y2 - y1)
        lo_y = np.minimum(y1, y2)
        hi_y = np.maximum(y1, y2)

        for iy in range(iy_lo, iy_hi + 1):
            yc = float(ys[iy])
            cross = (lo_y <= yc) & (yc < hi_y)
            if not np.any(cross):
                continue
            x_int = np.sort(x1[cross] + (yc - y1[cross]) * inv_dy[cross])
            for k in range(0, len(x_int) - 1, 2):
                ix_a = max(0, int(math.ceil((x_int[k] - x0_grid) / dx)))
                ix_b = min(nx, int(math.floor((x_int[k + 1] - x0_grid) / dx)) + 1)
                if ix_a < ix_b:
                    mask[iy, ix_a:ix_b] ^= True
    return mask


def rasterize_segment_capsule(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    half_w: float,
    xs: np.ndarray,
    ys: np.ndarray,
    target_mask: np.ndarray,
    supercover: bool = False,
) -> None:
    """Rasterize a thick line segment (capsule) into target_mask.

    When supercover=True, enforces radius >= 0.72 * grid_step (> sqrt(2)/2) so
    thin diagonal traces remain strictly 4-connected on coarse grids.
    """
    nx, ny = len(xs), len(ys)
    dx = float(xs[1] - xs[0]) if nx > 1 else 1.0
    dy = float(ys[1] - ys[0]) if ny > 1 else 1.0
    min_r = (0.72 if supercover else 0.51) * min(dx, dy)
    r = max(half_w, min_r)
    ix_lo = max(0, int(math.floor((min(x0, x1) - r - float(xs[0])) / dx)))
    ix_hi = min(nx - 1, int(math.ceil((max(x0, x1) + r - float(xs[0])) / dx)))
    iy_lo = max(0, int(math.floor((min(y0, y1) - r - float(ys[0])) / dy)))
    iy_hi = min(ny - 1, int(math.ceil((max(y0, y1) + r - float(ys[0])) / dy)))
    if ix_lo > ix_hi or iy_lo > iy_hi:
        return

    gx = xs[ix_lo : ix_hi + 1][None, :]
    gy = ys[iy_lo : iy_hi + 1][:, None]
    vx, vy = x1 - x0, y1 - y0
    seg_len2 = vx * vx + vy * vy
    if seg_len2 < 1e-12:
        dist2 = (gx - x0) ** 2 + (gy - y0) ** 2
    else:
        t = np.clip(((gx - x0) * vx + (gy - y0) * vy) / seg_len2, 0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        dist2 = (gx - px) ** 2 + (gy - py) ** 2
    target_mask[iy_lo : iy_hi + 1, ix_lo : ix_hi + 1] |= dist2 <= r * r


def _rasterize_pour_item(
    pour: dict[str, Any],
    xs: np.ndarray,
    ys: np.ndarray,
    target_mask: np.ndarray,
    supercover: bool = False,
) -> None:
    """Rasterize a single POUR/POURED/FILL/TEARDROP item (both fill and strokeWidth > 0)."""
    if pour.get("fill", True):
        target_mask |= rasterize_polygon_evenodd(pour["rings_mm"], xs, ys)
    sw = float(pour.get("stroke_width_mm", 0.0) or 0.0)
    if sw > 0.0 or not pour.get("fill", True):
        hw = 0.5 * max(sw, 0.15)
        for ring in pour["rings_mm"]:
            n = len(ring)
            for k in range(n - 1):
                rasterize_segment_capsule(
                    ring[k][0], ring[k][1], ring[k + 1][0], ring[k + 1][1],
                    hw, xs, ys, target_mask, supercover=supercover,
                )
            if n >= 3 and math.hypot(ring[-1][0] - ring[0][0], ring[-1][1] - ring[0][1]) > 1e-9:
                rasterize_segment_capsule(
                    ring[-1][0], ring[-1][1], ring[0][0], ring[0][1],
                    hw, xs, ys, target_mask, supercover=supercover,
                )


def _extract_stackup_thicknesses(
    board_data: dict[str, Any],
    copper_oz_override: float | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Compute per-copper-layer thickness (m), dielectric gaps (m), and layer Z coordinates (m)."""
    copper_layers = board_data["copper_layers"]
    n_layers = len(copper_layers)
    if copper_oz_override is not None:
        cu_thick_m = [copper_oz_override * 0.035e-3 for _ in range(n_layers)]
    else:
        cu_thick_m = [
            (float(c["thickness_mm"]) if float(c.get("thickness_mm", 0.0)) > 0.005 else 0.035) * 1e-3
            for c in copper_layers
        ]

    diel_thick_m: list[float] = []
    stackup = board_data.get("stackup", [])
    for i in range(n_layers - 1):
        z0 = copper_layers[i]["z_index"]
        z1 = copper_layers[i + 1]["z_index"]
        d_mm = sum(
            float(s.get("thickness_mm", 0.0))
            for s in stackup
            if s.get("layer_type") == "SUBSTRATE" and z0 < s.get("z_index", 0) < z1
        )
        if d_mm <= 0.05:
            d_mm = 1.6 if n_layers == 2 else (1.6 / max(1, n_layers - 1))
        diel_thick_m.append(d_mm * 1e-3)

    layer_z_m = [0.0]
    for d in diel_thick_m:
        layer_z_m.append(layer_z_m[-1] - d)
    return cu_thick_m, diel_thick_m, layer_z_m


def build_board_grid(
    board_data: dict[str, Any],
    grid_mm: float = 0.5,
    copper_oz_override: float | None = None,
    extra_vias: list[dict[str, Any]] | None = None,
) -> BoardGrid:
    """Build the full 2.5D thermal/copper BoardGrid from board_physics contract."""
    bbox = board_data["board"]["bbox_mm"]
    nx = max(2, int(math.ceil(bbox["width"] / grid_mm)))
    ny = max(2, int(math.ceil(bbox["height"] / grid_mm)))
    xs_mm = bbox["xmin"] + (np.arange(nx) + 0.5) * grid_mm
    ys_mm = bbox["ymin"] + (np.arange(ny) + 0.5) * grid_mm
    xs_m = xs_mm * 1e-3
    ys_m = ys_mm * 1e-3

    board_rings = [board_data["board"]["outline_mm"], *board_data["board"].get("cutouts_mm", [])]
    board_mask = rasterize_polygon_evenodd(board_rings, xs_mm, ys_mm)
    copper_layers = board_data["copper_layers"]
    n_layers = len(copper_layers)
    layer_idx_map = {int(c["layer_id"]): i for i, c in enumerate(copper_layers)}
    copper_mask = np.zeros((n_layers, ny, nx), dtype=bool)

    for pour in board_data.get("pours", []):
        li = layer_idx_map.get(int(pour["layer_id"]))
        if li is not None:
            _rasterize_pour_item(pour, xs_mm, ys_mm, copper_mask[li], supercover=False)

    for trk in board_data.get("tracks", []):
        li = layer_idx_map.get(int(trk["layer_id"]))
        if li is None:
            continue
        hw = 0.5 * float(trk["width_mm"])
        pts = trk["points_mm"]
        for k in range(len(pts) - 1):
            rasterize_segment_capsule(
                pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1],
                hw, xs_mm, ys_mm, copper_mask[li], supercover=False,
            )

    pth_barrels_grid: list[dict[str, Any]] = []
    for pad in board_data.get("pads", []):
        poly = pad.get("polygon_mm") or []
        pm = rasterize_polygon_evenodd([poly], xs_mm, ys_mm) if len(poly) >= 3 else np.zeros((ny, nx), dtype=bool)
        if not np.any(pm):
            ix = int(np.clip(round((pad["center_mm"][0] - float(xs_mm[0])) / grid_mm), 0, nx - 1))
            iy = int(np.clip(round((pad["center_mm"][1] - float(ys_mm[0])) / grid_mm), 0, ny - 1))
            pm[iy, ix] = True
        p_layer_indices: list[int] = []
        for lid in pad["layers"]:
            li = layer_idx_map.get(int(lid))
            if li is not None:
                copper_mask[li] |= pm
                p_layer_indices.append(li)
        pth_d = float(pad.get("plated_hole_mm", 0.0) or 0.0)
        uniq_layers = sorted(set(p_layer_indices))
        if pth_d > 0.0 and len(uniq_layers) >= 2:
            px, py = float(pad["center_mm"][0]), float(pad["center_mm"][1])
            ix = int(np.clip(round((px - float(xs_mm[0])) / grid_mm), 0, nx - 1))
            iy = int(np.clip(round((py - float(ys_mm[0])) / grid_mm), 0, ny - 1))
            for li in uniq_layers:
                copper_mask[li, iy, ix] = True
            pth_barrels_grid.append(
                {
                    "kind": "pth_pad",
                    "ix": ix,
                    "iy": iy,
                    "center_mm": [px, py],
                    "net": pad.get("net", ""),
                    "hole_mm": pth_d,
                    "layer_indices": uniq_layers,
                }
            )

    all_vias = list(board_data.get("vias", [])) + list(extra_vias or [])
    vias_grid: list[dict[str, Any]] = []
    for via in all_vias:
        vx, vy = float(via["center_mm"][0]), float(via["center_mm"][1])
        ix = int(np.clip(round((vx - float(xs_mm[0])) / grid_mm), 0, nx - 1))
        iy = int(np.clip(round((vy - float(ys_mm[0])) / grid_mm), 0, ny - 1))
        v_layers = [layer_idx_map[int(lid)] for lid in via.get("layers", [c["layer_id"] for c in copper_layers]) if int(lid) in layer_idx_map]
        if not v_layers:
            v_layers = list(range(n_layers))
        vias_grid.append(
            {
                "ix": ix,
                "iy": iy,
                "center_mm": [vx, vy],
                "net": via.get("net", ""),
                "hole_mm": float(via.get("hole_diameter_mm", 0.3)),
                "via_mm": float(via.get("via_diameter_mm", 0.6)),
                "layer_indices": sorted(set(v_layers)),
            }
        )
        r = max(0.5 * float(via.get("via_diameter_mm", 0.6)), 0.51 * grid_mm)
        for li in v_layers:
            rasterize_segment_capsule(vx, vy, vx, vy, r, xs_mm, ys_mm, copper_mask[li], supercover=False)

    # Via keepout mask: PROHIBIT VIA/ALL regions + NPTH holes + ALL drilled PTH pads (round & slotted)
    keepout_via_mask = np.zeros((ny, nx), dtype=bool)
    for ko in board_data.get("keepouts", []):
        proh = [str(p).upper() for p in (ko.get("prohibit") or [])]
        if any(p in ("VIA", "ALL", "ROUTE", "WIRE", "COPPER") for p in proh) or not proh:
            keepout_via_mask |= rasterize_polygon_evenodd(ko["rings_mm"], xs_mm, ys_mm)
    for hole in board_data.get("npth_holes", []):
        x0, y0, x1, y1, r = hole_capsule_mm(hole)
        if r > 0.0:
            rasterize_segment_capsule(x0, y0, x1, y1, r, xs_mm, ys_mm, keepout_via_mask, supercover=False)
    for pad in board_data.get("pads", []):
        if (
            float(pad.get("plated_hole_mm") or 0.0) > 0.0
            or float(pad.get("hole_width_mm") or 0.0) > 0.0
            or float(pad.get("hole_height_mm") or 0.0) > 0.0
        ):
            x0, y0, x1, y1, r = hole_capsule_mm(pad)
            if r > 0.0:
                rasterize_segment_capsule(x0, y0, x1, y1, r, xs_mm, ys_mm, keepout_via_mask, supercover=False)

    copper_mask &= board_mask[None, :, :]
    cu_thick_m, diel_thick_m, layer_z_m = _extract_stackup_thicknesses(board_data, copper_oz_override)

    return BoardGrid(
        grid_mm=grid_mm,
        grid_m=grid_mm * 1e-3,
        nx=nx,
        ny=ny,
        n_layers=n_layers,
        xs_mm=xs_mm,
        ys_mm=ys_mm,
        xs_m=xs_m,
        ys_m=ys_m,
        board_mask=board_mask,
        copper_mask=copper_mask,
        keepout_via_mask=keepout_via_mask,
        copper_layers=copper_layers,
        layer_idx_map=layer_idx_map,
        layer_cu_thick_m=cu_thick_m,
        diel_thick_m=diel_thick_m,
        layer_z_m=layer_z_m,
        vias_grid=vias_grid,
        pth_barrels_grid=pth_barrels_grid,
    )


def rasterize_net_mask(
    board_data: dict[str, Any],
    grid: BoardGrid,
    target_net: str,
    supercover: bool = True,
    extra_vias: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Independently rasterize ONLY `target_net` with optional 4-connected supercover guarantee."""
    mask = np.zeros((grid.n_layers, grid.ny, grid.nx), dtype=bool)
    xs_mm, ys_mm = grid.xs_mm, grid.ys_mm

    for pour in board_data.get("pours", []):
        if pour.get("net") != target_net:
            continue
        li = grid.layer_idx_map.get(int(pour["layer_id"]))
        if li is not None:
            _rasterize_pour_item(pour, xs_mm, ys_mm, mask[li], supercover=supercover)

    for trk in board_data.get("tracks", []):
        if trk.get("net") != target_net:
            continue
        li = grid.layer_idx_map.get(int(trk["layer_id"]))
        if li is None:
            continue
        hw = 0.5 * float(trk["width_mm"])
        pts = trk["points_mm"]
        for k in range(len(pts) - 1):
            rasterize_segment_capsule(
                pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1],
                hw, xs_mm, ys_mm, mask[li], supercover=supercover,
            )

    net_vias: list[dict[str, Any]] = []
    for pad in board_data.get("pads", []):
        if pad.get("net") != target_net:
            continue
        poly = pad.get("polygon_mm") or []
        pm = (
            rasterize_polygon_evenodd([poly], xs_mm, ys_mm)
            if len(poly) >= 3
            else np.zeros((grid.ny, grid.nx), dtype=bool)
        )
        if not np.any(pm):
            ix = int(np.clip(round((pad["center_mm"][0] - float(xs_mm[0])) / grid.grid_mm), 0, grid.nx - 1))
            iy = int(np.clip(round((pad["center_mm"][1] - float(ys_mm[0])) / grid.grid_mm), 0, grid.ny - 1))
            pm[iy, ix] = True
        p_layer_indices: list[int] = []
        for lid in pad["layers"]:
            li = grid.layer_idx_map.get(int(lid))
            if li is not None:
                mask[li] |= pm
                p_layer_indices.append(li)
        # Multi-layer plated through-hole pad provides a vertical copper barrel
        pth_d = float(pad.get("plated_hole_mm", 0.0) or 0.0)
        uniq_layers = sorted(set(p_layer_indices))
        if pth_d > 0.0 and len(uniq_layers) >= 2:
            px, py = float(pad["center_mm"][0]), float(pad["center_mm"][1])
            ix = int(np.clip(round((px - float(xs_mm[0])) / grid.grid_mm), 0, grid.nx - 1))
            iy = int(np.clip(round((py - float(ys_mm[0])) / grid.grid_mm), 0, grid.ny - 1))
            # Ensure center cell is active on all spanned layers so the vertical barrel always connects
            for li in uniq_layers:
                mask[li, iy, ix] = True
            net_vias.append(
                {
                    "kind": "pth_pad",
                    "ix": ix,
                    "iy": iy,
                    "hole_mm": pth_d,
                    "via_mm": pth_d,
                    "layer_indices": uniq_layers,
                }
            )

    all_vias = list(board_data.get("vias", [])) + list(extra_vias or [])
    for via in all_vias:
        if via.get("net") != target_net:
            continue
        vx, vy = float(via["center_mm"][0]), float(via["center_mm"][1])
        ix = int(np.clip(round((vx - float(xs_mm[0])) / grid.grid_mm), 0, grid.nx - 1))
        iy = int(np.clip(round((vy - float(ys_mm[0])) / grid.grid_mm), 0, grid.ny - 1))
        v_layers = [
            grid.layer_idx_map[int(lid)]
            for lid in via.get("layers", [c["layer_id"] for c in grid.copper_layers])
            if int(lid) in grid.layer_idx_map
        ] or list(range(grid.n_layers))
        net_vias.append(
            {
                "kind": "via",
                "ix": ix,
                "iy": iy,
                "hole_mm": float(via.get("hole_diameter_mm", 0.3)),
                "via_mm": float(via.get("via_diameter_mm", 0.6)),
                "layer_indices": sorted(set(v_layers)),
            }
        )
        r = max(0.5 * float(via.get("via_diameter_mm", 0.6)), (0.72 if supercover else 0.51) * grid.grid_mm)
        for li in v_layers:
            rasterize_segment_capsule(vx, vy, vx, vy, r, xs_mm, ys_mm, mask[li], supercover=supercover)

    mask &= grid.board_mask[None, :, :]
    return mask, net_vias


def rasterize_foreign_net_mask(
    board_data: dict[str, Any],
    grid: BoardGrid,
    target_net: str,
) -> np.ndarray:
    """Rasterize ALL copper primitives across all layers whose net != target_net.

    Used by the obstacle-avoiding thermal via planner (EDT clearance) so no foreign-net
    copper on any layer can be accidentally shorted by a through-hole thermal via.
    """
    foreign = np.zeros((grid.n_layers, grid.ny, grid.nx), dtype=bool)
    xs_mm, ys_mm = grid.xs_mm, grid.ys_mm

    for pour in board_data.get("pours", []):
        if pour.get("net") == target_net:
            continue
        li = grid.layer_idx_map.get(int(pour["layer_id"]))
        if li is not None:
            _rasterize_pour_item(pour, xs_mm, ys_mm, foreign[li], supercover=False)

    for trk in board_data.get("tracks", []):
        if trk.get("net") == target_net:
            continue
        li = grid.layer_idx_map.get(int(trk["layer_id"]))
        if li is None:
            continue
        hw = 0.5 * float(trk["width_mm"])
        pts = trk["points_mm"]
        for k in range(len(pts) - 1):
            rasterize_segment_capsule(
                pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1],
                hw, xs_mm, ys_mm, foreign[li], supercover=False,
            )

    for pad in board_data.get("pads", []):
        if pad.get("net") == target_net:
            continue
        poly = pad.get("polygon_mm") or []
        pm = (
            rasterize_polygon_evenodd([poly], xs_mm, ys_mm)
            if len(poly) >= 3
            else np.zeros((grid.ny, grid.nx), dtype=bool)
        )
        if not np.any(pm):
            ix = int(np.clip(round((pad["center_mm"][0] - float(xs_mm[0])) / grid.grid_mm), 0, grid.nx - 1))
            iy = int(np.clip(round((pad["center_mm"][1] - float(ys_mm[0])) / grid.grid_mm), 0, grid.ny - 1))
            pm[iy, ix] = True
        for lid in pad["layers"]:
            li = grid.layer_idx_map.get(int(lid))
            if li is not None:
                foreign[li] |= pm

    for via in board_data.get("vias", []):
        if via.get("net") == target_net:
            continue
        vx, vy = float(via["center_mm"][0]), float(via["center_mm"][1])
        r = max(0.5 * float(via.get("via_diameter_mm", 0.6)), 0.51 * grid.grid_mm)
        v_layers = [
            grid.layer_idx_map[int(lid)]
            for lid in via.get("layers", [c["layer_id"] for c in grid.copper_layers])
            if int(lid) in grid.layer_idx_map
        ] or list(range(grid.n_layers))
        for li in v_layers:
            rasterize_segment_capsule(vx, vy, vx, vy, r, xs_mm, ys_mm, foreign[li], supercover=False)

    return foreign


def find_connected_components_3d(
    net_mask: np.ndarray,
    net_vias: list[dict[str, Any]],
) -> tuple[np.ndarray, list[int]]:
    """Compute 3D connected components of a net across copper layers + vias."""
    n_layers, ny, nx = net_mask.shape
    via_map: dict[tuple[int, int], list[int]] = {}
    for v in net_vias:
        key = (v["ix"], v["iy"])
        via_map.setdefault(key, []).extend(v.get("layer_indices", list(range(n_layers))))

    comp_id = np.full((n_layers, ny, nx), -1, dtype=np.int32)
    comp_sizes: list[int] = []
    cur = 0
    for l0 in range(n_layers):
        ys_nz, xs_nz = np.nonzero(net_mask[l0])
        for iy0, ix0 in zip(ys_nz.tolist(), xs_nz.tolist()):
            if comp_id[l0, iy0, ix0] >= 0:
                continue
            stack = [(l0, iy0, ix0)]
            comp_id[l0, iy0, ix0] = cur
            cnt = 0
            while stack:
                cl, cy, cx = stack.pop()
                cnt += 1
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny_, nx_ = cy + dy, cx + dx
                    if 0 <= ny_ < ny and 0 <= nx_ < nx and net_mask[cl, ny_, nx_] and comp_id[cl, ny_, nx_] < 0:
                        comp_id[cl, ny_, nx_] = cur
                        stack.append((cl, ny_, nx_))
                v_layers = via_map.get((cx, cy))
                if v_layers and cl in v_layers:
                    for nl in v_layers:
                        if 0 <= nl < n_layers and net_mask[nl, cy, cx] and comp_id[nl, cy, cx] < 0:
                            comp_id[nl, cy, cx] = cur
                            stack.append((nl, cy, cx))
            comp_sizes.append(cnt)
            cur += 1
    return comp_id, comp_sizes
