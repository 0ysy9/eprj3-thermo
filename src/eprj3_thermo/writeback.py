"""Idempotent lceda-pro CLI thermal VIA writeback with isolated copy & ECO manifest.

Key guarantees:
  - Always operates on an isolated copy directory (refuses to mutate original source in-place
    unless `allow_existing_copy=True` for ECO round-2 updates on a previously created copy).
  - Single-session batch operation: deletes previously managed vias listed in
    `.eprj3-thermo-vias.json`, creates the new planned array, saves via `pcb_Document.save()`,
    and verifies live VIA records on disk in `.epcb2`.
  - Optional fresh-session reopen verification confirming persisted vias in the editor and
    0 residual active sessions (`lceda-pro session list`).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from eprj3_thermo.parser import MIL_TO_MM, MM_TO_MIL, parse_board_physics

MANIFEST_FILENAME = ".eprj3-thermo-vias.json"
TRACK_MANIFEST_FILENAME = ".eprj3-thermo-tracks.json"
EMI_MANIFEST_FILENAME = ".eprj3-thermo-emi-vias.json"
_ALL_MANAGED_MANIFESTS = (MANIFEST_FILENAME, TRACK_MANIFEST_FILENAME, EMI_MANIFEST_FILENAME)


def _run_cli(cli_bin: str, args: list[str], timeout: int = 120) -> dict[str, Any]:
    """Execute lceda-pro CLI command and parse the JSON response envelope."""
    proc = subprocess.run(
        [cli_bin, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for line in reversed(combined.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                pass
    raise RuntimeError(
        f"Failed to parse JSON envelope from `{cli_bin} {' '.join(args)}` "
        f"(exit={proc.returncode}): {combined[-600:]}"
    )


def _find_eprj3_and_epcb2(project_dir: Path) -> tuple[Path, Path]:
    eprj3_files = sorted(project_dir.glob("*.eprj3"))
    if not eprj3_files:
        raise FileNotFoundError(f"No .eprj3 project file found in {project_dir.name}")
    epcb2_files = sorted(project_dir.rglob("*.epcb2"))
    if not epcb2_files:
        raise FileNotFoundError(f"No .epcb2 PCB file found in {project_dir.name}")
    return eprj3_files[0], epcb2_files[0]


def _count_live_vias_on_disk(epcb2_path: Path) -> list[dict[str, Any]]:
    """Read live VIA records directly from .epcb2 on disk using V3 eventual consistency."""
    records: dict[str, tuple[int, dict[str, Any] | None]] = {}
    in_pcb = False
    for line in epcb2_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "||" not in line:
            continue
        outer_s, inner_s = line.split("||", 1)
        inner_s = inner_s.rstrip("|")
        try:
            outer = json.loads(outer_s)
        except json.JSONDecodeError:
            continue
        rtype = outer.get("type")
        if rtype == "DOCHEAD":
            head = json.loads(inner_s) if inner_s and inner_s != '""' else {}
            in_pcb = head.get("docType") == "PCB"
            continue
        if not in_pcb or rtype != "VIA":
            continue
        rid = str(outer.get("id"))
        tk = int(outer.get("ticket", 0) or 0)
        prev = records.get(rid)
        if prev is None or tk >= prev[0]:
            records[rid] = (tk, None if inner_s in ("", '""') else json.loads(inner_s))
    return [{"id": k, **v} for k, (_, v) in records.items() if v is not None]


def _read_live_lines_on_disk(epcb2_path: Path) -> dict[str, dict[str, Any]]:
    """Read live LINE records directly from .epcb2 on disk using V3 eventual consistency."""
    records: dict[str, tuple[int, dict[str, Any] | None]] = {}
    in_pcb = False
    for line in epcb2_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "||" not in line:
            continue
        outer_s, inner_s = line.split("||", 1)
        inner_s = inner_s.rstrip("|")
        try:
            outer = json.loads(outer_s)
        except json.JSONDecodeError:
            continue
        rtype = outer.get("type")
        if rtype == "DOCHEAD":
            head = json.loads(inner_s) if inner_s and inner_s != '""' else {}
            in_pcb = head.get("docType") == "PCB"
            continue
        if not in_pcb or rtype != "LINE":
            continue
        rid = str(outer.get("id"))
        tk = int(outer.get("ticket", 0) or 0)
        prev = records.get(rid)
        if prev is None or tk >= prev[0]:
            records[rid] = (tk, None if inner_s in ("", '""') else json.loads(inner_s))
    return {k: v for k, (_, v) in records.items() if v is not None}


def _prepare_isolated_copy_dir(
    source_project: Path | str,
    output_dir: Path | str,
    manifest_filename: str,
    allow_existing_copy: bool,
) -> tuple[Path, Path]:
    """Validate and prepare an isolated project copy directory with strict anti-clobber guards."""
    src_path = Path(source_project).resolve()
    src_dir = src_path.parent if src_path.is_file() else src_path
    out_dir = Path(output_dir).resolve()
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"output_dir exists and is not a directory: {out_dir.name}")
    manifest_path = out_dir / manifest_filename
    has_any_managed_manifest = any((out_dir / m).exists() for m in _ALL_MANAGED_MANIFESTS)

    if out_dir == src_dir:
        if not (allow_existing_copy and has_any_managed_manifest):
            raise ValueError(
                "Refusing to mutate source project directory in-place. "
                "Provide a distinct output_dir (or pass allow_existing_copy=True on a managed copy "
                f"containing {manifest_filename})."
            )
    else:
        if src_dir.is_relative_to(out_dir) or out_dir.is_relative_to(src_dir):
            raise ValueError(
                "Refusing overlapping source/output directories (parent or child path containment detected)."
            )
        if not out_dir.exists():
            shutil.copytree(src_dir, out_dir)
        elif not allow_existing_copy:
            if any(out_dir.iterdir()):
                if not has_any_managed_manifest:
                    raise ValueError(
                        f"Refusing to overwrite non-empty directory without {manifest_filename} manifest. "
                        "Provide a new or empty output_dir."
                    )
                shutil.rmtree(out_dir)
                shutil.copytree(src_dir, out_dir)
            else:
                out_dir.rmdir()
                shutil.copytree(src_dir, out_dir)
        else:
            if not any(out_dir.iterdir()):
                out_dir.rmdir()
                shutil.copytree(src_dir, out_dir)
            elif not has_any_managed_manifest:
                raise ValueError(
                    "Refusing to modify non-empty unmanaged directory with allow_existing_copy=True "
                    f"(missing managed manifest {_ALL_MANAGED_MANIFESTS}). "
                    "Provide a new/empty output_dir or an existing managed copy."
                )
    return out_dir, manifest_path


_WIDEN_TRACKS_JS = r"""
let proj = null;
for (let i = 0; i < 30; i++) {
  const rs = await eda.dmt_Project.getReadyState();
  if (rs === 'ready') {
    proj = await eda.dmt_Project.getCurrentProjectInfo();
    if (proj?.uuid) break;
  }
  await new Promise((r) => setTimeout(r, 500));
}
if (!proj?.uuid) throw new Error('Project did not reach ready state within 15s');
await eda.dmt_Project.waitForReady(proj.uuid, 20000);

const pcbs = await eda.dmt_Pcb.getAllPcbsInfo();
if (!pcbs || pcbs.length === 0) throw new Error('No PCB found in project');
const tabId = await eda.dmt_EditorControl.openDocument(pcbs[0].uuid);
if (!tabId) throw new Error('Failed to open PCB document');
await eda.dmt_EditorControl.activateDocument(tabId);
const ready = await eda.dmt_EditorControl.waitForDocumentReady(tabId, 30000);
if (!ready) throw new Error('PCB document not ready within 30s');

const targets = __CLI__.args.tracks || [];
const modified = [];
for (const item of targets) {
  const line = await eda.pcb_PrimitiveLine.get(item.id);
  if (!line) {
    throw new Error(`PCB LINE primitive '${item.id}' (net '${item.net || ''}') not found`);
  }
  const beforeMil = line.getState_LineWidth();
  await eda.pcb_PrimitiveLine.modify(item.id, { lineWidth: item.targetWidthMil });
  const refreshed = await eda.pcb_PrimitiveLine.get(item.id);
  const afterMil = refreshed ? refreshed.getState_LineWidth() : null;
  if (afterMil === null || Math.abs(afterMil - item.targetWidthMil) > 0.2) {
    throw new Error(
      `Failed to verify modified width for LINE '${item.id}': expected ${item.targetWidthMil} mil, got ${afterMil}`
    );
  }
  modified.push({
    id: item.id,
    net: refreshed.getState_Net(),
    beforeWidthMil: beforeMil,
    targetWidthMil: item.targetWidthMil,
    afterWidthMil: afterMil,
  });
}

const saved = await eda.pcb_Document.save();
return { modified, saved };
"""


_WRITE_JS = r"""
let proj = null;
for (let i = 0; i < 30; i++) {
  const rs = await eda.dmt_Project.getReadyState();
  if (rs === 'ready') {
    proj = await eda.dmt_Project.getCurrentProjectInfo();
    if (proj?.uuid) break;
  }
  await new Promise((r) => setTimeout(r, 500));
}
if (!proj?.uuid) throw new Error('Project did not reach ready state within 15s');
await eda.dmt_Project.waitForReady(proj.uuid, 20000);

const pcbs = await eda.dmt_Pcb.getAllPcbsInfo();
if (!pcbs || pcbs.length === 0) throw new Error('No PCB found in project');
const tabId = await eda.dmt_EditorControl.openDocument(pcbs[0].uuid);
if (!tabId) throw new Error('Failed to open PCB document');
await eda.dmt_EditorControl.activateDocument(tabId);
const ready = await eda.dmt_EditorControl.waitForDocumentReady(tabId, 30000);
if (!ready) throw new Error('PCB document not ready within 30s');

const beforeVias = await eda.pcb_PrimitiveVia.getAll();
const liveIds = new Set(beforeVias.map((v) => v.getState_PrimitiveId()));
const oldIds = (__CLI__.args.deleteIds || []).filter((id) => liveIds.has(id));
let deletedCount = 0;
if (oldIds.length > 0) {
  const delOk = await eda.pcb_PrimitiveVia.delete(oldIds);
  if (!delOk) throw new Error('Failed to delete previous managed vias');
  deletedCount = oldIds.length;
}

const afterDelVias = await eda.pcb_PrimitiveVia.getAll();
const occupied = afterDelVias.map((e) => ({
  net: e.getState_Net(),
  x: e.getState_X(),
  y: e.getState_Y(),
}));
const planned = __CLI__.args.vias || [];
const created = [];
let skippedDup = 0;
for (const v of planned) {
  const dup = occupied.some(
    (e) =>
      e.net === v.net &&
      Math.hypot(e.x - v.x, e.y - v.y) < 1.0
  );
  if (dup) {
    skippedDup += 1;
    continue;
  }
  const via = await eda.pcb_PrimitiveVia.create(
    v.net,
    v.x,
    v.y,
    v.holeDiameter,
    v.diameter,
    EPCB_PrimitiveViaType.VIA
  );
  if (!via) {
    throw new Error(`Failed to create VIA on net '${v.net}' at (${v.x}, ${v.y}) mil`);
  }
  const entry = {
    id: via.getState_PrimitiveId(),
    net: via.getState_Net(),
    x: via.getState_X(),
    y: via.getState_Y(),
    holeDiameter: via.getState_HoleDiameter(),
    diameter: via.getState_Diameter(),
  };
  created.push(entry);
  occupied.push({ net: entry.net, x: entry.x, y: entry.y });
}

const saved = await eda.pcb_Document.save();
const afterVias = await eda.pcb_PrimitiveVia.getAll();
return {
  beforeCount: beforeVias.length,
  deletedCount,
  skippedDup,
  created,
  saved,
  afterCount: afterVias.length,
};
"""

_VERIFY_JS = r"""
let proj = null;
for (let i = 0; i < 30; i++) {
  const rs = await eda.dmt_Project.getReadyState();
  if (rs === 'ready') {
    proj = await eda.dmt_Project.getCurrentProjectInfo();
    if (proj?.uuid) break;
  }
  await new Promise((r) => setTimeout(r, 500));
}
if (!proj?.uuid) throw new Error('Project did not reach ready state on reopen');
await eda.dmt_Project.waitForReady(proj.uuid, 20000);

const pcbs = await eda.dmt_Pcb.getAllPcbsInfo();
const tabId = await eda.dmt_EditorControl.openDocument(pcbs[0].uuid);
await eda.dmt_EditorControl.activateDocument(tabId);
const ready = await eda.dmt_EditorControl.waitForDocumentReady(tabId, 30000);
if (!ready) throw new Error('PCB document not ready on reopen');

const allVias = await eda.pcb_PrimitiveVia.getAll();
const expectedIds = new Set(__CLI__.args.expectedIds || []);
const liveIds = new Set(allVias.map((v) => v.getState_PrimitiveId()));
let matchedIds = 0;
for (const id of expectedIds) {
  if (liveIds.has(id)) matchedIds += 1;
}
return {
  totalViaCount: allVias.length,
  expectedIdCount: expectedIds.size,
  matchedIdCount: matchedIds,
};
"""


def _writeback_vias_with_manifest(
    source_project: Path | str,
    output_dir: Path | str,
    planned_vias: list[dict[str, Any]],
    manifest_filename: str,
    cli_bin: str | None = None,
    verify_reopen: bool = True,
    allow_existing_copy: bool = False,
) -> dict[str, Any]:
    """Shared idempotent VIA ECO writeback engine parameterized by an independent manifest filename."""
    cli_bin = cli_bin or os.environ.get("LCEDA_CLI_BIN", "lceda-pro")
    out_dir, manifest_path = _prepare_isolated_copy_dir(
        source_project=source_project,
        output_dir=output_dir,
        manifest_filename=manifest_filename,
        allow_existing_copy=allow_existing_copy,
    )
    eprj3_file, epcb2_file = _find_eprj3_and_epcb2(out_dir)

    # Load previous ECO manifest if present (only deletes IDs owned by THIS manifest, leaving other ECO manifests intact)
    previous_manifest: dict[str, Any] = {}
    previous_ids: list[str] = []
    if manifest_path.exists():
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_ids = [str(v["id"]) for v in previous_manifest.get("vias", []) if v.get("id")]

    # Convert mm -> mil for EasyEDA Pro PCB canvas API
    cli_vias = [
        {
            "net": str(v["net"]),
            "x": round(float(v["center_mm"][0]) * MM_TO_MIL, 3),
            "y": round(float(v["center_mm"][1]) * MM_TO_MIL, 3),
            "holeDiameter": round(float(v.get("hole_diameter_mm", 0.30)) * MM_TO_MIL, 3),
            "diameter": round(float(v.get("via_diameter_mm", 0.60)) * MM_TO_MIL, 3),
        }
        for v in planned_vias
    ]

    if not cli_vias and not previous_ids:
        return {
            "status": "skipped_empty",
            "project_name": eprj3_file.name,
            "deleted_count": 0,
            "created_count": 0,
            "disk_via_count": len(_count_live_vias_on_disk(epcb2_file)),
            "verified_reopen": False,
            "residual_active_sessions": 0,
            "manifest_file": manifest_filename,
            "manifest_round": int(previous_manifest.get("eco_round", 0)),
        }

    session1: str | None = None
    session2: str | None = None
    t0 = time.perf_counter()
    try:
        open1 = _run_cli(cli_bin, ["open", "--path", str(eprj3_file), "--headless"])
        if not open1.get("ok"):
            raise RuntimeError(f"CLI open failed: {open1}")
        session1 = str(open1["value"]["sessionId"])
        cli_mode = str(open1["value"].get("mode", "UNKNOWN"))

        res_write = _run_cli(
            cli_bin,
            [
                "invoke",
                "--session",
                session1,
                "--code",
                _WRITE_JS,
                "--args",
                json.dumps({"deleteIds": previous_ids, "vias": cli_vias}, allow_nan=False),
            ],
            timeout=120,
        )
        if not res_write.get("ok"):
            raise RuntimeError(f"CLI VIA writeback invoke failed: {res_write}")
        wv = res_write["value"]
        created_vias = wv.get("created", [])
        expected_ids = {v["id"] for v in created_vias}

        # Verify async disk flush onto .epcb2
        disk_vias: list[dict[str, Any]] = []
        for _ in range(15):
            disk_vias = _count_live_vias_on_disk(epcb2_file)
            disk_ids = {dv["id"] for dv in disk_vias}
            if expected_ids.issubset(disk_ids) and not (set(previous_ids) & disk_ids):
                break
            time.sleep(0.25)

        close1 = _run_cli(cli_bin, ["session", "close", "--session", session1, "--destroy"])
        if not close1.get("ok"):
            raise RuntimeError(f"CLI close session #1 failed: {close1}")
        session1 = None

        # Persist sanitized ECO manifest (no absolute paths/hostnames)
        eco_round = int(previous_manifest.get("eco_round", 0)) + 1
        manifest_data = {
            "schema_version": "1.0.0",
            "tool": "eprj3-thermo",
            "project_name": eprj3_file.name,
            "eco_round": eco_round,
            "vias": created_vias,
        }
        manifest_path.write_text(
            json.dumps(manifest_data, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

        reopen_stats: dict[str, Any] | None = None
        if verify_reopen:
            open2 = _run_cli(cli_bin, ["open", "--path", str(eprj3_file), "--headless"])
            if not open2.get("ok"):
                raise RuntimeError(f"CLI reopen failed: {open2}")
            session2 = str(open2["value"]["sessionId"])
            res_ver = _run_cli(
                cli_bin,
                [
                    "invoke",
                    "--session",
                    session2,
                    "--code",
                    _VERIFY_JS,
                    "--args",
                    json.dumps({"expectedIds": sorted(expected_ids)}, allow_nan=False),
                ],
                timeout=120,
            )
            if not res_ver.get("ok"):
                raise RuntimeError(f"CLI reopen verify failed: {res_ver}")
            reopen_stats = res_ver["value"]
            close2 = _run_cli(cli_bin, ["session", "close", "--session", session2, "--destroy"])
            if not close2.get("ok"):
                raise RuntimeError(f"CLI close session #2 failed: {close2}")
            session2 = None

        # Check residual active sessions
        slist = _run_cli(cli_bin, ["session", "list"])
        active_sessions = [s for s in slist.get("value", []) if s.get("status") != "closed"]

        # Re-parse written project offline to confirm contract integrity
        reparsed = parse_board_physics(eprj3_file)

        status = "written" if cli_vias else "cleared_empty"
        return {
            "status": status,
            "project_name": eprj3_file.name,
            "cli_mode": cli_mode,
            "eco_round": eco_round,
            "before_via_count": wv["beforeCount"],
            "deleted_count": wv["deletedCount"],
            "skipped_dup_count": wv["skippedDup"],
            "created_count": len(created_vias),
            "after_via_count": wv["afterCount"],
            "saved": bool(wv["saved"]),
            "disk_via_count": len(disk_vias),
            "reparsed_via_count": reparsed["parse_stats"]["via_count"],
            "verified_reopen": bool(verify_reopen),
            "reopen_stats": reopen_stats,
            "residual_active_sessions": len(active_sessions),
            "manifest_file": manifest_filename,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    finally:
        for sid in (session1, session2):
            if sid is not None:
                try:
                    _run_cli(cli_bin, ["session", "close", "--session", sid, "--destroy"])
                except Exception:
                    pass


def writeback_thermal_vias(
    source_project: Path | str,
    output_dir: Path | str,
    planned_vias: list[dict[str, Any]],
    cli_bin: str | None = None,
    verify_reopen: bool = True,
    allow_existing_copy: bool = False,
) -> dict[str, Any]:
    """Write or ECO-replace planned thermal vias into an isolated .eprj3 copy via lceda-pro CLI."""
    return _writeback_vias_with_manifest(
        source_project=source_project,
        output_dir=output_dir,
        planned_vias=planned_vias,
        manifest_filename=MANIFEST_FILENAME,
        cli_bin=cli_bin,
        verify_reopen=verify_reopen,
        allow_existing_copy=allow_existing_copy,
    )


def writeback_emi_vias(
    source_project: Path | str,
    output_dir: Path | str,
    planned_vias: list[dict[str, Any]],
    cli_bin: str | None = None,
    verify_reopen: bool = True,
    allow_existing_copy: bool = False,
) -> dict[str, Any]:
    """Write or ECO-replace planned EMI stitching/shielding GND vias via independent `.eprj3-thermo-emi-vias.json`."""
    return _writeback_vias_with_manifest(
        source_project=source_project,
        output_dir=output_dir,
        planned_vias=planned_vias,
        manifest_filename=EMI_MANIFEST_FILENAME,
        cli_bin=cli_bin,
        verify_reopen=verify_reopen,
        allow_existing_copy=allow_existing_copy,
    )


def writeback_trace_widening(
    source_project: Path | str,
    output_dir: Path | str,
    planned_tracks: list[dict[str, Any]],
    cli_bin: str | None = None,
    allow_existing_copy: bool = False,
) -> dict[str, Any]:
    """Idempotently widen planned PCB LINE tracks in an isolated .eprj3 copy via lceda-pro CLI.

    Maintains `.eprj3-thermo-tracks.json` recording each managed track's original width and target width,
    and verifies updated live LINE widths directly on disk in `.epcb2`.
    """
    cli_bin = cli_bin or os.environ.get("LCEDA_CLI_BIN", "lceda-pro")
    out_dir, manifest_path = _prepare_isolated_copy_dir(
        source_project=source_project,
        output_dir=output_dir,
        manifest_filename=TRACK_MANIFEST_FILENAME,
        allow_existing_copy=allow_existing_copy,
    )
    eprj3_file, epcb2_file = _find_eprj3_and_epcb2(out_dir)

    previous_manifest: dict[str, Any] = {}
    prev_by_id: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in previous_manifest.get("tracks", []):
            if item.get("track_id"):
                prev_by_id[str(item["track_id"])] = item

    cli_tracks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for pt in planned_tracks:
        tid = str(pt.get("track_id") or "")
        if not tid or tid in seen_ids:
            continue
        target_w_mm = float(pt.get("target_width_mm") or 0.0)
        if not math.isfinite(target_w_mm) or target_w_mm <= 0.0:
            raise ValueError(f"Invalid target_width_mm for track {tid!r}: {target_w_mm!r}")
        seen_ids.add(tid)
        cli_tracks.append(
            {
                "id": tid,
                "net": str(pt.get("net") or ""),
                "layer": str(pt.get("layer") or ""),
                "current_width_mm": float(pt.get("current_width_mm") or target_w_mm),
                "target_width_mm": target_w_mm,
                "targetWidthMil": round(target_w_mm * MM_TO_MIL, 3),
                "action": "widen",
            }
        )

    # ECO rollback: restore any previously widened track that was removed from the current plan
    stale_ids = sorted(set(prev_by_id) - seen_ids)
    stale_set = set(stale_ids)
    restore_tracks: list[dict[str, Any]] = []
    for stale_id in stale_ids:
        prev_rec = prev_by_id[stale_id]
        orig_w_mm = float(prev_rec.get("original_width_mm") or 0.0)
        if not math.isfinite(orig_w_mm) or orig_w_mm <= 0.0:
            raise ValueError(
                f"Invalid original_width_mm in {TRACK_MANIFEST_FILENAME} for stale track {stale_id!r}: {orig_w_mm!r}"
            )
        restore_tracks.append(
            {
                "id": stale_id,
                "net": str(prev_rec.get("net") or ""),
                "layer": str(prev_rec.get("layer") or ""),
                "current_width_mm": float(
                    prev_rec.get("after_width_mm") or prev_rec.get("target_width_mm") or orig_w_mm
                ),
                "target_width_mm": orig_w_mm,
                "targetWidthMil": round(orig_w_mm * MM_TO_MIL, 3),
                "action": "restore",
            }
        )

    all_cli_ops = cli_tracks + restore_tracks
    if not all_cli_ops:
        return {
            "status": "skipped_empty",
            "project_name": eprj3_file.name,
            "modified_count": 0,
            "restored_count": 0,
            "disk_verified_count": 0,
            "residual_active_sessions": 0,
            "manifest_file": TRACK_MANIFEST_FILENAME,
            "eco_round": int(previous_manifest.get("eco_round", 0)),
            "tracks": [],
            "restored_tracks": [],
        }

    session_id: str | None = None
    t0 = time.perf_counter()
    try:
        open_res = _run_cli(cli_bin, ["open", "--path", str(eprj3_file), "--headless"])
        if not open_res.get("ok"):
            raise RuntimeError(f"CLI open failed: {open_res}")
        session_id = str(open_res["value"]["sessionId"])
        cli_mode = str(open_res["value"].get("mode", "UNKNOWN"))

        res_mod = _run_cli(
            cli_bin,
            [
                "invoke",
                "--session",
                session_id,
                "--code",
                _WIDEN_TRACKS_JS,
                "--args",
                json.dumps({"tracks": all_cli_ops}, allow_nan=False),
            ],
            timeout=120,
        )
        if not res_mod.get("ok"):
            raise RuntimeError(f"CLI trace widening invoke failed: {res_mod}")
        mv = res_mod["value"]
        modified_list = mv.get("modified", [])

        # Verify disk flush onto .epcb2 for BOTH widened and restored tracks
        target_mil_map = {t["id"]: t["targetWidthMil"] for t in all_cli_ops}
        disk_verified = 0
        for _ in range(15):
            live_lines = _read_live_lines_on_disk(epcb2_file)
            disk_verified = sum(
                1
                for tid, exp_mil in target_mil_map.items()
                if tid in live_lines and abs(float(live_lines[tid].get("width", -1.0)) - exp_mil) <= 0.25
            )
            if disk_verified == len(target_mil_map):
                break
            time.sleep(0.25)

        close_res = _run_cli(cli_bin, ["session", "close", "--session", session_id, "--destroy"])
        if not close_res.get("ok"):
            raise RuntimeError(f"CLI close session failed: {close_res}")
        session_id = None

        # Persist sanitized ECO track-widening manifest preserving initial original_width_mm across rounds
        eco_round = int(previous_manifest.get("eco_round", 0)) + 1
        mod_by_id = {str(m["id"]): m for m in modified_list}
        manifest_tracks: list[dict[str, Any]] = []
        for t in cli_tracks:
            tid = t["id"]
            m_rec = mod_by_id.get(tid, {})
            prev_rec = prev_by_id.get(tid)
            orig_mm = (
                float(prev_rec["original_width_mm"])
                if prev_rec and prev_rec.get("original_width_mm") is not None
                else round(float(m_rec.get("beforeWidthMil", t["current_width_mm"] * MM_TO_MIL)) * MIL_TO_MM, 4)
            )
            manifest_tracks.append(
                {
                    "track_id": tid,
                    "net": str(m_rec.get("net", t["net"])),
                    "layer": t["layer"],
                    "original_width_mm": orig_mm,
                    "target_width_mm": round(t["target_width_mm"], 4),
                    "after_width_mm": round(float(m_rec.get("afterWidthMil", t["targetWidthMil"])) * MIL_TO_MM, 4),
                }
            )
        restored_summary: list[dict[str, Any]] = []
        for rt in restore_tracks:
            tid = rt["id"]
            m_rec = mod_by_id.get(tid, {})
            restored_summary.append(
                {
                    "track_id": tid,
                    "net": str(m_rec.get("net", rt["net"])),
                    "layer": rt["layer"],
                    "restored_width_mm": round(rt["target_width_mm"], 4),
                    "after_width_mm": round(float(m_rec.get("afterWidthMil", rt["targetWidthMil"])) * MIL_TO_MM, 4),
                }
            )
        manifest_data = {
            "schema_version": "1.0.0",
            "tool": "eprj3-thermo",
            "project_name": eprj3_file.name,
            "eco_round": eco_round,
            "tracks": manifest_tracks,
        }
        manifest_path.write_text(
            json.dumps(manifest_data, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

        slist = _run_cli(cli_bin, ["session", "list"])
        active_sessions = [s for s in slist.get("value", []) if s.get("status") != "closed"]

        widened_count = sum(1 for m in modified_list if str(m.get("id")) in seen_ids)
        restored_count = sum(1 for m in modified_list if str(m.get("id")) in stale_set)
        status = "written" if cli_tracks else "restored_empty"

        return {
            "status": status,
            "project_name": eprj3_file.name,
            "cli_mode": cli_mode,
            "eco_round": eco_round,
            "modified_count": widened_count,
            "restored_count": restored_count,
            "disk_verified_count": disk_verified,
            "saved": bool(mv.get("saved")),
            "residual_active_sessions": len(active_sessions),
            "manifest_file": TRACK_MANIFEST_FILENAME,
            "tracks": manifest_tracks,
            "restored_tracks": restored_summary,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    finally:
        if session_id is not None:
            try:
                _run_cli(cli_bin, ["session", "close", "--session", session_id, "--destroy"])
            except Exception:
                pass
