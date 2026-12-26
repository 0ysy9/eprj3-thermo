"""Case 3 Acceptance Test:
  - 3A (offline): Hotspot completely blocked by foreign-net copper -> safe skip & warning (0 violations)
  - 3B (offline): Source directory in-place mutation refusal guard
  - 3C (optional live CLI): 2-round ECO idempotent writeback on official eprj3-example copy
    (enabled only when EPRJ3_THERMO_RUN_CLI_TESTS=1; default offline pytest stays 100% CLI-free)
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest

from eprj3_thermo.optimizer import plan_thermal_vias
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.solver import run_coupled_simulation
from eprj3_thermo.writeback import MANIFEST_FILENAME, writeback_thermal_vias

ROOT = Path(__file__).resolve().parent.parent


def test_case3a_obstacle_full_hotspot_safe_skip_offline() -> None:
    """When hotspot copper is densely occupied by foreign-net tracks underneath, skip safely with 0 conflicts."""
    bp = copy.deepcopy(load_board_physics(ROOT / "fixtures" / "derived" / "eprj3_example_board_physics.json"))

    # Inject dense foreign-net (VCC) tracks covering the entire hotspot region [16..24, 9..15] mm on Bottom layer
    for idx, y_mm in enumerate([8.5 + 0.6 * k for k in range(13)]):
        bp["tracks"].append(
            {
                "id": f"block_vcc_{idx}",
                "kind": "LINE",
                "layer_id": 2,
                "net": "VCC",
                "width_mm": 0.45,
                "points_mm": [[15.0, y_mm], [25.0, y_mm]],
            }
        )

    sim_cfg = {
        "substrate": "fr4",
        "grid_mm": 0.5,
        "b_field_grid_mm": 0.5,
        "heat_sources": [
            {"name": "HOT_U1", "power_w": 1.8, "region_mm": [18.0, 10.5, 22.0, 13.5], "layer_id": 1}
        ],
    }
    res = run_coupled_simulation(bp, sim_cfg)
    plan = plan_thermal_vias(
        bp,
        res,
        target_net="GND",
        t_threshold_c=80.0,
        pitch_mm=1.2,
        clearance_mm=0.25,
        hotspot_radius_mm=2.5,
    )
    assert plan["status"] == "skipped_no_safe_space"
    assert plan["planned_count"] == 0
    assert plan["foreign_net_conflicts"] == 0
    assert plan["blocked_by_obstacles_cells"] > 0


def test_case3b_writeback_safety_guards(tmp_path: Path) -> None:
    """Verify writeback blocks in-place without manifest, parent/child containment, and non-empty unrelated dirs."""
    src = tmp_path / "src_proj"
    (src / "pcb").mkdir(parents=True)
    (src / "demo.eprj3").write_text("{}\n", encoding="utf-8")
    (src / "pcb" / "PCB1.epcb2").write_text("", encoding="utf-8")

    # 1. In-place mutation without allow_existing_copy -> refused
    with pytest.raises(ValueError, match="Refusing to mutate source project"):
        writeback_thermal_vias(src, src, planned_vias=[], verify_reopen=False, allow_existing_copy=False)

    # 2. In-place mutation with allow_existing_copy=True BUT missing manifest -> refused
    with pytest.raises(ValueError, match="Refusing to mutate source project"):
        writeback_thermal_vias(src, src, planned_vias=[], verify_reopen=False, allow_existing_copy=True)

    # 3. Parent directory containment (output_dir is ancestor of src_dir) -> refused & src preserved
    with pytest.raises(ValueError, match="overlapping source/output directories"):
        writeback_thermal_vias(src, tmp_path, planned_vias=[], verify_reopen=False, allow_existing_copy=False)
    assert (src / "demo.eprj3").exists()

    # 4. Child directory containment (output_dir is inside src_dir) -> refused
    with pytest.raises(ValueError, match="overlapping source/output directories"):
        writeback_thermal_vias(src, src / "nested_copy", planned_vias=[], verify_reopen=False, allow_existing_copy=False)
    assert not (src / "nested_copy").exists()

    # 5. Non-empty unrelated output directory without manifest -> refused & user files NOT deleted
    unrelated = tmp_path / "user_docs"
    unrelated.mkdir()
    sentinel = unrelated / "important.txt"
    sentinel.write_text("do not delete", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to overwrite non-empty directory"):
        writeback_thermal_vias(src, unrelated, planned_vias=[], verify_reopen=False, allow_existing_copy=False)
    assert sentinel.exists() and sentinel.read_text(encoding="utf-8") == "do not delete"

    # 6. Passing an existing regular file as output_dir -> raises clean ValueError (not raw NotADirectoryError)
    reg_file = tmp_path / "plain_file.txt"
    reg_file.write_text("regular file", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        writeback_thermal_vias(src, reg_file, planned_vias=[], verify_reopen=False, allow_existing_copy=False)
    assert reg_file.read_text(encoding="utf-8") == "regular file"


@pytest.mark.skipif(
    os.environ.get("EPRJ3_THERMO_RUN_CLI_TESTS") != "1",
    reason="Live lceda-pro CLI test disabled by default (set EPRJ3_THERMO_RUN_CLI_TESTS=1 to run)",
)
def test_case3c_cli_two_round_eco_idempotent_writeback(tmp_path: Path) -> None:
    example_dir = Path(
        os.environ.get(
            "EPRJ3_THERMO_EXAMPLE_DIR",
            str(ROOT / "fixtures" / "downloaded" / "eprj3-example"),
        )
    )
    if not example_dir.exists():
        pytest.skip("eprj3-example fixture not fetched; run scripts/fetch_fixtures.py eprj3-example")

    copy_dir = tmp_path / "eprj3_example_eco"

    # Round 1: write 4 GND thermal vias (1.5 mm pitch)
    vias_r1 = [
        {"net": "GND", "center_mm": [22.5, 11.5], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "GND", "center_mm": [24.0, 11.5], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "GND", "center_mm": [22.5, 13.0], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "GND", "center_mm": [24.0, 13.0], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
    ]
    r1 = writeback_thermal_vias(example_dir, copy_dir, vias_r1, verify_reopen=True)
    assert r1["status"] == "written"
    assert r1["eco_round"] == 1
    assert r1["created_count"] == 4
    assert r1["disk_via_count"] == 4
    assert r1["reparsed_via_count"] == 4
    assert r1["reopen_stats"]["matchedIdCount"] == 4
    assert r1["residual_active_sessions"] == 0
    assert (copy_dir / MANIFEST_FILENAME).exists()

    # Round 2 ECO revision: change pitch to 1.2 mm and expand to 6 vias -> must delete old 4 and create 6 (total=6, NO duplicates!)
    vias_r2 = [
        {"net": "GND", "center_mm": [22.2, 11.2], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "GND", "center_mm": [23.4, 11.2], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "GND", "center_mm": [24.6, 11.2], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "GND", "center_mm": [22.2, 12.4], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "GND", "center_mm": [23.4, 12.4], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
        {"net": "GND", "center_mm": [24.6, 12.4], "hole_diameter_mm": 0.30, "via_diameter_mm": 0.60},
    ]
    r2 = writeback_thermal_vias(
        copy_dir, copy_dir, vias_r2, verify_reopen=True, allow_existing_copy=True
    )
    assert r2["status"] == "written"
    assert r2["eco_round"] == 2
    assert r2["deleted_count"] == 4
    assert r2["created_count"] == 6
    assert r2["disk_via_count"] == 6
    assert r2["reparsed_via_count"] == 6
    assert r2["reopen_stats"]["totalViaCount"] == 6
    assert r2["reopen_stats"]["matchedIdCount"] == 6
    assert r2["residual_active_sessions"] == 0
