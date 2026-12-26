"""Case 2 Acceptance Test: Real 4-layer open-source board CH32H417 (pure offline via derived snapshot)."""

from __future__ import annotations

import json
from pathlib import Path

from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.solver import run_coupled_simulation

ROOT = Path(__file__).resolve().parent.parent


def test_case2_ch32h417_four_layer_coupled_offline() -> None:
    bp = load_board_physics(ROOT / "fixtures" / "derived" / "ch32h417_board_physics.json")
    cfg = json.loads((ROOT / "fixtures" / "derived" / "ch32h417_sim_config.json").read_text(encoding="utf-8"))

    res = run_coupled_simulation(bp, cfg)
    th = res.summary["thermal"]
    pn = res.summary["power_nets"][0]
    mag = res.summary["magnetic_near_field"]

    assert res.summary["grid_shape"][2] == 4
    assert th["vias_applied"] == 250
    assert th["pth_barrels_applied"] == 72
    assert th["energy_balance_rel_err"] < 1e-10
    assert th["T_top_max_c"] > 60.0
    assert th["T_bot_max_c"] > 50.0

    # Supercover guarantees realistic 3V3 multi-layer IR-Drop even at 0.50 mm grid
    assert pn["net"] == "3V3"
    assert 5.0 < pn["ir_drop_mv"] < 500.0
    assert abs(pn["joule_power_mw"] - pn["expected_iv_mw"]) / max(pn["expected_iv_mw"], 1e-6) < 1e-3

    # Near-field magnetic flux density at z = 2.0 mm
    assert mag["peak_B_uT"] > 20.0
    assert res.summary["total_solve_ms"] < 10000.0
