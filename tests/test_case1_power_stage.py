"""Case 1 Acceptance Test (MIT 2-layer power benchmark, 100% offline):
  (a) FR-4 1oz baseline (0 vias)
  (b) FR-4 1oz + EDT obstacle-avoiding thermal via array (delta_T < 0, 0 foreign shorts)
  (c) Aluminum MCPCB 1oz (major cooling, auto-blocks through-hole vias)
  plus DC narrow-neck bottleneck, z=2.0 mm near-field |B|, and EMI split-plane crossing.
"""

from __future__ import annotations

import json
from pathlib import Path

from eprj3_thermo.optimizer import evaluate_before_after, plan_thermal_vias
from eprj3_thermo.parser import load_board_physics
from eprj3_thermo.solver import run_coupled_simulation

ROOT = Path(__file__).resolve().parent.parent
CASE1_DIR = ROOT / "fixtures" / "power_stage_2l"


def test_case1_three_substrates_bottleneck_magnetic_and_emi() -> None:
    bp = load_board_physics(CASE1_DIR / "power_stage_2l.eprj3")
    cfg_fr4 = json.loads((CASE1_DIR / "sim_config_fr4.json").read_text(encoding="utf-8"))
    cfg_mcpcb = json.loads((CASE1_DIR / "sim_config_mcpcb.json").read_text(encoding="utf-8"))

    # (a) FR-4 1oz baseline
    res_fr4 = run_coupled_simulation(bp, cfg_fr4)
    t_fr4_base = res_fr4.summary["thermal"]["T_top_max_c"]
    assert res_fr4.summary["thermal"]["energy_balance_rel_err"] < 1e-10
    assert t_fr4_base > 130.0

    # DC IR-Drop & bottleneck detection on 1.0 mm segment x in [15, 20] mm
    pn = res_fr4.summary["power_nets"][0]
    assert pn["net"] == "PWR_DRAIN"
    assert pn["ir_drop_mv"] > 30.0
    assert abs(pn["joule_power_mw"] - pn["expected_iv_mw"]) / pn["expected_iv_mw"] < 1e-4
    bx, by = pn["bottleneck_mm"]
    assert 14.0 <= bx <= 21.0 and 18.5 <= by <= 21.5

    # Near-field magnetic flux density at z = 2.0 mm
    assert res_fr4.summary["magnetic_near_field"]["peak_B_uT"] > 350.0

    # EMI Split-Plane Crossing detection (SENSE_SIG crosses x in [34, 37] mm split)
    emi = res_fr4.summary["emi_split_plane"]
    assert emi["crossing_count"] >= 1
    assert any(c["net"] == "SENSE_SIG" for c in emi["crossings"])

    # (b) FR-4 1oz + EDT obstacle-avoiding thermal via array
    plan_fr4 = plan_thermal_vias(
        bp,
        res_fr4,
        target_net="PWR_DRAIN",
        t_threshold_c=100.0,
        pitch_mm=1.2,
        clearance_mm=0.25,
        max_vias=25,
    )
    assert plan_fr4["status"] == "planned"
    assert plan_fr4["planned_count"] >= 10
    assert plan_fr4["foreign_net_conflicts"] == 0
    # Verify EVERY planned via strictly avoids Bottom-layer GATE_DRV trace at y = 16.5 mm (half_w=0.25, via_r=0.30, clr=0.25 -> >= 0.80 mm)
    for v in plan_fr4["planned_vias"]:
        assert abs(v["center_mm"][1] - 16.5) >= 0.79

    eval_fr4 = evaluate_before_after(bp, cfg_fr4, plan_fr4, before_result=res_fr4)
    assert eval_fr4["comparison"]["delta_T_top_c"] < -25.0
    assert eval_fr4["after"].summary["thermal"]["energy_balance_rel_err"] < 1e-10

    # (c) Aluminum MCPCB 1oz: major cooling & safe-block on through-hole vias
    res_mcpcb = run_coupled_simulation(bp, cfg_mcpcb)
    t_mcpcb = res_mcpcb.summary["thermal"]["T_top_max_c"]
    assert res_mcpcb.summary["thermal"]["energy_balance_rel_err"] < 1e-10
    assert res_mcpcb.summary["thermal"]["vias_applied"] == 0
    assert t_mcpcb < t_fr4_base - 60.0

    plan_mcpcb = plan_thermal_vias(bp, res_mcpcb)
    assert plan_mcpcb["status"] == "skipped_mcpcb"
    assert plan_mcpcb["planned_count"] == 0
    assert len(plan_mcpcb["recommendations"]) >= 2
