"""Analytical regression tests for straight-wire DC IR-Drop and Biot-Savart magnetic field."""

from __future__ import annotations

import math

import numpy as np

from eprj3_thermo.solver import SIGMA_CU, compute_biot_savart_plane, solve_dc_ir_drop


def test_straight_wire_ir_drop_and_biot_savart_analytical_calibration() -> None:
    """Verify FVM IR-Drop against R=L/(sigma*t*w) and Biot-Savart against mu0*I/(2*pi*z).

    Uses nx = int(round(L_mm / grid_mm)) + 1 = 401 cells on a 0.5 mm grid (w = 0.5 mm)
    so the center-to-center effective wire length is identically L_eff = 200.0 mm for
    both DC resistance and Biot-Savart finite-length analytical comparisons.
    """
    L_mm = 200.0
    I_a = 5.0
    t_cu_m = 0.035e-3
    grid_mm = 0.5
    grid_m = grid_mm * 1e-3
    nx = int(round(L_mm / grid_mm)) + 1  # 401 cells => center-to-center L_eff = 200.0 mm
    ny = 3

    net_mask = np.zeros((1, ny, nx), dtype=bool)
    net_mask[0, 1, :] = True
    xs_m = (np.arange(nx) + 0.5) * grid_m
    ys_m = (np.arange(ny) + 0.5) * grid_m

    ir = solve_dc_ir_drop(
        net_mask=net_mask,
        layer_cu_thick_m=[t_cu_m],
        layer_z_m=[0.0],
        vias=[],
        grid_m=grid_m,
        source_cells=[(0, 1, 0)],
        sink_cells=[(0, 1, nx - 1)],
        current_a=I_a,
    )

    # 1. Exact DC resistance & Joule power conservation (L_eff = 200.0 mm, w = 0.5 mm)
    L_eff_m = (nx - 1) * grid_m
    assert abs(L_eff_m - 0.200) < 1e-12
    R_theory = L_eff_m / (SIGMA_CU * t_cu_m * grid_m)
    dv_theory_mv = I_a * R_theory * 1e3
    rel_err_dv = abs(ir["ir_drop_mv"] - dv_theory_mv) / dv_theory_mv
    assert rel_err_dv < 1e-8, f"IR-Drop relative error too high: {rel_err_dv}"
    assert abs(ir["total_joule_w"] - ir["expected_iv_w"]) / ir["expected_iv_w"] < 1e-9

    # Total dipole moment sum(Jx * dA) == I * L_eff exactly
    dipole_sum = float(np.sum(ir["Jx"]) * grid_m * grid_m)
    assert abs(dipole_sum - I_a * L_eff_m) / (I_a * L_eff_m) < 1e-9

    # 2. Biot-Savart calibration at z = 2.0 mm and z = 5.0 mm above wire midpoint
    x_mid = np.array([0.5 * (xs_m[0] + xs_m[-1])])
    y_mid = np.array([ys_m[1]])
    half_L = 0.5 * L_eff_m

    for z_mm, max_inf_err in ((2.0, 0.0005), (5.0, 0.002)):
        z_m = z_mm * 1e-3
        bs = compute_biot_savart_plane(
            ir["Jx"], ir["Jy"], xs_m, ys_m, [0.0], grid_m, x_mid, y_mid, z_m
        )
        b_inf_uT = (2e-7 * I_a / z_m) * 1e6
        b_fin_uT = b_inf_uT * (half_L / math.hypot(half_L, z_m))

        b_num = float(bs["Bmag_uT"][0, 0])
        bx_num = float(bs["Bx_uT"][0, 0])
        by_num = float(bs["By_uT"][0, 0])
        bz_num = float(bs["Bz_uT"][0, 0])

        # Right-hand rule: +x current observed at +z produces -y field
        assert by_num < 0.0
        assert abs(bx_num) < 1e-6
        assert abs(bz_num) < 1e-6

        err_inf = abs(b_num - b_inf_uT) / b_inf_uT
        err_fin = abs(b_num - b_fin_uT) / b_fin_uT
        assert err_inf < max_inf_err, f"z={z_mm}mm err vs B_inf={err_inf:.5f}"
        assert err_fin < 1e-4, f"z={z_mm}mm err vs B_finite={err_fin:.5f}"
