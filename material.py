from math import gamma
import tensorflow as tf
import numpy as np


def BTO_MD():
    # ===== 基本极化尺度 =====
    P0_unit = 0.18  # C/m^2
    P_scale = 0.18  # C/m^2
    P0 = P0_unit / P_scale

    # ===== DW width =====
    l_180dw_unit = 0.442E-9
    l_90dw_unit  = 3.16E-9
    l_scale = 0.4E-9
    l_180dw = l_180dw_unit / l_scale   # ≈1.125
    l_90dw  = l_90dw_unit  / l_scale   # ≈6.0

    eps0   = 0.781/100.

    # ===== piezoelectric coefficients =====
    e33_unit = 4.47
    e31_unit = 0.33
    e15_unit = 15.7
    e_scale  = P_scale

    e33 = e33_unit / e_scale
    e31 = e31_unit / e_scale
    e15 = e15_unit / e_scale

    # ===== DW energy =====
    gamma_ref = 4.8E-3
    gamma_180dw_unit = gamma_ref
    gamma_90dw_unit  = 4.0E-3
    gamma_scale = gamma_ref
    G_scale = gamma_scale / l_scale # 1.2E7 J/m^3

    gamma_180dw = gamma_180dw_unit / gamma_scale
    gamma_90dw  = gamma_90dw_unit  / gamma_scale

    # ===== elastic constant =====
    C11_unit = 173E9
    C12_unit = 103E9
    C44_unit = 45E9

    C11 = C11_unit / G_scale
    C12 = C12_unit / G_scale
    C44 = C44_unit / G_scale

    # ===== Dielectric constant =====
    Xi_a = 871.0
    Xi_c = 112.0
    K0 = 8.854E-12

    E_scale  = G_scale / P_scale # 6.67E7 V/m
    phi_scale = E_scale * l_scale
    D_scale   = P_scale
    K_scale   = D_scale / E_scale

    Ka_unit = (1.0 + Xi_a) * K0
    Kc_unit = (1.0 + Xi_c) * K0
    Ka = Ka_unit / K_scale
    Kc = Kc_unit / K_scale

    K_3D = tf.constant([
        [Ka, 0.0, 0.0],
        [0.0, Ka, 0.0],
        [0.0, 0.0, Kc]
    ], dtype=tf.float64)

    # ===== C =====
    C_3D = np.zeros((3, 3, 3, 3), dtype=np.float64)

    for i in range(3):
        C_3D[i, i, i, i] = C11

    for i in range(3):
        for j in range(3):
            if i != j:
                C_3D[i, i, j, j] = C12
                C_3D[j, j, i, i] = C12

    shear_pairs = [(0, 1), (1, 2), (0, 2)]
    for (i, j) in shear_pairs:
        C_3D[i, j, i, j] = C44
        C_3D[j, i, j, i] = C44
        C_3D[i, j, j, i] = C44
        C_3D[j, i, i, j] = C44

    return (
        P0,
        eps0,
        e31,
        e15,
        e33,
        gamma_180dw,
        l_180dw,
        C_3D,
        K_3D
    )
