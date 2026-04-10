import tensorflow as tf
import numpy as np

from .support import fwd_gradients


def spontaneous_strain_3D(eps0, P0, P):

    Px = P[:, 0:1]
    Py = P[:, 1:2]
    Pz = P[:, 2:3]

    # spontaneous strain components - (the whole domain)
    P_norm_sq = Px ** 2 + Py ** 2 + Pz ** 2

    coeff_eps_sp = 1.5 * eps0 / (P0 ** 2)

    eps_sp_xx = coeff_eps_sp * (Px ** 2 - (1 / 3) * P_norm_sq)
    eps_sp_xy = tf.zeros_like(eps_sp_xx, dtype=tf.keras.backend.floatx())
    eps_sp_xz = tf.zeros_like(eps_sp_xx, dtype=tf.keras.backend.floatx())

    eps_sp_yx = tf.zeros_like(eps_sp_xx, dtype=tf.keras.backend.floatx())
    eps_sp_yy = coeff_eps_sp * (Py ** 2 - (1 / 3) * P_norm_sq)
    eps_sp_yz = tf.zeros_like(eps_sp_xx, dtype=tf.keras.backend.floatx())

    eps_sp_zx = tf.zeros_like(eps_sp_xx, dtype=tf.keras.backend.floatx())
    eps_sp_zy = tf.zeros_like(eps_sp_xx, dtype=tf.keras.backend.floatx())
    eps_sp_zz = coeff_eps_sp * (Pz ** 2 - (1 / 3) * P_norm_sq)

    eps_sp = tf.stack([
        tf.concat([eps_sp_xx, eps_sp_xy, eps_sp_xz], axis=1),
        tf.concat([eps_sp_yx, eps_sp_yy, eps_sp_yz], axis=1),
        tf.concat([eps_sp_zx, eps_sp_zy, eps_sp_zz], axis=1),
    ], axis=1)

    return eps_sp


def elastic_strain(eps_sp, eps_tot):

    eps_ela = eps_tot - eps_sp

    return eps_ela


def stress(x, y, z, eps_ela, C, e_piezo, E):

    sigma1 = tf.einsum('ijkl, nkl -> nij', C, eps_ela)

    # e_piezo assumed to be e_ijk with shape [n, i, j, k]
    e_kij = tf.transpose(e_piezo, perm=[0, 3, 1, 2])  # -> [n, k, i, j]

    sigma2 = -tf.einsum('nkij, nk -> nij', e_kij, E)   # -e_kij E_k
    sigma = sigma1 + sigma2

    sigma_xx = sigma[:, 0, 0]
    sigma_xy = sigma[:, 0, 1]
    sigma_xz = sigma[:, 0, 2]

    sigma_yx = sigma[:, 1, 0]
    sigma_yy = sigma[:, 1, 1]
    sigma_yz = sigma[:, 1, 2]

    sigma_zx = sigma[:, 2, 0]
    sigma_zy = sigma[:, 2, 1]
    sigma_zz = sigma[:, 2, 2]

    # Calculate all gradients first
    dsigma_xx_dx = fwd_gradients(sigma_xx, x)
    dsigma_xy_dy = fwd_gradients(sigma_xy, y)
    dsigma_xz_dz = fwd_gradients(sigma_xz, z)

    dsigma_yx_dx = fwd_gradients(sigma_yx, x)
    dsigma_yy_dy = fwd_gradients(sigma_yy, y)
    dsigma_yz_dz = fwd_gradients(sigma_yz, z)

    dsigma_zx_dx = fwd_gradients(sigma_zx, x)
    dsigma_zy_dy = fwd_gradients(sigma_zy, y)
    dsigma_zz_dz = fwd_gradients(sigma_zz, z)

    div_sigma_x = dsigma_xx_dx + dsigma_xy_dy + dsigma_xz_dz
    div_sigma_y = dsigma_yx_dx + dsigma_yy_dy + dsigma_yz_dz
    div_sigma_z = dsigma_zx_dx + dsigma_zy_dy + dsigma_zz_dz

    return sigma1, sigma2, sigma, div_sigma_x, div_sigma_y, div_sigma_z
