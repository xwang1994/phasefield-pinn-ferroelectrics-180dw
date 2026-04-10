import tensorflow as tf
from .support import fwd_gradients


def landau_poly(a0, a1, a2, a4, P0, P):

    Pz = P[:, 2:3]

    Psi0 = a0

    Psi1 = (a1 / P0 ** 2) * (Pz ** 2)

    dPsi1_dPz = 2. * (a1 / P0 ** 2) * (Pz)

    Psi2 = (a2 / P0 ** 4) * (Pz ** 4)

    dPsi2_dPz = 4. * (a2 / P0 ** 4) * (Pz ** 3)

    Psi4 = (a4 / P0 ** 6) * (Pz ** 6)

    dPsi4_dPz = 6. * (a4 / P0 ** 6) * (Pz ** 5)

    Psi = Psi0 + Psi1 + Psi2 + Psi4

    dPsi_dPz = (dPsi1_dPz + dPsi2_dPz + dPsi4_dPz)

    return Psi, dPsi_dPz


def Seperation_energy(G, Psi):

    H_sep = G * Psi

    return H_sep


def Gradient_operator_energy(G, l, x, P, P0):

    def safe_gradients(y, x):
        dy_dx = fwd_gradients(y, x)
        return dy_dx if dy_dx is not None else tf.zeros_like(x, dtype=y.dtype)

    Pz = P[:, 2:3]

    dPz_dx = safe_gradients(Pz, x)
    d2Pz_dx2 = safe_gradients(dPz_dx, x)

    GL_grad_z = (l ** 2) / (P0 ** 2) * d2Pz_dx2

    H_grad = (0.5 * G * (l**2) / (P0**2)) * (dPz_dx**2)

    return GL_grad_z, H_grad


def bulk_energy(C, K, eps_ela, P, E, e_piezo):

    # bulk energy density
    # elastic energy
    H_elas = 0.5 * tf.einsum('ijkl, nij, nkl -> n', C, eps_ela, eps_ela)
    H_elas = tf.reshape(H_elas, (-1, 1))

    dHelas_dP = tf.gradients(H_elas, P)[0]  # shape: [N, 3]
    if dHelas_dP is None:
        dHelas_dP = tf.zeros_like(P)

    # electric energy
    H_elec1 = - 0.5 * tf.einsum('ij,ni,nj->n', K, E, E)
    H_elec2 = - tf.reduce_sum(P * E, axis=1)
    H_elec = H_elec1 + H_elec2

    H_elec = tf.reshape(H_elec, (-1, 1))

    dHelec_dP = tf.gradients(H_elec, P)[0]
    if dHelec_dP is None:
        dHelec_dP = tf.zeros_like(P)

    H_coup = - tf.einsum('nkij,nij,nk->n', e_piezo, eps_ela, E)

    H_coup = tf.reshape(H_coup, (-1, 1))

    dHcoup_dP = tf.gradients(H_coup, P)[0]
    if dHcoup_dP is None:
        dHcoup_dP = tf.zeros_like(P)

    H_bulk = H_elas + H_elec + H_coup

    dHbulk_dP = dHelas_dP + dHcoup_dP + dHelec_dP
    dHbulk_dPx = dHbulk_dP[:, 0:1]
    dHbulk_dPy = dHbulk_dP[:, 1:2]
    dHbulk_dPz = dHbulk_dP[:, 2:3]

    return H_bulk, H_elas, H_elec, H_coup, dHbulk_dPx, dHbulk_dPy, dHbulk_dPz
