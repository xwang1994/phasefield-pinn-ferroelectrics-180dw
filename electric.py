import tensorflow as tf
from .support import fwd_gradients


def electric_field(x, y, z, phi):

    Ex = -fwd_gradients(phi, x)
    Ey = -fwd_gradients(phi, y)
    Ez = -fwd_gradients(phi, z)

    E = tf.concat([Ex, Ey, Ez], axis=1)  # shape (N, 3)

    return E


def electric_displacement(x, y, z, P, E, e_piezo, K, eps_ela):

    D1 = tf.einsum('nijk, njk -> ni', e_piezo, eps_ela)
    D2 = tf.einsum('ij, nj -> ni', K, E)

    D = D1 + D2 + P

    Dx = D[:, 0]
    Dy = D[:, 1]
    Dz = D[:, 2]

    dDx_dx = fwd_gradients(Dx, x)
    dDy_dy = fwd_gradients(Dy, y)
    dDz_dz = fwd_gradients(Dz, z)

    div_D = dDx_dx + dDy_dy + dDz_dz

    return D, div_D

