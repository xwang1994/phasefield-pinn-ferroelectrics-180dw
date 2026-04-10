import tensorflow as tf


def piezoelectric_tensor(P0, e33, e31, e15, P):
    """
    Return e_ijk(P) with shape [n,3,3,3] (axis order: i, j, k).
    """
    P = tf.cast(P, tf.float64)
    batch_size = tf.shape(P)[0]

    # |P|^2  -> [n,1]
    P_norm_sq = tf.reduce_sum(tf.square(P), axis=1, keepdims=True)  # [n,1]
    P0_3 = tf.cast(P0, tf.float64) ** 3

    # PPP = P_i P_j P_k  -> [n,i,j,k]
    PPP = tf.einsum('ni,nj,nk->nijk', P, P, P)

    # delta_ij
    I3 = tf.eye(3, dtype=tf.float64)              # [3,3]
    I3n = tf.tile(tf.expand_dims(I3, 0), [batch_size, 1, 1])  # [n,3,3]

    # δ_ij P_k  -> [n,i,j,k]
    IP  = tf.einsum('nij,nk->nijk', I3n, P)

    # P_i δ_jk  -> [n,i,j,k]
    PI  = tf.einsum('ni,njk->nijk', P, I3n)

    # δ_ik P_j  -> [n,i,j,k]
    IKP = tf.einsum('nik,nj->nijk', I3n, P)

    coeff1 = (e33 - e31 - e15) / P0_3
    e1 = coeff1 * PPP

    coeff2 = tf.reshape(P_norm_sq / P0_3, [-1, 1, 1, 1])
    e2 = coeff2 * ( e31 * IP + 0.5 * e15 * (PI + IKP) )

    return e1 + e2  # e_ijk, [n,3,3,3]
