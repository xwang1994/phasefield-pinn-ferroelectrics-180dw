import tensorflow as tf
import numpy as np
import os
import tensorflow as tf
import datetime
import csv


def fwd_gradients(Y, x):
    dummy = tf.ones_like(Y)
    G = tf.gradients(Y, x, grad_ys=dummy)
    if G[0] is None:
        raise ValueError(f"Cannot compute gradient of {Y} with respect to {x}")
    return G[0]


# ==================== Rotation Utilities: Y-axis Rotation in XZ plane ====================

def get_rotation_matrix_y(angle_degrees):

    theta_rad = np.radians(angle_degrees)
    cos_theta = tf.constant(np.cos(theta_rad), dtype=tf.float64)
    sin_theta = tf.constant(np.sin(theta_rad), dtype=tf.float64)

    R_y = tf.stack([
        [cos_theta, 0.0, sin_theta],
        [0.0, 1.0, 0.0],
        [-sin_theta, 0.0, cos_theta]
    ], axis=0)  # shape: [3, 3]
    return R_y


def rotate_vector_field(vector, R_y):

    return tf.matmul(vector, tf.transpose(R_y))


def rotate_tensor_field(tensor, R_y):

    R_T = tf.transpose(R_y)
    return tf.matmul(R_y, tf.matmul(tensor, R_T))


def adaptive_resample(model, lb, ub, r_eqn_old, n_new, N_pool=100000, batch_size=5000):

    r_pool = lb + (ub - lb) * np.random.rand(N_pool, 3)

    residual_all = []
    for i in range(0, N_pool, batch_size):
        r_batch = r_pool[i:i + batch_size]
        feed_dict = {model.r_eqn_tf: r_batch}
        res_GL_x, res_GL_y, res_GL_z, res_div_sigma, res_div_D = model.sess.run([
            model.GL_res_x,
            model.GL_res_y,
            model.GL_res_z,
            model.div_sigma_res,
            model.div_D_res
        ], feed_dict)

        res_batch = res_GL_x + res_GL_y + res_GL_z + res_div_sigma + res_div_D
        residual_all.append(res_batch.reshape(-1))

    residual = np.concatenate(residual_all, axis=0)
    topk_idx = np.argsort(-residual)[:n_new]
    r_new = r_pool[topk_idx]
    r_eqn_new = np.copy(r_eqn_old)
    r_eqn_new[:n_new] = r_new
    np.save("topk_r_eqn_points.npy", r_new)
    np.save("topk_r_eqn_residuals.npy", residual[topk_idx])

    return r_eqn_new


class ResNetPINN(tf.Module):
    def __init__(self, activation='swish', use_output_activation=False, normalize_input=True, name=None):
        super().__init__(name=name)
        self.activation_name = activation
        self.use_output_activation = use_output_activation
        self.normalize_input = normalize_input

        if activation == 'swish':
            self.activation = self.swish
        elif activation == 'tanh':
            self.activation = tf.tanh
        else:
            raise ValueError(f"Unsupported activation function: {activation}")

    @staticmethod
    def swish(x):
        return x * tf.sigmoid(x)

    def residual_net(self, X, weights, biases, input_min=None, input_max=None):
        # 输入归一化
        if self.normalize_input and (input_min is not None and input_max is not None):
            X = 2.0 * (X - input_min) / (input_max - input_min) - 1.0

        W = weights[0]
        b = biases[0]
        V = W / tf.norm(W, axis=0, keepdims=True)
        H = tf.matmul(X, V) + b
        H = self.activation(H)

        for i in range(1, len(weights) - 1):
            W = weights[i]
            b = biases[i]
            V = W / tf.norm(W, axis=0, keepdims=True)
            H_dense = tf.matmul(H, V) + b
            H_dense = self.activation(H_dense)
            H = H + H_dense

        W = weights[-1]
        b = biases[-1]
        V = W / tf.norm(W, axis=0, keepdims=True)
        out = tf.matmul(H, V) + b

        if self.use_output_activation:
            out = self.activation(out)

        return out

# ============================ Training helpers (refactored) ============================
def _build_L0_feed_dict(self, loss_sample_size):
    """Build a stable feed_dict to initialize GradNorm L0 once."""
    # Use the same sampling size as loss logging
    L0_eqn_sample = np.empty((0, self.r_eqn.shape[1] if self.N_eqn > 0 else 3))
    if self.N_eqn > 0:
        if self.r_eqn.shape[0] > loss_sample_size:
            idx = np.random.choice(self.r_eqn.shape[0], size=loss_sample_size, replace=False)
            L0_eqn_sample = self.r_eqn[idx]
        else:
            L0_eqn_sample = self.r_eqn

    L0_data_sample = np.empty((0, self.r_data.shape[1] if self.N_data > 0 else 3))
    L0_Pz_sample = np.empty((0, 1))
    if self.N_data > 0:
        if self.N_data > loss_sample_size:
            idx = np.random.choice(self.N_data, size=loss_sample_size, replace=False)
            L0_data_sample = self.r_data[idx]
            L0_Pz_sample = self.Pz_data_norm[idx]
        else:
            L0_data_sample = self.r_data
            L0_Pz_sample = self.Pz_data_norm

    tf_dict_L0 = {}

    # eqn points
    tf_dict_L0[self.x_eqn_tf] = L0_eqn_sample[:, 0:1] if L0_eqn_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_L0[self.y_eqn_tf] = L0_eqn_sample[:, 1:2] if L0_eqn_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_L0[self.z_eqn_tf] = L0_eqn_sample[:, 2:3] if L0_eqn_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)

    # data points (supervision)
    tf_dict_L0[self.x_data_tf] = L0_data_sample[:, 0:1] if L0_data_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_L0[self.y_data_tf] = L0_data_sample[:, 1:2] if L0_data_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_L0[self.z_data_tf] = L0_data_sample[:, 2:3] if L0_data_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_L0[self.Pz_data_norm_tf] = L0_Pz_sample if L0_data_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)

    return tf_dict_L0


def _make_batches(self, batch_size_eqn, batch_size_data):
    """Yield tf_dict_batch for training (eqn mini-batch + stratified supervised mini-batch)."""
    # Shuffle eqn points (slice batching)
    idx_eqn = np.random.permutation(self.N_eqn) if self.N_eqn > 0 else np.array([], dtype=np.int64)
    r_eqn_shuffled = self.r_eqn[idx_eqn] if self.N_eqn > 0 else np.empty((0, 3))

    # Define how many eqn batches
    if self.N_eqn > 0:
        slice_bs_eqn = batch_size_eqn if batch_size_eqn > 0 else self.N_eqn
        num_batches_eqn = int(np.ceil(self.N_eqn / slice_bs_eqn))
    else:
        slice_bs_eqn = 0
        num_batches_eqn = 0

    # Define how many data batches (only controls how many model updates per epoch)
    if self.N_data > 0:
        slice_bs_data = batch_size_data if batch_size_data > 0 else self.N_data
        num_batches_data = int(np.ceil(self.N_data / slice_bs_data))
    else:
        slice_bs_data = 0
        num_batches_data = 0

    num_batches = max(num_batches_eqn, num_batches_data)
    if num_batches == 0 and (self.N_eqn > 0 or self.N_data > 0):
        num_batches = 1

    for batch in range(num_batches):
        # --------------------
        # (A) eqn batch (must be non-empty)
        # --------------------
        r_eqn_batch = np.empty((0, self.r_eqn.shape[1] if self.N_eqn > 0 else 3))
        if self.N_eqn > 0:
            start = batch * slice_bs_eqn
            if start < self.N_eqn:
                end = min(start + slice_bs_eqn, self.N_eqn)
                r_eqn_batch = r_eqn_shuffled[start:end]
            else:
                # fallback sample-with-replacement to avoid empty batch
                k = min(slice_bs_eqn, self.N_eqn)
                idx_fb = np.random.choice(self.N_eqn, size=k, replace=(k > self.N_eqn))
                r_eqn_batch = self.r_eqn[idx_fb]

        # If still empty, skip (cannot compute PDE losses)
        if r_eqn_batch.shape[0] == 0:
            continue

        # --------------------
        # (B) supervised batch (stratified wall/bulk if possible)
        # --------------------
        r_data_batch = np.empty((0, self.r_data.shape[1] if self.N_data > 0 else 3))
        Pz_data_batch = np.empty((0, 1))

        # --------------------
        # (B) supervised batch
        # --------------------
        r_data_batch = np.empty((0, self.r_data.shape[1] if self.N_data > 0 else 3))
        Pz_data_batch = np.empty((0, 1))

        if self.N_data > 0:
            bs = slice_bs_data if slice_bs_data > 0 else self.N_data
            idx = np.random.choice(self.N_data, size=bs, replace=(bs > self.N_data))

            r_data_batch = self.r_data[idx, :]
            Pz_data_batch = self.Pz_data_norm[idx, :]

        # --------------------
        # (C) build tf_dict_batch
        # --------------------
        tf_dict_batch = {}

        # eqn points
        tf_dict_batch[self.x_eqn_tf] = r_eqn_batch[:, 0:1] if r_eqn_batch.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
        tf_dict_batch[self.y_eqn_tf] = r_eqn_batch[:, 1:2] if r_eqn_batch.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
        tf_dict_batch[self.z_eqn_tf] = r_eqn_batch[:, 2:3] if r_eqn_batch.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)

        # data points
        tf_dict_batch[self.x_data_tf] = r_data_batch[:, 0:1] if r_data_batch.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
        tf_dict_batch[self.y_data_tf] = r_data_batch[:, 1:2] if r_data_batch.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
        tf_dict_batch[self.z_data_tf] = r_data_batch[:, 2:3] if r_data_batch.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
        tf_dict_batch[self.Pz_data_norm_tf] = Pz_data_batch if r_data_batch.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)

        yield tf_dict_batch


def _run_one_batch(self, tf_dict_batch, tf_dict_L0, gradnorm_L0_set):
    """Run one training batch. Handles the one-time GradNorm L0 init."""
    if not gradnorm_L0_set:
        L0 = self.sess.run(self.task_losses, feed_dict=tf_dict_L0)
        self.sess.run(
            self.set_task_losses0_op,
            feed_dict={self.set_task_losses0_ph: np.array(L0, dtype=np.float64).reshape(-1)}
        )
        gradnorm_L0_set = True
        print("✅ GradNorm L0 initialized:", L0)

        # one model update right after L0 init
        self.sess.run(self.optimizer_all_gn, feed_dict=tf_dict_batch)
        return gradnorm_L0_set

    # Step A: update task weights
    self.sess.run(self.train_op_w, feed_dict=tf_dict_batch)
    # Step B: update model + (G,l,a4)
    self.sess.run(self.optimizer_all_gn, feed_dict=tf_dict_batch)
    return gradnorm_L0_set


def _make_log_sample(self, loss_sample_size):
    """Build a feed_dict for logging (sampled eqn+data)."""
    # eqn sample
    r_eqn_sample = np.empty((0, self.r_eqn.shape[1] if self.N_eqn > 0 else 3))
    if self.N_eqn > 0:
        if self.r_eqn.shape[0] > loss_sample_size:
            idx = np.random.choice(self.r_eqn.shape[0], size=loss_sample_size, replace=False)
            r_eqn_sample = self.r_eqn[idx]
        else:
            r_eqn_sample = self.r_eqn

    # data sample
    r_data_sample = np.empty((0, self.r_data.shape[1] if self.N_data > 0 else 3))
    Pz_data_sample = np.empty((0, 1))
    if self.N_data > 0:
        if self.N_data > loss_sample_size:
            idx = np.random.choice(self.N_data, size=loss_sample_size, replace=False)
            r_data_sample = self.r_data[idx]
            Pz_data_sample = self.Pz_data_norm[idx]
        else:
            r_data_sample = self.r_data
            Pz_data_sample = self.Pz_data_norm

    tf_dict_sample = {}

    tf_dict_sample[self.x_eqn_tf] = r_eqn_sample[:, 0:1] if r_eqn_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_sample[self.y_eqn_tf] = r_eqn_sample[:, 1:2] if r_eqn_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_sample[self.z_eqn_tf] = r_eqn_sample[:, 2:3] if r_eqn_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)

    tf_dict_sample[self.x_data_tf] = r_data_sample[:, 0:1] if r_data_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_sample[self.y_data_tf] = r_data_sample[:, 1:2] if r_data_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_sample[self.z_data_tf] = r_data_sample[:, 2:3] if r_data_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)
    tf_dict_sample[self.Pz_data_norm_tf] = Pz_data_sample if r_data_sample.shape[0] > 0 else np.empty((0, 1), dtype=np.float64)

    return tf_dict_sample
