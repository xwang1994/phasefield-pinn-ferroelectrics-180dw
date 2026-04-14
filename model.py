"""
@author: Xuejian Wang
@Title:
@Themes: Physics-informed neural network (PINN)
         Parameters Identification and Fields Reconstruction
         Phase-field Method
@Material: Ferroelectrics, BTO
"""

from . import material, electric, piezo, strain_stress
from . import landau, io_utils, support
import datetime
import numpy as np
import tensorflow.compat.v1 as tf
from .support import ResNetPINN
from . import support

from typing import Optional

tf.disable_v2_behavior()
tf.keras.backend.set_floatx('float64')


class PhysicsInformedNN:

    def __init__(self, r_data,
                 Pz_data_norm,
                 r_eqn,
                 layers,
                 input_min, input_max, output_min, output_max,
                 results_dir: str = "results",
                 init_G: Optional[float] = None,
                 init_l: Optional[float] = None,
                 init_a4: Optional[float] = None):

        self.layers = layers
        self.weights, self.biases = self.initialize_NN(layers)

        # ---- Stage5 secondary-field network (Net-S) ----
        layers_s = [3, 32, 32, 1]  # 先用小网络，足够了
        self.weights_s, self.biases_s = self.initialize_NN(layers_s)
        self.nn_vars_s = self.weights_s + self.biases_s

        self.net_model = ResNetPINN(activation='swish', use_output_activation=False)
        self.results_dir = results_dir

        self.r_data = r_data
        self.x_data = self.r_data[:, 0:1]
        self.y_data = self.r_data[:, 1:2]
        self.z_data = self.r_data[:, 2:3]

        self.Pz_data_norm = Pz_data_norm

        self.r_eqn = r_eqn
        self.x_eqn = self.r_eqn[:, 0:1]
        self.y_eqn = self.r_eqn[:, 1:2]
        self.z_eqn = self.r_eqn[:, 2:3]

        self.input_min = input_min
        self.input_max = input_max
        self.output_min = tf.constant(output_min, dtype=tf.float64)
        self.output_max = tf.constant(output_max, dtype=tf.float64)
        self.output_range = self.output_max - self.output_min

        # =========================input parameters: constants==========================================================
        (P0, eps0, e31, e15, e33, gamma_180dw, l_180dw, C_3D, K_3D) = material.BTO_MD()

        self.P0 = P0
        self.eps0 = eps0
        self.e31 = tf.constant(e31, dtype=tf.float64)
        self.e15 = tf.constant(e15, dtype=tf.float64)
        self.e33 = tf.constant(e33, dtype=tf.float64)
        self.C = tf.convert_to_tensor(C_3D, dtype=tf.float64)
        self.K = tf.convert_to_tensor((K_3D), dtype=tf.float64)
        self.gamma_180dw = tf.constant(gamma_180dw, dtype=tf.float64)
        self.l_180dw = tf.constant(l_180dw, dtype=tf.float64)

        # ============================input parameters: Learnable parameters ===========================================
        def _clip_np(x, lo, hi, eps=1e-6):
            return np.minimum(np.maximum(x, lo + eps), hi - eps)
        # ============================ input parameters: Learnable parameters ===========================================
        def _raw_from_value_softsign(value, vmin, vmax, eps=1e-6):
            """
            inverse of:
                y = 0.5 * (softsign(raw) + 1)
                  = 0.5 * (raw / (1+|raw|) + 1)
                value = vmin + (vmax-vmin) * y

            softsign inverse:
                s = raw / (1+|raw|),  s in (-1,1)
                raw = s / (1-|s|)
            """
            value = float(value)
            value = _clip_np(value, vmin, vmax, eps=eps)

            y = (value - vmin) / (vmax - vmin)
            s = 2.0 * y - 1.0

            s = np.clip(s, -1.0 + eps, 1.0 - eps)
            raw = s / (1.0 - np.abs(s))
            return tf.constant([raw], dtype=tf.float64)

        def _raw_from_positive_value_log(value, name="param"):
            """
            inverse of:
                value = exp(raw)
            """
            value = float(value)
            if value <= 0.0:
                raise ValueError("{} must be > 0 for log-parameterization, got {}".format(name, value))
            return tf.constant([np.log(value)], dtype=tf.float64)

        def _raw_from_positive_value_softplus(value, name="param", eps=1e-12):
            value = float(value)
            if value <= 0.0:
                raise ValueError("{} must be > 0 for softplus-parameterization, got {}".format(name, value))

            # inverse softplus: raw = log(exp(value) - 1)
            # use expm1 for numerical stability
            raw = np.log(np.expm1(value) + eps)
            return tf.constant([raw], dtype=tf.float64)

        # a4  (bounded in [a4_min, a4_max] by softsign mapping)
        self.a4_min = 1.5
        self.a4_max = 2.0

        if init_a4 is None:
            raw_a4_init = tf.random.normal(shape=[1], dtype=tf.float64)
        else:
            raw_a4_init = _raw_from_value_softsign(init_a4, self.a4_min, self.a4_max)

        self.raw_a4 = tf.Variable(raw_a4_init, dtype=tf.float64, name='raw_a4')

        softsign_a4 = self.raw_a4 / (1.0 + tf.sqrt(self.raw_a4**2 + 1e-12))
        self.a4 = self.a4_min + (self.a4_max - self.a4_min) * 0.5 * (softsign_a4 + 1.0)

        self.a1 = self.a4 - 2.0
        self.a2 = 1.0 - 2.0 * self.a4
        self.a0 = 0.0

        # direct -------------------------------------------------------------------------------------------------------
        def _direct_positive_init(value, name="param"):
            value = float(value)
            if value <= 0.0:
                raise ValueError("{} must be > 0 for direct-parameterization, got {}".format(name, value))
            return tf.constant([value], dtype=tf.float64)

        # lower bounds for direct + clip
        self.G_min = tf.constant(0.1, dtype=tf.float64, name='G_min')
        self.l_min = tf.constant(0.1, dtype=tf.float64, name='l_min')

        # G  (directly train physical G, then clip to stay positive)
        if init_G is None:
            G_init = tf.constant([1.0], dtype=tf.float64)
        else:
            G_init = _direct_positive_init(init_G, name="G")

        self.raw_G = tf.Variable(G_init, dtype=tf.float64, name='raw_G')  # keep old name for compatibility
        self.G = tf.identity(self.raw_G, name='G')

        # l  (directly train physical l, then clip to stay positive)
        if init_l is None:
            l_init = tf.constant([1.0], dtype=tf.float64)
        else:
            l_init = _direct_positive_init(init_l, name="l")

        self.raw_l = tf.Variable(l_init, dtype=tf.float64, name='raw_l')  # keep old name for compatibility
        self.l = tf.identity(self.raw_l, name='l')
        # =======================================Build Placeholder =====================================================
        # supervision placeholder
        self.x_data_tf = tf.placeholder(tf.float64, shape=(None, 1))
        self.y_data_tf = tf.placeholder(tf.float64, shape=(None, 1))
        self.z_data_tf = tf.placeholder(tf.float64, shape=(None, 1))
        self.r_data_tf = tf.concat([self.x_data_tf, self.y_data_tf, self.z_data_tf], axis=1)

        self.Pz_data_norm_tf = tf.placeholder(tf.float64, shape=(None, 1))
        # equation placeholder
        self.x_eqn_tf = tf.placeholder(tf.float64, shape=(None, 1))
        self.y_eqn_tf = tf.placeholder(tf.float64, shape=(None, 1))
        self.z_eqn_tf = tf.placeholder(tf.float64, shape=(None, 1))
        self.r_eqn_tf = tf.concat([self.x_eqn_tf, self.y_eqn_tf, self.z_eqn_tf], axis=1)

        # ---- warmup factor for Step3 (runtime-fed) ----
        self.alpha_warm_tf = tf.placeholder(tf.float64, shape=(), name='alpha_warm')
        # ==============================================================================================================

        # -----------------------------
        # runtime-adjustable data weight
        # -----------------------------
        self.w_data0 = tf.constant(1e3, dtype=tf.float64)

        self.w_data_runtime = tf.Variable(
            initial_value=1e3,
            dtype=tf.float64,
            trainable=False,
            name='w_data_runtime'
        )

        self.w_data_set_ph = tf.placeholder(tf.float64, shape=(), name='w_data_set_ph')
        self.w_data_set_op = tf.assign(self.w_data_runtime, self.w_data_set_ph)

        self.w_data_add_ph = tf.placeholder(tf.float64, shape=(), name='w_data_add_ph')
        self.w_data_add_op = tf.assign_add(self.w_data_runtime, self.w_data_add_ph)

        self.w_data_fixed = self.w_data_runtime
        self.w_data_fixed1 = self.w_data_runtime

        # weight for stage 1, 2
        self.w_GL1 = tf.constant(1.0, dtype=tf.float64)
        self.w_GL2 = tf.constant(1.0, dtype=tf.float64)
        self.w_gamma2 = tf.constant(1, dtype=tf.float64)
        self.w_BL_elec2 = tf.constant(1, dtype=tf.float64)
        self.w_BL_mech2 = tf.constant(1, dtype=tf.float64)

        # weight for stage 3, 4
        self.w_stress_mean = tf.constant(1, dtype=tf.float64)
        self.w_stress_xx = tf.constant(1, dtype=tf.float64)
        self.w_stress_yy = tf.constant(1, dtype=tf.float64)
        self.w_gamma = tf.constant(1, dtype=tf.float64)

        # weight for stage 5
        self.w_BL_mech5 = tf.constant(1e1, dtype=tf.float64)
        self.w_BL_elec5 = tf.constant(1.0, dtype=tf.float64)
        self.w_stress_mean5 = tf.constant(1e1, dtype=tf.float64)
        self.w_stress_xx5 = tf.constant(1e2, dtype=tf.float64)
        self.w_stress_yy5 = tf.constant(1e1, dtype=tf.float64)

        # ============================ MD data informed neural networks ================================================
        self.output_data_norm = self.net_model.residual_net(X=self.r_data_tf,
                                                            weights=self.weights, biases=self.biases,
                                                            input_min=self.input_min,
                                                            input_max=self.input_max)
        self.Pz_data_norm_pred = tf.tanh(self.output_data_norm[:, 0:1])

        # calculate data loss by Normalization values
        self.loss_data_raw = tf.reduce_mean(tf.square(self.Pz_data_norm_tf - self.Pz_data_norm_pred))
        # ============================ Physics "informed" neural networks (Start) ======================================

        # ===== Part 1: phase-field PDEs Start =====
        self.output_eqn_norm = self.net_model.residual_net(X=self.r_eqn_tf,
                                                           weights=self.weights, biases=self.biases,
                                                           input_min=self.input_min,
                                                           input_max=self.input_max)
        self.Pz_eqn_norm_pred = tf.tanh(self.output_eqn_norm[:, 0:1])
        self.eps0_eqn_norm_pred = self.output_eqn_norm[:, 1:2]

        self.eps0_eqn_pred = (self.eps0_eqn_norm_pred + 1.0) * self.output_range[1:2] / 2.0 + self.output_min[1:2]

        # Denormalize predictions at the equation points for physical loss calculations
        self.Pz_eqn_pred = self.Pz_eqn_norm_pred
        self.Px_eqn_pred = tf.zeros_like(self.Pz_eqn_pred, dtype=tf.float64)
        self.Py_eqn_pred = tf.zeros_like(self.Pz_eqn_pred, dtype=tf.float64)
        self.P_eqn_pred = tf.concat([self.Px_eqn_pred, self.Py_eqn_pred, self.Pz_eqn_pred], axis=1)

        # ============================================================
        # Stage5: frozen Net-P + trainable Net-S(eps0)
        # ============================================================

        # Use the original polarization network output directly.
        # Net-P will be frozen in Stage5 because Stage5 optimizer does NOT update self.nn_vars.
        self.Px_eqn_stage5_pred = self.Px_eqn_pred
        self.Py_eqn_stage5_pred = self.Py_eqn_pred
        self.Pz_eqn_stage5_pred = self.Pz_eqn_pred
        self.P_stage5_pred = self.P_eqn_pred

        # 2) Net-S only predicts eps0
        self.output_stage5_norm = self.net_model.residual_net(
            X=self.r_eqn_tf,
            weights=self.weights_s,
            biases=self.biases_s,
            input_min=self.input_min,
            input_max=self.input_max
        )

        self.eps0_stage5_norm_pred = self.output_stage5_norm[:, 0:1]
        self.eps0_stage5_pred = (self.eps0_stage5_norm_pred + 1.0) * self.output_range[1:2] / 2.0 + self.output_min[1:2]

        # -----------------------------
        # Masks for normalized Pz in [-1, 1]
        # -----------------------------
        tol_domain = tf.constant(0.05, dtype=tf.float64)  # domain threshold around ±1 (try 0.05~0.10)
        tol_zero = tf.constant(0.05, dtype=tf.float64)  # near 0 (DW center-ish)

        self.mask_Pz_max = tf.less(tf.abs(self.Pz_eqn_pred - self.P0), tol_domain)  # near +1
        self.mask_Pz_min = tf.less(tf.abs(self.Pz_eqn_pred + self.P0), tol_domain)  # near -1
        self.mask_Pz_zero = tf.less(tf.abs(self.Pz_eqn_pred), tol_zero)  # near 0

        self.mask_domain = tf.logical_or(self.mask_Pz_max, self.mask_Pz_min)
        self.mask_domain_wall = tf.logical_not(self.mask_domain)

        # 1d mask
        self.mask_domain_1d = tf.reshape(self.mask_domain, [-1])
        self.mask_domain_wall_1d = tf.reshape(self.mask_domain_wall, [-1])
        self.mask_Pz_zero_1d = tf.reshape(self.mask_Pz_zero, [-1])

        # mean value
        def safe_mean(t):
            t1 = tf.reshape(t, [-1])
            return tf.cond(
                tf.greater(tf.size(t1), 0),
                lambda: tf.reduce_mean(t1),
                lambda: tf.constant(0.0, dtype=tf.float64)
            )

        # electric field
        zE = tf.zeros_like(self.Pz_eqn_pred, dtype=tf.float64)

        self.Ex_eqn_pred = zE
        self.Ey_eqn_pred = zE
        self.Ez_eqn_pred = zE
        self.E_eqn_pred = tf.concat([self.Ex_eqn_pred, self.Ey_eqn_pred, self.Ez_eqn_pred], axis=1)

        # spontaneous strain
        self.eps_sp_eqn_pred = strain_stress.spontaneous_strain_3D(eps0=self.eps0,
                                                                            P0=self.P0,
                                                                            P=self.P_eqn_pred
                                                                            )

        self.eps_sp_xx_eqn_pred = self.eps_sp_eqn_pred[:, 0, 0:1]
        self.eps_sp_yy_eqn_pred = self.eps_sp_eqn_pred[:, 1, 1:2]
        self.eps_sp_zz_eqn_pred = self.eps_sp_eqn_pred[:, 2, 2:3]

        self.eps_tot_xx_eqn_pred = safe_mean(self.eps_sp_xx_eqn_pred) + self.eps0_eqn_pred  # [N,1]
        zN = tf.zeros_like(self.eps_sp_xx_eqn_pred)
        self.eps_sp_yy_mean = safe_mean(self.eps_sp_yy_eqn_pred)
        self.eps_sp_zz_mean = safe_mean(self.eps_sp_zz_eqn_pred)

        self.eps_tot_yy_eqn_pred = zN + self.eps_sp_yy_mean
        self.eps_tot_zz_eqn_pred = zN + self.eps_sp_zz_mean
        self.eps_tot_xy_eqn_pred = zN
        self.eps_tot_xz_eqn_pred = zN
        self.eps_tot_yz_eqn_pred = zN

        # total strain
        self.eps_tot_eqn_pred = tf.stack([
            tf.concat([self.eps_tot_xx_eqn_pred, self.eps_tot_xy_eqn_pred, self.eps_tot_xz_eqn_pred], axis=1),
            tf.concat([self.eps_tot_xy_eqn_pred, self.eps_tot_yy_eqn_pred, self.eps_tot_yz_eqn_pred], axis=1),
            tf.concat([self.eps_tot_xz_eqn_pred, self.eps_tot_yz_eqn_pred, self.eps_tot_zz_eqn_pred], axis=1)
        ], axis=1)

        # elastic strain
        self.eps_ela_eqn_pred = strain_stress.elastic_strain(eps_sp=self.eps_sp_eqn_pred,
                                                                      eps_tot=self.eps_tot_eqn_pred
                                                                      )

        # piezoelectric tensor
        self.e_piezo_eqn_pred = piezo.piezoelectric_tensor(P0=self.P0,
                                                                    e33=self.e33,
                                                                    e31=self.e31,
                                                                    e15=self.e15,
                                                                    P=self.P_eqn_pred
                                                                    )

        # stress
        (self.sigma1_eqn_pred,
         self.sigma2_eqn_pred,
         self.sigma_eqn_pred,
         self.div_sigma_x_pred,
         self.div_sigma_y_pred,
         self.div_sigma_z_pred) = strain_stress.stress(x=self.x_eqn_tf,
                                                                y=self.y_eqn_tf,
                                                                z=self.z_eqn_tf,
                                                                eps_ela=self.eps_ela_eqn_pred,
                                                                C=self.C,
                                                                e_piezo=self.e_piezo_eqn_pred,
                                                                E=self.E_eqn_pred
                                                                )

        # electric displacement
        self.D_eqn_pred, self.div_D_pred = electric.electric_displacement(x=self.x_eqn_tf,
                                                                                   y=self.y_eqn_tf,
                                                                                   z=self.z_eqn_tf,
                                                                                   P=self.P_eqn_pred,
                                                                                   E=self.E_eqn_pred,
                                                                                   e_piezo=self.e_piezo_eqn_pred,
                                                                                   K=self.K,
                                                                                   eps_ela=self.eps_ela_eqn_pred
                                                                                   )

        # energy density
        (self.Psi_eqn_pred, self.dPsi_dPz_eqn_pred) = landau.landau_poly(a0=self.a0,
                                                                              a1=self.a1,
                                                                              a2=self.a2,
                                                                              a4=self.a4,
                                                                              P0=self.P0,
                                                                              P=self.P_eqn_pred
                                                                              )

        self.H_sep_eqn_pred = landau.Seperation_energy(G=self.G,
                                                            Psi=self.Psi_eqn_pred
                                                            )

        self.GL_grad_z, self.H_grad_eqn_pred = landau.Gradient_operator_energy(G=self.G,
                                                                                    l=self.l,
                                                                                    P0=self.P0,
                                                                                    P=self.P_eqn_pred,
                                                                                    x=self.x_eqn_tf
                                                                                    )

        (self.H_bulk_eqn_pred,
         self.H_elas_eqn_pred,
         self.H_elec_eqn_pred,
         self.H_coup_eqn_pred,
         _, _,
         self.dHbulk_dPz_eqn_pred) = landau.bulk_energy(C=self.C,
                                                            K=self.K,
                                                            eps_ela=self.eps_ela_eqn_pred,
                                                            P=self.P_eqn_pred,
                                                            E=self.E_eqn_pred,
                                                            e_piezo=self.e_piezo_eqn_pred
                                                            )
        # =====  Part 1: phase-field PDEs End =====

        # ===== Part 2: Loss Function construct Start =====

        # [2.1.1] loss from G-L equation ----------
        self.GL_left1 = self.GL_grad_z
        self.GL_right1 = self.dPsi_dPz_eqn_pred

        self.GL_left2 = self.GL_grad_z
        self.GL_right21 = self.dPsi_dPz_eqn_pred
        self.GL_right22 = self.dHbulk_dPz_eqn_pred / self.G

        self.GL_res_z1 = tf.square(self.GL_left1 - self.GL_right1)
        self.GL_res_z = tf.square(self.GL_left2 - self.GL_right21 - self.GL_right22)

        self.loss_GL_raw1 = tf.reduce_mean(self.GL_res_z1)
        self.loss_GL_raw = tf.reduce_mean(self.GL_res_z)

        self.loss_GL_effective1 = self.w_GL1 * self.loss_GL_raw1  # used in stage 1
        self.loss_GL_effective2 = self.w_GL2 * self.loss_GL_raw # used in stage 2

        # [2.1.2] loss from balance equation ----------
        # loss from mechanical balance equation ===================
        self.div_sigma_x_res = tf.square(self.div_sigma_x_pred)
        self.div_sigma_y_res = tf.square(self.div_sigma_y_pred)
        self.div_sigma_z_res = tf.square(self.div_sigma_z_pred)
        self.loss_BL_mech_x = tf.reduce_mean(self.div_sigma_x_res)
        self.loss_BL_mech_y = tf.reduce_mean(self.div_sigma_y_res)
        self.loss_BL_mech_z = tf.reduce_mean(self.div_sigma_z_res)

        self.loss_BL_mech_raw = self.loss_BL_mech_x + self.loss_BL_mech_y + self.loss_BL_mech_z

        # effective loss of mechanical BL for stage 2 (warm-up)
        self.loss_BL_mech_effective2 = self.w_BL_mech2 * self.loss_BL_mech_raw # used in stage 2

        # loss from electrostatic balance equation =================
        self.div_D_res = tf.square(self.div_D_pred)
        self.loss_BL_elec_raw = tf.reduce_mean(self.div_D_res)

        # # effective loss of electrostatic BL for stage 2 (warm-up)
        self.loss_BL_elec_effective2 = self.w_BL_elec2 * self.loss_BL_elec_raw # used in stage 2
        # --------------------------------------------------------------------------------------------------------------

        # [2.2.1] loss from mean.(stress): The average stress over the whole box should be ~ zero -----
        sxx = self.sigma_eqn_pred[:, 0, 0:1]
        syy = self.sigma_eqn_pred[:, 1, 1:2]
        szz = self.sigma_eqn_pred[:, 2, 2:3]
        sxy = self.sigma_eqn_pred[:, 0, 1:2]
        sxz = self.sigma_eqn_pred[:, 0, 2:3]
        syz = self.sigma_eqn_pred[:, 1, 2:3]

        self.sxx_mean = safe_mean(sxx)
        self.syy_mean = safe_mean(syy)
        self.szz_mean = safe_mean(szz)

        self.sxy_mean = safe_mean(sxy)
        self.sxz_mean = safe_mean(sxz)
        self.syz_mean = safe_mean(syz)

        self.loss_stress_mean_normal = (tf.square(self.sxx_mean) +
                                       tf.square(self.syy_mean) +
                                       tf.square(self.szz_mean)
                                       )

        self.loss_stress_mean_shear = (tf.square(self.sxy_mean) +
                                      tf.square(self.sxz_mean) +
                                      tf.square(self.syz_mean)
                                      )

        self.loss_mean_stress_raw = self.loss_stress_mean_normal + self.loss_stress_mean_shear

        # effective loss for stage 3,4
        self.loss_mean_stress_effective = self.w_stress_mean * self.loss_mean_stress_raw
        # --------------------------------------------------------------------------------------------------------------

        # [2.2] ------------------------------------------------
        self.sxx_flat = tf.reshape(sxx, [-1])  # (N,)
        self.syy_flat = tf.reshape(syy, [-1])  # (N,)

        # ---- (A) ----
        self.cnt_all = tf.cast(tf.maximum(tf.size(self.sxx_flat), 1), tf.float64)
        self.loss_stress_xx_raw = tf.reduce_sum(tf.square(self.sxx_flat)) / self.cnt_all

        # ---- (B) ----
        self.syy_domain = tf.boolean_mask(self.syy_flat, self.mask_domain_1d)  # (M,)
        self.cnt_domain = tf.cast(tf.maximum(tf.size(self.syy_domain), 1), tf.float64)
        self.loss_stress_yy_raw = tf.reduce_sum(tf.square(self.syy_domain)) / self.cnt_domain

        # ---- combine ----
        self.loss_stress_xx_effective = self.w_stress_xx * self.loss_stress_xx_raw # used in stage 3, 4
        self.loss_stress_yy_effective = self.w_stress_yy * self.loss_stress_yy_raw # used in stage 3, 4
        # --------------------------------------------------------------------------------------------------------------

        # (2.3) Fixed data term ----------------------------------------------------------------------------------------
        self.loss_data_effective = self.w_data_fixed * self.loss_data_raw

        self.loss_data_effective1 = self.w_data_fixed1 * self.loss_data_raw
        #---------------------------------------------------------------------------------------------------------------

        # (2.4) Fixed energy term
        self.H_tot_eqn_pred = self.H_bulk_eqn_pred + self.H_sep_eqn_pred + self.H_grad_eqn_pred  # (N,1)

        X = self.x_eqn_tf  # wall-normal direction for 180DW
        X_min = tf.constant(self.input_min[0], dtype=tf.float64)
        X_max = tf.constant(self.input_max[0], dtype=tf.float64)
        Lx = X_max - X_min

        # ---- 1) binning along x ----
        Nx_bin = tf.constant(200, dtype=tf.int64)
        dx = tf.cast(Lx, tf.float64) / tf.cast(Nx_bin, tf.float64)

        xi = tf.reshape((X - X_min) / (dx + 1e-30), [-1])
        bin_id = tf.cast(tf.floor(xi), tf.int64)
        bin_id = tf.clip_by_value(bin_id, 0, Nx_bin - 1)

        H_flat = tf.reshape(self.H_tot_eqn_pred, [-1])

        H_bin = tf.math.unsorted_segment_mean(H_flat, bin_id, Nx_bin)

        ones = tf.ones_like(H_flat, dtype=tf.float64)
        cnt_bin = tf.math.unsorted_segment_sum(ones, bin_id, Nx_bin)
        valid_bin = cnt_bin > 0.0

        H_bin_valid = tf.boolean_mask(H_bin, valid_bin)
        H_bin_valid = tf.cond(
            tf.greater(tf.size(H_bin_valid), 0),
            lambda: H_bin_valid,
            lambda: tf.zeros([1], dtype=tf.float64)
        )

        # ---- 2) far-field reference from left/right bins ----
        eta = tf.constant(0.15, dtype=tf.float64)
        n_left = tf.cast(tf.maximum(tf.constant(1.0, dtype=tf.float64),
                                    eta * tf.cast(Nx_bin, tf.float64)), tf.int64)
        n_right = n_left

        bin_idx = tf.range(Nx_bin, dtype=tf.int64)
        left_mask = bin_idx < n_left
        right_mask = bin_idx >= (Nx_bin - n_right)

        left_valid = tf.boolean_mask(H_bin, tf.logical_and(left_mask, valid_bin))
        right_valid = tf.boolean_mask(H_bin, tf.logical_and(right_mask, valid_bin))

        left_ref = safe_mean(left_valid)
        right_ref = safe_mean(right_valid)
        H_ref = 0.5 * (left_ref + right_ref)

        # ---- 3) integrate excess energy along x ----
        excess_valid = tf.boolean_mask(H_bin - H_ref, valid_bin)
        self.gamma_pred = dx * safe_mean(excess_valid) * tf.cast(tf.size(excess_valid), tf.float64)

        # loss
        self.loss_gamma_raw = tf.square(self.gamma_pred - self.gamma_180dw)
        self.loss_gamma_effective2 = self.w_gamma2 * self.loss_gamma_raw
        self.loss_gamma_effective = self.w_gamma * self.loss_gamma_raw
        # --------------------------------------------------------------------------------------------------------------

        # Non-GN and simplified GL residual term for Stage-1 =========================================================
        self.loss_total_effective1 = (self.loss_data_effective1 +
                                      self.loss_GL_effective1
                                      )

        # warm-up stage Stage-2 =========================================================================
        self.loss_total_effective2 = (self.loss_data_effective +
                                      self.alpha_warm_tf * (self.loss_GL_effective2 +
                                                            self.loss_BL_elec_effective2 +
                                                            self.loss_BL_mech_effective2 +
                                                            self.loss_stress_xx_effective +
                                                            self.loss_stress_yy_effective +
                                                            self.loss_mean_stress_effective +
                                                            self.loss_gamma_effective
                                                            )
                                      )
        # =======================================================================================================

        # Everything used in Stage 5 ===================================================================================
        # spontaneous strain from frozen Pz
        self.eps_sp_stage5_pred = strain_stress.spontaneous_strain_3D(
            eps0=self.eps0,
            P0=self.P0,
            P=self.P_stage5_pred
        )

        self.eps_sp_xx_stage5_pred = self.eps_sp_stage5_pred[:, 0, 0:1]
        self.eps_sp_yy_stage5_pred = self.eps_sp_stage5_pred[:, 1, 1:2]
        self.eps_sp_zz_stage5_pred = self.eps_sp_stage5_pred[:, 2, 2:3]

        self.eps_tot_xx_stage5_pred = safe_mean(self.eps_sp_xx_stage5_pred) + self.eps0_stage5_pred
        zN5 = tf.zeros_like(self.eps_sp_xx_stage5_pred)

        self.eps_sp_yy_stage5_mean = safe_mean(self.eps_sp_yy_stage5_pred)
        self.eps_sp_zz_stage5_mean = safe_mean(self.eps_sp_zz_stage5_pred)

        self.eps_tot_yy_stage5_pred = zN5 + self.eps_sp_yy_stage5_mean
        self.eps_tot_zz_stage5_pred = zN5 + self.eps_sp_zz_stage5_mean
        self.eps_tot_xy_stage5_pred = zN5
        self.eps_tot_xz_stage5_pred = zN5
        self.eps_tot_yz_stage5_pred = zN5

        self.eps_tot_stage5_pred = tf.stack([
            tf.concat([self.eps_tot_xx_stage5_pred, self.eps_tot_xy_stage5_pred, self.eps_tot_xz_stage5_pred], axis=1),
            tf.concat([self.eps_tot_xy_stage5_pred, self.eps_tot_yy_stage5_pred, self.eps_tot_yz_stage5_pred], axis=1),
            tf.concat([self.eps_tot_xz_stage5_pred, self.eps_tot_yz_stage5_pred, self.eps_tot_zz_stage5_pred], axis=1)
        ], axis=1)

        self.eps_ela_stage5_pred = strain_stress.elastic_strain(
            eps_sp=self.eps_sp_stage5_pred,
            eps_tot=self.eps_tot_stage5_pred
        )

        self.e_piezo_stage5_pred = piezo.piezoelectric_tensor(
            P0=self.P0,
            e33=self.e33,
            e31=self.e31,
            e15=self.e15,
            P=self.P_stage5_pred
        )

        (self.sigma1_stage5_pred,
         self.sigma2_stage5_pred,
         self.sigma_stage5_pred,
         self.div_sigma_x_stage5_pred,
         self.div_sigma_y_stage5_pred,
         self.div_sigma_z_stage5_pred) = strain_stress.stress(
            x=self.x_eqn_tf,
            y=self.y_eqn_tf,
            z=self.z_eqn_tf,
            eps_ela=self.eps_ela_stage5_pred,
            C=self.C,
            e_piezo=self.e_piezo_stage5_pred,
            E=self.E_eqn_pred
        )

        self.D_stage5_pred, self.div_D_stage5_pred = electric.electric_displacement(
            x=self.x_eqn_tf,
            y=self.y_eqn_tf,
            z=self.z_eqn_tf,
            P=self.P_stage5_pred,
            E=self.E_eqn_pred,
            e_piezo=self.e_piezo_stage5_pred,
            K=self.K,
            eps_ela=self.eps_ela_stage5_pred
        )

        (self.Psi_stage5_pred, self.dPsi_dPz_stage5_pred) = landau.landau_poly(
            a0=self.a0,
            a1=self.a1,
            a2=self.a2,
            a4=self.a4,
            P0=self.P0,
            P=self.P_stage5_pred
        )

        self.H_sep_stage5_pred = landau.Seperation_energy(
            G=self.G,
            Psi=self.Psi_stage5_pred
        )

        self.GL_grad_z_stage5, self.H_grad_stage5_pred = landau.Gradient_operator_energy(
            G=self.G,
            l=self.l,
            P0=self.P0,
            P=self.P_stage5_pred,
            x=self.x_eqn_tf
        )

        (self.H_bulk_stage5_pred,
         self.H_elas_stage5_pred,
         self.H_elec_stage5_pred,
         self.H_coup_stage5_pred,
         _,
         _,
         self.dHbulk_dPz_stage5_pred) = landau.bulk_energy(
            C=self.C,
            K=self.K,
            eps_ela=self.eps_ela_stage5_pred,
            P=self.P_stage5_pred,
            E=self.E_eqn_pred,
            e_piezo=self.e_piezo_stage5_pred
        )

        # ---- Stage5 stress losses ----
        sxx5 = self.sigma_stage5_pred[:, 0, 0:1]
        syy5 = self.sigma_stage5_pred[:, 1, 1:2]
        szz5 = self.sigma_stage5_pred[:, 2, 2:3]
        sxy5 = self.sigma_stage5_pred[:, 0, 1:2]
        sxz5 = self.sigma_stage5_pred[:, 0, 2:3]
        syz5 = self.sigma_stage5_pred[:, 1, 2:3]

        self.sxx_mean_stage5 = safe_mean(sxx5)
        self.syy_mean_stage5 = safe_mean(syy5)
        self.szz_mean_stage5 = safe_mean(szz5)
        self.sxy_mean_stage5 = safe_mean(sxy5)
        self.sxz_mean_stage5 = safe_mean(sxz5)
        self.syz_mean_stage5 = safe_mean(syz5)

        self.loss_mean_stress_raw_stage5 = (
                tf.square(self.sxx_mean_stage5) +
                tf.square(self.syy_mean_stage5) +
                tf.square(self.szz_mean_stage5) +
                tf.square(self.sxy_mean_stage5) +
                tf.square(self.sxz_mean_stage5) +
                tf.square(self.syz_mean_stage5)
        )

        self.sxx_flat_stage5 = tf.reshape(sxx5, [-1])
        self.syy_flat_stage5 = tf.reshape(syy5, [-1])

        self.cnt_all_stage5 = tf.cast(tf.maximum(tf.size(self.sxx_flat_stage5), 1), tf.float64)
        self.loss_stress_xx_raw_stage5 = tf.reduce_sum(tf.square(self.sxx_flat_stage5)) / self.cnt_all_stage5

        self.mask_Pz_max_stage5 = tf.less(tf.abs(self.Pz_eqn_stage5_pred - self.P0), tol_domain)
        self.mask_Pz_min_stage5 = tf.less(tf.abs(self.Pz_eqn_stage5_pred + self.P0), tol_domain)
        self.mask_domain_stage5 = tf.logical_or(self.mask_Pz_max_stage5, self.mask_Pz_min_stage5)
        self.mask_domain_1d_stage5 = tf.reshape(self.mask_domain_stage5, [-1])

        self.syy_domain_stage5 = tf.boolean_mask(self.syy_flat_stage5, self.mask_domain_1d_stage5)
        self.cnt_domain_stage5 = tf.cast(tf.maximum(tf.size(self.syy_domain_stage5), 1), tf.float64)
        self.loss_stress_yy_raw_stage5 = tf.reduce_sum(tf.square(self.syy_domain_stage5)) / self.cnt_domain_stage5

        self.loss_BL_mech_raw_stage5 = (
                tf.reduce_mean(tf.square(self.div_sigma_x_stage5_pred)) +
                tf.reduce_mean(tf.square(self.div_sigma_y_stage5_pred)) +
                tf.reduce_mean(tf.square(self.div_sigma_z_stage5_pred))
        )

        self.loss_BL_elec_raw_stage5 = tf.reduce_mean(tf.square(self.div_D_stage5_pred))

        self.loss_total_effective5 = (
                self.w_BL_mech5 * self.loss_BL_mech_raw_stage5 +
                self.w_BL_elec5 * self.loss_BL_elec_raw_stage5 +
                self.w_stress_mean5 * self.loss_mean_stress_raw_stage5 +
                self.w_stress_xx5 * self.loss_stress_xx_raw_stage5 +
                self.w_stress_yy5 * self.loss_stress_yy_raw_stage5
        )
        # Everything used in Stage 5 End ===============================================================================

        # =============================================== GN =============================================
        # setup task list
        self.task_losses = [self.loss_GL_raw, self.loss_BL_elec_raw, self.loss_BL_mech_raw]
        self.num_tasks = 3

        # ---- (1) trainable raw logits for task weights ----
        self.raw_task_w = tf.Variable(tf.zeros([self.num_tasks], dtype=tf.float64), name='raw_task_w')

        # ---- (2) softmax normalization for task weights ----
        # temperature: smaller -> sharper (more extreme weights); larger -> smoother
        self.w_softmax_tau = tf.constant(0.15, dtype=tf.float64, name='w_softmax_tau')

        # clip logits to avoid overflow when training gets wild
        raw_w_clip = tf.clip_by_value(self.raw_task_w, -20.0, 20.0)

        w_prob_soft = tf.nn.softmax(raw_w_clip / self.w_softmax_tau)

        w_floor = tf.constant(0.10, dtype=tf.float64)  # 每个任务至少占 10% 的概率质量
        uniform_prob = tf.ones_like(w_prob_soft, dtype=tf.float64) / tf.cast(self.num_tasks, tf.float64)

        w_prob = (1.0 - self.num_tasks * w_floor) * w_prob_soft + self.num_tasks * w_floor * uniform_prob

        self.task_w_norm = self.num_tasks * w_prob

        # explicit task weights for logging/debug
        self.w_GL = self.task_w_norm[0]
        self.w_elec = self.task_w_norm[1]
        self.w_mech = self.task_w_norm[2]

        # ---- (3) weighted physics tasks (explicit) ----
        self.loss_GL_effective = self.w_GL * self.loss_GL_raw
        self.loss_BL_elec_effective = self.w_elec * self.loss_BL_elec_raw
        self.loss_BL_mech_effective = self.w_mech * self.loss_BL_mech_raw

        self.loss_tasks_effective = (self.loss_GL_effective +
                                     self.loss_BL_elec_effective +
                                     self.loss_BL_mech_effective
                                     )

        # ---- (4) total loss used for training model/params under GradNorm weights ----
        self.loss_hard_effective34 = tf.squeeze(self.loss_mean_stress_effective +
                                                self.loss_stress_xx_effective +
                                                self.loss_stress_yy_effective +
                                                self.loss_gamma_effective
                                                )

        self.loss_total_effective34 = tf.squeeze(self.loss_data_effective +
                                                 self.loss_tasks_effective +
                                                 self.loss_hard_effective34
                                                 )

        # ============================================================
        # Per-loss gradients w.r.t. trainable physical parameters
        # monitor gradients of each individual loss to raw_G / raw_l / raw_a4
        # ============================================================
        def _safe_single_grad(loss_tensor, var_tensor):
            g = tf.gradients(loss_tensor, var_tensor)[0]
            return tf.zeros_like(var_tensor) if g is None else g

        # -------- core raw losses --------
        self.dloss_data_dG_rawvar   = _safe_single_grad(self.loss_data_raw,      self.raw_G)
        self.dloss_data_dl_rawvar   = _safe_single_grad(self.loss_data_raw,      self.raw_l)
        self.dloss_data_da4_rawvar  = _safe_single_grad(self.loss_data_raw,      self.raw_a4)

        self.dloss_GL_dG_rawvar     = _safe_single_grad(self.loss_GL_raw,           self.raw_G)
        self.dloss_GL_dl_rawvar     = _safe_single_grad(self.loss_GL_raw,           self.raw_l)
        self.dloss_GL_da4_rawvar    = _safe_single_grad(self.loss_GL_raw,           self.raw_a4)

        self.dloss_BL_elec_dG_rawvar  = _safe_single_grad(self.loss_BL_elec_raw,    self.raw_G)
        self.dloss_BL_elec_dl_rawvar  = _safe_single_grad(self.loss_BL_elec_raw,    self.raw_l)
        self.dloss_BL_elec_da4_rawvar = _safe_single_grad(self.loss_BL_elec_raw,    self.raw_a4)

        self.dloss_BL_mech_dG_rawvar  = _safe_single_grad(self.loss_BL_mech_raw,    self.raw_G)
        self.dloss_BL_mech_dl_rawvar  = _safe_single_grad(self.loss_BL_mech_raw,    self.raw_l)
        self.dloss_BL_mech_da4_rawvar = _safe_single_grad(self.loss_BL_mech_raw,    self.raw_a4)

        self.dloss_mean_stress_dG_rawvar  = _safe_single_grad(self.loss_mean_stress_raw, self.raw_G)
        self.dloss_mean_stress_dl_rawvar  = _safe_single_grad(self.loss_mean_stress_raw, self.raw_l)
        self.dloss_mean_stress_da4_rawvar = _safe_single_grad(self.loss_mean_stress_raw, self.raw_a4)

        self.dloss_sxx_dG_rawvar = _safe_single_grad(self.loss_stress_xx_raw, self.raw_G)
        self.dloss_sxx_dl_rawvar = _safe_single_grad(self.loss_stress_xx_raw, self.raw_l)
        self.dloss_sxx_da4_rawvar = _safe_single_grad(self.loss_stress_xx_raw, self.raw_a4)

        self.dloss_syy_dG_rawvar   = _safe_single_grad(self.loss_stress_yy_raw,     self.raw_G)
        self.dloss_syy_dl_rawvar   = _safe_single_grad(self.loss_stress_yy_raw,     self.raw_l)
        self.dloss_syy_da4_rawvar  = _safe_single_grad(self.loss_stress_yy_raw,     self.raw_a4)

        self.dloss_gamma_dG_rawvar   = _safe_single_grad(self.loss_gamma_raw,       self.raw_G)
        self.dloss_gamma_dl_rawvar   = _safe_single_grad(self.loss_gamma_raw,       self.raw_l)
        self.dloss_gamma_da4_rawvar  = _safe_single_grad(self.loss_gamma_raw,       self.raw_a4)

        # ---- (5) GradNorm objective: balance gradient norms across tasks ----
        # Store initial task losses L_i(0) at the first joint-training step after pretrain
        self.task_losses0 = tf.Variable(tf.ones([self.num_tasks], dtype=tf.float64),
                                        trainable=False, name='task_losses0')
        self.set_task_losses0_ph = tf.placeholder(tf.float64, shape=(self.num_tasks,), name='set_task_losses0_ph')
        self.set_task_losses0_op = tf.assign(self.task_losses0, self.set_task_losses0_ph)

        # Hyperparameter alpha (typical 0.5~2.0). 1.5 is a common default.
        self.gradnorm_alpha = tf.constant(1.5, dtype=tf.float64)

        # Shared vars for Gi computation:
        # include NN params + physical params so width task has non-zero Gi
        self.gn_shared_vars = (self.weights + self.biases) + [self.raw_l, self.raw_G, self.raw_a4]

        def _gn_base_norm(Li, shared_vars):
            """Compute base grad norm ||dLi/dθ|| with None grads filtered."""
            grads = tf.gradients(Li, shared_vars)
            grads = [g for g in grads if g is not None]
            return tf.cast(tf.linalg.global_norm(grads), tf.float64)

        # Base gradient norms (for debugging)
        self.g_GL_base = _gn_base_norm(self.loss_GL_raw, self.gn_shared_vars)
        self.g_elec_base = _gn_base_norm(self.loss_BL_elec_raw, self.gn_shared_vars)
        self.g_mech_base = _gn_base_norm(self.loss_BL_mech_raw, self.gn_shared_vars)

        self.task_grad_norms_base = tf.stack([self.g_GL_base, self.g_elec_base, self.g_mech_base])

        # Gi = wi * ||dLi/dθ||  (linear in wi; avoids 2nd-order graph)
        self.g_GL = self.w_GL * self.g_GL_base
        self.g_elec = self.w_elec * self.g_elec_base
        self.g_mech = self.w_mech * self.g_mech_base

        self.task_grad_norms = tf.stack([self.g_GL, self.g_elec, self.g_mech])  # shape (3,)

        # ri: relative inverse training rate
        loss_ratio = tf.stack([
            self.loss_GL_raw / (self.task_losses0[0] + 1e-12),
            self.loss_BL_elec_raw / (self.task_losses0[1] + 1e-12),
            self.loss_BL_mech_raw / (self.task_losses0[2] + 1e-12),
        ])
        self.ri = tf.pow(loss_ratio, self.gradnorm_alpha)
        self.ri = self.ri / (tf.reduce_mean(self.ri) + 1e-12)

        g_avg = tf.reduce_mean(self.task_grad_norms)
        self.g_target = g_avg * self.ri

        # L2 version (smoother than abs)
        diff_g = self.task_grad_norms - tf.stop_gradient(self.g_target)
        self.gradnorm_loss = tf.reduce_sum(tf.square(diff_g))

        # debug: gradient of gradnorm_loss w.r.t raw_task_w
        self.grads_raw_task_w = tf.gradients(self.gradnorm_loss, self.raw_task_w)[0]

        # =============================================== optimizer =============================================
        # ---- global step ----
        self.global_step = tf.Variable(0, trainable=False, name='global_step')

        self.learning_rate_model = tf.constant(1e-3, dtype=tf.float64)
        self.learning_rate_nn = tf.constant(1e-3, dtype=tf.float64)
        self.learning_rate_l = tf.constant(5e-4, dtype=tf.float64)
        self.learning_rate_G = tf.constant(1e-3, dtype=tf.float64)
        self.learning_rate_a4 = tf.constant(5e-4, dtype=tf.float64)

        # GN weight lr
        self.learning_rate_w = tf.constant(1e-3, dtype=tf.float64)

        # scaled versions
        self.small_scale = tf.constant(1e-2, dtype=tf.float64)
        self.tiny_scale = tf.constant(1e-3, dtype=tf.float64)
        self.large_scale = tf.constant(10.0, dtype=tf.float64)

        self.lr_nn_small = self.small_scale * self.learning_rate_nn
        self.lr_G_small = self.small_scale * self.learning_rate_G
        self.lr_l_small = self.small_scale * self.learning_rate_l
        self.lr_a4_small = self.small_scale * self.learning_rate_a4

        self.lr_nn_tiny = self.tiny_scale * self.learning_rate_model
        self.lr_G_tiny = self.tiny_scale * self.learning_rate_G
        self.lr_l_tiny = self.tiny_scale * self.learning_rate_l
        self.lr_a4_tiny = self.tiny_scale * self.learning_rate_a4

        self.lr_G_large = self.large_scale * self.learning_rate_G
        self.lr_l_large = self.large_scale * self.learning_rate_l

        # ---- variable groups ----
        self.nn_vars = self.weights + self.biases
        self.param_G_var = [self.raw_G]
        self.param_l_var = [self.raw_l]
        self.param_a4_var = [self.raw_a4]

        # ---- base optimizers ----
        self.optimizer_nn = tf.train.AdamOptimizer(self.learning_rate_model)
        self.optimizer_G = tf.train.AdamOptimizer(self.learning_rate_G)
        self.optimizer_l = tf.train.AdamOptimizer(self.learning_rate_l)
        self.optimizer_a4 = tf.train.AdamOptimizer(self.learning_rate_a4)

        # ---- scaled optimizers ----
        self.optimizer_l_large = tf.train.AdamOptimizer(self.lr_l_large)
        self.optimizer_G_large = tf.train.AdamOptimizer(self.lr_G_large)
        self.optimizer_l_small = tf.train.AdamOptimizer(self.lr_l_small)
        self.optimizer_a4_small = tf.train.AdamOptimizer(self.lr_a4_small)

        self.optimizer_nn_tiny = tf.train.AdamOptimizer(self.lr_nn_tiny)
        self.optimizer_G_tiny = tf.train.AdamOptimizer(self.lr_G_tiny)
        self.optimizer_l_tiny = tf.train.AdamOptimizer(self.lr_l_tiny)
        self.optimizer_a4_tiny = tf.train.AdamOptimizer(self.lr_a4_tiny)

        # ---- optimizer for GradNorm weights ----
        self.optimizer_w = tf.train.AdamOptimizer(self.learning_rate_w)

        # ---- gradients under Stage1 loss ----
        self.grads_nn_stage1 = tf.gradients(self.loss_total_effective1, self.nn_vars)
        self.grads_G_stage1 = tf.gradients(self.loss_total_effective1, self.param_G_var)
        self.grads_l_stage1 = tf.gradients(self.loss_total_effective1, self.param_l_var)
        self.grads_a4_stage1 = tf.gradients(self.loss_total_effective1, self.param_a4_var)

        # ---- gradients under Stage2 warm-up loss ----
        self.grads_nn_stage2 = tf.gradients(self.loss_total_effective2, self.nn_vars)
        self.grads_G_stage2 = tf.gradients(self.loss_total_effective2, self.param_G_var)
        self.grads_l_stage2 = tf.gradients(self.loss_total_effective2, self.param_l_var)
        self.grads_a4_stage2 = tf.gradients(self.loss_total_effective2, self.param_a4_var)

        # ---- gradients under Stage3/4 loss ----
        self.grads_nn_stage34 = tf.gradients(self.loss_total_effective34, self.nn_vars)
        self.grads_G_stage34 = tf.gradients(self.loss_total_effective34, self.param_G_var)
        self.grads_l_stage34 = tf.gradients(self.loss_total_effective34, self.param_l_var)
        self.grads_a4_stage34 = tf.gradients(self.loss_total_effective34, self.param_a4_var)

        def _safe_grad(g, v):
            return tf.zeros_like(v) if g is None else g

        # ===== total-loss grads for Stage1 =====
        self.dloss1_drawG = _safe_grad(
            self.grads_G_stage1[0] if len(self.grads_G_stage1) > 0 else None,
            self.raw_G
        )
        self.dloss1_drawl = _safe_grad(
            self.grads_l_stage1[0] if len(self.grads_l_stage1) > 0 else None,
            self.raw_l
        )
        self.dloss1_drawa4 = _safe_grad(
            self.grads_a4_stage1[0] if len(self.grads_a4_stage1) > 0 else None,
            self.raw_a4
        )

        # ===== total-loss grads for Stage2 =====
        self.dloss2_drawG = _safe_grad(
            self.grads_G_stage2[0] if len(self.grads_G_stage2) > 0 else None,
            self.raw_G
        )
        self.dloss2_drawl = _safe_grad(
            self.grads_l_stage2[0] if len(self.grads_l_stage2) > 0 else None,
            self.raw_l
        )
        self.dloss2_drawa4 = _safe_grad(
            self.grads_a4_stage2[0] if len(self.grads_a4_stage2) > 0 else None,
            self.raw_a4
        )

        # ===== total-loss grads for Stage3/4 =====
        self.dloss34_drawG = _safe_grad(
            self.grads_G_stage34[0] if len(self.grads_G_stage34) > 0 else None,
            self.raw_G
        )
        self.dloss34_drawl = _safe_grad(
            self.grads_l_stage34[0] if len(self.grads_l_stage34) > 0 else None,
            self.raw_l
        )
        self.dloss34_drawa4 = _safe_grad(
            self.grads_a4_stage34[0] if len(self.grads_a4_stage34) > 0 else None,
            self.raw_a4
        )

        # （可选但推荐）过滤 None，避免偶发 zip(None, var) 报错
        def _zip_grads(grads, vars_):
            pairs = []
            for g, v in zip(grads, vars_):
                if g is not None:
                    pairs.append((g, v))
            return pairs

        def _clip_positive_var(var_, lower_bound):
            return tf.assign(var_, tf.maximum(var_, lower_bound))

        # ---- apply gradients ----
        # ---- apply gradients for Stage3/4 base loss ----
        self.train_op_nn = self.optimizer_nn.apply_gradients(
            _zip_grads(self.grads_nn_stage34, self.nn_vars),
            global_step=self.global_step
        )
        _train_op_G_raw = self.optimizer_G.apply_gradients(
            _zip_grads(self.grads_G_stage34, self.param_G_var)
        )
        with tf.control_dependencies([_train_op_G_raw]):
            self.train_op_G = tf.group(_clip_positive_var(self.raw_G, self.G_min))

        _train_op_l_raw = self.optimizer_l.apply_gradients(
            _zip_grads(self.grads_l_stage34, self.param_l_var)
        )
        with tf.control_dependencies([_train_op_l_raw]):
            self.train_op_l = tf.group(_clip_positive_var(self.raw_l, self.l_min))
        self.train_op_a4 = self.optimizer_a4.apply_gradients(
            _zip_grads(self.grads_a4_stage34, self.param_a4_var)
        )

        # ---- Stage1 apply_gradients ----
        self.train_op_nn_stage1 = self.optimizer_nn.apply_gradients(
            _zip_grads(self.grads_nn_stage1, self.nn_vars),
            global_step=self.global_step
        )

        _train_op_l_stage1_raw = self.optimizer_l.apply_gradients(
            _zip_grads(self.grads_l_stage1, self.param_l_var)
        )
        with tf.control_dependencies([_train_op_l_stage1_raw]):
            self.train_op_l_stage1 = tf.group(_clip_positive_var(self.raw_l, self.l_min))

        # ---- Stage2 warm-up apply_gradients ----
        self.train_op_nn_stage2 = self.optimizer_nn.apply_gradients(
            _zip_grads(self.grads_nn_stage2, self.nn_vars),
            global_step=self.global_step
        )

        _train_op_G_stage2_raw = self.optimizer_G.apply_gradients(
            _zip_grads(self.grads_G_stage2, self.param_G_var)
        )
        with tf.control_dependencies([_train_op_G_stage2_raw]):
            self.train_op_G_stage2 = tf.group(_clip_positive_var(self.raw_G, self.G_min))

        self.train_op_a4_stage2 = self.optimizer_a4.apply_gradients(
            _zip_grads(self.grads_a4_stage2, self.param_a4_var)
        )

        # ---- tiny refine ops for Stage4 ----
        self.train_op_nn_tiny = self.optimizer_nn_tiny.apply_gradients(
            _zip_grads(self.grads_nn_stage34, self.nn_vars)
        )
        _train_op_G_tiny_raw = self.optimizer_G_tiny.apply_gradients(
            _zip_grads(self.grads_G_stage34, self.param_G_var)
        )
        with tf.control_dependencies([_train_op_G_tiny_raw]):
            self.train_op_G_tiny = tf.group(_clip_positive_var(self.raw_G, self.G_min))

        _train_op_l_tiny_raw = self.optimizer_l_tiny.apply_gradients(
            _zip_grads(self.grads_l_stage34, self.param_l_var)
        )
        with tf.control_dependencies([_train_op_l_tiny_raw]):
            self.train_op_l_tiny = tf.group(_clip_positive_var(self.raw_l, self.l_min))
        self.train_op_a4_tiny = self.optimizer_a4_tiny.apply_gradients(
            _zip_grads(self.grads_a4_stage34, self.param_a4_var)
        )
        self.train_op_a4_small = self.optimizer_a4_small.apply_gradients(
            _zip_grads(self.grads_a4_stage34, self.param_a4_var)
        )

        _train_op_G_large_raw = self.optimizer_G_large.apply_gradients(
            _zip_grads(self.grads_G_stage34, self.param_G_var)
        )
        with tf.control_dependencies([_train_op_G_large_raw]):
            self.train_op_G_large = tf.group(_clip_positive_var(self.raw_G, self.G_min))

        _train_op_l_large_raw = self.optimizer_l_large.apply_gradients(
            _zip_grads(self.grads_l_stage34, self.param_l_var)
        )
        with tf.control_dependencies([_train_op_l_large_raw]):
            self.train_op_l_large = tf.group(_clip_positive_var(self.raw_l, self.l_min))

        # ---- phase train ops ----
        # Stage1 : train l
        self.train_stage1 = tf.group(
            self.train_op_nn_stage1,
            self.train_op_l_stage1
        )

        # Stage2 : warm-up (NN + G + a4)
        self.train_stage2 = tf.group(
            self.train_op_nn_stage2,
            self.train_op_G_stage2,
            self.train_op_a4_stage2
        )

        # Stage3 : GN stage (NN + G + a4)
        self.train_stage3 = tf.group(
            self.train_op_nn,
            self.train_op_G,
            self.train_op_a4
        )

        # Stage4 : tiny refinement (all parameters)
        self.train_stage4 = tf.group(
            self.train_op_nn_tiny,
            self.train_op_a4_small
        )

        # ---- optimizer for GN task weights (raw_task_w only) ----
        self.train_op_w = self.optimizer_w.minimize(self.gradnorm_loss, var_list=[self.raw_task_w])

        # optimizer for stage 5 ----------------------------------------------------------------------------------------
        self.learning_rate_stage5 = tf.constant(1e-4, dtype=tf.float64)
        self.optimizer_stage5 = tf.train.AdamOptimizer(self.learning_rate_stage5)

        self.grads_stage5 = tf.gradients(self.loss_total_effective5, self.nn_vars_s)

        self.train_op_stage5 = self.optimizer_stage5.apply_gradients(
            _zip_grads(self.grads_stage5, self.nn_vars_s)
        )

        self.train_stage5 = tf.group(self.train_op_stage5)
        # ==============================================================================================================

        # ==============================================================================================================
        # Initialize session (keep same)
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        config.graph_options.rewrite_options.disable_meta_optimizer = True
        self.sess = tf.Session(config=config)
        self.sess.run(tf.global_variables_initializer())
        self.sess.run(self.w_data_set_op, feed_dict={self.w_data_set_ph: self.sess.run(self.w_data0)})
        #tf.summary.FileWriter("logs/", self.sess.graph)
        # ==============================================================================================================

    def initialize_NN(self, layers):
        weights = []
        biases = []
        for l in range(len(layers) - 1):
            in_dim = layers[l]
            out_dim = layers[l + 1]
            stddev = np.sqrt(1 / (in_dim + out_dim))
            W = tf.Variable(tf.random.normal([in_dim, out_dim], stddev=stddev, dtype=tf.float64), dtype=tf.float64)
            b = tf.Variable(tf.zeros([1, out_dim], dtype=tf.float64), dtype=tf.float64)
            weights.append(W)
            biases.append(b)
        return weights, biases

    def train(self,
              nIter_stage1=450,
              nIter_stage2=100,
              nIter_stage3=450,
              nIter_stage4=101,
              nIter_stage5=200,
              batch_size_eqn=512,
              batch_size_data=512,
              loss_sample_size=5000,
              record_save=50,
              delta_switch_l=5e-3,
              delta_switch_G=5e-4,
              delta_switch_a4=1e-4,
              data_loss_target=5e-4,
              patience_switch=20):

        # -----------------------------
        # basic info
        # -----------------------------
        self.N_eqn = self.r_eqn.shape[0]
        self.N_data = self.r_data.shape[0]
        start_time = datetime.datetime.now()

        # histories
        self.loss_rec = []
        self.param_rec = []
        self.grad_rec = []

        # safe cast
        nIter_stage1 = int(nIter_stage1)
        nIter_stage2 = int(nIter_stage2)
        nIter_stage3 = int(nIter_stage3)
        nIter_stage4 = int(nIter_stage4)
        nIter_stage5 = int(nIter_stage5)

        if min(nIter_stage1, nIter_stage2, nIter_stage3, nIter_stage4, nIter_stage5) < 0:
            raise ValueError("All stage iteration counts must be >= 0.")

        max_total_iters = (
                nIter_stage1 +
                nIter_stage2 +
                nIter_stage3 +
                nIter_stage4 +
                nIter_stage5
        )

        # -----------------------------
        # stage status
        # -----------------------------
        current_stage = 1
        stage_iter = 0

        stable_count_l = 0
        stable_count_Ga4 = 0

        # adaptive data loss ============
        data_good_patience = 100
        data_good_count = 0
        data_bad_patience = 50
        data_bad_count = 0

        data_weight_increment = 1e3
        data_weight_decrement = 1e3

        data_weight_min = 1.0
        data_weight_max = 1e12
        # adaptive data loss ============
        prev_monitor_params = None
        gradnorm_L0_set = False

        eps_switch = 1e-12

        # Stage5 cached frozen Pz
        self.Pz_stage5_cache = None

        # -----------------------------
        # helper: alpha warm-up
        # -----------------------------
        def _alpha_warm_value(stage_now, stage_iter_now):
            """
            Stage1: 0
            Stage2: linear warm-up from alpha0 -> 1
            Stage3/4/5: 1
            """
            if stage_now == 1:
                return 0.0
            elif stage_now == 2:
                j = stage_iter_now
                T = max(nIter_stage2 - 1, 1)
                alpha0 = 0.05
                return alpha0 + (1.0 - alpha0) * (j / T)
            else:
                return 1.0

        # -----------------------------
        # helper: choose train op
        # -----------------------------
        def _get_phase_info(stage_now):
            if stage_now == 1:
                return self.train_stage1, "Stage1", 1
            elif stage_now == 2:
                return self.train_stage2, "Stage2", 2
            elif stage_now == 3:
                return self.train_stage3, "Stage3", 3
            elif stage_now == 4:
                return self.train_stage4, "Stage4", 4
            elif stage_now == 5:
                return self.train_stage5, "Stage5", 5
            else:
                raise ValueError(f"Unknown current_stage={stage_now}")

        # -----------------------------
        # helper: monitor params
        # -----------------------------
        def _monitor_param_change(tf_dict_sample, prev_params, eps=1e-12):
            out_param = self.sess.run(
                {
                    "G": self.G,
                    "l": self.l,
                    "a4": self.a4,
                },
                feed_dict=tf_dict_sample
            )

            cur_params = {
                "G": float(np.array(out_param["G"]).reshape(-1)[0]),
                "l": float(np.array(out_param["l"]).reshape(-1)[0]),
                "a4": float(np.array(out_param["a4"]).reshape(-1)[0]),
            }

            if prev_params is None:
                info = {
                    "dG": 0.0,
                    "dl": 0.0,
                    "da4": 0.0,
                    "rel_dG": 0.0,
                    "rel_dl": 0.0,
                    "rel_da4": 0.0,
                }
            else:
                dG = cur_params["G"] - prev_params["G"]
                dl = cur_params["l"] - prev_params["l"]
                da4 = cur_params["a4"] - prev_params["a4"]

                rel_dG = abs(dG) / (abs(cur_params["G"]) + eps)
                rel_dl = abs(dl) / (abs(cur_params["l"]) + eps)
                rel_da4 = abs(da4) / (abs(cur_params["a4"]) + eps)

                info = {
                    "dG": dG,
                    "dl": dl,
                    "da4": da4,
                    "rel_dG": rel_dG,
                    "rel_dl": rel_dl,
                    "rel_da4": rel_da4,
                }

            return cur_params, info

        # -----------------------------
        # helper: Stage5 full-field feed
        # -----------------------------
        def _make_stage5_full_feed():
            if self.Pz_stage5_cache is None:
                raise ValueError("self.Pz_stage5_cache is None, but Stage5 feed was requested.")
            return {
                # eqn branch
                self.x_eqn_tf: self.r_eqn[:, 0:1],
                self.y_eqn_tf: self.r_eqn[:, 1:2],
                self.z_eqn_tf: self.r_eqn[:, 2:3],

                # data branch
                self.x_data_tf: self.r_data[:, 0:1],
                self.y_data_tf: self.r_data[:, 1:2],
                self.z_data_tf: self.r_data[:, 2:3],
                self.Pz_data_norm_tf: self.Pz_data_norm,

                # misc
                self.alpha_warm_tf: 1.0,
            }

        # -----------------------------
        # main loop
        # -----------------------------
        # initial snapshot before any training step
        train_op, phase_name, step_mode = _get_phase_info(current_stage)
        alpha_now = _alpha_warm_value(current_stage, stage_iter)

        if current_stage == 5:
            tf_dict_sample_monitor = _make_stage5_full_feed()
        else:
            tf_dict_sample_monitor = self._make_log_sample(loss_sample_size)
            tf_dict_sample_monitor.update({
                self.alpha_warm_tf: alpha_now,
            })

        cur_monitor_params, monitor_info = _monitor_param_change(
            tf_dict_sample=tf_dict_sample_monitor,
            prev_params=None,
            eps=eps_switch
        )

        io_utils._log_and_save(
            model=self,
            it=-1,
            start_time=start_time,
            tf_dict_sample=tf_dict_sample_monitor,
            record_save=record_save,
            is_last_iteration=False,
            phase_name=phase_name,
            step_mode=step_mode,
            monitor_info=monitor_info,
        )

        print("✅ Initial snapshot saved before training step (it=-1)")

        for it in range(max_total_iters):

            # ---- choose current phase train op ----
            train_op, phase_name, step_mode = _get_phase_info(current_stage)

            # ---- initialize GradNorm L0 exactly at Stage3 start ----
            if (current_stage == 3) and (not gradnorm_L0_set):
                tf_dict_sample = self._make_log_sample(loss_sample_size)
                tf_dict_sample.update({
                    self.alpha_warm_tf: 1.0,
                })

                L0_vals = self.sess.run(
                    [self.loss_GL_raw, self.loss_BL_elec_raw, self.loss_BL_mech_raw],
                    feed_dict=tf_dict_sample
                )
                L0_vals = np.array([float(x) for x in L0_vals], dtype=np.float64)
                L0_vals = np.maximum(L0_vals, 1e-12)

                self.sess.run(
                    self.set_task_losses0_op,
                    feed_dict={self.set_task_losses0_ph: L0_vals}
                )
                gradnorm_L0_set = True
                print("✅ GradNorm L0 initialized (Stage3 start):", L0_vals.tolist())

            alpha_now = _alpha_warm_value(current_stage, stage_iter)

            # -------------------------------------------------
            # 1) training step
            # -------------------------------------------------
            if current_stage == 5:
                # Stage5: full-field training only
                feed_train = _make_stage5_full_feed()
                self.sess.run(train_op, feed_dict=feed_train)
            else:
                # Stage1-4: normal mini-batch training
                for tf_dict_batch in self._make_batches(batch_size_eqn, batch_size_data):
                    feed_train = dict(tf_dict_batch)
                    feed_train.update({
                        self.alpha_warm_tf: alpha_now,
                    })

                    # update model / physical parameters
                    self.sess.run(train_op, feed_dict=feed_train)

                    # update GradNorm task weights ONLY in Stage3
                    if current_stage == 3:
                        self.sess.run(self.train_op_w, feed_dict=feed_train)

            # -------------------------------------------------
            # 2) monitor feed
            # -------------------------------------------------
            if current_stage == 5:
                tf_dict_sample_monitor = _make_stage5_full_feed()
            else:
                tf_dict_sample_monitor = self._make_log_sample(loss_sample_size)
                tf_dict_sample_monitor.update({
                    self.alpha_warm_tf: alpha_now,
                })

            cur_monitor_params, monitor_info = _monitor_param_change(
                tf_dict_sample=tf_dict_sample_monitor,
                prev_params=prev_monitor_params,
                eps=eps_switch
            )

            # -------------------------------------------------
            # 2.5) adaptive data-weight control
            # -------------------------------------------------
            data_loss_now = self.sess.run(self.loss_data_raw, feed_dict=tf_dict_sample_monitor)

            if current_stage in [1, 3, 4]:
                if data_loss_now < data_loss_target:
                    data_good_count += 1
                    data_bad_count = 0
                else:
                    data_bad_count += 1
                    data_good_count = 0

                if data_good_count >= data_good_patience:
                    w_old = self.sess.run(self.w_data_runtime)

                    if w_old > data_weight_min:
                        w_new = max(data_weight_min, w_old - data_weight_decrement)
                        self.sess.run(self.w_data_set_op, feed_dict={self.w_data_set_ph: w_new})

                        print(
                            f"✅ Adaptive w_data decreased | "
                            f"data_loss_raw={data_loss_now:.3e} < {data_loss_target:.1e} "
                            f"for {data_good_patience} consecutive monitor steps | "
                            f"w_data: {w_old:.3e} -> {w_new:.3e}"
                        )

                    data_good_count = 0
                    data_bad_count = 0

                elif data_bad_count >= data_bad_patience:
                    w_old = self.sess.run(self.w_data_runtime)

                    if w_old < data_weight_max:
                        delta_w = min(data_weight_increment, data_weight_max - w_old)
                        self.sess.run(self.w_data_add_op, feed_dict={self.w_data_add_ph: delta_w})
                        w_new = self.sess.run(self.w_data_runtime)

                        print(
                            f"⚠️ Adaptive w_data increased | "
                            f"data_loss_raw={data_loss_now:.3e} >= {data_loss_target:.1e} "
                            f"for {data_bad_patience} consecutive monitor steps | "
                            f"w_data: {w_old:.3e} -> {w_new:.3e}"
                        )

                    data_good_count = 0
                    data_bad_count = 0

            else:
                data_good_count = 0
                data_bad_count = 0

            # -------------------------------------------------
            # 3) stage switch logic
            # -------------------------------------------------
            if current_stage == 1:
                # Stage1: require l stable + raw data loss small
                data_loss_now = self.sess.run(self.loss_data_raw, feed_dict=tf_dict_sample_monitor)
                cond_l = (monitor_info["rel_dl"] < delta_switch_l)
                cond_data = (data_loss_now < data_loss_target)

                if cond_l and cond_data:
                    stable_count_l += 1
                else:
                    stable_count_l = 0

                if stable_count_l >= patience_switch:
                    print(
                        f"✅ Switch Stage1 -> Stage2 | "
                        f"it={it} | stage_iter={stage_iter} | "
                        f"rel_dl={monitor_info['rel_dl']:.3e} (thr={delta_switch_l:.3e}) | "
                        f"data_loss={data_loss_now:.3e} (thr={data_loss_target:.1e}) | "
                        f"stable_count_l={stable_count_l}"
                    )
                    current_stage = 2
                    stage_iter = -1
                    stable_count_l = 0
                    data_good_count = 0
                    data_bad_count = 0
                    prev_monitor_params = None

                elif stage_iter + 1 >= nIter_stage1:
                    print(
                        f"⚠️ Stage1 reached max iter {nIter_stage1} before convergence; forced switch to Stage2 | "
                        f"rel_dl={monitor_info['rel_dl']:.3e} | data_loss={data_loss_now:.3e}"
                    )
                    current_stage = 2
                    stage_iter = -1
                    stable_count_l = 0
                    data_good_count = 0
                    data_bad_count = 0
                    prev_monitor_params = None

            elif current_stage == 2:
                if stage_iter + 1 >= nIter_stage2:
                    print(f"✅ Switch Stage2 -> Stage3 | it={it} | Stage2 warm-up finished")
                    current_stage = 3
                    stage_iter = -1
                    data_good_count = 0
                    data_bad_count = 0
                    prev_monitor_params = None
                    gradnorm_L0_set = False


            elif current_stage == 3:

                gamma_now = self.sess.run(self.gamma_pred, feed_dict=tf_dict_sample_monitor)

                cond_relaxed = ((0.8 < gamma_now < 0.85))

                cond_switch = cond_relaxed

                if cond_switch:

                    stable_count_Ga4 += 1

                else:

                    stable_count_Ga4 = 0

                if stable_count_Ga4 >= patience_switch:

                    print(

                        f"✅ Switch Stage3 -> Stage4 | "

                        f"it={it} | stage_iter={stage_iter} | "

                        f"rel_dG={monitor_info['rel_dG']:.3e} (thr={3.0 * delta_switch_G:.3e}) | "

                        f"rel_da4={monitor_info['rel_da4']:.3e} (thr={delta_switch_a4:.3e}) | "

                        f"gamma_pred={gamma_now:.3e} | "

                        f"cond_relaxed={cond_relaxed} | "

                        f"stable_count_Ga4={stable_count_Ga4}"

                    )

                    current_stage = 4
                    stage_iter = -1
                    stable_count_Ga4 = 0
                    data_good_count = 0
                    data_bad_count = 0
                    prev_monitor_params = None

                elif stage_iter + 1 >= nIter_stage3:

                    print(

                        f"⚠️ Stage3 reached max iter {nIter_stage3} before convergence; forced switch to Stage4 | "

                        f"rel_dG={monitor_info['rel_dG']:.3e} | "

                        f"rel_da4={monitor_info['rel_da4']:.3e} | "

                        f"gamma_pred={gamma_now:.3e}"

                    )

                    current_stage = 4
                    stage_iter = -1
                    stable_count_Ga4 = 0
                    data_good_count = 0
                    data_bad_count = 0
                    prev_monitor_params = None


            elif current_stage == 4:

                if stage_iter + 1 >= nIter_stage4:
                    print(f"✅ Switch Stage4 -> Stage5 | it={it} | Stage4 finished")

                    feed_eqn_full = {

                        self.x_eqn_tf: self.r_eqn[:, 0:1],

                        self.y_eqn_tf: self.r_eqn[:, 1:2],

                        self.z_eqn_tf: self.r_eqn[:, 2:3],

                        self.alpha_warm_tf: 1.0,

                    }

                    self.Pz_stage5_cache = self.sess.run(self.Pz_eqn_pred, feed_dict=feed_eqn_full)

                    current_stage = 5
                    stage_iter = -1
                    prev_monitor_params = None
                    # refresh logging context immediately
                    phase_name, step_mode = "Stage5", 5

                    tf_dict_sample_monitor = _make_stage5_full_feed()

            elif current_stage == 5:
                if stage_iter + 1 >= nIter_stage5:
                    is_last_iteration = True

                    io_utils._log_and_save(
                        model=self,
                        it=it,
                        start_time=start_time,
                        tf_dict_sample=tf_dict_sample_monitor,
                        record_save=record_save,
                        is_last_iteration=is_last_iteration,
                        phase_name=phase_name,
                        step_mode=step_mode,
                        monitor_info=monitor_info,
                    )

                    print("✅ Training finished: Stage5 completed")
                    break

            # -------------------------------------------------
            # 4) logging / saving
            # -------------------------------------------------
            log_cond = (it % 100 == 0)
            save_cond = (it % record_save == 0)
            is_last = (it == max_total_iters - 1)

            if log_cond or save_cond or is_last:
                is_last_iteration = (it == max_total_iters - 1)

                io_utils._log_and_save(
                    model=self,
                    it=it,
                    start_time=start_time,
                    tf_dict_sample=tf_dict_sample_monitor,
                    record_save=record_save,
                    is_last_iteration=is_last_iteration,
                    phase_name=phase_name,
                    step_mode=step_mode,
                    monitor_info=monitor_info,
                )

                print(
                    f" | switch-monitor: "
                    f"stage={current_stage} "
                    f"rel_dG={monitor_info['rel_dG']:.3e}/thrG={delta_switch_G:.3e} "
                    f"rel_dl={monitor_info['rel_dl']:.3e}/thrl={delta_switch_l:.3e} "
                    f"rel_da4={monitor_info['rel_da4']:.3e}/thra4={delta_switch_a4:.3e} "
                    f"| count_l={stable_count_l} "
                    f"count_Ga4={stable_count_Ga4}"
                )

            # -------------------------------------------------
            # 5) update monitor memory
            # -------------------------------------------------
            prev_monitor_params = cur_monitor_params

            # -------------------------------------------------
            # 6) stage counter update
            # -------------------------------------------------
            stage_iter += 1


    def predict_all(self, r_eqn_feed):

        feed_dict_pred = {
            self.x_eqn_tf: r_eqn_feed[:, 0:1],
            self.y_eqn_tf: r_eqn_feed[:, 1:2],
            self.z_eqn_tf: r_eqn_feed[:, 2:3],
        }

        results_to_fetch = [
            self.Px_eqn_pred,
            self.Py_eqn_pred,
            self.Pz_eqn_pred,
            self.H_elas_eqn_pred,
            self.H_grad_eqn_pred,
            self.H_coup_eqn_pred,
            self.H_sep_eqn_pred,
            self.H_elec_eqn_pred,
            self.eps_ela_eqn_pred,
            self.eps_sp_eqn_pred,
            self.eps_tot_eqn_pred,
            self.sigma1_eqn_pred,
            self.sigma2_eqn_pred,
            self.sigma_eqn_pred,
            self.E_eqn_pred,
            self.D_eqn_pred,
            self.e_piezo_eqn_pred,
        ]

        fetched_results = self.sess.run(results_to_fetch, feed_dict=feed_dict_pred)

        return fetched_results

    def predict_all_stage5(self, r_eqn_feed):
        feed_dict_pred = {
            self.x_eqn_tf: r_eqn_feed[:, 0:1],
            self.y_eqn_tf: r_eqn_feed[:, 1:2],
            self.z_eqn_tf: r_eqn_feed[:, 2:3],
        }

        results_to_fetch = [
            self.Px_eqn_stage5_pred,  # 0
            self.Py_eqn_stage5_pred,  # 1
            self.Pz_eqn_stage5_pred,  # 2
            self.H_elas_stage5_pred,  # 3
            self.H_grad_stage5_pred,  # 4
            self.H_coup_stage5_pred,  # 5
            self.H_sep_stage5_pred,  # 6
            self.H_elec_stage5_pred,  # 7
            self.eps_ela_stage5_pred,  # 8
            self.eps_sp_stage5_pred,  # 9
            self.eps_tot_stage5_pred,  # 10
            self.sigma1_stage5_pred,  # 11
            self.sigma2_stage5_pred,  # 12
            self.sigma_stage5_pred,  # 13
            self.E_eqn_pred,  # 14
            self.D_stage5_pred,  # 15
            self.e_piezo_stage5_pred,  # 16
        ]

        return self.sess.run(results_to_fetch, feed_dict=feed_dict_pred)


# ===== attach training helper methods (only once) =====
PhysicsInformedNN._build_L0_feed_dict = support._build_L0_feed_dict
PhysicsInformedNN._make_batches       = support._make_batches
PhysicsInformedNN._run_one_batch      = support._run_one_batch
PhysicsInformedNN._make_log_sample    = support._make_log_sample
# ======================================================

# ===============================
# train_model(): for main running
# ===============================
# train_180_gn_v14.py
import os, random
import tensorflow.compat.v1 as tf
from pyDOE import lhs


def _set_all_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.set_random_seed(seed)


def train_MD(nIter_stage1=300,
             nIter_stage2=300,
             nIter_stage3=100,
             nIter_stage4=400,
             nIter_stage5=200,
             batch_size_eqn=512, batch_size_data=512,
             loss_sample_size=5000,
             record_save=50,
             delta_switch_l=1e-3,
             delta_switch_G=1e-3,
             delta_switch_a4=1e-3,
             data_loss_target=5e-4,
             patience_switch=20,
             seed: int = 1234,
             run_tag: Optional[str] = None,
             init_G: Optional[float] = None,
             init_l: Optional[float] = None,
             init_a4: Optional[float] = None,
             data_path: Optional[str] = None,
             output_root: str = 'results',
             experiment_name: str = 'gn180'):

    tf.reset_default_graph()
    _set_all_seeds(seed)
    nIter_adam = nIter_stage1 + nIter_stage2 + nIter_stage3 + nIter_stage4 + nIter_stage5

    # -----------------------------
    # per-run output dir
    # -----------------------------
    if run_tag is None:
        now = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        tag_G  = f"{init_G:.3g}"  if init_G  is not None else "rand"
        tag_l  = f"{init_l:.3g}"  if init_l  is not None else "rand"
        tag_a4 = f"{init_a4:.3g}" if init_a4 is not None else "rand"
        run_tag = f"seed{seed}_l{tag_l}_G{tag_G}_a4{tag_a4}_{now}"

    results_dir = os.path.join(output_root, experiment_name, run_tag)
    os.makedirs(os.path.join(results_dir, "record"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "1D_csv"), exist_ok=True)

    print(f"📁 results_dir = {results_dir}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if data_path is None:
        data_path = os.path.join(base_dir, '..', '..', 'data', 'MD', 'pinn', 'Step7.csv')
    data_path = os.path.abspath(data_path)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f'Missing training data: {data_path}. Place Step7.csv under data/MD/pinn/ or pass --data-path.')

    data = np.loadtxt(data_path, delimiter=',', skiprows=1)

    print(f"🧬 RUN seed={seed}, tag={run_tag}, nIter={nIter_adam}")

    r_data = data[:, 0:3]
    input_min = np.min(r_data, axis=0)
    input_max = np.max(r_data, axis=0)
    Pz = data[:, 3:4]

    Pz_min = np.min(Pz, axis=0)
    Pz_max = np.max(Pz, axis=0)

    eps0_min = np.array([-2e-3], dtype=np.float64)
    eps0_max = np.array([2e-3], dtype=np.float64)

    output_min = np.concatenate((Pz_min, eps0_min), axis=0)
    output_max = np.concatenate((Pz_max, eps0_max), axis=0)
    output_max[output_max == output_min] += 1e-9

    # Pz_data_norm 仅对监督数据进行归一化, 归一化时使用 output_min 和 output_max 中对应的范围
    Pz_data_norm = 2.0 * (Pz - output_min[0]) / (output_max[0] - output_min[0]) - 1.0

    print("Pz_data min/max:", Pz.min(), Pz.max())
    N_data = r_data.shape[0]
    cn = 3
    N_eqn = cn * N_data

    ratio_global = 0.4
    ratio_dw = 1.0 - ratio_global

    N_eqn_global = int(N_eqn * ratio_global)
    N_eqn_dw = N_eqn - N_eqn_global
    r_eqn_global = input_min + (input_max - input_min) * lhs(3, N_eqn_global)
    x_min, y_min, z_min = input_min
    x_max, y_max, z_max = input_max

    x_center = 0.5 * (x_min + x_max)
    dw_half_width = 0.10 * (x_max - x_min)

    x_dw_min = max(x_min, x_center - dw_half_width)
    x_dw_max = min(x_max, x_center + dw_half_width)

    dw_min = np.array([x_dw_min, y_min, z_min], dtype=np.float64)
    dw_max = np.array([x_dw_max, y_max, z_max], dtype=np.float64)

    r_eqn_dw = dw_min + (dw_max - dw_min) * lhs(3, N_eqn_dw)
    r_eqn = np.vstack([r_eqn_global, r_eqn_dw])

    print(f"N_eqn_total   = {r_eqn.shape[0]}")
    print(f"N_eqn_global  = {N_eqn_global}")
    print(f"N_eqn_dw      = {N_eqn_dw}")
    print(f"DW x-range    = [{x_dw_min:.6g}, {x_dw_max:.6g}]")

    layers = [3] + 4 * [50] + [2]

    model = PhysicsInformedNN(
        r_data=r_data,
        Pz_data_norm=Pz_data_norm,
        r_eqn=r_eqn,
        layers=layers,
        input_min=input_min,
        input_max=input_max,
        output_min=output_min,
        output_max=output_max,
        results_dir=results_dir,
        init_G=init_G,
        init_l=init_l,
        init_a4=init_a4
    )

    print("🔧 Start training MD-data Supervised Physics-Informed Neural Network (PINN)...")

    model.train(
        nIter_stage1=nIter_stage1,
        nIter_stage2=nIter_stage2,
        nIter_stage3=nIter_stage3,
        nIter_stage4=nIter_stage4,
        nIter_stage5=nIter_stage5,
        batch_size_eqn=batch_size_eqn,
        batch_size_data=batch_size_data,
        loss_sample_size=loss_sample_size,
        record_save=record_save,
        delta_switch_l=delta_switch_l,
        delta_switch_G=delta_switch_G,
        delta_switch_a4=delta_switch_a4,
        data_loss_target=data_loss_target,
        patience_switch=patience_switch,
    )

    print("✅ Prediction Complted")
