import numpy as np
from scipy.special import comb
from scipy import signal


class TrajectoryUtils:
    def __init__(self, cassie_env):
        self.env = cassie_env
        self.sfast_b = np.ones((1, 22))
        self.sfast_b[0, :2] = 0.
        self.sslow_b = np.ones((1, 6))
        self.sslow_b[0, :2] = 0.

    def calc_s_curves(self, s):
        env = self.env
        if env.override_s_slow_fast:
            env.s_fast = s
            env.ds_fast = 1
            env.s_slow = s
            env.ds_slow = 1
        else:
            env.s_fast = self.bezier(self.sfast_b, s)[0]
            env.ds_fast = self.dbezier(self.sfast_b, s)[0]
            env.s_slow = self.bezier(self.sslow_b, s)[0]
            env.ds_slow = self.dbezier(self.sslow_b, s)[0]

    def dbezier(self, coeff, s):
        dcoeff = self.diff_coeff(coeff)
        return self.bezier(dcoeff, s)

    def bezier(self, coeff, s):  # accepts S in row or column and returns an array of the same orientation
        (n, m) = coeff.shape
        if isinstance(s, float):
            x = 1
        else:
            x = s.shape[0]
        m = m - 1  # Bezier polynomials have m terms for m-1 order
        fcn = np.zeros((n,))
        for k in range(m + 1):
            fcn = fcn + coeff[:, k] * self.singleterm_bezier(m, k, s)
        return fcn

    def singleterm_bezier(self, m, k, s):
        if k == 0:
            return comb(m, k, exact=False) * np.power(1 - s, m - k)
        elif m == k:
            return comb(m, k, exact=False) * np.power(s, k)
        else:
            return comb(m, k, exact=False) * np.power(s, k) * np.power(1 - s, m - k)

    def diff_coeff(self, coeff):
        M = coeff.shape[1] - 1
        A = np.zeros((M, M + 1))

        for i in range(M):
            A[i, i] = -(M - i) * comb(M, i, exact=False) / (comb(M - 1, i, exact=False) + np.finfo(float).eps)
            A[i, i + 1] = (i + 1) * comb(M, i + 1, exact=False) / (comb(M - 1, i, exact=False) + np.finfo(float).eps)

        A[M - 1, M] = M * comb(M, M, exact=False)
        return np.dot(coeff, np.transpose(A))

    def dbezier(self, coeff, s):
        dcoeff = self.diff_coeff(coeff)
        return self.bezier(dcoeff, s)

    def calc_IK(self):
        env = self.env
        h_joint, dh_joint = self.calc_IK_v1(env.hd, env.dhd)
        if env.left_leg_swinging:
            env.ref_traj_sw_leg[:4] = h_joint[:4]
            env.ref_traj_sw_leg[4:] = dh_joint[:4]
            env.ref_traj_st_leg[:2] = h_joint[[6, 8]]
            env.ref_traj_st_leg[2:] = dh_joint[[6, 8]]
        else:
            env.ref_traj_sw_leg[:4] = h_joint[5:-1]
            env.ref_traj_sw_leg[4:] = dh_joint[5:-1]
            env.ref_traj_st_leg[:2] = h_joint[[1, 3]]
            env.ref_traj_st_leg[2:] = dh_joint[[1, 3]]

    def calc_FK(self):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, )[env.pos_idx]
        qvel = np.copy(env.sim.qvel()).reshape(-1, )[env.vel_idx]
        env.h0 ,env.dh0 = self.calc_FK_v1(qpos, qvel)
        env.hd, env.dhd = np.zeros((10,)), np.zeros((10,))
        if env.left_leg_swinging:
            env.hd[:4] = env.ref_traj_sw_leg[:4]
            env.dhd[:4] = env.ref_traj_sw_leg[4:]
            env.hd[5:-1] = np.array([qpos[5], env.ref_traj_st_leg[0], qpos[7], env.ref_traj_st_leg[1]])
            env.dhd[5:-1] = np.array([qvel[5], env.ref_traj_st_leg[2], qvel[7], env.ref_traj_st_leg[3]])
        else:
            env.hd[5:-1] = env.ref_traj_sw_leg[:4]
            env.dhd[5:-1] = env.ref_traj_sw_leg[4:]
            env.hd[:4] = np.array([qpos[0], env.ref_traj_st_leg[0], qpos[2], env.ref_traj_st_leg[1]])
            env.dhd[:4] = np.array([qvel[0], env.ref_traj_st_leg[2], qvel[2], env.ref_traj_st_leg[3]])
        env.hd, env.dhd = self.calc_FK_v1(env.hd, env.dhd)

    def calc_IK_v1(self, h0, dh0):
        h_joint = h0
        dh_joint = dh0
        h0[3] = min(h0[3], 1.02)
        h0[8] = min(h0[8], 1.02)
        h_joint[2], h_joint[3] = self.inverse_kinematics_p(h0[2], h0[3])
        h_joint[7], h_joint[8] = self.inverse_kinematics_p(h0[7], h0[8])
        dh_joint[2], dh_joint[3] = self.inverse_kinematics_v(h0[2], h0[3], dh0[2], dh0[3])
        dh_joint[7], dh_joint[8] = self.inverse_kinematics_v(h0[7], h0[8], dh0[7], dh0[8])
        return h_joint, dh_joint

    def calc_FK_v1(self, h_joint, dh_joint):
        h0 = h_joint
        dh0 = dh_joint
        h0[2], h0[3] = self.forward_kinematics_p(h_joint[2], h_joint[3])
        h0[7], h0[8] = self.forward_kinematics_p(h_joint[7], h_joint[8])
        dh0[2], dh0[3] = self.forward_kinematics_v(h_joint[2], h_joint[3], dh_joint[2], dh_joint[3])
        dh0[7], dh0[8] = self.forward_kinematics_v(h_joint[7], h_joint[8], dh_joint[7], dh_joint[8])
        return h0, dh0

    # takes leg angle, leg length
    # returns joint pitch and joint knee
    def inverse_kinematics_p(self, LA, LL):
        t2 = np.power(LL, 2.)
        qFlexion = LA + np.arccos((t2 * 9.44822373393802e-1 + 2.839440665154953e-2) / LL) - 1.0 / 1.0e1
        qKnee = -np.arccos(t2 * 1.889644746787604 - 1.001611186696901) - 7.0 / 2.0e2
        return qFlexion, qKnee

    # takes leg angle, leg length, dLA , dLL
    # returns joint dpitch and joint dknee
    def inverse_kinematics_v(self, LA, LL, dLA, dLL):
        t2 = 1.0 / LL ** 2
        t3 = LL ** 2
        t4 = t3 + 3.005264000000002e-2
        dqFlexion = dLA + dLL * 1.0 / np.sqrt(t2 * t4 ** 2. * (-8.926893172654969e-1) + 1.0) * (
                t2 * t4 * 9.44822373393802e-1 - 1.889644746787604)
        t5 = t3 * 1.889644746787604 - 1.001611186696901
        dqKnee = LL * dLL * 1.0 / np.sqrt(-t5 ** 2 + 1.0) * 3.779289493575208
        return dqFlexion, dqKnee

    # takes joint pitch and joint knee
    # returns leg angle, leg length
    def forward_kinematics_p(self, qFlexion, qKnee):
        t2 = qKnee + 7.0 / 2.0e2
        t3 = np.cos(t2)
        t4 = t3 * 5.292e-1
        t5 = t4 + 5.300526400000001e-1
        LA = qFlexion - np.arccos(1.0 / np.sqrt(t5) * (t4 + 5.601052800000001e-1) * 9.44822373393802e-1) + 1.0 / 1.0e1
        LL = np.sqrt(t5)
        return LA, LL

    # takes joint pitch, joint knee, joint dpitch and joint dknee
    # returns dLA, dLL
    def forward_kinematics_v(self, qFlexion, qKnee, dqFlexion, dqKnee):
        t2 = qKnee + 7.0 / 2.0e2
        t3 = np.sin(t2)
        t4 = np.cos(t2)
        t5 = t4 * 5.292e-1
        t6 = t5 + 5.300526400000001e-1
        t7 = t5 + 5.601052800000001e-1
        t8 = 1.0 / np.sqrt(t6)
        dLA = dqFlexion - dqKnee * 1.0 / np.sqrt((t7 ** 2. * (-8.926893172654969e-1)) / t6 + 1.0) * (
                t3 * t8 * (1.0 / 2.0) - t3 * 1.0 / t6 ** (3.0 / 2.0) * t7 * (1.0 / 4.0))
        dLL = dqKnee * t3 * t8 * (-2.646e-1)
        return dLA, dLL

    def first_order_filter(self, prev, new, para):
        return prev * (1 - para) + new * para

    # def butter_filter_init(self, param=1):
    #     env = self.env
    #     b, a = signal.butter(3, param, fs=2000.)
    #     zi = signal.lfilter_zi(b, a)
    #     z = zi * 0

    def butter_filter(self, new):
        env = self.env
        result, env.z_x = signal.lfilter(env.b_x, env.a_x, [new], zi=env.z_x)
        return result[0]

    # Rotate theta radians about the z-axis
    def Rz(self, theta):
        R = np.array([np.cos(theta), -np.sin(theta), 0, np.sin(theta), np.cos(theta), 0, 0, 0, 1]).reshape(3, 3)
        return R

    def calc_s_LR(self):
        env = self.env

        s_L = (-env.cassie_state.leftFoot.heelForce[2] - env.stance_thre_lb) / (env.stance_thre_ub - env.stance_thre_lb)
        s_R = (-env.cassie_state.rightFoot.heelForce[2] - env.stance_thre_lb) / (env.stance_thre_ub - env.stance_thre_lb)
        env.s_L = np.median([0, 1, s_L])
        env.s_R = np.median([0, 1, s_R])
        env.knee_joint_list.append(env.s_L)
        env.qsL_1.append(env.s_R)

    def clamp(self, a, lim1, lim2):
        # CLAMP Clamp value between two bounds.
        # Find which limit is min and max
        a_min = np.minimum(lim1, lim2)
        a_max = np.maximum(lim1, lim2)
        # Clamp value between limits
        b = np.maximum(np.minimum(a, a_max), a_min)
        return b
