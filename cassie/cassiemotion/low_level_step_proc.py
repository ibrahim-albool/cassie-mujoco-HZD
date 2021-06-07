from ..cassiemujoco import pd_in_t
import numpy as np
from time import sleep as _sleep


class CassieLowStepProcessor:
    def __init__(self, cassie_env):
        self.env = cassie_env

    # Kd length of 5
    # Kfp length of 4
    # Kt length of 4
    def process_pd_gains(self, pd_gains):
        env = self.env
        # print(pd_gains.shape)

        if env.robot_is_initializing:
            env.Kt = np.array([0, 0, 0, 0])
            env.Kfp = np.array([0, 0, 0, 0, 0, 0])
            env.D = np.array([15., 15.0, 15.0, 25., 5])
            env.P = np.array([500, 500, 500., 400., 20])
        else:
            env.D = pd_gains[:5] * env.D_max
            env.Kfp = pd_gains[5:11] * env.Kfp_gain + env.Kfp_offset + 5.
            env.Kt = pd_gains[11:15] * np.array([10.0, 10.0, 10.0, 10.0]) - 5
            env.D[4] = 0
            env.P = np.array([2500, 1000, 1500., 1500., 0])

            # print("Kt = " + str(env.Kt))
            # print("Kfp = " + str(env.Kfp))
            # env.D[3] = 10
            # env.D = np.array([10, 10, 10., 10., 0])
            # env.P = np.array([500, 300, 300., 300., 0])
            # env.Kt = np.array([500, 25, -1500, -15])
            # env.Kt[2:] = np.array([-1.5, -0.2])

        # calculate the average of :
        # env.v_x_avg
        # env.v_y_avg
        # env.e_v_x_avg
        # env.e_v_y_avg

    def calculate_phi_theta_psi(self):
        env = self.env
        # Pelvis Orientation
        qpos = np.copy(env.sim.qpos())
        qw, qx, qy, qz = qpos[3:7]
        # roll (x-axis rotation)
        sinr_cosp = 2 * (qw * qx + qy * qz)
        cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
        env.phi = np.arctan2(sinr_cosp, cosr_cosp)

        # pitch (y-axis rotation)
        sinp = 2 * (qw * qy - qz * qx)
        if np.abs(sinp) >= 1:
            env.theta = np.copysign(np.pi / 2, sinp)  # use 90 degrees if out of range
        else:
            env.theta = np.arcsin(sinp)

        # yaw (z-axis rotation)
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        env.psi = np.arctan2(siny_cosp, cosy_cosp)

        # Right Foot Orientation
        qw = env.cassie_state.rightFoot.orientation[0]
        qx = env.cassie_state.rightFoot.orientation[1]
        qy = env.cassie_state.rightFoot.orientation[2]
        qz = env.cassie_state.rightFoot.orientation[3]

        sinp = 2 * (qw * qy - qz * qx)
        if np.abs(sinp) >= 1:
            env.theta_fr = np.copysign(np.pi / 2, sinp)  # use 90 degrees if out of range
        else:
            env.theta_fr = np.arcsin(sinp)

        # Left Foot Orientation
        qw = env.cassie_state.leftFoot.orientation[0]
        qx = env.cassie_state.leftFoot.orientation[1]
        qy = env.cassie_state.leftFoot.orientation[2]
        qz = env.cassie_state.leftFoot.orientation[3]

        sinp = 2 * (qw * qy - qz * qx)
        if np.abs(sinp) >= 1:
            env.theta_fl = np.copysign(np.pi / 2, sinp)  # use 90 degrees if out of range
        else:
            env.theta_fl = np.arcsin(sinp)

        env.theta_fr += env.theta
        env.theta_fl += env.theta

    # when foot is on the ground foot position = 0.005646181489023121
    # when force > 0.015 robot is stepping on it
    def check_legs_impact(self):
        env = self.env
        leftFootForce = (env.cassie_state.leftFoot.toeForce[2] + env.cassie_state.leftFoot.heelForce[2]) / 2.
        rightFootForce = (env.cassie_state.rightFoot.toeForce[2] + env.cassie_state.rightFoot.heelForce[2]) / 2.

        left_filter_out = env.impact_filter_alpha * leftFootForce + (
                1 - env.impact_filter_alpha) * env.impact_left_filter_mmry
        right_filter_out = env.impact_filter_alpha * rightFootForce + (
                1 - env.impact_filter_alpha) * env.impact_right_filter_mmry
        # print("left_filter_out, impact_left_filter_mmry: " + str(left_filter_out) + ", " + str(env.impact_left_filter_mmry))
        if left_filter_out <= env.impact_filter_thrshld_heavy < env.impact_left_filter_mmry or \
                left_filter_out <= env.impact_filter_thrshld_light < env.impact_left_filter_mmry:
            if env.left_leg_swinging:
                if env.trigger_swinging:
                    # env.left_leg_swinging = not env.left_leg_swinging
                    # env.counter = 0
                    if not env.robot_is_initializing:
                        env.end_of_step_impact_is_ready = True
                        # print("Left end_of_step_impact_is_ready")
                else:
                    env.trigger_swinging = True
            env.left_impacts_has_occurred = True
            env.both_impacts_has_occurred = env.left_impacts_has_occurred and env.right_impacts_has_occurred

            # print("Left Leg Impact")
            # print(env.two_legs_impacts_counter)
            if env.both_impacts_has_occurred:
                if env.two_legs_impacts_counter == 1:
                    # env.left_impacts_has_occurred = False
                    # env.right_impacts_has_occurred = False
                    # env.both_impacts_has_occurred = False
                    # env.trigger_swinging = True
                    env.first_tick = True
                env.two_legs_impacts_counter += 1
            # print("Left Leg Impact")

        if right_filter_out <= env.impact_filter_thrshld_heavy < env.impact_right_filter_mmry or \
                right_filter_out <= env.impact_filter_thrshld_light < env.impact_right_filter_mmry:
            if not env.left_leg_swinging:
                if env.trigger_swinging:
                    # env.left_leg_swinging = not env.left_leg_swinging
                    # env.counter = 0
                    if not env.robot_is_initializing:
                        env.end_of_step_impact_is_ready = True
                        # print("Right end_of_step_impact_is_ready")
                else:
                    env.trigger_swinging = True
                    # _sleep(2)
            # print("Right Leg Impact")
            env.right_impacts_has_occurred = True
            env.both_impacts_has_occurred = env.left_impacts_has_occurred and env.right_impacts_has_occurred
            if env.both_impacts_has_occurred:
                if env.two_legs_impacts_counter < 1:
                    # env.left_impacts_has_occurred = False
                    # env.right_impacts_has_occurred = False
                    # env.both_impacts_has_occurred = False
                    # env.trigger_swinging = True
                    env.first_tick = True
                    # env.P[4] = 10
                env.two_legs_impacts_counter += 1
            # print("Right Leg Impact")
            # _sleep(2)
        if env.two_legs_impacts_counter > 1 and env.sim.time() > 0.61:
            if env.robot_is_initializing:
                self.init_desired_spd()
            env.robot_is_initializing = False

        env.impact_left_filter_mmry = left_filter_out
        env.impact_right_filter_mmry = right_filter_out

    def step_simulation(self):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]
        qvel = np.copy(env.sim.qvel()).reshape(-1, 1)[env.vel_idx]
        env.u = pd_in_t()
        for i in range(5):
            env.u.leftLeg.motorPd.pGain[i] = env.P[i]
            env.u.rightLeg.motorPd.pGain[i] = env.P[i]

            env.u.leftLeg.motorPd.dGain[i] = env.D[i]
            env.u.rightLeg.motorPd.dGain[i] = env.D[i]

            env.u.leftLeg.motorPd.torque[i] = 0  # Feedforward torque
            env.u.rightLeg.motorPd.torque[i] = 0
        # print("P: " + str(env.P))
        # print("D: " + str(env.D))

        if env.left_leg_swinging:
            env.u.leftLeg.motorPd.torque[4] = env.gamma_sw_foot

            for i in range(4):
                env.u.leftLeg.motorPd.pTarget[i] = env.ref_traj_sw_leg[i]
                env.u.leftLeg.motorPd.dTarget[i] = env.ref_traj_sw_leg[i + 4]
                env.u.rightLeg.motorPd.pTarget[i] = env.ref_traj_st_leg[i]
                env.u.rightLeg.motorPd.dTarget[i] = env.ref_traj_st_leg[i + 4]

            env.u.leftLeg.motorPd.pTarget[0] += env.delta_sw_hroll
            env.u.leftLeg.motorPd.pTarget[2] += env.delta_sw_hpitch
            env.u.leftLeg.motorPd.pTarget[0] = np.clip(env.u.leftLeg.motorPd.pTarget[0], env.joints_lower_limit[0],
                                                       env.joints_upper_limit[0])
            env.u.leftLeg.motorPd.pTarget[2] = np.clip(env.u.leftLeg.motorPd.pTarget[2], env.joints_lower_limit[2],
                                                       env.joints_upper_limit[2])

            env.u.rightLeg.motorPd.pTarget[0] += env.u_st_hroll
            env.u.rightLeg.motorPd.pTarget[2] += env.u_st_hpitch
            env.u.rightLeg.motorPd.pTarget[0] = np.clip(env.u.rightLeg.motorPd.pTarget[0], env.joints_lower_limit[5],
                                                        env.joints_upper_limit[5])
            env.u.rightLeg.motorPd.pTarget[2] = np.clip(env.u.rightLeg.motorPd.pTarget[2], env.joints_lower_limit[7],
                                                        env.joints_upper_limit[7])

        else:
            env.u.rightLeg.motorPd.torque[4] = env.gamma_sw_foot

            for i in range(4):
                env.u.rightLeg.motorPd.pTarget[i] = env.ref_traj_sw_leg[i]
                env.u.rightLeg.motorPd.dTarget[i] = env.ref_traj_sw_leg[i + 4]
                env.u.leftLeg.motorPd.pTarget[i] = env.ref_traj_st_leg[i]
                env.u.leftLeg.motorPd.dTarget[i] = env.ref_traj_st_leg[i + 4]

            env.u.rightLeg.motorPd.pTarget[0] += env.delta_sw_hroll
            env.u.rightLeg.motorPd.pTarget[2] += env.delta_sw_hpitch
            env.u.rightLeg.motorPd.pTarget[0] = np.clip(env.u.rightLeg.motorPd.pTarget[0], env.joints_lower_limit[5],
                                                        env.joints_upper_limit[5])
            env.u.rightLeg.motorPd.pTarget[2] = np.clip(env.u.rightLeg.motorPd.pTarget[2], env.joints_lower_limit[7],
                                                        env.joints_upper_limit[7])

            env.u.leftLeg.motorPd.pTarget[0] += env.u_st_hroll
            env.u.leftLeg.motorPd.pTarget[2] += env.u_st_hpitch
            env.u.leftLeg.motorPd.pTarget[0] = np.clip(env.u.leftLeg.motorPd.pTarget[0], env.joints_lower_limit[0],
                                                       env.joints_upper_limit[0])
            env.u.leftLeg.motorPd.pTarget[2] = np.clip(env.u.leftLeg.motorPd.pTarget[2], env.joints_lower_limit[2],
                                                       env.joints_upper_limit[2])

        if env.robot_is_initializing:
            env.u.rightLeg.motorPd.torque[4] = 0
            env.u.leftLeg.motorPd.torque[4] = 0
            env.u.leftLeg.motorPd.pTarget[4] = env.foot_init_pos
            env.u.rightLeg.motorPd.pTarget[4] = env.foot_init_pos
        env.cassie_state = env.sim.step_pd(env.u)

    def init_desired_spd(self):
        env = self.env
        # env.v_x_desired = 0.3
        if np.random.rand() > 0.4:
            env.v_x_desired = np.random.uniform(-0.5, 1.0)
            env.v_y_desired = 0.
        else:
            env.v_x_desired = 0.
            env.v_y_desired = np.random.uniform(-0.3, 0.3)

