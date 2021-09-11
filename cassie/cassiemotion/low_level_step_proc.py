from ..cassiemujoco import pd_in_t
import numpy as np
from time import sleep as _sleep
from ..cassiemujoco.cassiemujoco_ctypes import cassie_user_in_t

class CassieLowStepProcessor:
    def __init__(self, cassie_env):
        self.env = cassie_env

    # Kd length of 5
    # Kfp length of 4
    # Kt length of 4
    def process_pd_gains(self, pd_gains):
        env = self.env
        # print(pd_gains.shape)
        env.Kt = pd_gains[5:9] * env.Kt_max
        env.D = pd_gains[:5] * env.D_max
        env.P = env.P_init
        # env.P = np.array([1100, 1000, 1300., 1600., 0])
        if env.robot_is_initializing:
            env.Kfp = np.array([0, 0, 0, 0])
            env.P = np.array([400, 200, 200, 500., 600.])
        else:
            env.Kfp = pd_gains[9:13] * env.Kfp_gain + env.Kfp_offset
            env.smo = pd_gains[13:17] * env.smox_gain + env.smox_offset
            env.fil_para_x = 0.04
            # if env.tg_velocity_x_is_transient:
            #     # env.Kfp = pd_gains[9:13] * env.Kfp_gain + env.Kfp_offset
            #     # env.smo = pd_gains[13:17] * env.smox_gain + env.smox_offset
            #     env.fil_para_x = 0.2
            # else:
            #     # env.Kfp = pd_gains[9:13] * env.Kfp_gain_2 + env.Kfp_offset_2
            #     # env.smo = pd_gains[13:17] * env.smox_gain_2 + env.smox_offset_2
            #     env.fil_para_x = 0.04

            # env.long_lambda = 7.0
            # print(env.Kfp)
            # env.Kfp = np.array([0.1, 0.25, 0.4, 0.35])
            # env.Kt = np.array([100, 20, -100, -20])
            # env.P = np.array([400., 200., 500., 500., 0.])

            # print(env.D)
            # env.D = np.array([10. , 4.  , 15. , 15. , 0.])
            # env.P = np.array([1381.12396002, 1524.67489243, 1277.8519392, 1611.56505346, 0.])
            # env.Kfp[:3] = np.array([-0.93531036, -1.26725531, -0.5520571])
                                    # P     D     I
            # env.Kfp = np.array([-1.0, -0.2, -0.1, -0.1, -0.1, -0.1])

            # print("P= " + str(env.P))
            # print("D= " + str(env.D))
            # print("Kt= " + str(env.Kt))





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

        # print("leftFootForce, rightFootForce: " + str(leftFootForce) + ", " + str(rightFootForce))
        left_filter_out = env.impact_filter_alpha * leftFootForce + (
                1 - env.impact_filter_alpha) * env.impact_left_filter_mmry
        right_filter_out = env.impact_filter_alpha * rightFootForce + (
                1 - env.impact_filter_alpha) * env.impact_right_filter_mmry
        # print("right_filter_out, impact_right_filter_mmry: " + str(right_filter_out) + ", " + str(env.impact_right_filter_mmry))
        if left_filter_out <= env.impact_filter_thrshld_heavy < env.impact_left_filter_mmry or \
                left_filter_out <= env.impact_filter_thrshld_light < env.impact_left_filter_mmry:
            if env.left_leg_swinging:
                if env.trigger_swinging:
                    # env.left_leg_swinging = not env.left_leg_swinging
                    # env.counter = 0
                    if not env.robot_is_initializing and env.s > 0.5:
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
                    if not env.robot_is_initializing and env.s > 0.5:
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
        if env.two_legs_impacts_counter > 1 and env.sim.time() > env.time_to_go_walking:
            # if env.task_prev == 2 and env.task == 1:
                # self.init_desired_spd()
                # env.dqx_b_fil = 0.
                # env.dqy_b_fil = 0.
                # env.dqz_b_fil = 0.
            # self.init_desired_spd()
            env.robot_is_initializing = False
            env.swap_legs = True

        env.impact_left_filter_mmry = left_filter_out
        env.impact_right_filter_mmry = right_filter_out

        if env.left_leg_swinging:
            env.swing_grf = -env.cassie_state.leftFoot.heelForce[2]
            env.stance_grf = -env.cassie_state.rightFoot.heelForce[2]
        else:
            env.swing_grf = -env.cassie_state.rightFoot.heelForce[2]
            env.stance_grf = -env.cassie_state.leftFoot.heelForce[2]

    def step_simulation(self):
        env = self.env
        if env.robot_is_initializing:# or env.dont_release:
            self.step_simulation_stance()
        else:
            self.step_simulation_walking()

        # env.cassie_state = env.sim.step_pd(env.u)
        env.u_ = self.clip_signals(env.u)
        env.cassie_state = env.sim.step_w_state_out(env.u_)

    def init_desired_spd(self):
        env = self.env
        if not env.speed_is_initialized:
            # env.v_x_desired = 1.
            # env.v_x_desired = np.random.uniform(0., 0.8)
            # if np.random.rand() > 0.4:
            # env.v_x_desired = np.random.uniform(0.0, 0.6)
            # env.v_y_desired = 0.
            # else:
            #     env.v_x_desired = 0.
            #     env.v_y_desired = np.random.uniform(-0.10, 0.10)
            # env.v_x_desired = 0.0
            # env.v_y_desired = 0.0
            # print("vx_des = " + str(env.v_x_desired))
            # print("vy_des = " + str(env.v_y_desired))
            # env.v_x_desired = np.random.uniform(-0.5, 1.0)
            # if np.random.rand() > 0.4:
            #     env.v_x_desired = np.random.uniform(-0.5, 1.0)
            #     env.v_y_desired = 0.
            # else:
            #     env.v_x_desired = 0.
            #     env.v_y_desired = np.random.uniform(-0.3, 0.3)
            env.speed_is_initialized = True

    def clip_signals(self, u):
        env = self.env
        u_ = cassie_user_in_t()
        qpos = np.copy(env.sim.qpos())[env.pos_idx]
        qvel = np.copy(env.sim.qvel())[env.vel_idx]

        # if env.left_leg_swinging:
        #     print(str(env.u.leftLeg.motorPd.pTarget[2]) + " before clip L")
        # else:
        #     print(str(env.u.rightLeg.motorPd.pTarget[2]) + " before clip R")

        for i in range(5):
            if not env.robot_is_initializing:
                if env.left_leg_swinging:
                    env.u.leftLeg.motorPd.pTarget[i] = np.clip(env.u.leftLeg.motorPd.pTarget[i],
                                                               env.swing_joints_lower_limit[i],
                                                               env.swing_joints_upper_limit[i])
                    if np.abs(env.u.leftLeg.motorPd.pTarget[i] - env.swing_joints_lower_limit[i]) < 0.01 or \
                            np.abs(env.u.leftLeg.motorPd.pTarget[i] - env.swing_joints_upper_limit[i]) < 0.01:
                        env.u.leftLeg.motorPd.dTarget[i] = 0.
                    env.u.rightLeg.motorPd.pTarget[i] = np.clip(env.u.rightLeg.motorPd.pTarget[i],
                                                                env.stance_joints_lower_limit[i + 5],
                                                                env.stance_joints_upper_limit[i + 5])
                    if np.abs(env.u.rightLeg.motorPd.pTarget[i] - env.stance_joints_lower_limit[i]) < 0.01 or \
                            np.abs(env.u.rightLeg.motorPd.pTarget[i] - env.stance_joints_upper_limit[i]) < 0.01:
                        env.u.rightLeg.motorPd.dTarget[i] = 0.
                else:
                    env.u.rightLeg.motorPd.pTarget[i] = np.clip(env.u.rightLeg.motorPd.pTarget[i],
                                                                env.swing_joints_lower_limit[i + 5],
                                                                env.swing_joints_upper_limit[i + 5])
                    if np.abs(env.u.rightLeg.motorPd.pTarget[i] - env.swing_joints_lower_limit[i]) < 0.01 or \
                            np.abs(env.u.rightLeg.motorPd.pTarget[i] - env.swing_joints_upper_limit[i]) < 0.01:
                        env.u.rightLeg.motorPd.dTarget[i] = 0.
                    env.u.leftLeg.motorPd.pTarget[i] = np.clip(env.u.leftLeg.motorPd.pTarget[i],
                                                               env.stance_joints_lower_limit[i],
                                                               env.stance_joints_upper_limit[i])
                    if np.abs(env.u.leftLeg.motorPd.pTarget[i] - env.stance_joints_lower_limit[i]) < 0.01 or \
                            np.abs(env.u.leftLeg.motorPd.pTarget[i] - env.stance_joints_upper_limit[i]) < 0.01:
                        env.u.leftLeg.motorPd.dTarget[i] = 0.

            u_.torque[i] = u.leftLeg.motorPd.torque[i] + u.leftLeg.motorPd.pGain[i] * (
                    u.leftLeg.motorPd.pTarget[i] - qpos[i]) + u.leftLeg.motorPd.dGain[i] * (
                                   u.leftLeg.motorPd.dTarget[i] - qvel[i])

            u_.torque[i + 5] = u.rightLeg.motorPd.torque[i] + u.rightLeg.motorPd.pGain[i] * (
                    u.rightLeg.motorPd.pTarget[i] - qpos[i + 5]) + u.rightLeg.motorPd.dGain[i] * (
                                       u.rightLeg.motorPd.dTarget[i] - qvel[i + 5])

            u_.torque[i] = np.clip(u_.torque[i], -env.joints_torque_limit[i], env.joints_torque_limit[i])
            u_.torque[i + 5] = np.clip(u_.torque[i + 5], -env.joints_torque_limit[i], env.joints_torque_limit[i])
        # if env.left_leg_swinging:
        #     print(str(env.u.leftLeg.motorPd.pTarget[2]) + " from clip L")
        #     # print(str(env.u.rightLeg.motorPd.pTarget[3]) + " from clip")
        #     # print("Knee " + str(qpos[8]))
        #     # print("Pitch " + str(qpos[7]))
        #     # print("foot " + str(qpos[9]))
        # else:
        #     print(str(env.u.rightLeg.motorPd.pTarget[2]) + " from clip R")
        #     # print(str(env.u.leftLeg.motorPd.pTarget[3]) + " from clip")
        #     # print("Knee " + str(qpos[3]))
        #     # print("Pitch " + str(qpos[2]))
        #     # print("foot " + str(qpos[4]))
        # print("height " + str(env.sim.qpos()[2]))
        return u_

    def step_simulation_walking(self):
        env = self.env
        qpos = np.copy(env.sim.qpos())[env.pos_idx]
        qvel = np.copy(env.sim.qvel())[env.vel_idx]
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

            # Swing legs
            for i in range(4):
                env.u.leftLeg.motorPd.pTarget[i] = env.ref_traj_sw_leg[i]
                env.u.leftLeg.motorPd.dTarget[i] = env.ref_traj_sw_leg[i + 4]

            env.u.leftLeg.motorPd.pGain[0] *= 1 - env.s_L
            env.u.leftLeg.motorPd.dGain[0] *= 1 - env.s_L
            env.u.leftLeg.motorPd.pTarget[0] += env.delta_sw_hroll
            env.u.leftLeg.motorPd.dTarget[0] += env.delta_sw_dhroll
            env.u.leftLeg.motorPd.torque[0] = env.s_L * env.u_st_hroll

            env.u.leftLeg.motorPd.pGain[2] *= 1 - env.s_L
            env.u.leftLeg.motorPd.dGain[2] *= 1 - env.s_L
            env.u.leftLeg.motorPd.pTarget[2] += env.delta_sw_hpitch
            env.u.leftLeg.motorPd.dTarget[2] += env.delta_sw_dhpitch
            env.u.leftLeg.motorPd.torque[2] = env.s_L * env.u_st_hpitch


            # Stance legs
            env.u.rightLeg.motorPd.pGain[0] = 0.
            env.u.rightLeg.motorPd.dGain[0] = 0.
            env.u.rightLeg.motorPd.torque[0] = env.s_R * env.u_st_hroll
            # env.u.rightLeg.motorPd.pTarget[1] = env.ref_traj_st_leg[0]
            # env.u.rightLeg.motorPd.dTarget[1] = env.ref_traj_st_leg[2]
            env.u.rightLeg.motorPd.torque[1] = env.u_st_hyaw

            # if the leg is off the ground, use the pd and give it the same of its position
            env.u.rightLeg.motorPd.pGain[2] *= 1 - env.s_R
            env.u.rightLeg.motorPd.dGain[2] *= 1 - env.s_R
            env.u.rightLeg.motorPd.pTarget[2] = qpos[7]
            env.u.rightLeg.motorPd.dTarget[2] = 0.
            env.u.rightLeg.motorPd.torque[2] = env.s_R * env.u_st_hpitch

            env.u.rightLeg.motorPd.pTarget[3] = env.ref_traj_st_leg[1]
            env.u.rightLeg.motorPd.dTarget[3] = env.ref_traj_st_leg[3]

        else:
            env.u.rightLeg.motorPd.torque[4] = env.gamma_sw_foot

            # Swing legs
            for i in range(4):
                env.u.rightLeg.motorPd.pTarget[i] = env.ref_traj_sw_leg[i]
                env.u.rightLeg.motorPd.dTarget[i] = env.ref_traj_sw_leg[i + 4]

            env.u.rightLeg.motorPd.pGain[0] *= 1 - env.s_R
            env.u.rightLeg.motorPd.dGain[0] *= 1 - env.s_R
            env.u.rightLeg.motorPd.pTarget[0] += env.delta_sw_hroll
            env.u.rightLeg.motorPd.dTarget[0] += env.delta_sw_dhroll
            env.u.rightLeg.motorPd.torque[0] = env.s_R * env.u_st_hroll

            env.u.rightLeg.motorPd.pGain[2] *= 1 - env.s_R
            env.u.rightLeg.motorPd.dGain[2] *= 1 - env.s_R
            # print(str(env.u.rightLeg.motorPd.pTarget[2]) + " before adding hpitch")
            env.u.rightLeg.motorPd.pTarget[2] += env.delta_sw_hpitch
            # print(str(env.u.rightLeg.motorPd.pTarget[2]) + " after adding hpitch")
            env.u.rightLeg.motorPd.dTarget[2] += env.delta_sw_dhpitch
            env.u.rightLeg.motorPd.torque[2] = env.s_R * env.u_st_hpitch


            # Stance legs
            env.u.leftLeg.motorPd.pGain[0] = 0.
            env.u.leftLeg.motorPd.dGain[0] = 0.
            env.u.leftLeg.motorPd.torque[0] = env.s_L * env.u_st_hroll
            # env.u.leftLeg.motorPd.pTarget[1] = env.ref_traj_st_leg[0]
            # env.u.leftLeg.motorPd.dTarget[1] = env.ref_traj_st_leg[2]
            env.u.leftLeg.motorPd.torque[1] = env.u_st_hyaw
            # if the leg is off the ground, use the pd and give it the same of its position
            env.u.leftLeg.motorPd.pGain[2] *= 1 - env.s_L
            env.u.leftLeg.motorPd.dGain[2] *= 1 - env.s_L
            env.u.leftLeg.motorPd.pTarget[2] = qpos[2]
            env.u.leftLeg.motorPd.dTarget[2] = 0
            env.u.leftLeg.motorPd.torque[2] = env.s_L * env.u_st_hpitch

            env.u.leftLeg.motorPd.pTarget[3] = env.ref_traj_st_leg[1]
            env.u.leftLeg.motorPd.dTarget[3] = env.ref_traj_st_leg[3]

        # print(env.u.rightLeg.motorPd.pTarget[0])
        # print(env.s_R)


    def step_simulation_stance(self):
        env = self.env

        for i in range(5):
            env.u.leftLeg.motorPd.pGain[i] = 0.
            env.u.leftLeg.motorPd.dGain[i] = 0.
            env.u.rightLeg.motorPd.pGain[i] = 0.
            env.u.rightLeg.motorPd.dGain[i] = 0.

            env.u.leftLeg.motorPd.torque[i] = env.u_stance[i]
            env.u.rightLeg.motorPd.torque[i] = env.u_stance[i + 5]
