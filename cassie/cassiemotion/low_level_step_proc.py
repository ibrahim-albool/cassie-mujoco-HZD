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
        env.D = pd_gains[:5] * env.D_max
        env.Kfp = pd_gains[5:9] * env.Kfp_gain + env.Kfp_offset
        env.Kt = pd_gains[9:] * env.Kt_max
        # env.D[2] *= 1.8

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

        if left_filter_out <= env.impact_filter_thrshld < env.impact_left_filter_mmry:
            if env.trigger_swinging:
                # env.left_leg_swinging = not env.left_leg_swinging
                # env.counter = 0
                env.go_on_sweet_heart = True
            else:
                if env.left_leg_swinging:
                    env.trigger_swinging = True
            # print("Left Leg Impact")

        if right_filter_out <= env.impact_filter_thrshld < env.impact_right_filter_mmry:
            if env.trigger_swinging:
                # env.left_leg_swinging = not env.left_leg_swinging
                # env.counter = 0
                env.go_on_sweet_heart = True
            else:
                if not env.left_leg_swinging:
                    env.trigger_swinging = True
                    # _sleep(2)
            # print("Right Leg Impact")
            # _sleep(2)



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
            env.u.rightLeg.motorPd.pGain[4] = 0
            env.u.rightLeg.motorPd.dGain[4] = 0
            env.u.leftLeg.motorPd.pGain[4] = 0
            env.u.leftLeg.motorPd.dGain[4] = 0

            env.u.leftLeg.motorPd.torque[4] = env.gamma_sw_foot

            for i in range(4):
                env.u.leftLeg.motorPd.pTarget[i] = env.ref_traj_sw_leg[i]
                env.u.leftLeg.motorPd.dTarget[i] = env.ref_traj_sw_leg[i + 4]

                env.u.rightLeg.motorPd.pTarget[i] = env.ref_traj_st_leg[i]
                env.u.rightLeg.motorPd.dTarget[i] = env.ref_traj_st_leg[i + 4]

            env.u.rightLeg.motorPd.pGain[0] = 0
            env.u.rightLeg.motorPd.dGain[0] = 0
            env.u.rightLeg.motorPd.pGain[2] = 0
            env.u.rightLeg.motorPd.dGain[2] = 0
            env.u.rightLeg.motorPd.torque[0] = env.u_st_hroll
            env.u.rightLeg.motorPd.torque[2] = env.u_st_hpitch
            # if not env.trigger_swinging:
            #     env.u.leftLeg.motorPd.pGain[0] = 0
            #     env.u.leftLeg.motorPd.dGain[0] = 0
            #     env.u.leftLeg.motorPd.pGain[2] = 0
            #     env.u.leftLeg.motorPd.dGain[2] = 0
            #     env.u.leftLeg.motorPd.torque[0] = env.u_st_hroll
            #     env.u.leftLeg.motorPd.torque[2] = env.u_st_hpitch

        else:
            env.u.leftLeg.motorPd.pGain[4] = 0
            env.u.leftLeg.motorPd.dGain[4] = 0
            env.u.rightLeg.motorPd.pGain[4] = 0
            env.u.rightLeg.motorPd.dGain[4] = 0
            env.u.rightLeg.motorPd.torque[4] = env.gamma_sw_foot

            for i in range(4):
                env.u.rightLeg.motorPd.pTarget[i] = env.ref_traj_sw_leg[i]  # env.start_traj_sw_leg[i] #
                env.u.rightLeg.motorPd.dTarget[i] = env.ref_traj_sw_leg[i + 4]  # 0. #

                env.u.leftLeg.motorPd.pTarget[i] = env.ref_traj_st_leg[i]  # env.end_traj_sw_leg[i] #
                env.u.leftLeg.motorPd.dTarget[i] = env.ref_traj_st_leg[i + 4]  # 0. #

            env.u.rightLeg.motorPd.pTarget[0] = -0.1
            env.u.rightLeg.motorPd.dTarget[0] = 0.

            env.u.leftLeg.motorPd.pGain[0] = 0
            env.u.leftLeg.motorPd.dGain[0] = 0
            env.u.leftLeg.motorPd.pGain[2] = 0
            env.u.leftLeg.motorPd.dGain[2] = 0
            env.u.leftLeg.motorPd.torque[0] = env.u_st_hroll
            env.u.leftLeg.motorPd.torque[2] = env.u_st_hpitch
            # if not env.trigger_swinging:
            #     env.u.rightLeg.motorPd.pGain[0] = 0
            #     env.u.rightLeg.motorPd.dGain[0] = 0
            #     env.u.rightLeg.motorPd.pGain[2] = 0
            #     env.u.rightLeg.motorPd.dGain[2] = 0
            #     env.u.rightLeg.motorPd.torque[0] = env.u_st_hroll
            #     env.u.rightLeg.motorPd.torque[2] = env.u_st_hpitch


        env.cassie_state = env.sim.step_pd(env.u)
        # print("knee right pos, vel: " + str([env.u.rightLeg.motorPd.pTarget[3], env.u.rightLeg.motorPd.dTarget[3], qpos[8][0]]))

        # print("orient force: " + str(env.theta_fr))
        # print("toe force: " + str(env.cassie_state.leftFoot.toeForce[2]))
        # print("heel force: " + str(env.cassie_state.leftFoot.heelForce[2]))
        # if env.cassie_state.leftFoot.toeForce[2] < -80.:
        #     _sleep(2)

        # env.cassie_state, env.u_ = env.sim.step_pd_(env.u)
