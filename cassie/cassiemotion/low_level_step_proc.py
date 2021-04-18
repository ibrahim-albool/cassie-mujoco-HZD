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

    # when foot is on the ground foot position = 0.005646181489023121
    # when force > 0.015 robot is stepping on it
    def check_legs_impact(self):
        env = self.env
        qpos = np.copy(env.sim.qpos())
        leftHeelSpring = qpos[17]
        rightHeelSpring = qpos[31]
        pos = np.zeros((6,))
        env.sim.foot_pos(pos)
        zPosLeft = pos[2]
        zPosRight = pos[-1]
        # print("rightHeelSpringc "  + str(rightHeelSpring))
        # print("zPosRight "  + str(zPosRight))

        steppingOnLeftLeg = np.abs(leftHeelSpring) > 0.015 and zPosLeft < 0.0065
        steppingOnRightLeg = np.abs(rightHeelSpring) > 0.015 and zPosRight < 0.0065

        # print("steppingOnLeftLeg "  + str(steppingOnLeftLeg))
        # print("steppingOnRightLeg "  + str(steppingOnRightLeg))

        left_filter_out = env.impact_filter_alpha * float(steppingOnLeftLeg) + (1 - env.impact_filter_alpha) * env.impact_left_filter_mmry
        right_filter_out = env.impact_filter_alpha * float(steppingOnRightLeg) + (1 - env.impact_filter_alpha) * env.impact_right_filter_mmry

        # print("steppingOnLeftLeg: " + str(steppingOnLeftLeg))

        if left_filter_out >= env.impact_filter_thrshld > env.impact_left_filter_mmry:
            if env.left_leg_swinging:
                env.trigger_swinging = True
            # print("Left Leg Impact")
            # env.step_start_time = env.sim.time()
            env.impact_delay_timer_active = True
            env.impact_delay_timer_counter = 0
            env.impact_delay_timer_buffer = False

        if right_filter_out >= env.impact_filter_thrshld > env.impact_right_filter_mmry:
            if not env.left_leg_swinging:
                env.trigger_swinging = True
            # print("Right Leg Impact")
            # env.step_start_time = env.sim.time()
            env.impact_delay_timer_active = True
            env.impact_delay_timer_counter = 0
            env.impact_delay_timer_buffer = True

        self.impact_delay_timer()
        env.impact_left_filter_mmry = left_filter_out
        env.impact_right_filter_mmry = right_filter_out

    # # the left_leg_swinging next value is stored in impact_delay_timer_buffer
    # # when the time comes the value is moved to left_leg_swinging
    def impact_delay_timer(self):
        env = self.env
        if env.impact_delay_timer_active:
            env.impact_delay_timer_counter += 1
            if env.impact_delay_timer_counter >= env.impact_delay_timer_count:
                # env.left_leg_swinging = env.impact_delay_timer_buffer
                # env.steps_counter += 1
                # env.trigger_swinging = True
                env.impact_delay_timer_counter = 0
                env.impact_delay_timer_active = False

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

        torques = np.array([env.cassie_state.leftLeg.hipRollDrive.torque,
                            env.cassie_state.leftLeg.hipYawDrive.torque,
                            env.cassie_state.leftLeg.hipPitchDrive.torque,
                            env.cassie_state.leftLeg.kneeDrive.torque,
                            env.cassie_state.leftLeg.footDrive.torque,
                            env.cassie_state.rightLeg.hipRollDrive.torque,
                            env.cassie_state.rightLeg.hipYawDrive.torque,
                            env.cassie_state.rightLeg.hipPitchDrive.torque,
                            env.cassie_state.rightLeg.kneeDrive.torque,
                            env.cassie_state.rightLeg.footDrive.torque]).reshape(-1, 1)
        # position
        # velocity
        # torque
        # driveTemperature
        # dcLinkVoltage
        # torqueLimit

        # hipRollDrive
        # hipYawDrive
        # hipPitchDrive
        # kneeDrive
        # footDrive



        if env.left_leg_swinging:
            env.u.rightLeg.motorPd.pGain[4] = 0
            env.u.rightLeg.motorPd.dGain[4] = 0

            env.u.leftLeg.motorPd.pGain[4] = 0
            env.u.leftLeg.motorPd.dGain[4] = 0

            env.u.leftLeg.motorPd.pTarget[4] = np.clip(env.gamma_sw_foot, env.joints_lower_limit[4],
                                                       env.joints_upper_limit[4])  # - 1.099557429 #

            # env.u.rightLeg.motorPd.pTarget[4] = - 1.099557429 # np.clip(env.gamma_sw_foot,
            # env.joints_lower_limit[9],env.joints_upper_limit[9])
            for i in range(4):
                env.u.leftLeg.motorPd.pTarget[i] = env.ref_traj_sw_leg[i]
                env.u.leftLeg.motorPd.dTarget[i] = env.ref_traj_sw_leg[i + 4]

                env.u.rightLeg.motorPd.pTarget[i] = env.ref_traj_st_leg[i]
                env.u.rightLeg.motorPd.dTarget[i] = env.ref_traj_st_leg[i + 4]

            # env.u.leftLeg.motorPd.pTarget[0] += env.delta_sw_hroll_p + env.delta_sw_hroll_d
            # env.u.leftLeg.motorPd.dTarget[0] += env.delta_sw_hroll_d
            # env.u.leftLeg.motorPd.pTarget[2] += env.delta_sw_hpitch_p + env.delta_sw_hpitch_d
            # env.u.leftLeg.motorPd.dTarget[2] += env.delta_sw_hpitch_d

            # env.u.rightLeg.motorPd.pTarget[0] += env.u_st_hroll
            # env.u.rightLeg.motorPd.pTarget[2] += env.u_st_hpitch

            env.u.rightLeg.motorPd.pGain[0] = 0
            env.u.rightLeg.motorPd.dGain[0] = 0
            env.u.rightLeg.motorPd.pGain[2] = 0
            env.u.rightLeg.motorPd.dGain[2] = 0
            env.u.rightLeg.motorPd.torque[0] = env.u_st_hroll
            env.u.rightLeg.motorPd.torque[2] = env.u_st_hpitch
            if not env.trigger_swinging:
                env.u.leftLeg.motorPd.pGain[0] = 0
                env.u.leftLeg.motorPd.dGain[0] = 0
                env.u.leftLeg.motorPd.pGain[2] = 0
                env.u.leftLeg.motorPd.dGain[2] = 0
                env.u.leftLeg.motorPd.torque[0] = env.u_st_hroll
                env.u.leftLeg.motorPd.torque[2] = env.u_st_hpitch

            # print("right knee st, pos, taw: " + str([env.u.rightLeg.motorPd.pTarget[3],qpos[8][0], env.taw]))
            # print("right knee st vel: " + str(env.u.leftLeg.motorPd.dTarget[3]))
            env.trajectories[0:4, env.counter:env.counter+1] = qpos[:4]
            env.trajectories[4:8, env.counter:env.counter+1] = qvel[:4]
            env.trajectories[8:12, env.counter:env.counter+1] = torques[:4]

        else:
            env.u.leftLeg.motorPd.pGain[4] = 0
            env.u.leftLeg.motorPd.dGain[4] = 0

            env.u.rightLeg.motorPd.pGain[4] = 0
            env.u.rightLeg.motorPd.dGain[4] = 0

            env.u.rightLeg.motorPd.pTarget[4] = np.clip(env.gamma_sw_foot, env.joints_lower_limit[9],
                                                        env.joints_upper_limit[9])  # - 1.82 #

            # env.u.leftLeg.motorPd.pTarget[4] = - 1.82 # np.clip(env.gamma_sw_foot,env.joints_lower_limit[4],env.joints_upper_limit[4])
            for i in range(4):
                env.u.rightLeg.motorPd.pTarget[i] = env.ref_traj_sw_leg[i]  # env.start_traj_sw_leg[i] #
                env.u.rightLeg.motorPd.dTarget[i] = env.ref_traj_sw_leg[i + 4]  # 0. #

                env.u.leftLeg.motorPd.pTarget[i] = env.ref_traj_st_leg[i]  # env.end_traj_sw_leg[i] #
                env.u.leftLeg.motorPd.dTarget[i] = env.ref_traj_st_leg[i + 4]  # 0. #

            # env.u.rightLeg.motorPd.pTarget[0] += env.delta_sw_hroll_p + env.delta_sw_hroll_d
            # env.u.rightLeg.motorPd.dTarget[0] += env.delta_sw_hroll_d
            # env.u.rightLeg.motorPd.pTarget[2] += env.delta_sw_hpitch_p + env.delta_sw_hpitch_d
            # env.u.rightLeg.motorPd.dTarget[2] += env.delta_sw_hpitch_d

            # env.u.leftLeg.motorPd.pTarget[0] += env.u_st_hroll
            # env.u.leftLeg.motorPd.dTarget[0] += env.u_st_hroll_d
            # env.u.leftLeg.motorPd.pTarget[2] += env.u_st_hpitch
            # env.u.leftLeg.motorPd.dTarget[2] += env.u_st_hpitch_d

            env.u.leftLeg.motorPd.pGain[0] = 0
            env.u.leftLeg.motorPd.dGain[0] = 0
            env.u.leftLeg.motorPd.pGain[2] = 0
            env.u.leftLeg.motorPd.dGain[2] = 0
            env.u.leftLeg.motorPd.torque[0] = env.u_st_hroll
            env.u.leftLeg.motorPd.torque[2] = env.u_st_hpitch
            if not env.trigger_swinging:
                env.u.rightLeg.motorPd.pGain[0] = 0
                env.u.rightLeg.motorPd.dGain[0] = 0
                env.u.rightLeg.motorPd.pGain[2] = 0
                env.u.rightLeg.motorPd.dGain[2] = 0
                env.u.rightLeg.motorPd.torque[0] = env.u_st_hroll
                env.u.rightLeg.motorPd.torque[2] = env.u_st_hpitch

            # print(qpos[5:-1].shape)
            # print(env.trajectories[0:4, env.counter:env.counter+1].shape)
            env.trajectories[0:4, env.counter:env.counter+1] = qpos[5:-1]
            env.trajectories[4:8, env.counter:env.counter+1] = qvel[5:-1]
            env.trajectories[8:12, env.counter:env.counter+1] = torques[5:-1]

            # print("left knee st, err: " + str(env.u.leftLeg.motorPd.pTarget[3]) + ", " + str(qpos[3]) + ", " + str(env.u.leftLeg.motorPd.pTarget[3] - qpos[3]))
            # print("left knee st vel: " + str(env.u.leftLeg.motorPd.dTarget[3]))
            # if hasattr(env, 'u_'):
            #     print("left knee st, pos, u, taw: " + str([env.u.leftLeg.motorPd.pTarget[3], qpos[3][0], env.u_.torque[3], env.taw]))

            # Pitch preprepared trajectory tracking
            # if env.cntt_>=env.traj_pos.shape[0]:
            #     env.cntt_=0
            # env.u.rightLeg.motorPd.pTarget[2] = env.traj_pos[env.cntt_]
            # env.u.rightLeg.motorPd.dTarget[2] = env.traj_vel[env.cntt_]

            # env.u.leftLeg.motorPd.pTarget[2] = env.traj_pos[env.cntt_]
            # env.u.leftLeg.motorPd.dTarget[2] = env.traj_vel[env.cntt_]
            # env.cntt_+=1

        # for i in range(4):
        #     env.u.leftLeg.motorPd.pTarget[i] = np.clip(env.u.leftLeg.motorPd.pTarget[i], env.joints_lower_limit[i],
        #                                                env.joints_upper_limit[i])
        #     env.u.leftLeg.motorPd.dTarget[i] = np.clip(env.u.leftLeg.motorPd.dTarget[i], -env.max_joint_speed[i][0],
        #                                                env.max_joint_speed[i][0])
        #
        #     env.u.rightLeg.motorPd.pTarget[i] = np.clip(env.u.rightLeg.motorPd.pTarget[i],
        #                                                 env.joints_lower_limit[i + 5], env.joints_upper_limit[i + 5])
        #     env.u.rightLeg.motorPd.dTarget[i] = np.clip(env.u.rightLeg.motorPd.dTarget[i],
        #                                                 -env.max_joint_speed[i][0], env.max_joint_speed[i][0])

        # print("current pr,dr target, taw: " + str(env.u.rightLeg.motorPd.pTarget[2]) + ", " + str(env.u.rightLeg.motorPd.dTarget[2]) + ", " + str(env.taw))
        # qpos = np.copy(env.sim.qpos())[env.pos_idx]
        # qvel = np.copy(env.sim.qvel())
        # print("e_rpitch p,s = " + str(env.u.rightLeg.motorPd.pTarget[2] - qpos[23]) + ", " + str(env.u.rightLeg.motorPd.dTarget[2] - qvel[21]) )

        # print("ly,ry: " + str(qpos[[1,6]]))

        # env.u.leftLeg.motorPd.pTarget[0] = 0.
        # env.u.leftLeg.motorPd.dTarget[0] = 0.
        # env.u.rightLeg.motorPd.pTarget[0] = 0.
        # env.u.rightLeg.motorPd.dTarget[0] = 0.

        # print("lr,rr, reference lr,rr: " + str([qpos[[0,5]],env.u.leftLeg.motorPd.pTarget[0],env.u.rightLeg.motorPd.pTarget[0]]))
        # if not env.left_leg_swinging:
        #     print("rpref,rp,ref_vel,taw: " + str([env.u.rightLeg.motorPd.pTarget[2],qpos[7],env.u.rightLeg.motorPd.dTarget[2],env.taw]))
        # else:
        #     print("rp,theta: " + str([qpos[7],env.theta]))

        # print("qpos lp,lk,rp,rk,taw: " + str([qpos[[2,3,7,8]],env.taw]))
        # print("qpos lp,rp: " + str(qpos[[2,7]]))
        # print("swing:r,y,p,k,speeds, dswr,dswp: " + str([env.ref_traj_sw_leg,env.delta_sw_hroll,env.delta_sw_hpitch]))

        # right leg pitch and knee joints' position
        # print("err rght p,k:" + str(env.ref_traj_sw_leg[[2,3]] ))#- qpos[[7,8]][:,0]))
        # print("err rght p,k:" + str( qpos[[7,8]][:,0]))

        # right leg roll and yaw joints' positions
        # print("err rght r,y:" + str(env.ref_traj_sw_leg[[0,1]] - qpos[[5,6]][:,0]))

        # print("stnc:r,y,p,k,speeds, dstr,dstp: " + str([env.ref_traj_st_leg,env.u_st_hroll,env.u_st_hpitch]))

        # env.cassie_state = env.sim.step_pd(env.u)
        env.cassie_state, env.u_ = env.sim.step_pd_(env.u)
