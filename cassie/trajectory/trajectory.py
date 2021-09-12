import numpy as np
from time import sleep as _sleep
from scipy import signal


class CassieTrajectory:
    def __init__(self, cassie_env):
        self.alphas = np.zeros((4, 6))
        self.env = cassie_env

    def prepare_standing_trajectories(self):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]
        env.step_start_time = 0.
        env.s = 0.
        env.s_prev = 0.
        # if not env.left_leg_swinging:
        #     # the first execution
        #     if not env.both_impacts_has_occurred:
        #         env.end_traj_st_leg = qpos[[6, 8]]
        #         env.end_traj_sw_leg = qpos[:4]
        #         # print("both_impacts_has_occurred")
        #     # at first impact feed with the desired Cassie pose
        #     elif env.robot_is_initializing:
        #         # knee
        #         # qpos[3] = -1.335
        #         # qpos[8] = -1.335
        #         qpos[3] = -1.28
        #         qpos[8] = -1.28
        #         env.end_traj_st_leg = qpos[[6, 8]]
        #         env.end_traj_sw_leg = qpos[:4]
        #         # print("robot_is_initializing")
        #         # env.impact_filter_alpha = 0.6
        # else:
        #     # the first execution
        #     if not env.both_impacts_has_occurred:
        #         env.end_traj_st_leg = qpos[[1, 3]]
        #         env.end_traj_sw_leg = qpos[5:-1]
        #     # at first impact feed with the desired Cassie pose
        #     elif env.robot_is_initializing:
        #         # knee
        #         qpos[3] = -1.28
        #         qpos[8] = -1.28
        #         env.end_traj_st_leg = qpos[[1, 3]]
        #         env.end_traj_sw_leg = qpos[5:-1]

        if not env.left_leg_swinging:
            env.ref_traj_sw_leg[2] = qpos[7, 0]
        else:
            env.ref_traj_sw_leg[2] = qpos[2, 0]
        env.ref_traj_sw_leg[0] = 0.
        env.ref_traj_sw_leg[3] = env.end_traj_st_leg[1, 0]
        env.ref_traj_sw_leg[1] = 0.
        env.ref_traj_st_leg[1] = env.end_traj_sw_leg[3, 0]
        env.ref_traj_st_leg[0] = 0.

    def swap_legs_trajectories(self):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]
        env.step_start_time = env.sim.time()
        env.s = 0.
        env.s_prev = 0.
        env.left_leg_swinging = not env.left_leg_swinging
        env.s = 0.
        env.trajectories_cnt = 0
        env.steps_counter += 1
        env.swap_legs = True
        env.end_of_step_impact_is_ready = False
        if not env.left_leg_swinging:
            env.start_traj_sw_leg = self.clip_right_joint_position(np.array([qpos[5, 0],
                                                                             qpos[6, 0],
                                                                             qpos[7, 0],
                                                                             env.u.rightLeg.motorPd.pTarget[3]]),#+0.3]),
                                                                   True).reshape(-1, 1)

            env.start_traj_st_leg = self.clip_left_joint_position(np.array([0.,
                                                                            env.u.leftLeg.motorPd.pTarget[1],
                                                                            0.,
                                                                            env.u.leftLeg.motorPd.pTarget[3]]),
                                                                  False).reshape(-1, 1)[[1, 3]]

            env.end_traj_sw_leg = self.left_to_right_transform(np.array(
                [env.u.leftLeg.motorPd.pTarget[0],
                 env.u.leftLeg.motorPd.pTarget[1],
                 env.u.leftLeg.motorPd.pTarget[2],
                 env.start_traj_st_leg[1, 0]]).reshape(-1, 1), True)

            env.end_traj_st_leg = self.right_to_left_transform(np.array(
                [qpos[5, 0],
                 env.u.rightLeg.motorPd.pTarget[1],
                 qpos[7, 0],
                 env.u.rightLeg.motorPd.pTarget[3]]).reshape(-1, 1), False)[[1, 3]]
        else:

            env.start_traj_sw_leg = self.clip_left_joint_position(np.array([qpos[0, 0],
                                                                            qpos[1, 0],
                                                                            qpos[2, 0],
                                                                            env.u.leftLeg.motorPd.pTarget[3]]),#+0.3]),
                                                                  True).reshape(-1, 1)

            env.start_traj_st_leg = self.clip_right_joint_position(np.array([0.,
                                                                             env.u.rightLeg.motorPd.pTarget[1],
                                                                             0.,
                                                                             env.u.rightLeg.motorPd.pTarget[3]]),
                                                                   False).reshape(-1, 1)[[1, 3]]

            env.end_traj_sw_leg = self.right_to_left_transform(np.array(
                [env.u.rightLeg.motorPd.pTarget[0],
                 env.u.rightLeg.motorPd.pTarget[1],
                 env.u.rightLeg.motorPd.pTarget[2],
                 env.start_traj_st_leg[1, 0]]).reshape(-1, 1), True)
            env.end_traj_st_leg = self.left_to_right_transform(np.array(
                [qpos[0, 0],
                 env.u.leftLeg.motorPd.pTarget[1],
                 qpos[2, 0],
                 env.u.leftLeg.motorPd.pTarget[3]]).reshape(-1, 1), False)[[1, 3]]

    # Generates speed and position trajectories basically for all the motors of the swinging leg except for the ankle's motor.
    # The function also generates the trajectory for the hip motors (roll and pitch) of the stance leg in the reverse direction
    # of the swing leg.
    def prepare_alphas(self, alphas):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]

        if env.robot_is_initializing:
            return None

        # process alphas : ----------------------------
        alphas = alphas.reshape(6, -1)
        # alphas = alphas.reshape(5, -1)
        # alphas 6x4
        # first four rows are for position sw
        # 1) Roll (different configuration)
        # 2) Yaw  (different configuration)
        # 3) Pitch (same configuration)
        # 4) Knee (same configuration)
        # second two rows are for position stance
        # 5) Yaw  (different configuration)
        # 6) Knee (same configuration)

        alphas_sw = np.concatenate((env.start_traj_sw_leg, alphas[:4], env.end_traj_sw_leg), axis=1)
        alphas_st = np.concatenate((env.start_traj_st_leg, alphas[4:], env.end_traj_st_leg), axis=1)
        # alphas_st = np.concatenate(
        #     (env.start_traj_st_leg, np.concatenate((np.zeros((1, 4)), alphas[4:]), axis=0), env.end_traj_st_leg),
        #     axis=1)

        self.fill_in_alphas_sw(alphas_sw[:, 1:-1])
        self.fill_in_alphas_st(alphas_st[:, 1:-1])

        env.alphas_sw = alphas_sw
        env.alphas_st = alphas_st

    def process_instant_trajectories(self):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]

        if env.robot_is_initializing:
            return None

        self.calc_s()
        env.trajectory_utils.calc_s_curves(env.s)
        # print("s = " + str(env.s))
        # swinging leg ref_traj_sw_leg
        # 1) Roll Pos
        # 2) Yaw  Pos
        # 3) Pitch Pos
        # 4) Knee Pos
        # 5) Roll Vel
        # 6) Yaw Vel
        # 7) Pitch Vel
        # 8) Knee Vel

        # stance leg ref_traj_st_leg
        # 1) Yaw  Pos
        # 2) Knee Pos
        # 3) Yaw Vel
        # 4) Knee Vel

        env.ref_traj_sw_leg[:4] = env.trajectory_utils.bezier(env.alphas_sw, env.s)
        env.ref_traj_sw_leg[4:] = env.trajectory_utils.dbezier(env.alphas_sw, env.s)

        env.ref_traj_st_leg[:2] = env.trajectory_utils.bezier(env.alphas_st, env.s)
        env.ref_traj_st_leg[2:] = env.trajectory_utils.dbezier(env.alphas_st, env.s)

        # print("alphas_sw: " + str(alphas_sw))
        # print("alphas_st: " + str(alphas_st))
        # print("ref_traj_sw_leg: " + str(env.ref_traj_sw_leg[:4]) + " taws pos: " + str(taws_pos))
        # print("ref_traj_st_leg: " + str(env.ref_traj_st_leg[:4]))


    def monitor_end_of_step(self):
        env = self.env
        if env.trigger_swinging:
            if env.s >= env.step_force_end_time:
                if env.end_of_step_impact_is_ready:
                    env.left_leg_swinging = not env.left_leg_swinging
                    env.s = 0.
                    env.trajectories_cnt = 0
                    env.swap_legs = True
                    env.end_of_step_impact_is_ready = False
        else:
            env.ref_traj_sw_leg[4:] = 0.
            env.ref_traj_st_leg[4:] = 0.

    def fill_in_alphas_sw(self, alphas):
        env = self.env
        if env.left_leg_swinging:
            alphas[0] = alphas[0] * env.swing_joints_gain[0] + env.swing_joints_offset[0]
            alphas[1] = alphas[1] * env.swing_joints_gain[1] + env.swing_joints_offset[1]
            alphas[2] = alphas[2] * env.swing_joints_gain[2] + env.swing_joints_offset[2]
            alphas[3] = alphas[3] * env.swing_joints_gain[3] + env.swing_joints_offset[3]
        else:
            alphas[0] = alphas[0] * env.swing_joints_gain[5] + env.swing_joints_offset[5]
            alphas[1] = alphas[1] * env.swing_joints_gain[6] + env.swing_joints_offset[6]
            alphas[2] = alphas[2] * env.swing_joints_gain[7] + env.swing_joints_offset[7]
            alphas[3] = alphas[3] * env.swing_joints_gain[8] + env.swing_joints_offset[8]

    def fill_in_alphas_st(self, alphas):
        env = self.env
        if env.left_leg_swinging:
            alphas[0] = alphas[0] * env.stance_joints_gain[6] + env.stance_joints_offset[6]
            # knee of right leg
            alphas[1] = alphas[1] * env.stance_joints_gain[8] + env.stance_joints_offset[8]
        else:
            # yaw of left leg
            alphas[0] = alphas[0] * env.stance_joints_gain[1] + env.stance_joints_offset[1]
            # knee of left leg
            alphas[1] = alphas[1] * env.stance_joints_gain[3] + env.stance_joints_offset[3]

    def right_to_left_transform(self, right, to_swing):
        env = self.env
        left = right.copy().reshape(-1,)
        left[:2] = (left[:2] - env.swing_joints_offset[5:7]) / env.swing_joints_gain[5:7]
        left[:2] = left[:2] * env.swing_joints_gain[:2] + env.swing_joints_offset[:2]
        left = self.clip_left_joint_position(left, to_swing).reshape(-1, )
        return left.reshape(-1, 1)

    def left_to_right_transform(self, left, to_swing):
        env = self.env
        right = left.copy().reshape(-1,)
        # print("left_to_right_transform")
        # print(str(right) + " left")
        right[:2] = (right[:2] - env.swing_joints_offset[:2]) / env.swing_joints_gain[:2]
        right[:2] = right[:2] * env.swing_joints_gain[5:7] + env.swing_joints_offset[5:7]
        right = self.clip_right_joint_position(right, to_swing)
        return right.reshape(-1, 1)

    def clip_right_joint_position(self, right, to_swing):
        env = self.env
        if to_swing:
            return np.clip(right, env.swing_joints_lower_limit[5:-1], env.swing_joints_upper_limit[5:-1])
        else:
            return np.clip(right, env.stance_joints_lower_limit[5:-1], env.stance_joints_upper_limit[5:-1])

    def clip_left_joint_position(self, left, to_swing):
        env = self.env
        if to_swing:
            return np.clip(left, env.swing_joints_lower_limit[:4], env.swing_joints_upper_limit[:4])
        else:
            return np.clip(left, env.stance_joints_lower_limit[:4], env.stance_joints_upper_limit[:4])

    def process_averages(self):
        env = self.env
        qvel = np.copy(env.sim.qvel())
        # rotate the translational velocity vector around the z-axis
        Rz = env.trajectory_utils.Rz(env.psi)
        env.dq_b = np.matmul(np.transpose(Rz), qvel[:3])

        # filter the x, y, and z velocities
        env.dqx_b_fil = env.trajectory_utils.first_order_filter(env.dqx_b_fil, env.dq_b[0], env.fil_para_x)
        # env.dqx_b_fil = env.trajectory_utils.butter_filter(env.dq_b[0])

        env.dqy_b_fil = env.trajectory_utils.first_order_filter(env.dqy_b_fil, env.dq_b[1], env.fil_para_y)
        env.dqz_b_fil = env.trajectory_utils.first_order_filter(env.dqz_b_fil, env.dq_b[2], env.fil_para_x)

        # env.dqx_b_fil_fil = env.trajectory_utils.first_order_filter(env.dqx_b_fil_fil, env.dqx_b_fil, 0.01)

        # env.x_vel.append(env.dq_b[0])
        # env.x_vel_fltr.append(env.dqx_b_fil)
        # env.x_des_fltr.append(env.tg_velocity_x_fil)
        # env.x_vel.append(env.v_x_ls)
        # env.y_vel.append(env.dq_b[1])
        # env.y_vel_fltr.append(env.dqy_b_fil)
        # env.y_des_fltr.append(env.lateral_move_fil)
        # print("x vel " + str(env.dq_b[0]) + ", x fil " + str(env.dqx_b_fil))
        # print(env.time/250.)
        filter_x_param = 0.005
        # filter the desired velocities
        # if env.time > 2500:
        #     env.v_x_desired = 0.2
        #     # filter_x_param = 0.1

        # env.tg_velocity_x_fil_prev = env.tg_velocity_x_fil
        env.tg_velocity_x_fil = env.trajectory_utils.first_order_filter(env.tg_velocity_x_fil, env.v_x_desired, filter_x_param)

        # tg_velocity_x_fil_dot = (env.tg_velocity_x_fil - env.tg_velocity_x_fil_prev)*2000.
        # tg_velocity_x_fil_dot_dot = (tg_velocity_x_fil_dot - env.tg_velocity_x_fil_dot_prev)
        # env.tg_velocity_x_fil_dot_prev = tg_velocity_x_fil_dot
        #
        # if np.abs(tg_velocity_x_fil_dot_dot) > 0.05:
        #     env.tg_velocity_x_fil_dot_normalize = tg_velocity_x_fil_dot
        # tg_velocity_x_fil_dot /= env.tg_velocity_x_fil_dot_normalize
        #
        # env.tg_velocity_x_is_transient = tg_velocity_x_fil_dot > 0.20


        env.lateral_move_fil = env.trajectory_utils.first_order_filter(env.lateral_move_fil, env.v_y_desired, 0.01)
        # print(env.v_x_desired)

        if env.s >= env.step_force_end_time:
            env.v_x_ls = env.dqx_b_fil
            env.v_y_ls = env.dqy_b_fil
            env.v_final_avgy = env.lateral_velocity_weight * env.dqy_b_fil \
                               + (1 - env.lateral_velocity_weight) * env.dqy_b_start
            env.dqy_b_start = env.dqy_b_fil

    # calculating s for the next step
    def calc_s(self):
        env = self.env
        env.s_prev = env.s
        env.s_unsat_prev = env.s_unsat
        env.s_unsat = env.s_prev + env.step_const * 5.0e-4
        env.s = min(env.s_unsat, 1.00)
