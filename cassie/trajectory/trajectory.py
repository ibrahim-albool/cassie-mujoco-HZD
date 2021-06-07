import numpy as np
from time import sleep as _sleep
from scipy import signal


class CassieTrajectory:
    def __init__(self, cassie_env):
        self.alphas = np.zeros((4, 6))
        self.env = cassie_env

    def process_trajectories(self):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]
        if not env.left_leg_swinging:
            # the first execution
            if not env.both_impacts_has_occurred:
                env.end_traj_st_leg = qpos[5:-1]
                env.end_traj_sw_leg = qpos[:4]
                # print("both_impacts_has_occurred")
                return None
            # at first impact feed with the desired Cassie pose
            elif env.robot_is_initializing:
                # knee
                # qpos[3] = -1.335
                # qpos[8] = -1.335
                qpos[3] = -1.28
                qpos[8] = -1.28
                env.end_traj_st_leg = qpos[5:-1]
                env.end_traj_sw_leg = qpos[:4]
                # print("robot_is_initializing")
                # env.impact_filter_alpha = 0.6
                return None
            # print("go")
            # env.start_traj_sw_leg[[1, 3]] = env.end_traj_st_leg[[1, 3]]
            # env.start_traj_sw_leg[[0, 2]] = qpos[[5, 7]]
            env.start_traj_sw_leg = env.end_traj_st_leg
            env.start_traj_st_leg = env.end_traj_sw_leg
            env.end_traj_sw_leg = self.left_to_right_transform(qpos[:4])
            env.end_traj_st_leg = self.right_to_left_transform(qpos[5:-1])
        else:
            # the first execution
            if not env.both_impacts_has_occurred:
                env.end_traj_st_leg = qpos[:4]
                env.end_traj_sw_leg = qpos[5:-1]
                return None
            # at first impact feed with the desired Cassie pose
            elif env.robot_is_initializing:
                # knee
                qpos[3] = -1.28
                qpos[8] = -1.28
                env.end_traj_st_leg = qpos[:4]
                env.end_traj_sw_leg = qpos[5:-1]
                return None
            # print("go")
            # env.start_traj_sw_leg[[1, 3]] = env.end_traj_st_leg[[1, 3]]
            # env.start_traj_sw_leg[[0, 2]] = qpos[[0, 2]]
            env.start_traj_sw_leg = env.end_traj_st_leg
            env.start_traj_st_leg = env.end_traj_sw_leg
            env.end_traj_sw_leg = self.right_to_left_transform(qpos[5:-1])
            env.end_traj_st_leg = self.left_to_right_transform(qpos[:4])

    # Generates speed and position trajectories basically for all the motors of the swinging leg except for the ankle's motor.
    # The function also generates the trajectory for the hip motors (roll and pitch) of the stance leg in the reverse direction
    # of the swing leg.
    def get_current_location(self, alphas):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]
        # if env.foot_rest_counter < 100.:
        #     env.foot_rest_counter += 1.
        #     env.counter = 0
        # else:
        #     env.foot_rest_counter = 0.
        if env.robot_is_initializing:
            if not env.left_leg_swinging:
                env.ref_traj_sw_leg[:4] = qpos[5:-1, 0]
            else:
                env.ref_traj_sw_leg[:4] = qpos[:4, 0]
            env.ref_traj_sw_leg[:4] = env.end_traj_st_leg[:, 0]
            env.ref_traj_st_leg[:4] = env.end_traj_sw_leg[:, 0]
            return None

        # process alphas : ----------------------------
        alphas = alphas.reshape(8, -1)
        # alphas 8x4
        # first four rows are for position sw
        # 1) Roll (different configuration)
        # 2) Yaw  (different configuration)
        # 3) Pitch (same configuration)
        # 4) Knee (same configuration)
        # second four rows are for position stance
        # 5) Roll (different configuration)
        # 6) Yaw  (different configuration)
        # 7) Pitch (same configuration)
        # 8) Knee (same configuration)

        alphas_sw = np.concatenate((env.start_traj_sw_leg, alphas[:4], env.end_traj_sw_leg), axis=1)
        alphas_st = np.concatenate((env.start_traj_st_leg, alphas[4:], env.end_traj_st_leg), axis=1)

        self.fill_in_alphas_sw(alphas_sw[:, 1:-1])
        self.fill_in_alphas_st(alphas_st[:, 1:-1])

        taws_pos = env.taws_pos[:, env.counter]
        taws_vel = env.taws_vel[:, env.counter]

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

        env.ref_traj_sw_leg[:4] = np.dot(alphas_sw, taws_pos)
        env.ref_traj_sw_leg[4:] = np.dot(alphas_sw, taws_vel)

        env.ref_traj_st_leg[:4] = np.dot(alphas_st, taws_pos)
        env.ref_traj_st_leg[4:] = np.dot(alphas_st, taws_vel)
        # ---------------------------------------------
        if env.trigger_swinging:
            env.counter += 1
            if env.counter >= env.step_length:
                # if env.end_of_step_impact_is_ready:
                    env.left_leg_swinging = not env.left_leg_swinging
                    env.trajectories_cnt = 0
                    env.counter = 0
                    # env.end_of_step_impact_is_ready = False
                # else:
                #     env.counter = env.step_length - 1
        else:
            env.ref_traj_sw_leg[4:] = 0.
            env.counter = 0

    def fill_in_alphas_sw(self, alphas):
        env = self.env
        if env.left_leg_swinging:
            alphas[0] = alphas[0] * env.joint_gain[0] + env.joint_offset[0]
            alphas[1] = alphas[1] * env.joint_gain[1] + env.joint_offset[1]
            alphas[2] = alphas[2] * env.joint_gain[2] + env.joint_offset[2]
            alphas[3] = alphas[3] * env.joint_gain[3] + env.joint_offset[3]
        else:
            alphas[0] = alphas[0] * env.joint_gain[5] + env.joint_offset[5]
            alphas[1] = alphas[1] * env.joint_gain[6] + env.joint_offset[6]
            alphas[2] = alphas[2] * env.joint_gain[7] + env.joint_offset[7]
            alphas[3] = alphas[3] * env.joint_gain[8] + env.joint_offset[8]

    def fill_in_alphas_st(self, alphas):
        env = self.env
        if env.left_leg_swinging:
            alphas[0] = alphas[0] * env.joint_gain[5] + env.joint_offset[5]
            alphas[1] = alphas[1] * env.joint_gain[6] + env.joint_offset[6]
            alphas[2] = alphas[2] * env.joint_gain[7] + env.joint_offset[7]
            alphas[3] = alphas[3] * env.joint_gain[8] + env.joint_offset[8]
        else:
            alphas[0] = alphas[0] * env.joint_gain[0] + env.joint_offset[0]
            alphas[1] = alphas[1] * env.joint_gain[1] + env.joint_offset[1]
            alphas[2] = alphas[2] * env.joint_gain[2] + env.joint_offset[2]
            alphas[3] = alphas[3] * env.joint_gain[3] + env.joint_offset[3]

    def right_to_left_transform(self, right):
        env = self.env
        left = self.clip_right_joint_position(right).reshape(-1, )
        left[:2] = (left[:2] - env.joint_offset[5:7]) / env.joint_gain[5:7]
        left[:2] = left[:2] * env.joint_gain[:2] + env.joint_offset[:2]
        return left.reshape(-1, 1)

    def left_to_right_transform(self, left):
        env = self.env
        right = self.clip_left_joint_position(left).reshape(-1, )
        right[:2] = (right[:2] - env.joint_offset[:2]) / env.joint_gain[:2]
        right[:2] = right[:2] * env.joint_gain[5:7] + env.joint_offset[5:7]
        return right.reshape(-1, 1)

    def clip_right_joint_position(self, right):
        env = self.env
        return np.clip(right, env.joints_lower_limit[5:-1].reshape(-1, 1), env.joints_upper_limit[5:-1].reshape(-1, 1))

    def clip_left_joint_position(self, left):
        env = self.env
        return np.clip(left, env.joints_lower_limit[:4].reshape(-1, 1), env.joints_upper_limit[:4].reshape(-1, 1))

    def process_averages(self):
        env = self.env
        qvel = np.copy(env.sim.qvel())

        env.v_x_sum += qvel[0]
        env.v_x_sums.append(qvel[0])
        if len(env.v_x_sums) > int(env.step_time * 1000.0):
            env.v_x_sum -= env.v_x_sums.pop(0)
        env.v_x_avg_i = env.v_x_sum / len(env.v_x_sums)

        env.v_y_sum += qvel[1]
        env.v_y_sums.append(qvel[1])
        if len(env.v_y_sums) > int(env.step_time * 1000.0):
            env.v_y_sum -= env.v_y_sums.pop(0)
        env.v_y_avg_i = env.v_y_sum / len(env.v_y_sums)

        env.v_x_e_sum += env.v_x_desired - env.v_x_avg_i
        env.v_x_e_sums.append(env.v_x_desired - env.v_x_avg_i)
        if len(env.v_x_e_sums) > int(env.step_time * 1000.0):
            env.v_x_e_sum -= env.v_x_e_sums.pop(0)
        env.e_v_x_avg_i = env.v_x_e_sum / len(env.v_x_e_sums)

        env.v_y_e_sum += env.v_y_desired - env.v_y_avg_i
        env.v_y_e_sums.append(env.v_y_desired - env.v_y_avg_i)
        if len(env.v_y_e_sums) > int(env.step_time * 1000.0):
            env.v_y_e_sum -= env.v_y_e_sums.pop(0)
        env.e_v_y_avg_i = env.v_y_e_sum / len(env.v_y_e_sums)

        if env.counter == 0:
            env.v_x_avg = env.v_x_avg_i
            env.v_y_avg = env.v_y_avg_i
            env.e_v_x_avg = env.e_v_x_avg_i
            env.e_v_y_avg = env.e_v_y_avg_i
        if env.counter == env.step_length-1:
            env.v_x_ls = qvel[0]
            env.v_y_ls = qvel[1]
