import numpy as np
from time import sleep as _sleep


class CassieTrajectory:
    def __init__(self, cassie_env):
        self.alphas = np.zeros((4, 6))
        self.env = cassie_env

    def process_trajectories(self, alphas):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]
        qvel = np.copy(env.sim.qvel()).reshape(-1, 1)[env.vel_idx]
        if not env.left_leg_swinging:
            env.start_traj_sw_leg[:4] = qpos[5:-1]
            # env.start_traj_sw_leg[4:] = qvel[5:-1]
            env.end_traj_sw_leg[:4] = qpos[:4] + np.array([env.delta_sw_hroll,
                                                           0.,
                                                           env.delta_sw_hpitch,
                                                           0.]).reshape(4, 1)
            env.end_traj_sw_leg[:4] = self.left_to_right_transform(env.end_traj_sw_leg[:4])
            env.ref_traj_st_leg[:4] = qpos[:4].reshape(-1, )[:4]
            # env.end_traj_sw_leg[4:] = qvel[:4]
        else:
            env.start_traj_sw_leg[:4] = qpos[:4]
            # env.start_traj_sw_leg[4:] = qvel[:4]
            env.end_traj_sw_leg[:4] = qpos[5:-1] + np.array([env.delta_sw_hroll,
                                                             0.,
                                                             env.delta_sw_hpitch,
                                                             0.]).reshape(4, 1)
            env.end_traj_sw_leg[:4] = self.right_to_left_transform(env.end_traj_sw_leg[:4])
            env.ref_traj_st_leg[:4] = qpos[5:-1].reshape(-1, )[:4]
            # env.end_traj_sw_leg[4:] = qvel[5:-1]
        # env.ref_traj_st_leg[:4] = env.end_traj_sw_leg.reshape(-1, )[:4]
        env.ref_traj_st_leg[4:] = 0.
        # env.end_traj_sw_leg[0] += env.delta_sw_hroll
        # env.end_traj_sw_leg[2] += env.delta_sw_hpitch

        # print("qpos: " + str(env.start_traj_sw_leg[:4]))
        # print("start traj: " + str(env.start_traj_sw_leg))
        # print("end traj: " + str(env.end_traj_sw_leg))

        alphas = alphas.reshape(4, -1)
        # alphas 4x4
        # first four raws are for position
        # 1) Roll (different configuration)
        # 2) Yaw  (different configuration)
        # 3) Pitch (same configuration)
        # 4) Knee (same configuration)

        # if self.left_leg_swinging == False:
        #     alphas[:2] = 1.0 - alphas[:2]
        #     alphas[:4] *= self.joint_gain[5:-1,:]
        #     alphas[:4] += self.joint_offset[5:-1,:]
        # else:

        # alphas[4:] *= 2 * env.max_joint_speed
        # alphas[4:] -= env.max_joint_speed
        alphas = np.concatenate((env.start_traj_sw_leg[:4, :], alphas, env.end_traj_sw_leg[:4, :]), axis=1)

        self.fill_in_alphas(alphas)

        # print(alphas[2])

        taw_step = 0.001 / (env.step_time - 0.001)
        taw = np.arange(0, 1.0005, taw_step).reshape(-1, 1)

        taws = np.power(1.0 - taw, np.arange(5, -1, -1)) * np.power(taw, np.arange(6))
        taws *= np.array([1.0, 5, 10.0, 10.0, 5.0, 1.0])
        # max_values = np.array([1., 0.4096, 0.3456, 0.3456, 0.4096, 1.])
        # taws = taws.reshape(-1, 1)
        taws = np.transpose(taws)
        # print(taws.shape)
        # print(self.alphas.shape)

        # print("taw taws: " + str([taw,taws]))
        # print("taw : " + str(taw))

        # swinging leg
        # 1) Roll Pos
        # 2) Yaw  Pos
        # 3) Pitch Pos
        # 4) Knee Pos
        # 5) Roll Vel
        # 6) Yaw Vel
        # 7) Pitch Vel
        # 8) Knee Vel
        # alphas[2] = np.array([0.4973007, 0.4973007, 0.4973007, 0.4973007, 0.4973007, 0.4973007])
        # alphas[3] = np.array([-1.19969972, -0.85, -1.0 , -2.2, -1.3 ,-1.19969972])
        ref_traj_pos = np.dot(alphas, taws)
        ref_traj_vel = (ref_traj_pos - np.concatenate((np.zeros((4, 1)), ref_traj_pos[:, :-1]), axis=1)) / 0.001
        ref_traj_vel[:, 0] = ref_traj_vel[:, 1]

        env.ref_traj_sw_leg_raw = np.concatenate((ref_traj_pos, ref_traj_vel), axis=0)

        # import matplotlib.pyplot as plt
        # fig, axs = plt.subplots(2)
        # fig.suptitle('Vertically stacked subplots')
        # axs[0].plot(np.arange(ref_traj_pos.shape[1]), ref_traj_pos[2])
        # axs[1].plot(np.arange(ref_traj_vel.shape[1]), ref_traj_vel[2])
        # # print(ref_traj_pos[0][-10:])
        # # print(ref_traj_vel[2][-10:])
        # plt.show()

        # print(ref_traj_vel)
        # print(ref_traj_vel)
        # env.ref_traj_sw_leg = np.dot(self.alphas, taws)
        # print(env.ref_traj_sw_leg.shape)
        # print(env.ref_traj_sw_leg)

    # Generates speed and position trajectories basically for all the motors of the swinging leg except for the ankle's motor.
    # The function also generates the trajectory for the hip motors (roll and pitch) of the stance leg in the reverse direction
    # of the swing leg.
    def get_current_location(self):
        env = self.env

        # if env.foot_rest_counter < 100.:
        #     env.foot_rest_counter += 1.
        #     env.counter = 0
        # else:
        #     env.foot_rest_counter = 0.

        env.ref_traj_sw_leg = env.ref_traj_sw_leg_raw[:, env.counter]

        if env.trigger_swinging:
            env.counter += 1
            if env.counter >= env.ref_traj_sw_leg_raw.shape[1]:
                env.left_leg_swinging = not env.left_leg_swinging
                env.trigger_swinging = False
                env.counter = 0
        else:
            env.ref_traj_sw_leg[4:] = 0.
            env.counter = 0


    def get_current_location_(self, alphas):
        env = self.env
        if env.first_tick:
            # print("first Tick")
            env.step_start_time = env.sim.time()
            self.process_trajectories(alphas)
            env.first_tick = False
        # taw = 0.
        # if self.taw<0.5:
        taw = (env.sim.time() - env.step_start_time) / env.step_time
        # else:
        #     taw = 0.5

        if np.abs(taw) <= 0.0014:
            taw = 0
        # print("taw: " + str(taw))
        if taw == 0.:
            if env.foot_rest_counter < 30.:
                env.foot_rest_counter += 1.
                env.step_start_time = env.sim.time() + 0.001
            else:
                # _sleep(1)
                env.foot_rest_counter = 0.

        if np.abs(taw - 0.5) <= 0.0014:
            taw = 0.5
        if taw >= 1:
            taw = 1.0
            env.step_start_time = env.sim.time() + 0.001
            env.left_leg_swinging = not env.left_leg_swinging
            self.process_trajectories(alphas)
            env.steps_counter += 1
            # _sleep(1)

        # print("pitch alphas, taws, traj, taw : " + str([alphas[2], taws, env.ref_traj_sw_leg[2], taw]))
        # print("knee alphas, taws, traj, taw : " + str([alphas[3], taws, env.ref_traj_sw_leg[3], taw]))
        # print("roll alphas, taw : " + str([alphas[0], taw]))

        # print("taw,swr,str: " + str([taw,self.ref_traj_sw_leg[0],self.ref_traj_st_leg[0]]))

        # stance leg will have the mirrored pos and vel trajectories for
        # hip (roll, pitch and yaw)
        # knee's motor will stay still

        # hip_joints = np.r_[0:3,4:7]
        # self.ref_traj_st_leg[hip_joints] = self.start_traj_sw_leg[hip_joints].reshape(-1,) - self.ref_traj_sw_leg[hip_joints] + self.end_traj_sw_leg[hip_joints].reshape(-1,)
        # self.ref_traj_st_leg[3] = self.end_traj_sw_leg[3]
        # self.ref_traj_st_leg[-1] = 0

        # print("taw pitch: " + str([taw,self.ref_traj_st_leg[2]]))

    def fill_in_alphas(self, alphas):
        env = self.env
        # pitch alphas
        alphas[2, 1] = alphas[2, 0] + alphas[2, 1] * -0.6  # scale of alpha 1 the push down leaning before going up
        alphas[2, 2:4] = alphas[2, 0] + alphas[2, 2:4] * 1.42  # scale of the jump up
        # limit the end velocity
        alphas[2, 4] = alphas[2, 5] + np.copysign(alphas[2, 4], (alphas[2, 0] - alphas[2, 5])) * 0.3



        # knee alphas
        alphas[3, 1] = alphas[3, 0] + alphas[3, 1] * 1.0  # scale of alpha 1 the push down leaning before going up
        alphas[3, 2:4] = alphas[3, 0] + alphas[3, 2:4] * -2.  # scale of the jump up
        # limit the end velocity
        alphas[3, 4] = alphas[3, 5] + np.copysign(alphas[3, 4], (alphas[3, 0] - alphas[3, 5])) * 0.3

        alphas[2, 1] = alphas[2, 0] - 0.45
        alphas[2, 2] = alphas[2, 0] - 0.5

        alphas[3, 1] = alphas[3, 0] + 0.4
        # alphas[3, 2] = alphas[3, 0] - 0.5

        # roll alphas
        alphas[0, 1] *= 0.05
        if env.v_y_desired > 0.:
            alphas[0, 1] = alphas[0, 0] - alphas[0, 1]
        elif env.v_y_desired < 0.:
            alphas[0, 1] += alphas[0, 0]
        else:
            alphas[0, 1] = alphas[0, 0]
        # linearly interpolated from the starting point
        alphas[0, 2:5] = alphas[0, 0] + (alphas[0, 5] - alphas[0, 0]) * alphas[0, 2:5]
        # no need to limit alpha 4 as the range is already small
        # # alpha 4 with a scale of 0.3 from alpha 5 in the direction of alpha 0
        # alphas[0, 4] = alphas[0, 5] + np.copysign(alphas[0, 4], (alphas[0, 0] - alphas[0, 5])) * 0.3

        if env.left_leg_swinging:
            alphas[1, 1:5] *= 0.1
            alphas[:, 1:2] = np.clip(alphas[:, 1:2],
                                     (env.joints_lower_limit[:4] - env.alpha1_margin).reshape(-1, 1),
                                     (env.joints_upper_limit[:4] + env.alpha1_margin).reshape(-1, 1))
            alphas[:, 2:5] = np.clip(alphas[:, 2:5],
                                     env.joints_lower_limit[:4].reshape(-1, 1),
                                     env.joints_upper_limit[:4].reshape(-1, 1))
        else:
            alphas[1, 1:5] *= -0.1
            alphas[:, 1:2] = np.clip(alphas[:, 1:2],
                                     (env.joints_lower_limit[5:-1] - env.alpha1_margin).reshape(-1, 1),
                                     (env.joints_upper_limit[5:-1] + env.alpha1_margin).reshape(-1, 1))
            alphas[:, 2:5] = np.clip(alphas[:, 2:5],
                                     env.joints_lower_limit[5:-1].reshape(-1, 1),
                                     env.joints_upper_limit[5:-1].reshape(-1, 1))

    def right_to_left_transform(self, right):
        env = self.env
        left = np.clip(right, env.joints_lower_limit[5:-1].reshape(-1, 1), env.joints_upper_limit[5:-1].reshape(-1, 1))
        left[0] -= 0.065
        # Ignore the symmetry in Yaw and set the next location to zero
        left[1] = 0.
        return left

    def left_to_right_transform(self, left):
        env = self.env
        right = np.clip(left, env.joints_lower_limit[:4].reshape(-1, 1), env.joints_upper_limit[:4].reshape(-1, 1))
        right[0] += 0.065
        # Ignore the symmetry in Yaw and set the next location to zero
        right[1] = 0.

        return right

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
            env.v_x_k_1 = env.v_x_k
            env.v_y_k_1 = env.v_y_k
            env.v_x_k = env.v_x_avg_i
            env.v_y_k = env.v_y_avg_i
            env.v_x_avg = env.v_x_avg_i
            env.v_y_avg = env.v_y_avg_i
            env.e_v_x_avg = env.e_v_x_avg_i
            env.e_v_y_avg = env.e_v_y_avg_i

