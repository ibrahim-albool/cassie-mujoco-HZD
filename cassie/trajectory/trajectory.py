import numpy as np
import random


class CassieTrajectory:
    def __init__(self, cassie_env):
        self.env = cassie_env



    def set_step_start_end_trajectories(self):
        env = self.env
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]
        qvel = np.copy(env.sim.qvel()).reshape(-1, 1)[env.vel_idx]
        if env.left_leg_swinging == False:
            env.start_traj_sw_leg[:4] = qpos[5:-1]
            env.start_traj_sw_leg[4:] = qvel[5:-1]
            env.end_traj_sw_leg[:4] = qpos[:4]
            env.end_traj_sw_leg[4:] = qvel[:4]
        else:
            env.start_traj_sw_leg[:4] = qpos[:4]
            env.start_traj_sw_leg[4:] = qvel[:4]
            env.end_traj_sw_leg[:4] = qpos[5:-1]
            env.end_traj_sw_leg[4:] = qvel[5:-1]

    # Generates speed and position trajectories basically for all the motors of the swinging leg except for the ankle's motor.
    # The function also generates the trajectory for the hip motors (roll and pitch) of the stance leg in the reverse direction
    # of the swing leg.
    def process_trajectories(self, alphas):
        env = self.env
        if env.first_tick:
            # print("first Tick")
            env.step_start_time = env.sim.time()
            self.set_step_start_end_trajectories()
            env.first_tick = False
        # taw = 0.
        # if self.taw<0.5:
        taw = (env.sim.time() - env.step_start_time) / env.step_time
        # else:
        #     taw = 0.5

        if np.abs(taw) <= 0.0014:
            taw = 0
        if taw == 0.:
            if env.foot_rest_counter < 30.:
                env.foot_rest_counter += 1.
                env.step_start_time = env.sim.time() + 0.001
            else:
                env.foot_rest_counter = 0.

        if np.abs(taw - 0.5) <= 0.0014:
            taw = 0.5
        if taw >= 1:
            taw = 1.0
            env.step_start_time = env.sim.time() + 0.001
            env.left_leg_swinging = not env.left_leg_swinging
            env.set_step_start_end_trajectories()
            env.steps_counter += 1
        env.taw = taw
        taws = np.power(1.0 - taw, np.arange(5, -1, -1)) * np.power(taw, np.arange(6))
        taws *= np.array([1.0, 5, 10.0, 10.0, 5.0, 1.0])
        # max_values = np.array([1., 0.4096, 0.3456, 0.3456, 0.4096, 1.])
        taws = taws.reshape(-1, 1)

        # print("taw taws: " + str([taw,taws]))
        # print("taw : " + str(taw))

        alphas = alphas.reshape(8, -1)
        # alphas 8x4
        # first four raws are for position
        # 1) Roll (different configuration)
        # 2) Yaw  (different configuration)
        # 3) Pitch (same configuration)
        # 4) Knee (same configuration)
        # second four raws are for velocities
        # the same as above
        # (same configuration for all legs)

        # if self.left_leg_swinging == False:
        #     alphas[:2] = 1.0 - alphas[:2]
        #     alphas[:4] *= self.joint_gain[5:-1,:]
        #     alphas[:4] += self.joint_offset[5:-1,:]
        # else:
        alphas[:4] *= env.joint_gain[:4, :]
        alphas[:4] += env.joint_offset[:4, :]

        alphas[4:] *= 2 * env.max_joint_speed
        alphas[4:] -= env.max_joint_speed
        alphas = np.concatenate((env.start_traj_sw_leg, alphas, env.end_traj_sw_leg), axis=1)

        # swinging leg
        # 1) Roll Pos
        # 2) Yaw  Pos
        # 3) Pitch Pos
        # 4) Knee Pos
        # 5) Roll Vel
        # 6) Yaw Vel
        # 7) Pitch Vel
        # 8) Knee Vel
        env.ref_traj_sw_leg = np.dot(alphas, taws).reshape(-1)

        # print("knee alphas, taw : " + str(alphas[3]) + ", " + str(taw))

        # print("taw,swr,str: " + str([taw,self.ref_traj_sw_leg[0],self.ref_traj_st_leg[0]]))

        # stance leg will have the mirrored pos and vel trajectories for
        # hip (roll, pitch and yaw)
        # knee's motor will stay still

        # hip_joints = np.r_[0:3,4:7]
        # self.ref_traj_st_leg[hip_joints] = self.start_traj_sw_leg[hip_joints].reshape(-1,) - self.ref_traj_sw_leg[hip_joints] + self.end_traj_sw_leg[hip_joints].reshape(-1,)
        # self.ref_traj_st_leg[3] = self.end_traj_sw_leg[3]
        # self.ref_traj_st_leg[-1] = 0
        env.ref_traj_st_leg[:4] = env.end_traj_sw_leg.reshape(-1, )[:4]
        env.ref_traj_st_leg[4:] = 0.

        # print("taw pitch: " + str([taw,self.ref_traj_st_leg[2]]))

    def process_averages(self):
        env = self.env
        qvel = np.copy(env.sim.qvel())

        env.v_x_sum += qvel[0]
        env.v_x_sums.append(qvel[0])
        if len(env.v_x_sums) > int(env.step_time * 1000.0):
            env.v_x_sum -= env.v_x_sums.pop(0)
        env.v_x_avg = env.v_x_sum / len(env.v_x_sums)

        env.v_y_sum += qvel[1]
        env.v_y_sums.append(qvel[1])
        if len(env.v_y_sums) > int(env.step_time * 1000.0):
            env.v_y_sum -= env.v_y_sums.pop(0)
        env.v_y_avg = env.v_y_sum / len(env.v_y_sums)

        env.v_x_e_sum += env.v_x_desired - env.v_x_avg
        env.v_x_e_sums.append(env.v_x_desired - env.v_x_avg)
        if len(env.v_x_e_sums) > int(env.step_time * 1000.0):
            env.v_x_e_sum -= env.v_x_e_sums.pop(0)
        env.e_v_x_avg = env.v_x_e_sum / len(env.v_x_e_sums)

        env.v_y_e_sum += env.v_y_desired - env.v_y_avg
        env.v_y_e_sums.append(env.v_y_desired - env.v_y_avg)
        if len(env.v_y_e_sums) > int(env.step_time * 1000.0):
            env.v_y_e_sum -= env.v_y_e_sums.pop(0)
        env.e_v_y_avg = env.v_y_e_sum / len(env.v_y_e_sums)

        if env.taw == 0.5:
            env.v_x_k_1 = env.v_x_k
            env.v_y_k_1 = env.v_y_k
            env.v_x_k = env.v_x_avg
            env.v_y_k = env.v_y_avg
            env.v_x_desired = env.vx_ref
            env.v_y_desired = env.vy_ref