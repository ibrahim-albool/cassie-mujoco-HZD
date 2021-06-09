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
            env.start_traj_sw_leg = np.array([qpos[5, 0],
                                              env.u.rightLeg.motorPd.pTarget[1],
                                              qpos[7, 0],
                                              env.u.rightLeg.motorPd.pTarget[3]]).reshape(-1, 1)
            env.start_traj_st_leg = np.array([env.u.leftLeg.motorPd.pTarget[0],
                                              env.u.leftLeg.motorPd.pTarget[1],
                                              env.u.leftLeg.motorPd.pTarget[2],
                                              env.u.leftLeg.motorPd.pTarget[3]]).reshape(-1, 1)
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
            env.start_traj_sw_leg = np.array([qpos[0, 0],
                                              env.u.leftLeg.motorPd.pTarget[1],
                                              qpos[2, 0],
                                              env.u.leftLeg.motorPd.pTarget[3]]).reshape(-1, 1)
            env.start_traj_st_leg = np.array([env.u.rightLeg.motorPd.pTarget[0],
                                              env.u.rightLeg.motorPd.pTarget[1],
                                              env.u.rightLeg.motorPd.pTarget[2],
                                              env.u.rightLeg.motorPd.pTarget[3]]).reshape(-1, 1)
            env.end_traj_sw_leg = self.right_to_left_transform(qpos[5:-1])
            env.end_traj_st_leg = self.left_to_right_transform(qpos[:4])
        # print("start_sw" + str(env.start_traj_sw_leg))
        # print("end_sw" + str(env.end_traj_sw_leg))
        # print("start_st" + str(env.start_traj_st_leg))
        # print("end_st" + str(env.end_traj_st_leg))
        # print("Left Swing?: " + str(env.left_leg_swinging))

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
                if env.end_of_step_impact_is_ready:
                    env.left_leg_swinging = not env.left_leg_swinging
                    env.trajectories_cnt = 0
                    env.counter = 0
                    env.end_of_step_impact_is_ready = False
                else:
                    env.counter = env.step_length - 1
        else:
            env.ref_traj_sw_leg[4:] = 0.
            env.counter = 0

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
            alphas[0] = alphas[0] * env.stance_joints_gain[5] + env.stance_joints_offset[5]
            alphas[1] = alphas[1] * env.stance_joints_gain[6] + env.stance_joints_offset[6]
            alphas[2] = alphas[2] * env.stance_joints_gain[7] + env.stance_joints_offset[7]
            alphas[3] = alphas[3] * env.stance_joints_gain[8] + env.stance_joints_offset[8]
        else:
            alphas[0] = alphas[0] * env.stance_joints_gain[0] + env.stance_joints_offset[0]
            alphas[1] = alphas[1] * env.stance_joints_gain[1] + env.stance_joints_offset[1]
            alphas[2] = alphas[2] * env.stance_joints_gain[2] + env.stance_joints_offset[2]
            alphas[3] = alphas[3] * env.stance_joints_gain[3] + env.stance_joints_offset[3]

    def right_to_left_transform(self, right):
        env = self.env
        left = self.clip_right_joint_position(right).reshape(-1, )
        left[:2] = (left[:2] - env.swing_joints_offset[5:7]) / env.swing_joints_gain[5:7]
        left[:2] = left[:2] * env.swing_joints_gain[:2] + env.swing_joints_offset[:2]
        return left.reshape(-1, 1)

    def left_to_right_transform(self, left):
        env = self.env
        right = self.clip_left_joint_position(left).reshape(-1, )
        right[:2] = (right[:2] - env.swing_joints_offset[:2]) / env.swing_joints_gain[:2]
        right[:2] = right[:2] * env.swing_joints_gain[5:7] + env.swing_joints_offset[5:7]
        return right.reshape(-1, 1)

    def clip_right_joint_position(self, right):
        env = self.env
        return np.clip(right, env.swing_joints_lower_limit[5:-1].reshape(-1, 1), env.swing_joints_upper_limit[5:-1].reshape(-1, 1))

    def clip_left_joint_position(self, left):
        env = self.env
        return np.clip(left, env.swing_joints_lower_limit[:4].reshape(-1, 1), env.swing_joints_upper_limit[:4].reshape(-1, 1))

    def process_averages(self):
        env = self.env
        qvel = np.copy(env.sim.qvel())

        if env.counter == env.step_length-1:
            env.v_x_ls = qvel[0]
            env.v_y_ls = qvel[1]
