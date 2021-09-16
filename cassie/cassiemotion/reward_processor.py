import numpy as np


class CassieRewardProcessor:
    def __init__(self, cassie_env):
        self.env = cassie_env

    def compute_reward(self):
        return self.compute_mixed_reward()
        # return self.compute_quad_reward()
        # return self.compute_exp_reward()

    def compute_mixed_reward(self):
        env = self.env
        qpos = np.copy(env.sim.qpos())
        qvel = np.copy(env.sim.qvel())

        ref_pos = np.zeros((10,))
        ref_vel = np.zeros((10,))
        u = np.zeros((10,))

        for i in range(5):
            ref_pos[i] = env.u.leftLeg.motorPd.pTarget[i]
            ref_vel[i] = env.u.leftLeg.motorPd.dTarget[i]
            ref_pos[i + 5] = env.u.rightLeg.motorPd.pTarget[i]
            ref_vel[i + 5] = env.u.rightLeg.motorPd.dTarget[i]

            u[i] = env.u_.torque[i]
            u[i + 5] = env.u_.torque[i + 5]

        # each joint pos
        weight = np.array([0.15, 0.15, 0.1, 0.1, 0., 0.15, 0.15, 0.1, 0.1, 0.])

        # if env.left_leg_swinging:
        #     weight[[5, 7, 9]] = 0.
        # else:
        #     weight[[0, 2, 4]] = 0.

        # print(weight)
        joint_error = np.sum(weight * np.abs(ref_pos - qpos[env.pos_idx]))
        joint_vel_error = np.sum(weight * np.abs(ref_vel - qvel[env.vel_idx]))

        joint_error *= 0.8
        joint_error += 0.1 * np.abs(env.phi - env.phi_desired) + 0.1 * np.abs(env.theta - env.theta_desired) + 0.1 * np.abs(env.psi)

        joint_vel_error *= 0.8
        joint_vel_error += 0.1 * np.abs(env.sim.qvel()[3] - env.phi_rate_desired) + 0.1 * np.abs(
            env.sim.qvel()[4] - env.theta_rate_desired) + np.abs(env.sim.qvel()[5])

        # print("ref,act pos: " + str(ref_pos) + ", " + str(qpos[env.pos_idx]))

        # print("swr,swp,str,stp: "+str(np.array([env.delta_sw_hroll,env.delta_sw_hpitch,env.u_st_hroll,env.u_st_hpitch])))

        weight_u = np.array([0.15, 0.15, 0.1, 0.1, 0., 0.15, 0.15, 0.1, 0.1, 0.])

        u_punishment = np.sum(weight_u * np.abs(u))

        # forward_diff = 15.0 * np.abs(qvel[0] - env.v_x_desired)
        # forward_diff = np.square(qvel[0] - env.v_x_desired)
        # env.v_x_k = env.v_x_avg
        # env.v_y_k = env.v_y_avg
        # env.v_x_desired = env.vx_ref
        # env.v_y_desired = env.vy_ref
        forward_diff = np.abs(env.tg_velocity_x_fil - env.dqx_b_fil)
        # forward_diff = np.abs(env.tg_velocity_x_fil - env.v_x_ls)
        if forward_diff < 0.001:
            forward_diff = 0

        # lateral_diff = 100.0 * np.abs(qvel[1] - env.v_y_desired)
        # lateral_diff = np.abs(env.lateral_move_fil - env.dqx_b_fil)
        lateral_diff = np.abs(env.dqy_b_fil_error)
        if lateral_diff < 0.001:
            lateral_diff = 0

            # straight_diff = np.abs(qpos[1])
        # if straight_diff < 0.05:
        #   straight_diff = 0

        # foot placement reward
        # ft_pos = np.zeros((6,))
        ft_pos = np.array(env.sim.foot_pos())
        foot_distance = np.linalg.norm(ft_pos[:2] - ft_pos[3:5])
        foot_distance_error = 0.
        if foot_distance > 0.4:
            foot_distance_error = - np.abs(foot_distance - 0.4) ** 2
        elif foot_distance < 0.2:
            foot_distance_error = - (foot_distance - 0.2) ** 2
        else:
            foot_distance_error = 0.

        # print("foot_distance: " + str(foot_distance))

        # pelvis height reward
        pelvis_height = qpos[2]
        pelvis_height_error = 0.
        if pelvis_height < 0.85:
            pelvis_height_error = - 45 * (pelvis_height - 0.85) ** 2
        elif pelvis_height > 1.:
            pelvis_height_error = -60 * (pelvis_height - 1.) ** 2


        # COM reward
        distance = 0.1
        s = (ft_pos[:2] + ft_pos[3:5]) / 2
        r = np.linalg.norm(s - qpos[:2])
        if r < distance:
            COM_reward = np.clip(0.01 / np.abs(r + np.finfo(float).eps), 0, 1)
        else:
            # the gain is 100 * (1/COM weight) = 100 * 1/0.1 = 1000
            COM_reward = - 1000 * ((r - distance) ** 2)

        errors = np.array([u_punishment,  # 0.008
                           joint_vel_error,  # 3.0
                           joint_error,  # 30.0
                           forward_diff,  # 15.0
                           lateral_diff,  # 1500.0
                           COM_reward,
                           foot_distance_error,  # 1500.0
                           pelvis_height_error])

        exp_weights = np.array([0.002,  # u_punishment
                                1.5,  # joint_vel_error
                                10.0,  # joint_error
                                10.0,  # forward_diff
                                10.0])  # lateral_diff

        weights = np.array([0.100,  # u_punishment
                            0.150,  # joint_vel_error
                            0.200,  # joint_error
                            0.300,  # forward_diff
                            0.200,  # lateral_diff
                            0.100,  # COM_reward
                            1.0,  # foot_distance_error
                            1.0])  # pelvis_height_error

        reward = np.concatenate((weights[:5] * np.exp(- errors[:5] * exp_weights), weights[5:] * errors[5:]))

        # reward[3] = reward[3] / 0.3 * 5 - 4
        # reward[3] = -40.0*forward_diff + 2.0
        if env.time <= 275:
            reward[3] = 0.
        # env.long_list.append(reward[3])
        # print(reward[1])
        # print(env.phi - env.phi_desired)

        if env.record_reward_from_start_of_episode or not env.robot_is_initializing:
            if len(env.reward_list.shape) == 1:
                env.reward_list = reward.reshape((-1, 1))
            else:
                env.reward_list = np.concatenate((env.reward_list, reward.reshape((-1, 1))), axis=1)

        reward = np.sum(reward)

        return reward

    def compute_quad_reward(self):
        env = self.env
        qpos = np.copy(env.sim.qpos())
        qvel = np.copy(env.sim.qvel())

        ref_pos = np.zeros((10,))
        ref_vel = np.zeros((10,))
        u = np.zeros((10,))

        for i in range(5):
            ref_pos[i] = env.u.leftLeg.motorPd.pTarget[i]
            ref_vel[i] = env.u.leftLeg.motorPd.dTarget[i]
            ref_pos[i + 5] = env.u.rightLeg.motorPd.pTarget[i]
            ref_vel[i + 5] = env.u.rightLeg.motorPd.dTarget[i]

            u[i] = env.cassie_state.motor.torque[i]
            u[i + 5] = env.cassie_state.motor.torque[i + 5]

        # each joint pos
        weight = np.array([0.15, 0.15, 0.1, 0.05, 0.05, 0.15, 0.15, 0.1, 0.05, 0.05])

        if env.left_leg_swinging:
            weight[[5, 7, 9]] = 0.
        else:
            weight[[0, 2, 4]] = 0.

        # print(weight)
        joint_error = np.sum(weight * np.square(ref_pos - qpos[env.pos_idx]))
        joint_vel_error = np.sum(weight * np.square(ref_vel - qvel[env.vel_idx]))

        # joint_error *= 0.8
        joint_error += 0.15 * np.square(env.phi - env.phi_desired) + 0.15 * np.square(env.theta - env.theta_desired)

        # joint_vel_error *= 0.8
        joint_vel_error += 0.15 * np.square(env.sim.qvel()[3] - env.phi_rate_desired) + 0.15 * np.square(
            env.sim.qvel()[4] - env.theta_rate_desired)

        # print("ref,act pos: " + str(ref_pos) + ", " + str(qpos[env.pos_idx]))

        # print("swr,swp,str,stp: "+str(np.array([env.delta_sw_hroll,env.delta_sw_hpitch,env.u_st_hroll,env.u_st_hpitch])))

        weight_u = np.array([0.15, 0.15, 0.1, 0.05, 0.05, 0.15, 0.15, 0.1, 0.05, 0.05])

        u_punishment = np.sum(weight_u * np.square(u))

        # forward_diff = 15.0 * np.abs(qvel[0] - env.v_x_desired)
        # forward_diff = np.square(qvel[0] - env.v_x_desired)
        # env.v_x_k = env.v_x_avg
        # env.v_y_k = env.v_y_avg
        # env.v_x_desired = env.vx_ref
        # env.v_y_desired = env.vy_ref
        forward_diff = np.square(env.e_v_x_avg_i)
        if forward_diff < 0.0025:
            forward_diff = 0

        # lateral_diff = 100.0 * np.abs(qvel[1] - env.v_y_desired)
        lateral_diff = np.square(env.e_v_y_avg_i)
        if lateral_diff < 0.0009:
            lateral_diff = 0

            # straight_diff = np.abs(qpos[1])
        # if straight_diff < 0.05:
        #   straight_diff = 0

        # foot placement reward
        ft_pos = np.zeros((6,))
        env.sim.foot_pos(ft_pos)
        foot_distance = np.linalg.norm(ft_pos[:2] - ft_pos[3:5])
        foot_distance_error = 0.
        if foot_distance > 0.4:
            foot_distance_error = (foot_distance - 0.4) ** 2
        elif foot_distance < 0.2:
            foot_distance_error = (foot_distance - 0.2) ** 2
        else:
            foot_distance_error = 0.

        # print("foot_distance: " + str(foot_distance))

        # pelvis height reward
        pelvis_height = qpos[2]
        pelvis_height_error = (pelvis_height - 0.95) ** 2
        # pelvis_height_error = 0.
        # if pelvis_height < 0.90:
        #     pelvis_height_error = (pelvis_height - 0.90) ** 2
        # elif pelvis_height > 1.05:
        #     pelvis_height_error = (pelvis_height - 1.05) ** 2


        # COM reward
        distance = 0.1
        s = (ft_pos[:2] + ft_pos[3:5]) / 2
        r = np.linalg.norm(s - qpos[:2])
        if r < distance:
            COM_reward = np.clip(0.01 / np.abs(r + np.finfo(float).eps), 0, 1)
        else:
            COM_reward = - 100 * ((r - distance) ** 2)

        errors = np.array([u_punishment,  # 0.008
                           joint_vel_error,  # 3.0
                           joint_error,  # 30.0
                           forward_diff,  # 15.0
                           lateral_diff,  # 100.0
                           foot_distance_error,  # 1500.0
                           COM_reward,  # 1500.0
                           pelvis_height_error])  # 1500.0


        errors_weights = np.array([1.0,  # 0.008,
                                   2000.0,  # 3.0,
                                   20000.0,  # 10.0, #30.0,
                                   20000.0,  # 5.0, #15.0,
                                   20000.0,
                                   20000.0,  # 1500.0,
                                   2000.0,  # 1500.0,
                                   20000.0])  # 1500.0]) * 0.5

        dist_weights = np.array([0.100,  # u_punishment
                                 0.100,  # joint_vel_error
                                 0.250,  # joint_error
                                 0.200,  # forward_diff
                                 0.150,  # lateral_diff
                                 0.075,  # foot_distance_error
                                 0.075,  # COM_reward
                                 0.050])  # pelvis_height_error

        # dist_weights = np.array([0.000,  # u_punishment
        #                          0.000,  # joint_vel_error
        #                          0.000,  # joint_error
        #                          0.200,  # forward_diff
        #                          0.150,  # lateral_diff
        #                          0.075,  # foot_distance_error
        #                          0.075,  # COM_reward
        #                          0.050])  # pelvis_height_error

        reward = -dist_weights * errors * errors_weights

        # print("r:u,jv,j,f,l,fd,com,h" + str(errors))
        # print("r:u,jv,j,f,l,fd,com,h" + str(reward))

        # print("r,s : " + str(reward) + ", " + str(np.sum(reward)))
        # print("fv,fe : " + str(env.v_x_avg) + ", " + str(forward_diff))

        reward = np.sum(reward)
        # print(reward)
        return reward + 2500.0

    def compute_exp_reward(self):
        env = self.env
        qpos = np.copy(env.sim.qpos())
        qvel = np.copy(env.sim.qvel())

        ref_pos = np.zeros((10,))
        ref_vel = np.zeros((10,))
        u = np.zeros((10,))
        for i in range(5):
            ref_pos[i] = env.u.leftLeg.motorPd.pTarget[i]
            ref_vel[i] = env.u.leftLeg.motorPd.dTarget[i]
            ref_pos[i + 5] = env.u.rightLeg.motorPd.pTarget[i]
            ref_vel[i + 5] = env.u.rightLeg.motorPd.dTarget[i]

            u[i] = env.cassie_state.motor.torque[i]
            u[i + 5] = env.cassie_state.motor.torque[i + 5]

        # each joint pos
        weight = np.array([0.15, 0.15, 0.1, 0.05, 0.05, 0.15, 0.15, 0.1, 0.05, 0.05])

        if env.left_leg_swinging:
            weight[[5, 7, 9]] = 0.
        else:
            weight[[0, 2, 4]] = 0.

        # print(weight)
        joint_error = np.sum(weight * np.square(ref_pos - qpos[env.pos_idx]))
        joint_vel_error = np.sum(weight * np.square(ref_vel - qvel[env.vel_idx]))

        # joint_error *= 0.8
        joint_error += 0.15 * np.square(env.phi - env.phi_desired) + 0.15 * np.square(env.theta - env.theta_desired)

        # joint_vel_error *= 0.8
        joint_vel_error += 0.15 * np.square(env.sim.qvel()[3] - env.phi_rate_desired) + 0.15 * np.square(
            env.sim.qvel()[4] - env.theta_rate_desired)

        # print("ref,act pos: " + str(ref_pos) + ", " + str(qpos[env.pos_idx]))

        # print("swr,swp,str,stp: "+str(np.array([env.delta_sw_hroll,env.delta_sw_hpitch,env.u_st_hroll,env.u_st_hpitch])))

        weight_u = np.array([0.15, 0.15, 0.1, 0.05, 0.05, 0.15, 0.15, 0.1, 0.05, 0.05])

        u_punishment = np.sum(weight_u * np.square(u))

        # forward_diff = 15.0 * np.abs(qvel[0] - env.v_x_desired)
        # forward_diff = np.square(qvel[0] - env.v_x_desired)
        forward_diff = np.square(env.e_v_x_avg_i)
        if forward_diff < 0.0025:
            forward_diff = 0

        # lateral_diff = 100.0 * np.abs(qvel[1] - env.v_y_desired)
        lateral_diff = np.square(env.e_v_y_avg_i)
        if lateral_diff < 0.0009:
            lateral_diff = 0

            # straight_diff = np.abs(qpos[1])
        # if straight_diff < 0.05:
        #   straight_diff = 0

        # foot placement reward
        ft_pos = np.zeros((6,))
        env.sim.foot_pos(ft_pos)
        foot_distance = np.linalg.norm(ft_pos[:2] - ft_pos[3:5])
        foot_distance_error = 0.
        if foot_distance > 0.4:
            foot_distance_error = (foot_distance - 0.4) ** 2
        elif foot_distance < 0.2:
            foot_distance_error = 30.0 * (foot_distance - 0.2) ** 2

        # foot_distance_error *= 1500.0
        # else:
        #     foot_distance_error = 0*(foot_distance-0.3)**2

        # print("foot_distance: " + str(foot_distance))

        # pelvis height reward
        pelvis_height = qpos[2]
        pelvis_height_error = 0.
        if pelvis_height < 0.85:
            pelvis_height_error = (pelvis_height - 0.85) ** 2
        elif pelvis_height > 1.05:
            pelvis_height_error = (pelvis_height - 1.05) ** 2
        # pelvis_height_error *= 1500.0


        # COM reward
        distance = 0.1
        s = (ft_pos[:2] + ft_pos[3:5]) / 2
        r = np.linalg.norm(s - qpos[:2])
        if r < distance:
            COM_reward = np.clip(0.05 / (r + np.finfo(float).eps), 0., 1.)
        else:
            COM_reward = np.clip(0.03 / (r + np.finfo(float).eps), 0., 1.)



        # for i, j in enumerate(env.pos_idx):
        #     target = ref_pos[j]
        #     actual = qpos[j]

        #     joint_error += 30 * weight[i] * (target - actual) ** 2

        # straight_diff = np.abs(qpos[1])
        # if straight_diff < 0.05:
        #   straight_diff = 0

        # actual_q = qpos[3:7]
        # target_q = [1, 0, 0, 0]
        # orientation_error = 5 * (1 - np.inner(actual_q, target_q) ** 2)

        # # left and right shin springs
        # for i in [15, 29]:
        #     target = ref_pos[i]
        #     actual = qpos[i]

        #     spring_error += 1000 * (target - actual) ** 2

        # print("r:avel,a,vx,vy,fd,com,h,u" + str(np.array([joint_vel_error,joint_error,forward_diff,lateral_diff,foot_distance_error,COM_reward,pelvis_height_error,motor_torques_punishment])))
        # print("err:fd,com,h" + str(np.array([foot_distance,r,pelvis_height])))

        # print("u_punishment: " + str(u_punishment))

        errors = np.array([u_punishment,  # 0.008
                           joint_vel_error,  # 3.0
                           joint_error,  # 30.0
                           forward_diff,  # 15.0
                           lateral_diff,  # 100.0
                           foot_distance_error,  # 1500.0
                           COM_reward,  # 1500.0
                           pelvis_height_error])  # 1500.0

        errors_weights = np.array([0.00008,  # 0.008,
                                   0.7,  # 3.0,
                                   1.0,  # 10.0, #30.0,
                                   0.3,  # 5.0, #15.0,
                                   5.0,
                                   1.0,  # 1500.0,
                                   1.0,  # 1500.0,
                                   50.0])  # 1500.0]) * 0.5

        exp_weights = np.array([0.100,  # u_punishment
                                0.100,  # joint_vel_error
                                0.250,  # joint_error
                                0.200,  # forward_diff
                                0.150,  # lateral_diff
                                0.075,  # foot_distance_error
                                0.075,  # COM_reward
                                0.050])  # pelvis_height_error

        # u_punishment_0.050, joint_vel_error_0.050, joint_error_0.100, forward_diff_0.300, lateral_diff_0.200, foot_distance_error_0.100, COM_reward_0.100, pelvis_height_error_0.100

        # exp_weights = np.array([0.000,  # u_punishment
        #                         0.000,  # joint_vel_error
        #                         0.000,  # joint_error
        #                         0.200,  # forward_diff
        #                         0.150,  # lateral_diff
        #                         0.075,  # foot_distance_error
        #                         0.075,  # COM_reward
        #                         0.050])  # pelvis_height_error
        # exp_weights *= 1.818181818

        reward = exp_weights * np.exp(- errors * errors_weights)

        # print("r,s : " + str(reward) + ", " + str(np.sum(reward)))
        # print("fv,fe : " + str(env.v_x_avg) + ", " + str(forward_diff))
        env.reward_list.append(reward)

        COM_reward = 0.
        # if r>distance:
        #     COM_reward = - 100 * ((r - distance) ** 2)

        reward = np.sum(reward) + COM_reward

        # reward = 0.000 + \
        #          0.100 * np.exp(-motor_torques_punishment) + \
        #          0.100 * np.exp(-joint_vel_error) + \
        #          0.200 * np.exp(-joint_error) +       \
        #          0.200 * np.exp(-forward_diff) +      \
        #          0.200 * np.exp(-lateral_diff) +      \
        #          0.075 * np.exp(-foot_distance_error) + \
        #          0.075 * np.exp(-COM_reward) + \
        #          0.050 * np.exp(-pelvis_height_error)

        # print("r: " + str(reward))
        # print("errors: " + str(errors * errors_weights))

        return reward
