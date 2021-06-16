import numpy as np


class CassieHZD:
    def __init__(self, cassie_env):
        self.env = cassie_env

    def periodic_process(self):
        env = self.env
        Kpx, Kdx, Kix, Kpy, Kdy, Kiy = env.Kfp
        qvel = np.copy(env.sim.qvel())
        Ts = 5e-4

        integral_x = Kix * Ts * env.x_err_1 + env.x_sum_1
        integral_x = np.clip(integral_x, env.hzd_x_fp_lower_thrsh, env.hzd_x_fp_upper_thrsh)
        env.delta_sw_hpitch = Kpx * (qvel[0] - env.v_x_desired) + Kdx * (qvel[0] - env.v_x_ls) + integral_x
        env.delta_sw_hpitch = np.clip(env.delta_sw_hpitch, env.hzd_x_fp_lower_thrsh, env.hzd_x_fp_upper_thrsh)
        env.x_err_1 = qvel[0] - env.v_x_desired
        env.x_sum_1 = integral_x

        integral_y = Kiy * Ts * env.y_err_1 + env.y_sum_1
        integral_y = np.clip(integral_y, env.hzd_y_fp_lower_thrsh, env.hzd_y_fp_upper_thrsh)
        env.delta_sw_hroll = Kpy * (qvel[1] - env.v_y_desired) + Kdy * (qvel[1] - env.v_y_ls) + integral_y
        env.delta_sw_hroll = np.clip(env.delta_sw_hroll, env.hzd_y_fp_lower_thrsh, env.hzd_y_fp_upper_thrsh)
        env.y_err_1 = qvel[1] - env.v_y_desired
        env.y_sum_1 = integral_y

        taw = float(env.simrate * env.counter + env.internal_loop_counter) / (env.simrate * env.step_length)

        env.delta_sw_hpitch *= taw
        env.delta_sw_hroll *= taw
        # if not env.robot_is_initializing:
        #     self.capture_step_controller_states(qvel[0], env.delta_sw_hpitch, integral_x, qvel[1], env.delta_sw_hroll,
        #                                         integral_y)


    def instantaneous_process(self):
        env = self.env
        Kproll, Kdroll, Kppitch, Kdpitch = env.Kt
        Kr_x, Kr_y = env.Ktt

        qpos = np.copy(env.sim.qpos())

        # Kproll:+, Kdroll:+, Kppitch:-, Kdpitch:-

        # Kproll, Kdroll = 55.5,10.5
        # print("Kppitch,Kppitch: " + str([Kppitch,Kdpitch]))

        env.u_st_hroll = Kproll * (env.phi - env.phi_desired) + Kdroll * (env.sim.qvel()[3] - env.phi_rate_desired)
        env.u_st_hpitch = Kppitch * (env.theta - env.theta_desired) + Kdpitch * (env.sim.qvel()[4] - env.theta_rate_desired)

        # ft_pos = np.zeros((6,))
        # env.sim.foot_pos(ft_pos)
        # s = (ft_pos[:2] + ft_pos[3:5]) / 2
        # r = qpos[:2] - s
        # r_x = r[0] * np.cos(env.psi) - r[1] * np.sin(env.psi)
        # r_y = r[0] * np.sin(env.psi) + r[1] * np.cos(env.psi)
        # env.r_x = r_x
        # env.r_y = r_y

        # env.u_st_hroll += r_y * Kr_y
        # print(Kr_y)
        # env.u_st_hpitch += r_x * Kr_x

        # print("e_theta = " + str(env.theta - env.theta_desired))
        # print("theta,theta_d = " + str(env.theta) + "," + str(env.sim.qvel()[4]))
        # print("phi,hroll_p,phi_d,hroll_d = " + str([env.phi, env.u_st_hroll_p, env.sim.qvel()[3], env.u_st_hroll_d]))
        # print("psi,psi_d = " + str(env.psi) + "," + str(env.sim.qvel()[5]))

        # if env.robot_is_initializing:
        #     ft_pos = np.zeros((6,))
        #     env.sim.foot_pos(ft_pos)
        #     s = (ft_pos[0] + ft_pos[3]) / 2
        #     qpos = np.copy(env.sim.qpos())
        #     env.gamma_sw_foot = env.P[4] * (s - qpos[0])
        # else:
        foot_theta = 0.
        if env.left_leg_swinging:
            foot_theta = env.theta_fl
        else:
            foot_theta = env.theta_fr
        env.gamma_sw_foot = 500. * foot_theta

    def capture_step_controller_states(self, qvel0, delta_sw_hpitch, integral_x, qvel1, delta_sw_hroll, integral_y):
        env = self.env
        env.x_v_list.append(qvel0)
        env.x_cntrl_list.append(delta_sw_hpitch)
        env.x_integ_list.append(integral_x)
        env.y_v_list.append(qvel1)
        env.y_cntrl_list.append(delta_sw_hroll)
        env.y_integ_list.append(integral_y)
