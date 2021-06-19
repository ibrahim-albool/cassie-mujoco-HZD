import numpy as np


class CassieHZD:
    def __init__(self, cassie_env):
        self.env = cassie_env

    def foot_placement_controller(self):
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

    def torso_orient_controller(self):
        env = self.env
        Kproll, Kdroll, Kppitch, Kdpitch = env.Kt

        env.u_st_hroll = Kproll * (env.phi - env.phi_desired) + Kdroll * (env.sim.qvel()[3] - env.phi_rate_desired)
        env.u_st_hpitch = Kppitch * (env.theta - env.theta_desired) + Kdpitch * (env.sim.qvel()[4] - env.theta_rate_desired)

        foot_theta = 0.
        if env.left_leg_swinging:
            foot_theta = env.theta_fl
        else:
            foot_theta = env.theta_fr
        env.gamma_sw_foot = 500. * foot_theta

    def torque_compensator(self):
        env = self.env
        if env.left_leg_swinging:
            st_thigh = 2
            env.abduction_direction = -1
        else:
            st_thigh = 7
            env.abduction_direction = 1
        # abduction compensation
        if env.abduction_com == 1:
            env.st_abduction_comp = env.abduction_direction * env.u_abduction_cp * env.s_fast
            env.sw_abduction_comp = - env.abduction_direction * env.u_abduction_cp * (1 - env.s_fast)
        env.sw_abduction_comp += - env.abduction_direction * env.uHip_gravity_2 * env.s_fast

        # knee compensation
        if env.knee_com == 1:
            env.st_knee_comp = env.u_knee_cp * env.s_fast * np.cos(env.h0[st_thigh])
            env.sw_knee_comp = env.u_knee_cp * (1 - env.s_fast)
        # thigh_compensation
        if env.thigh_compensation == 1:
            env.st_thigh_comp = env.u_thigh_cp * env.s_fast
            env.sw_thigh_comp = env.u_thigh_cp * (1 - env.s_fast)

    def capture_step_controller_states(self, qvel0, delta_sw_hpitch, integral_x, qvel1, delta_sw_hroll, integral_y):
        env = self.env
        env.x_v_list.append(qvel0)
        env.x_cntrl_list.append(delta_sw_hpitch)
        env.x_integ_list.append(integral_x)
        env.y_v_list.append(qvel1)
        env.y_cntrl_list.append(delta_sw_hroll)
        env.y_integ_list.append(integral_y)
