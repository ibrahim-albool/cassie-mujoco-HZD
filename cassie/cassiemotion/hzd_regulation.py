import numpy as np


class CassieHZD:
    def __init__(self, cassie_env):
        self.env = cassie_env

    def foot_placement_controller(self):
        env = self.env
        Kpx, Kdx, Kpy, Kdy = env.Kfp

        if env.left_leg_swinging:
            env.abduction_direction = -1
            sw_abduction = 0
        else:
            env.abduction_direction = 1
            sw_abduction = 5

        # foot placement in frontal plane + add roll angle in outputs
        dqy_b_avg_1 = env.lateral_velocity_weight * env.dqy_b_fil + (1 - env.lateral_velocity_weight) * env.dqy_b_start
        lateral_ftpl = (Kpy * dqy_b_avg_1 +
                        Kdy * (dqy_b_avg_1 - env.v_final_avgy) +
                        env.abduction_direction * env.init_lateral_velocity * np.median([0, 1, env.dqx_b_fil])
                        ) * min(1.5 * env.s, 1)
        p = 1

        env.delta_sw_hroll = p * lateral_ftpl * env.s_slow + env.v_y_desired * env.s_slow - env.phi * env.s_slow
        env.delta_sw_dhroll = p * lateral_ftpl * env.ds_slow + env.v_y_desired * env.ds_slow \
                              - env.phi * env.ds_slow - env.sim.qvel()[3] * env.s_slow

        env.delta_sw_hroll = np.median([env.swing_joints_lower_limit[sw_abduction] + 0.01, env.delta_sw_hroll,
                                        env.swing_joints_upper_limit[sw_abduction] - 0.01])

        # foot placement in saggital plane + add pitch angle in outputs
        env.delta_sw_hpitch = (Kpx * (env.dqx_b_fil - env.tg_velocity_x_fil)
                               + env.sagittal_offset + Kdx * (env.dqx_b_fil - env.v_x_ls)) * env.s_slow \
                              + env.theta * env.s_slow
        env.delta_sw_dhpitch = (Kpx * (env.dqx_b_fil - env.tg_velocity_x_fil)
                                + env.sagittal_offset + Kdx * (env.dqx_b_fil - env.v_x_ls)) * env.ds_slow \
                               + env.theta * env.ds_slow \
                               + env.sim.qvel()[4] * env.s_slow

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
