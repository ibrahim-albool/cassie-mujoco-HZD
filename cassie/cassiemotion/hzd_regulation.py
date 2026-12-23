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

        # Kiy = env.smo[0]
        # Kpy = 0.6
        # Kdy = 0.09
        # Kpy = 0.5
        # Kdy = 0.03
        # Kiy = 0.05
        # Kpy = 0.45
        # Kdy = 0.45
        # for filter 0.025
        # Kpy, Kdy, Kiy = 0.2, 0.6, 0.5

        #for filter 0.04 @ spd 0.1
        # Kpy, Kdy, Kiy = 0.45, 0.35, 0.55

        # for filter 0.04 @ spd 0.2
        # Kpy, Kdy, Kiy = 0.40, 0.35, 0.25

        # if env.time > 1000:
        #     Kpy, Kdy, Kiy = 0.00, 0.0, 0.0
            # for filter 0.04 @ spd 0.2
            # Kpy, Kdy, Kiy = 0.35, 0.35, 0.25
            # for filter 0.04 @ spd = 0.1
            # Kpy, Kdy, Kiy = 0.4, 0.6, 0.4
        #     # Kpy = 0.7
        #     # Kdy = 0.03
        Kiy = 0.0
        #     # Kiy = 0.1
        # Kpy, Kdy, Kiy = 0., 0., 0.


        # foot placement in frontal plane + add roll angle in outputs
        lateral_ftpl = Kpy * (env.dqy_b_fil - env.lateral_move_fil) + Kdy * (env.dqy_b_fil - env.v_final_avgy) + Kiy * self.integrator_y_2(env.dqy_b_fil - env.lateral_move_fil)

        env.delta_sw_hroll = lateral_ftpl * env.s_slow
        env.delta_sw_dhroll = lateral_ftpl * env.ds_slow


        # print(env.delta_sw_hroll)

        # env.delta_sw_hroll = np.median([env.swing_joints_lower_limit[sw_abduction] + 0.001, env.delta_sw_hroll,
        #                                 env.swing_joints_upper_limit[sw_abduction] - 0.001])

        # print("Kpy, Kdy, Kiy" + str([Kpy, Kdy, Kiy]))

        # foot placement in saggital plane + add pitch angle in outputs
        #0.1 --> reward 11917.021640682957,, 10727.90473971598
        #0.15 --> reward 11985.529511342997,, 11177.563299292515

        # @ x_des=0.00 ==> Kpx = 0.073, Kdx = 0.58
        # @ x_des=0.10 ==> Kpx = 0.073, Kdx = 0.45
        # @ x_des=0.20 ==> Kpx = 0.068, Kdx = 0.45
        # @ x_des=0.35 ==> Kpx = 0.068, Kdx = 0.48
        # @ x_des=0.50 ==> Kpx = 0.062, Kdx = 0.38
        # @ x_des=0.65 ==> Kpx = 0.062, Kdx = 0.38

        # Kpx = 0.073
        # Kdx = 0.58

        # Kpx = 0.05
        # Kdx = 0.38

        #     # env.v_x_desired = np.random.uniform(0.0, 0.6)
        #     # Kpx = 0.047
        #     # Kdx = 0.30

        offset_x = 0.0
        # offset_x = 0.05 # - 0.0475
        # if env.steps_counter ==5:
        #     offset_x = -0.05
        # if env.steps_counter >5:
        #     offset_x = 0.
        # env.delta_sw_hpitch = (Kpx * (env.dqx_b_fil - env.tg_velocity_x_fil) + offset_x
        #                         + Kdx * (env.dqx_b_fil - env.v_x_ls)) * env.s_slow
        # env.delta_sw_dhpitch = (Kpx * (env.dqx_b_fil - env.tg_velocity_x_fil) + offset_x
        #                         + Kdx * (env.dqx_b_fil - env.v_x_ls)) * env.ds_slow



        # Kpx = 0.005
        # Kdx = 0.10

        # 1.0
        # if env.time > 500:
        #     Kpx = 0.038
        #     Kdx = 0.146
        # else:
        #     Kpx = 0.035
        #     Kdx = 0.180

        # 0.8
        # if env.time > 500:
        #     Kpx = 0.043
        #     Kdx = 0.13
        # else:
        #     Kpx = 0.033
        #     Kdx = 0.25

        # Working gain for 2-SMO
        # if env.time > 3750:
        #     Kpx = 0.15
        #     Kdx = 0.03068137931823731
        # else:
        #     Kpx = 0.09936386078596114
        #     Kdx = 0.04768137931823731



        # Kpx = 0.4
        # Kdx = 0.06



        #0.5
        # if env.time > 700:
        #     Kpx = 0.043
        #     Kdx = 0.13
        # else:
        #     Kpx = 0.005
        #     Kdx = 0.1

        #     # Kpx = 0.0046576789021492
        #     # Kdx = 0.16376561522483826

        # print("Kpx,Kdx,beta,omega,lambda,Ks= " + str([Kpx, Kdx]) + str([env.long_beta, env.long_omega, env.long_lambda, env.long_Ks]))
        # if env.time > 1051:
        # print("t, Kpx, Kix, Kdx,lambda, Ks= " + str(
        #         [env.time / 250., Kpx, env.Kix, Kdx, env.long_lambda, env.long_Ks]))



        u_sw = - self.sosmc_x(env.tg_velocity_x_fil - env.dqx_b_fil, env.v_x_ls - env.dqx_b_fil, Kpx, Kdx)

        # u_sw_clipped = np.clip(u_sw+env.ref_traj_sw_leg[2],0.35 , 1.42)-env.ref_traj_sw_leg[2]
        env.delta_sw_hpitch = (offset_x + u_sw) * env.s_slow
        env.delta_sw_dhpitch = (offset_x + u_sw) * env.ds_slow
        # if env.time > 1051:
        #     # print(env.left_leg_swinging)
        #     print(env.delta_sw_hpitch)
        #     env.delta_sw_hpitch = -0.112 * env.s_slow
        #     if env.delta_sw_hpitch <- 0.1 :
        #         while True:
        #             pass
        # env.delta_sw_hpitch_list.append(tg_velocity_x_fil_dot)
        # env.delta_sw_dhpitch_list.append(env.tg_velocity_x_is_transient)
        # env.delta_sw_hpitch = 0.
        # env.delta_sw_dhpitch = 0.
        # env.delta_sw_hpitch_list.append(env.delta_sw_hpitch)
        # env.delta_sw_dhpitch_list.append(env.delta_sw_dhpitch)

        # print(str(Kpx) + " Kpx")
        # print(str(Kdx) + " Kdx")
        # print(str(env.tg_velocity_x_fil) + " tg_velocity_x_fil")

        # print(str(env.s) + " s")
        # print(str(env.s_slow) + " s_slow")
        # print(env.dqx_b_fil)


    def torso_orient_controller(self):
        env = self.env
        Kproll, Kdroll, Kppitch, Kdpitch, Kpyaw, Kdyaw = env.Kt

        # Kppitch = -400.
        # Kdpitch = -10.0
        # Kppitch, Kdpitch = -1551.2055158615112, -11.20060533285141
        # Kpyaw = 2500.
        # Kdyaw = 5.0

        env.u_st_hroll = Kproll * (env.phi - env.phi_desired) + Kdroll * (env.sim.qvel()[3] - env.phi_rate_desired)
        env.u_st_hpitch = Kppitch * (env.theta - env.theta_desired) + Kdpitch * (env.sim.qvel()[4] - env.theta_rate_desired)
        env.u_st_hyaw = Kpyaw * (env.psi) + Kdyaw * (env.sim.qvel()[5])
        env.u_st_hyaw *= env.s_slow
        # print("Kppitch ,Kdpitch " + str(Kppitch) + ', ' + str(Kdpitch))
        # print("Kproll ,Kdroll " + str(Kproll) + ', ' + str(Kdroll))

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

    def stance_stage_controller(self):
        env = self.env
        qpos = np.copy(env.sim.qpos())[env.pos_idx]
        qvel = np.copy(env.sim.qvel())[env.vel_idx]

        Kp_abduction_stand, Kp_rotation_stand, Kp_thigh_stand, Kp_knee_stand, Kp_toe_stand = env.P
        Kd_abduction_stand, Kd_rotation_stand, Kd_thigh_stand, Kd_knee_stand, Kd_toe_stand = env.D

        env.u_stance = np.zeros((10,))

        # Based on the commanded roll angle, and lateral_shift,
        # decide the Leg Length Difference in right and left
        # leg.

        if env.sim.time() > env.time_to_go_walking - env.shift_time:
            env.task_next = 1

        if env.task_next == 1:
            env.t1 = env.t1 + 5e-4
            env.s1 = env.t1 / env.shift_time
            env.lateral_shift = env.shift_distance * env.s1
        else:
            env.lateral_shift = 0.

        left_tune = - env.s2 * max(env.s_L, env.s_R) * (env.Kp_lateral_stand * (env.phi - env.roll_des_fil - (-env.lateral_shift)) + env.Kd_lateral_stand * env.sim.qvel()[3])
        right_tune = env.s2 * max(env.s_L, env.s_R) * (env.Kp_lateral_stand * (env.phi - env.roll_des_fil - (-env.lateral_shift)) + env.Kd_lateral_stand * env.sim.qvel()[3])

        # Inverse kinematics
        qthigh_d_L, qknee_d_L = env.trajectory_utils.inverse_kinematics_p(env.pitch_des_fil, min(env.LL_des_fil + left_tune, 0.90))
        qthigh_d_R, qknee_d_R = env.trajectory_utils.inverse_kinematics_p(env.pitch_des_fil, min(env.LL_des_fil + right_tune, 0.90))
        dqthigh_d_L, dqknee_d_L = env.trajectory_utils.inverse_kinematics_v(env.pitch_des_fil, min(env.LL_des_fil + left_tune, 0.90), 0, 0)
        dqthigh_d_R, dqknee_d_R = env.trajectory_utils.inverse_kinematics_v(env.pitch_des_fil, min(env.LL_des_fil + right_tune, 0.90), 0, 0)
        y_thigh = np.array([qpos[2] - qthigh_d_L, qpos[7] - qthigh_d_R])
        dy_thigh = np.array([qvel[2] - dqthigh_d_L, qvel[7] - dqthigh_d_R])
        y_knee = np.array([qpos[3] - qknee_d_L, qpos[8] - qknee_d_R])
        dy_knee = np.array([qvel[3] - dqknee_d_L, qvel[8] - dqknee_d_R])

        # These are only used at the beginning of walking by taking the correct reference values.
        env.u.rightLeg.motorPd.pTarget[3] = qknee_d_R
        env.u.leftLeg.motorPd.pTarget[3] = qknee_d_L
        env.u.rightLeg.motorPd.pTarget[2] = qthigh_d_R
        env.u.leftLeg.motorPd.pTarget[2] = qthigh_d_L

        Kproll, Kdroll, Kppitch, Kdpitch, _, _ = env.Kt

        # env.u_st_hpitch = Kppitch * (env.theta - env.theta_desired) + Kdpitch * (env.sim.qvel()[4] - env.theta_rate_desired)

        # calculate the torque ( except toe).
        env.u_stance[[0, 5]] = - (Kp_abduction_stand * np.array([qpos[0] - env.standing_abduction_offset, qpos[5] - (- env.standing_abduction_offset)]) + Kd_abduction_stand * np.array([qvel[0], qvel[5]]))
        env.u_stance[[1, 6]] = - (Kp_rotation_stand * np.array([qpos[1],qpos[6]]) + Kd_rotation_stand * np.array([qvel[1], qvel[6]]))
        env.u_stance[[2, 7]] = - (Kp_thigh_stand * y_thigh + Kd_thigh_stand * dy_thigh) + Kppitch * (env.theta) + Kdpitch * (env.sim.qvel()[4])
        env.u_stance[[3, 8]] = - (Kp_knee_stand * y_knee + Kd_knee_stand * dy_knee)

        # Capture to plot the errors in Thigh, Knee, and Abduction
        # env.y_thigh_list.append(y_thigh)
        # env.y_knee_list.append(y_knee)
        # env.dy_thigh_list.append(dy_thigh)
        # env.dy_knee_list.append(dy_knee)
        # env.y_abduction_list.append(np.array([qpos[0] - standing_abduction_offset, qpos[5] - (- standing_abduction_offset)]))
        # env.dy_abduction_list.append(np.array([qvel[0], qvel[5]]))


        # ft_pos = np.zeros((6,))
        ft_pos = env.sim.foot_pos()

        # calculate the toe torque
        P_feedback_toe = (np.copy(env.sim.qpos())[0] - env.stand_offset - (ft_pos[0] + ft_pos[3]) / 2.)
        env.P_feedback_toe_fil = env.trajectory_utils.first_order_filter(env.P_feedback_toe_fil, P_feedback_toe, 0.2)
        u_toe = - (Kp_toe_stand * env.P_feedback_toe_fil + Kd_toe_stand * (env.dqx_b_fil - 0))
        env.u_stance[[4, 9]] = max(env.s_L, env.s_R) * u_toe

        env.t2 = env.t2 + 5e-4
        env.s2 = min(env.t2 / env.standing_switch_time, 1)

    def fix_pelvis_translation(self):
        env = self.env
        if env.fix_pelvis_translation:
            cqpos = np.copy(env.sim.qpos())
            cqvel = np.copy(env.sim.qvel())
            # fixing_x = True
            # fixing_y = True
            # fixing_z = False
            # release_x_fix = False
            fixing_x = False
            fixing_y = False
            fixing_z = False
            release_x_fix = False
            # env.s = 0.
            # cqvel[5] = 0.
            # if env.time < 200:
            #     fixing_z = True
            # if env.time > 1000:
            # if env.time > 375:
            # if env.time > 750:
            # if env.time > 1250:
            # #     fixing_x = False
            #     fixing_y = False
            #     # env.step_proc.init_desired_spd()
            #     # fixing_y=False
            #     # release_x_fix = True
            x_fix_limit = 0.1
            # if env.steps_counter >= 14:
            #     env.s = 0.
            #     # cqpos[2] = 0.8796273795145136
            #     # cqvel[2] = 0.
            # if env.time == 2000:
            #     print(cqpos)
            #     print(cqvel)
            #     # cqpos[3:7] = np.array([9.99812916e-01, 1.13281423e-02, 1.56751017e-02, -3.11622364e-04])
            #     cqvel[5] = np.array([0.])
            #
            #
            #     # while True:
            #     #     pass
            #     cqvel[0] = 0.
            #     # fixing_x = True
            #     # fixing_z = True

            if fixing_x:
                if release_x_fix:
                    if cqpos[0] >= x_fix_limit:
                        cqpos[0] = x_fix_limit
                    if cqpos[0] <= -x_fix_limit:
                        cqpos[0] = -x_fix_limit
                else:
                    # cqpos[0] = 0.
                    cqvel[0] = 0.
            if fixing_y:
                # cqpos[1] = 0.
                cqvel[1] = 0.
            if fixing_z:
                # cqpos[2] = env.fixing_height
                cqvel[2] = 0.
            env.sim.set_qpos(cqpos)
            env.sim.set_qvel(cqvel)

    def sosmc_x(self, e, e_dot, Kp, Kd):
        env = self.env
        env.long_beta, env.long_omega, env.long_lambda, env.long_Ks = env.smo



        # env.long_Ks =  2.0

        # env.long_lambda = 1.2

        # temporarily taking the value of env.long_Ks
        Ki = env.long_omega
        # if env.time>750:
        #     Ki = 0.0
        #     Kp = 0.44
        #     Kd = 0.55
        #     env.long_lambda = 3.0
        # elif env.time > 1363:
        #     # Ki = 0.65
        #     Ki = 0.0
        # Kp = 0.25
        # Kd = 0.22
        #     env.long_lambda = 0.8

        env.Kix = Ki

        # Ki = 0.0
        # env.long_lambda = 3.0
        # Kp = 0.3
        # Kd = 0.04
        #
        # if env.time > 700:
        #     env.fil_para_x = 0.04
        #     Kp = 0.0
        #     Ki = 1.20
        #     Kd = 1.2
        #     env.long_lambda = 1.8
        #     # Kp = 0.30
        #     # Ki = 0.23
        #     # Kd = 0.13
        #     # env.long_lambda = 1.8
        # # if env.time > 1000:
        # #     env.fil_para_x = 0.025
        # #     Kp = 0.20
        # #     Ki = 0.23
        # #     Kd = 0.08
        # #     env.long_lambda = 3.0



        # env.long_Ks = 0.23
        # if env.time > 770:
        # env.long_Ks = 0.35 @ filter = 0.2
        # env.long_Ks = 0.28
        # Ki = 0.2
        # env.long_lambda = 3.0
        # env.long_lambda = 2.0
        # Kp = 0.2
        # Kd = 0.04

        # if env.time > 750:
        #     # if env.tg_velocity_x_fil > 0.7:
        #     Ki = 0.0
        #     env.long_lambda = 3.0
        #     Kp = 0.10
        #     Kd = 0.04
        # if env.time > 800:
        #     Ki = 0.2
        #     env.long_lambda = 3.0
        #     Kp = 0.3
        #     Kd = 0.04
        # if env.tg_velocity_x_fil < 0.1 and env.time > 2500:
        #     Ki = 0.2
        #     env.long_lambda = 0.5
        #     Kp = 0.2
        #     Kd = 0.06
        # if env.time > 2812:
        # Ki = 0.3
        # env.long_lambda = 1.2
        #     Kp = 0.25
        #     Kd = 0.04

        # env.long_Ks = 0.23
        env.long_omega = 0.1
        env.long_beta = 1.5

        # e_integral = np.clip(e, -0.2, 0.2)

        env.long_s_dot = -env.long_s * env.long_beta + Kp * e + Kd * e_dot + Ki * self.integrator_x_2(e)
        env.long_tanh_term = env.long_Ks * np.tanh(env.long_s_dot/env.long_omega)
        u_sw = env.long_lambda * env.long_s + env.long_tanh_term

        # capture the 2-SMC readings
        # env.long_s_list.append(env.long_s)
        # env.long_e_list.append(e)
        # env.long_e_dot_list.append(e_dot)
        # env.long_integral_term_list.append(integral_term)
        # env.long_s_dot_list.append(env.long_s_dot)
        # env.long_s_term_list.append(-env.long_beta * env.long_s)
        # env.long_e_term_list.append(prop_term)
        # env.long_e_dot_term_list.append(deriv_term)
        # env.long_integral_term_ki_list.append(Ki * integral_term)
        # env.u_sw_list.append(u_sw)


        # ---------------------------------

        env.long_s = self.integrator_x(env.long_s_dot)
        return u_sw


    # def sosmc_x(self, e, e_dot, Kp, Kd):
    #     env = self.env
    #     env.smo
    #     env.long_s_dot = -env.long_s * env.long_beta + Kp * e + Kd * e_dot
    #     u_sw = env.long_lambda * env.long_s + env.long_Ks * np.tanh(env.long_s_dot/env.long_omega)
    #     env.long_s = self.integrator_x(env.long_s_dot)
    #     return u_sw

    # def eqcontr_x(self, e_, e_dot_dot, Kp, Kd):
    #     env = self.env
    #     return (-env.long_s * env.long_beta + Kp * e_ + Kd * e_dot_dot) / env.C / Kp


    def integrator_x(self, inp):
        env = self.env
        env.integrator_long_y_prev = env.integrator_long_y_prev + 5e-4 * env.integrator_long_u_prev
        env.integrator_long_u_prev = inp
        return env.integrator_long_y_prev

    def integrator_x_2(self, inp):
        env = self.env
        env.integrator_long_y_prev_2 = env.integrator_long_y_prev_2 + 5e-4 * env.integrator_long_u_prev_2
        env.integrator_long_u_prev_2 = inp
        return env.integrator_long_y_prev_2


    def integrator_y_2(self, inp):
        env = self.env
        env.integrator_lat_y_prev_2 = env.integrator_lat_y_prev_2 + 5e-4 * env.integrator_lat_u_prev_2
        env.integrator_lat_u_prev_2 = inp
        return env.integrator_lat_y_prev_2