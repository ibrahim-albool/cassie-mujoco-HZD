import numpy as np
import matplotlib.pyplot as plt


class CassieStatePlotter:

    def __init__(self, cassie_env):
        self.env = cassie_env

    def capture_sample_for_plotting(self, include_stance=False, include_swing=False, include_orientation=False):
        env = self.env
        env.height_list.append(env.sim.qpos()[2])
        if env.robot_is_initializing:
            return None
        torques = np.array([env.cassie_state.motor.torque[0],
                            env.cassie_state.motor.torque[1],
                            env.cassie_state.motor.torque[2],
                            env.cassie_state.motor.torque[3],
                            env.cassie_state.motor.torque[4],
                            env.cassie_state.motor.torque[5],
                            env.cassie_state.motor.torque[6],
                            env.cassie_state.motor.torque[7],
                            env.cassie_state.motor.torque[8],
                            env.cassie_state.motor.torque[9]]).reshape(-1, 1)
        qpos = np.copy(env.sim.qpos()).reshape(-1, 1)[env.pos_idx]
        qvel = np.copy(env.sim.qvel()).reshape(-1, 1)[env.vel_idx]
        if include_swing:
            if env.left_leg_swinging:
                env.trajectories_sw[0:4, env.trajectories_cnt:env.trajectories_cnt + 1] = qpos[:4]
                env.trajectories_sw[4:8, env.trajectories_cnt:env.trajectories_cnt + 1] = qvel[:4]
                env.trajectories_sw[8:12, env.trajectories_cnt:env.trajectories_cnt + 1] = torques[:4]
                env.trajectories_sw_ref[:, env.trajectories_cnt] = np.array([env.u.leftLeg.motorPd.pTarget[0],
                                                                             env.u.leftLeg.motorPd.pTarget[1],
                                                                             env.u.leftLeg.motorPd.pTarget[2],
                                                                             env.u.leftLeg.motorPd.pTarget[3],
                                                                             env.u.leftLeg.motorPd.dTarget[0],
                                                                             env.u.leftLeg.motorPd.dTarget[1],
                                                                             env.u.leftLeg.motorPd.dTarget[2],
                                                                             env.u.leftLeg.motorPd.dTarget[3]])
            else:
                env.trajectories_sw[0:4, env.trajectories_cnt:env.trajectories_cnt + 1] = qpos[5:-1]
                env.trajectories_sw[4:8, env.trajectories_cnt:env.trajectories_cnt + 1] = qvel[5:-1]
                env.trajectories_sw[8:12, env.trajectories_cnt:env.trajectories_cnt + 1] = torques[5:-1]
                env.trajectories_sw_ref[:, env.trajectories_cnt] = np.array([env.u.rightLeg.motorPd.pTarget[0],
                                                                             env.u.rightLeg.motorPd.pTarget[1],
                                                                             env.u.rightLeg.motorPd.pTarget[2],
                                                                             env.u.rightLeg.motorPd.pTarget[3],
                                                                             env.u.rightLeg.motorPd.dTarget[0],
                                                                             env.u.rightLeg.motorPd.dTarget[1],
                                                                             env.u.rightLeg.motorPd.dTarget[2],
                                                                             env.u.rightLeg.motorPd.dTarget[3]])

        if include_stance:
            if env.left_leg_swinging:
                env.trajectories_st[0:4, env.trajectories_cnt:env.trajectories_cnt + 1] = qpos[5:-1]
                env.trajectories_st[4:8, env.trajectories_cnt:env.trajectories_cnt + 1] = qvel[5:-1]
                env.trajectories_st[8:12, env.trajectories_cnt:env.trajectories_cnt + 1] = torques[5:-1]
                env.trajectories_st_ref[:, env.trajectories_cnt] = np.array([env.u.rightLeg.motorPd.pTarget[0],
                                                                             env.u.rightLeg.motorPd.pTarget[1],
                                                                             env.u.rightLeg.motorPd.pTarget[2],
                                                                             env.u.rightLeg.motorPd.pTarget[3],
                                                                             env.u.rightLeg.motorPd.dTarget[0],
                                                                             env.u.rightLeg.motorPd.dTarget[1],
                                                                             env.u.rightLeg.motorPd.dTarget[2],
                                                                             env.u.rightLeg.motorPd.dTarget[3]])
            else:
                env.trajectories_st[0:4, env.trajectories_cnt:env.trajectories_cnt + 1] = qpos[:4]
                env.trajectories_st[4:8, env.trajectories_cnt:env.trajectories_cnt + 1] = qvel[:4]
                env.trajectories_st[8:12, env.trajectories_cnt:env.trajectories_cnt + 1] = torques[:4]
                env.trajectories_st_ref[:, env.trajectories_cnt] = np.array([env.u.leftLeg.motorPd.pTarget[0],
                                                                             env.u.leftLeg.motorPd.pTarget[1],
                                                                             env.u.leftLeg.motorPd.pTarget[2],
                                                                             env.u.leftLeg.motorPd.pTarget[3],
                                                                             env.u.leftLeg.motorPd.dTarget[0],
                                                                             env.u.leftLeg.motorPd.dTarget[1],
                                                                             env.u.leftLeg.motorPd.dTarget[2],
                                                                             env.u.leftLeg.motorPd.dTarget[3]])
            # print(qpos[5])
        if include_orientation:
            env.trajectories_orient[0, env.trajectories_cnt:env.trajectories_cnt + 1] = env.phi
            env.trajectories_orient[1, env.trajectories_cnt:env.trajectories_cnt + 1] = env.theta
            env.trajectories_orient[2, env.trajectories_cnt:env.trajectories_cnt + 1] = env.sim.qvel()[3]
            env.trajectories_orient[3, env.trajectories_cnt:env.trajectories_cnt + 1] = env.sim.qvel()[4]
            env.trajectories_orient[4:8, env.trajectories_cnt:env.trajectories_cnt + 1] = np.array(
                [env.u_st_hroll,
                 env.u_st_hpitch,
                 env.u_st_hroll,
                 env.u_st_hpitch]).reshape(-1, 1)
            env.trajectories_orient[8, env.trajectories_cnt:env.trajectories_cnt + 1] = env.r_y
            env.trajectories_orient[9, env.trajectories_cnt:env.trajectories_cnt + 1] = env.r_x
            # env.trajectories_orient[4:8, env.trajectories_cnt:env.trajectories_cnt + 1] = torques[[0, 2, 5, 7]]

        env.trajectories_cnt += 1
        if env.trajectories_cnt >= env.trajectories_sw.shape[1]:
            env.trajectories_cnt = 0
        if env.trajectories_cnt == 0:
            env.trajectories_sw = np.zeros_like(env.trajectories_sw)
            env.trajectories_st = np.zeros_like(env.trajectories_sw)

    def plot_trajectories(self, plot_sw=True, plot_st=True, plot_orient=False, plot_cycles=False, plot_roll=False, plot_yaw=False, plot_pitch=True, plot_knee=True):
        # left_leg_swinging is flipped here as it happens right after the switch to show the data in the previous step
        # so if left_leg_swinging = True that means the right leg was swining or the represented data is for the right leg
        env = self.env
        ref_traj_pos = env.trajectories_sw_ref[:4]
        ref_traj_vel = env.trajectories_sw_ref[4:]
        leg = 'Right'
        if env.left_leg_swinging:
            leg = 'Left'

        if plot_roll and plot_sw:
            plt.figure('Roll Swing Curves')
            plt.subplot(311)
            plt.title(leg + ' Roll Position Plot')
            plt.plot(ref_traj_pos[0, :-1])
            plt.plot(env.trajectories_sw[0, :-1])

            plt.subplot(312)
            plt.title(leg + ' Roll Velocity Plot')
            plt.plot(ref_traj_vel[0, :-1])
            plt.plot(env.trajectories_sw[4, :-1])

            plt.subplot(313)
            plt.title(leg + ' Roll Torque Plot')
            plt.plot(env.trajectories_sw[8, :-1])
            plt.get_current_fig_manager().window.setGeometry(0, 0, 960, 530)

        if plot_yaw and plot_sw:
            plt.figure('Yaw Swing Curves')
            plt.subplot(311)
            plt.title(leg + ' Yaw Position Plot')
            plt.plot(ref_traj_pos[1, :-1])
            plt.plot(env.trajectories_sw[1, :-1])

            plt.subplot(312)
            plt.title(leg + ' Yaw Velocity Plot')
            plt.plot(ref_traj_vel[1, :-1])
            plt.plot(env.trajectories_sw[5, :-1])

            plt.subplot(313)
            plt.title(leg + ' Yaw Torque Plot')
            plt.plot(env.trajectories_sw[9, :-1])
            plt.get_current_fig_manager().window.setGeometry(960, 0, 960, 530)

        if plot_pitch and plot_sw:
            plt.figure('Pitch Swing Curves')
            plt.subplot(311)
            plt.title(leg + ' Pitch Position Plot')
            plt.plot(ref_traj_pos[2, :-1])
            plt.plot(env.trajectories_sw[2, :-1])

            plt.subplot(312)
            plt.title(leg + ' Pitch Velocity Plot')
            plt.plot(ref_traj_vel[2, :-1])
            plt.plot(env.trajectories_sw[6, :-1])

            plt.subplot(313)
            plt.title(leg + ' Pitch Torque Plot')
            plt.plot(env.trajectories_sw[10, :-1])
            plt.get_current_fig_manager().window.setGeometry(1920, 0, 960, 520)

        if plot_knee and plot_sw:
            plt.figure('Knee Swing Curves')
            plt.subplot(311)
            plt.title(leg + ' Knee Position Plot')
            plt.plot(ref_traj_pos[3, :-1])
            plt.plot(env.trajectories_sw[3, :-1])
            plt.subplot(312)
            plt.title(leg + ' Knee Velocity Plot')
            plt.plot(ref_traj_vel[3, :-1])
            plt.plot(env.trajectories_sw[7, :-1])
            plt.subplot(313)
            plt.title(leg + ' Knee Torque Plot')
            plt.plot(env.trajectories_sw[11, :-1])
            plt.get_current_fig_manager().window.setGeometry(2880, 0, 960, 520)

        ref_traj_pos = env.trajectories_st_ref[:4]
        ref_traj_vel = env.trajectories_st_ref[4:]
        leg = 'Right'
        if env.left_leg_swinging:
            leg = 'Left'

        if plot_roll and plot_st:
            plt.figure('Roll Stance Curves')
            plt.subplot(311)
            plt.title(leg + ' Roll Position Plot')
            plt.plot(ref_traj_pos[0, :-1])
            plt.plot(env.trajectories_st[0, :-1])

            plt.subplot(312)
            plt.title(leg + ' Roll Velocity Plot')
            plt.plot(ref_traj_vel[0, :-1])
            plt.plot(env.trajectories_st[4, :-1])

            plt.subplot(313)
            plt.title(leg + ' Roll Torque Plot')
            plt.plot(env.trajectories_st[8, :-1])
            plt.get_current_fig_manager().window.setGeometry(0, 550, 960, 530)

        if plot_yaw and plot_st:
            plt.figure('Yaw Stance Curves')
            plt.subplot(311)
            plt.title(leg + ' Yaw Position Plot')
            plt.plot(ref_traj_pos[1, :-1])
            plt.plot(env.trajectories_st[1, :-1])

            plt.subplot(312)
            plt.title(leg + ' Yaw Velocity Plot')
            plt.plot(ref_traj_vel[1, :-1])
            plt.plot(env.trajectories_st[5, :-1])

            plt.subplot(313)
            plt.title(leg + ' Yaw Torque Plot')
            plt.plot(env.trajectories_st[9, :-1])
            plt.get_current_fig_manager().window.setGeometry(960, 550, 960, 530)

        if plot_pitch and plot_st:
            plt.figure('Pitch Stance Curves')
            plt.subplot(311)
            plt.title(leg + ' Pitch Position Plot')
            plt.plot(ref_traj_pos[2, :-1])
            plt.plot(env.trajectories_st[2, :-1])

            plt.subplot(312)
            plt.title(leg + ' Pitch Velocity Plot')
            plt.plot(ref_traj_vel[2, :-1])
            plt.plot(env.trajectories_st[6, :-1])

            plt.subplot(313)
            plt.title(leg + ' Pitch Torque Plot')
            plt.plot(env.trajectories_st[10, :-1])
            plt.get_current_fig_manager().window.setGeometry(1920, 570, 960, 520)

        if plot_knee and plot_st:
            plt.figure('Knee Stance Curves')
            plt.subplot(311)
            plt.title(leg + ' Knee Position Plot')
            plt.plot(ref_traj_pos[3, :-1])
            plt.plot(env.trajectories_st[3, :-1])
            plt.subplot(312)
            plt.title(leg + ' Knee Velocity Plot')
            plt.plot(ref_traj_vel[3, :-1])
            plt.plot(env.trajectories_st[7, :-1])
            plt.subplot(313)
            plt.title(leg + ' Knee Torque Plot')
            plt.plot(env.trajectories_st[11, :-1])
            plt.get_current_fig_manager().window.setGeometry(2880, 570, 960, 520)

        if plot_roll and plot_orient:
            plt.figure('Roll Orientation Plots')
            plt.subplot(311)
            plt.title('Roll Phi Plot')
            plt.plot(env.trajectories_orient[0, :-1])
            plt.subplot(312)
            # plt.title('Roll Phi_dot Plot')
            # plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[2, :-1])
            plt.title('Roll Lateral COM diff Plot')
            plt.plot(env.trajectories_orient[8, :-1])
            if env.left_leg_swinging:
                plt.subplot(313)
                plt.title('Left Orient HZD Cont. Torque Component')
                plt.plot(env.trajectories_orient[4, :-1])
            else:
                plt.subplot(313)
                plt.title('Right Orient HZD Cont. Torque Component')
                plt.plot(env.trajectories_orient[6, :-1])
            plt.get_current_fig_manager().window.setGeometry(960, 0, 960, 530)

        if plot_pitch and plot_orient:
            plt.figure('Pitch Orientation Plots')
            plt.subplot(311)
            plt.title('Pitch Theta Plot')
            plt.plot(env.trajectories_orient[1, :-1])
            plt.subplot(312)
            # plt.title('Pitch Theta_dot Plot')
            # plt.plot(env.trajectories_orient[3, :-1])
            plt.title('Longitudinal COM diff Plot')
            plt.plot(env.trajectories_orient[9, :-1])
            if env.left_leg_swinging:
                plt.subplot(313)
                plt.title('Left Orient HZD Cont. Torque Component')
                plt.plot(env.trajectories_orient[5, :-1])
            else:
                plt.subplot(313)
                plt.title('Right Orient HZD Cont. Torque Component')
                plt.plot(env.trajectories_orient[7, :-1])
            plt.get_current_fig_manager().window.setGeometry(2880, 0, 960, 520)

        if plot_pitch and plot_cycles:
            plt.figure('Pitch Cycle Plots')
            plt.subplot(111)
            plt.title('Pitch Cycle Plot')
            plt.plot(env.trajectories_sw[2, :5], env.trajectories_sw[6, :5])
            plt.plot(env.trajectories_sw[2, 4:-2], env.trajectories_sw[6, 4:-2])
            plt.get_current_fig_manager().window.setGeometry(2880, 0, 960, 520)

        if plot_knee and plot_cycles:
            plt.figure('Knee Cycle Plots')
            plt.subplot(111)
            plt.title('Knee Cycle Plot')
            plt.plot(env.trajectories_sw[3, :5], env.trajectories_sw[7, :5])
            plt.plot(env.trajectories_sw[3, 4:-2], env.trajectories_sw[7, 4:-2])
            plt.get_current_fig_manager().window.setGeometry(2880, 520, 960, 520)

        if plot_roll or plot_yaw or plot_pitch or plot_knee:
            plt.show()

    def plot_robot_hzd_velocity_control(self):
        env = self.env
        plt.figure('HZD Foot Placement Robot Velocity Controller Plots')
        plt.subplot(211)
        plt.title('Longitudinal Velocity')
        plt.plot(env.x_v_list)
        plt.plot(env.x_cntrl_list)
        plt.plot(env.x_integ_list)

        plt.subplot(212)
        plt.title('Lateral Velocity')
        plt.plot(env.y_v_list)
        plt.plot(env.y_cntrl_list)
        plt.plot(env.y_integ_list)

        plt.get_current_fig_manager().window.setGeometry(1920, 0, 960, 520)
        plt.show()

    def plot_robot_height(self):
        env = self.env
        plt.figure('Robot Height and reward')
        plt.subplot(111)
        plt.title('Height')
        plt.plot(np.arange(len(env.height_list)) / 250., env.height_list)
        # plt.subplot(212)
        # plt.title('Height reward')
        # plt.plot(env.reward_list[-1])
        plt.get_current_fig_manager().window.setGeometry(1920, 0, 960, 520)
        plt.show()

    def plot_rewards(self):
        env = self.env
        plt.figure('Robot rewards')
        plt.subplot(421)
        plt.title('Input signals U')
        plt.plot(env.reward_list[0])
        plt.subplot(422)
        plt.title('Joints Velocity')
        plt.plot(env.reward_list[1])
        plt.subplot(423)
        plt.title('Joints position')
        plt.plot(env.reward_list[2])
        plt.subplot(424)
        plt.title('Forward Velocity')
        plt.plot(env.reward_list[3])
        plt.subplot(425)
        plt.title('Lateral Velocity')
        plt.plot(env.reward_list[4])
        plt.subplot(426)
        plt.title('Center Of Mass')
        plt.plot(env.reward_list[5])
        plt.subplot(427)
        plt.title('Feet Distance')
        plt.plot(env.reward_list[6])
        plt.subplot(428)
        plt.title('Pelvis Height reward')
        plt.plot(env.reward_list[7])

        plt.get_current_fig_manager().window.setGeometry(1920, 0, 960, 520)
        plt.show()

    def plot_stance_joints(self):
        env = self.env
        import matplotlib.pyplot as plt
        x = np.arange(0., len(env.y_thigh_list) * 5e-4, 5e-4)
        # plt.plot(x, env.knee_joint_list)
        # plt.plot(x, env.qsL_1)
        plt.figure('Thigh, Knee, dThigh, dKnee stance curves')
        plt.subplot(411)
        plt.plot(x, env.y_thigh_list)
        plt.subplot(412)
        plt.plot(x, env.y_knee_list)
        plt.subplot(413)
        plt.plot(x, env.dy_thigh_list)
        plt.subplot(414)
        plt.plot(x, env.dy_knee_list)

        plt.figure('Abduction , dAbduction stance curves')
        plt.subplot(211)
        plt.plot(x, env.y_abduction_list)
        plt.subplot(212)
        plt.plot(x, env.dy_abduction_list)

        plt.show()

    def plot_torso_velocities(self, longitudinal=True, lateral=True, print_to_file=False):
        env = self.env
        if longitudinal:
            x = np.arange(len(env.x_vel_fltr)) / 250.
            plt.figure('Longitudinal Torso Velocity')
            a, = plt.plot(x, env.x_des_fltr, label='Desired Velocity')
            b, = plt.plot(x, env.x_vel_fltr, label='Filtered Velocity')
            # c, = plt.plot(x, env.x_vel, label='Velocity')
            # plt.legend(handles=[a, b, c])
            plt.legend(handles=[a, b])
        if lateral:
            x = np.arange(len(env.y_vel_fltr)) / 250.
            plt.figure('Lateral Torso Velocity')
            # plt.plot(x, env.y_vel)

            plt.plot(x, env.y_des_fltr)
            plt.plot(x, env.y_vel_fltr)
            # plt.plot(x, env.y_vel)
            # plt.plot(x, env.y_vel_2)
        if print_to_file:
            output_file = open("output_spd_file.csv", "w")
            output_file.write("des_x,x,des_y,y\n")
            for i in range(len(env.x_des_fltr)):
                output_file.write(
                    str(env.x_des_fltr[i]) + "," + str(env.x_vel_fltr[i]) + "," + str(env.y_des_fltr[i]) + "," +
                    str(env.y_vel_fltr[i]) + "\n")
            output_file.close()

        if lateral or longitudinal:
            plt.show()

    def plot_torso_controller_outputs(self):
        env = self.env
        x = np.arange(len(env.x_vel)) / 250.
        xsw = np.arange(len(env.delta_sw_hpitch_list)) / 2000.
        plt.figure('Longitudinal Torso Velocity and delta_sw_hpitch')
        plt.plot(x, env.x_vel)
        plt.plot(x, env.x_vel_fltr)
        plt.plot(xsw, env.delta_sw_hpitch_list)

        plt.figure('Longitudinal Torso Velocity and delta_sw_dhpitch')
        plt.plot(x, env.x_vel)
        plt.plot(x, env.x_vel_fltr)
        plt.plot(xsw, env.delta_sw_dhpitch_list)
        plt.show()

    def plot_long_2_SMC_Vars(self):
        env = self.env
        x = np.arange(len(env.x_vel_fltr)) / 250.
        x_2 = np.arange(len(env.long_s_dot_list)) / 2000.
        plt.figure('2-SMC Controller internal states')
        # plt.plot(x, env.x_vel)
        # plt.subplot(411)
        plt.title('Primitive Terms')
        a, = plt.plot(x_2, env.long_s_list, label='s')
        b, = plt.plot(x_2, env.long_e_list, label='e')
        c, = plt.plot(x_2, env.long_e_dot_list, label='e dot')
        d, = plt.plot(x_2, env.long_integral_term_list, label='i')
        plt.legend(handles=[a, b, c, d])
        # plt.subplot(412)
        plt.figure('Weighted terms')
        plt.title('Weighted terms')
        a, = plt.plot(x_2, env.long_s_dot_list, label='s dot')
        b, = plt.plot(x_2, env.long_s_term_list, label='s beta')
        c, = plt.plot(x_2, env.long_e_term_list, label='e kp')
        d, = plt.plot(x_2, env.long_e_dot_term_list, label='e dot kd')
        e, = plt.plot(x_2, env.long_integral_term_ki_list, label='i ki')
        plt.legend(handles=[a, b, c, d, e])
        # plt.subplot(413)
        plt.figure('u_sw')
        plt.title('u_sw')
        a, = plt.plot(x_2, env.u_sw_list, label='u_sw')
        plt.legend(handles=[a])
        # plt.subplot(414)
        plt.figure('des x, vel')
        plt.title('des x, vel')
        a, = plt.plot(x, env.x_des_fltr, label='des x')
        b, = plt.plot(x, env.x_vel_fltr, label='vel fltrd x')
        # c, = plt.plot(x, env.x_vel, label='vel x')
        # plt.legend(handles=[a, b, c])
        plt.legend(handles=[a, b])
        # plt.subplot(414)
        # plt.title('hpitch, dhpitch')
        # a, = plt.plot(env.delta_sw_hpitch_list, label='hpitch')
        # b, = plt.plot(env.delta_sw_dhpitch_list, label='dhpitch')
        # plt.legend(handles=[a, b])

        plt.show()