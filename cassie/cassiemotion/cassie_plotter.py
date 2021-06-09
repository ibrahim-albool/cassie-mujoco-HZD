import numpy as np
import matplotlib.pyplot as plt


class CassieStatePlotter:

    def __init__(self, cassie_env):
        self.env = cassie_env

    def capture_sample_for_plotting(self, include_stance=False, include_swing=False, include_orientation=False):
        env = self.env
        if env.robot_is_initializing:
            return None
        env.height_list.append(env.sim.qpos()[2])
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
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_pos[0, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[0, :-2])

            plt.subplot(312)
            plt.title(leg + ' Roll Velocity Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_vel[0, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[4, :-2])

            plt.subplot(313)
            plt.title(leg + ' Roll Torque Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[8, :-2])
            plt.get_current_fig_manager().window.setGeometry(0, 0, 960, 530)

        if plot_yaw and plot_sw:
            plt.figure('Yaw Swing Curves')
            plt.subplot(311)
            plt.title(leg + ' Yaw Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_pos[1, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[1, :-2])

            plt.subplot(312)
            plt.title(leg + ' Yaw Velocity Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_vel[1, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[5, :-2])

            plt.subplot(313)
            plt.title(leg + ' Yaw Torque Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[9, :-2])
            plt.get_current_fig_manager().window.setGeometry(960, 0, 960, 530)

        if plot_pitch and plot_sw:
            plt.figure('Pitch Swing Curves')
            plt.subplot(311)
            plt.title(leg + ' Pitch Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_pos[2, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[2, :-2])

            plt.subplot(312)
            plt.title(leg + ' Pitch Velocity Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_vel[2, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[6, :-2])

            plt.subplot(313)
            plt.title(leg + ' Pitch Torque Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[10, :-2])
            plt.get_current_fig_manager().window.setGeometry(1920, 0, 960, 520)

        if plot_knee and plot_sw:
            plt.figure('Knee Swing Curves')
            plt.subplot(311)
            plt.title(leg + ' Knee Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_pos[3, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[3, :-2])
            plt.subplot(312)
            plt.title(leg + ' Knee Velocity Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_vel[3, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[7, :-2])
            plt.subplot(313)
            plt.title(leg + ' Knee Torque Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_sw[11, :-2])
            plt.get_current_fig_manager().window.setGeometry(2880, 0, 960, 520)

        ref_traj_pos = env.trajectories_st_ref[:4]
        ref_traj_vel = env.trajectories_st_ref[4:]
        leg = 'Right'
        if not env.left_leg_swinging:
            leg = 'Left'

        if plot_roll and plot_st:
            plt.figure('Roll Stance Curves')
            plt.subplot(311)
            plt.title(leg + ' Roll Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_pos[0, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[0, :-2])

            plt.subplot(312)
            plt.title(leg + ' Roll Velocity Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_vel[0, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[4, :-2])

            plt.subplot(313)
            plt.title(leg + ' Roll Torque Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[8, :-2])
            plt.get_current_fig_manager().window.setGeometry(0, 550, 960, 530)

        if plot_yaw and plot_st:
            plt.figure('Yaw Stance Curves')
            plt.subplot(311)
            plt.title(leg + ' Yaw Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_pos[1, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[1, :-2])

            plt.subplot(312)
            plt.title(leg + ' Yaw Velocity Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_vel[1, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[5, :-2])

            plt.subplot(313)
            plt.title(leg + ' Yaw Torque Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[9, :-2])
            plt.get_current_fig_manager().window.setGeometry(960, 550, 960, 530)

        if plot_pitch and plot_st:
            plt.figure('Pitch Stance Curves')
            plt.subplot(311)
            plt.title(leg + ' Pitch Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_pos[2, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[2, :-2])

            plt.subplot(312)
            plt.title(leg + ' Pitch Velocity Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_vel[2, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[6, :-2])

            plt.subplot(313)
            plt.title(leg + ' Pitch Torque Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[10, :-2])
            plt.get_current_fig_manager().window.setGeometry(1920, 570, 960, 520)

        if plot_knee and plot_st:
            plt.figure('Knee Stance Curves')
            plt.subplot(311)
            plt.title(leg + ' Knee Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_pos[3, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[3, :-2])
            plt.subplot(312)
            plt.title(leg + ' Knee Velocity Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), ref_traj_vel[3, :-2])
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[7, :-2])
            plt.subplot(313)
            plt.title(leg + ' Knee Torque Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_st[11, :-2])
            plt.get_current_fig_manager().window.setGeometry(2880, 570, 960, 520)

        if plot_roll and plot_orient:
            plt.figure('Roll Orientation Plots')
            plt.subplot(311)
            plt.title('Roll Phi Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[0, :-2])
            plt.subplot(312)
            # plt.title('Roll Phi_dot Plot')
            # plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[2, :-2])
            plt.title('Roll Lateral COM diff Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[8, :-2])
            if not env.left_leg_swinging:
                plt.subplot(313)
                plt.title('Left Orient HZD Cont. Torque Component')
                plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[4, :-2])
            else:
                plt.subplot(313)
                plt.title('Right Orient HZD Cont. Torque Component')
                plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[6, :-2])
            plt.get_current_fig_manager().window.setGeometry(960, 0, 960, 530)

        if plot_pitch and plot_orient:
            plt.figure('Pitch Orientation Plots')
            plt.subplot(311)
            plt.title('Pitch Theta Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[1, :-2])
            plt.subplot(312)
            # plt.title('Pitch Theta_dot Plot')
            # plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[3, :-2])
            plt.title('Longitudinal COM diff Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[9, :-2])
            if not env.left_leg_swinging:
                plt.subplot(313)
                plt.title('Left Orient HZD Cont. Torque Component')
                plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[5, :-2])
            else:
                plt.subplot(313)
                plt.title('Right Orient HZD Cont. Torque Component')
                plt.plot(np.arange(ref_traj_pos.shape[1] - 2), env.trajectories_orient[7, :-2])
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
        plt.subplot(211)
        plt.title('Height')
        plt.plot(env.height_list)
        plt.subplot(212)
        plt.title('Height reward')
        plt.plot(env.reward_list[-1])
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