import numpy as np
import matplotlib.pyplot as plt


class CassieStatePlotter:

    def __init__(self, cassie_env):
        self.env = cassie_env

    def capture_sample_for_plotting(self, include_stance=False, include_swing=False):
        env = self.env
        if not env.both_impacts_has_occurred:
            return None
        # torques = np.array([env.cassie_state.leftLeg.hipRollDrive.torque,
        #                     env.cassie_state.leftLeg.hipYawDrive.torque,
        #                     env.cassie_state.leftLeg.hipPitchDrive.torque,
        #                     env.cassie_state.leftLeg.kneeDrive.torque,
        #                     env.cassie_state.leftLeg.footDrive.torque,
        #                     env.cassie_state.rightLeg.hipRollDrive.torque,
        #                     env.cassie_state.rightLeg.hipYawDrive.torque,
        #                     env.cassie_state.rightLeg.hipPitchDrive.torque,
        #                     env.cassie_state.rightLeg.kneeDrive.torque,
        #                     env.cassie_state.rightLeg.footDrive.torque]).reshape(-1, 1)

        # torques = np.zeros((10)).reshape(-1, 1)
        # position
        # velocity
        # torque
        # driveTemperature
        # dcLinkVoltage
        # torqueLimit

        # hipRollDrive
        # hipYawDrive
        # hipPitchDrive
        # kneeDrive
        # footDrive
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
                env.trajectories_sw[0:4, env.trajectories_sw_cnt:env.trajectories_sw_cnt + 1] = qpos[:4]
                env.trajectories_sw[4:8, env.trajectories_sw_cnt:env.trajectories_sw_cnt + 1] = qvel[:4]
                env.trajectories_sw[8:12, env.trajectories_sw_cnt:env.trajectories_sw_cnt + 1] = torques[:4]
            else:
                env.trajectories_sw[0:4, env.trajectories_sw_cnt:env.trajectories_sw_cnt + 1] = qpos[5:-1]
                env.trajectories_sw[4:8, env.trajectories_sw_cnt:env.trajectories_sw_cnt + 1] = qvel[5:-1]
                env.trajectories_sw[8:12, env.trajectories_sw_cnt:env.trajectories_sw_cnt + 1] = torques[5:-1]
                env.trajectories_sw_ref[:, env.trajectories_sw_cnt:env.trajectories_sw_cnt + 1] = env.ref_traj_sw_leg_raw[:,
                                                                                              env.counter:env.counter + 1]
            # print(qpos[5])
            env.trajectories_sw_cnt += 1
            if env.trajectories_sw_cnt >= env.trajectories_sw.shape[1]:
                env.trajectories_sw_cnt = 0
        if not env.trigger_swinging and include_stance:
            env.trajectories_st[0, env.trajectories_st_cnt:env.trajectories_st_cnt + 1] = env.phi
            env.trajectories_st[1, env.trajectories_st_cnt:env.trajectories_st_cnt + 1] = env.theta
            env.trajectories_st[2, env.trajectories_st_cnt:env.trajectories_st_cnt + 1] = env.sim.qvel()[3]
            env.trajectories_st[3, env.trajectories_st_cnt:env.trajectories_st_cnt + 1] = env.sim.qvel()[4]
            env.trajectories_st[4:8, env.trajectories_st_cnt:env.trajectories_st_cnt + 1] = torques[[0, 2, 5, 7]]
            env.trajectories_st_cnt += 1
            if env.trajectories_st_cnt >= env.trajectories_st.shape[1]:
                env.trajectories_st_cnt = 0

    def plot_swing_trajectories(self, plot_roll=False, plot_yaw=False, plot_pitch=True, plot_knee=True):
        env = self.env
        ref_traj_pos = env.trajectories_sw_ref[:4]
        ref_traj_vel = env.trajectories_sw_ref[4:]
        leg = 'Right'
        if env.left_leg_swinging:
            leg = 'Left'

        if plot_roll:
            plt.figure(1)
            plt.subplot(311)
            plt.title(leg + ' Roll Position Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), ref_traj_pos[0, :env.trajectories_sw_cnt])
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[0, :env.trajectories_sw_cnt])

            plt.subplot(312)
            plt.title(leg + ' Roll Velocity Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), ref_traj_vel[0, :env.trajectories_sw_cnt])
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[4, :env.trajectories_sw_cnt])

            plt.subplot(313)
            plt.title(leg + ' Roll Torque Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[8, :env.trajectories_sw_cnt])

        if plot_yaw:
            plt.figure(2)
            plt.subplot(311)
            plt.title(leg + ' Yaw Position Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), ref_traj_pos[0, :env.trajectories_sw_cnt])
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[1, :env.trajectories_sw_cnt])

            plt.subplot(312)
            plt.title(leg + ' Yaw Velocity Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), ref_traj_vel[0, :env.trajectories_sw_cnt])
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[5, :env.trajectories_sw_cnt])

            plt.subplot(313)
            plt.title(leg + ' Yaw Torque Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[9, :env.trajectories_sw_cnt])

        if plot_pitch:
            plt.figure(3)
            plt.subplot(311)
            plt.title(leg + ' Pitch Position Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), ref_traj_pos[2, :env.trajectories_sw_cnt])
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[2, :env.trajectories_sw_cnt])

            plt.subplot(312)
            plt.title(leg + ' Pitch Velocity Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), ref_traj_vel[2, :env.trajectories_sw_cnt])
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[6, :env.trajectories_sw_cnt])

            plt.subplot(313)
            plt.title(leg + ' Pitch Torque Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[10, :env.trajectories_sw_cnt])

        if plot_knee:
            plt.figure(4)
            plt.subplot(311)
            plt.title(leg + ' Knee Position Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), ref_traj_pos[3, :env.trajectories_sw_cnt])
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[3, :env.trajectories_sw_cnt])
            plt.subplot(312)
            plt.title(leg + ' Knee Velocity Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), ref_traj_vel[3, :env.trajectories_sw_cnt])
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[7, :env.trajectories_sw_cnt])
            plt.subplot(313)
            plt.title(leg + ' Knee Torque Plot')
            plt.plot(np.arange(env.trajectories_sw_cnt), env.trajectories_sw[11, :env.trajectories_sw_cnt])

        if plot_roll or plot_yaw or plot_pitch or plot_knee:
            plt.show()

    def plot_stance_trajectories(self, plot_roll=False, plot_pitch=False):
        env = self.env
        if plot_roll:
            plt.figure(1)
            plt.subplot(311)
            plt.title('Roll Phi Plot')
            plt.plot(np.arange(env.trajectories_st_cnt), env.trajectories_st[0, :env.trajectories_st_cnt])
            plt.subplot(312)
            plt.title('Roll Phi_dot Plot')
            plt.plot(np.arange(env.trajectories_st_cnt), env.trajectories_st[2, :env.trajectories_st_cnt])
            if not env.left_leg_swinging:
                plt.subplot(313)
                plt.title('Roll Left Leg Torque Plot')
                plt.plot(np.arange(env.trajectories_st_cnt), env.trajectories_st[4, :env.trajectories_st_cnt])
            else:
                plt.subplot(313)
                plt.title('Roll Right Leg Torque Plot')
                plt.plot(np.arange(env.trajectories_st_cnt), env.trajectories_st[6, :env.trajectories_st_cnt])

        if plot_pitch:
            plt.figure(2)
            plt.subplot(311)
            plt.title('Pitch Theta Plot')
            plt.plot(np.arange(env.trajectories_st_cnt), env.trajectories_st[1, :env.trajectories_st_cnt])
            plt.subplot(312)
            plt.title('Pitch Theta_dot Plot')
            plt.plot(np.arange(env.trajectories_st_cnt), env.trajectories_st[3, :env.trajectories_st_cnt])
            if not env.left_leg_swinging:
                plt.subplot(313)
                plt.title('Pitch Left Leg Torque Plot')
                plt.plot(np.arange(env.trajectories_st_cnt), env.trajectories_st[5, :env.trajectories_st_cnt])
            else:
                plt.subplot(313)
                plt.title('Pitch Right Leg Torque Plot')
                plt.plot(np.arange(env.trajectories_st_cnt), env.trajectories_st[7, :env.trajectories_st_cnt])

        if plot_roll or plot_pitch:
            plt.show()
