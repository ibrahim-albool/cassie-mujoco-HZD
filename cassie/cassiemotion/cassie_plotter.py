import numpy as np
import matplotlib.pyplot as plt


class CassieStatePlotter:

    def __init__(self, cassie_env):
        self.env = cassie_env

    def plot_trajectories(self, plot_roll=False, plot_yaw=False, plot_pitch=True, plot_knee=True):
        env = self.env
        ref_traj_pos = env.ref_traj_sw_leg_raw[:4]
        ref_traj_vel = env.ref_traj_sw_leg_raw[4:]
        leg = 'Right'
        if env.left_leg_swinging:
            leg = 'Left'

        if plot_roll:
            plt.figure(1)
            plt.subplot(311)
            plt.title(leg + ' Roll Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1]), ref_traj_pos[0])
            plt.plot(np.arange(env.counter), env.trajectories[0, :env.counter])

            plt.subplot(312)
            plt.title(leg + ' Roll Velocity Plot')
            plt.plot(np.arange(ref_traj_vel.shape[1]), ref_traj_vel[0])
            plt.plot(np.arange(env.counter), env.trajectories[4, :env.counter])

            plt.subplot(313)
            plt.title(leg + ' Roll Torque Plot')
            plt.plot(np.arange(env.counter), env.trajectories[8, :env.counter])

        if plot_yaw:
            plt.figure(2)
            plt.subplot(311)
            plt.title(leg + ' Yaw Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1]), ref_traj_pos[0])
            plt.plot(np.arange(env.counter), env.trajectories[1, :env.counter])

            plt.subplot(312)
            plt.title(leg + ' Yaw Velocity Plot')
            plt.plot(np.arange(ref_traj_vel.shape[1]), ref_traj_vel[0])
            plt.plot(np.arange(env.counter), env.trajectories[5, :env.counter])

            plt.subplot(313)
            plt.title(leg + ' Yaw Torque Plot')
            plt.plot(np.arange(env.counter), env.trajectories[9, :env.counter])

        if plot_pitch:
            plt.figure(3)
            plt.subplot(311)
            plt.title(leg + ' Pitch Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1]), ref_traj_pos[2])
            # plt.plot(np.arange(ref_traj_pos.shape[1]), env.trajectories[2])
            plt.plot(np.arange(env.counter), env.trajectories[2, :env.counter])

            plt.subplot(312)
            plt.title(leg + ' Pitch Velocity Plot')
            plt.plot(np.arange(ref_traj_vel.shape[1]), ref_traj_vel[2])
            # plt.plot(np.arange(ref_traj_pos.shape[1]), env.trajectories[6])
            plt.plot(np.arange(env.counter), env.trajectories[6, :env.counter])

            plt.subplot(313)
            plt.title(leg + ' Pitch Torque Plot')
            plt.plot(np.arange(env.counter), env.trajectories[10, :env.counter])

        if plot_knee:
            plt.figure(4)
            plt.subplot(311)
            plt.title(leg + ' Knee Position Plot')
            plt.plot(np.arange(ref_traj_pos.shape[1]), ref_traj_pos[3])
            # plt.plot(np.arange(ref_traj_pos.shape[1]), env.trajectories[3])
            plt.plot(np.arange(env.counter), env.trajectories[3, :env.counter])
            plt.subplot(312)
            plt.title(leg + ' Knee Velocity Plot')
            plt.plot(np.arange(ref_traj_vel.shape[1]), ref_traj_vel[3])
            # plt.plot(np.arange(ref_traj_pos.shape[1]), env.trajectories[7])
            plt.plot(np.arange(env.counter), env.trajectories[7, :env.counter])
            plt.subplot(313)
            plt.title(leg + ' Knee Torque Plot')
            plt.plot(np.arange(env.counter), env.trajectories[11, :env.counter])

        if plot_roll or plot_yaw or plot_pitch or plot_knee:
            plt.show()

        # fig, axs = plt.subplots(2, fig_kw=plt.figure(200))
        # fig.suptitle('Pitch Plot')
        # plt.figure(200)
        # axs[0].plot(np.arange(ref_traj_pos.shape[1]), ref_traj_pos[2])
        # axs[0].plot(np.arange(ref_traj_pos.shape[1]), env.trajectories[2])
        # axs[1].plot(np.arange(ref_traj_vel.shape[1]), ref_traj_vel[2])
        # axs[1].plot(np.arange(ref_traj_pos.shape[1]), env.trajectories[6])
        #
        # plt.show()
        #
        # fig, axs = plt.subplots(2, fig_kw=plt.figure(300))
        # fig.suptitle('Knee Plot')
        # axs[0].plot(np.arange(ref_traj_pos.shape[1]), ref_traj_pos[3])
        # axs[0].plot(np.arange(ref_traj_pos.shape[1]), env.trajectories[3])
        # axs[1].plot(np.arange(ref_traj_vel.shape[1]), ref_traj_vel[3])
        # axs[1].plot(np.arange(ref_traj_pos.shape[1]), env.trajectories[7])
        # # plt.figure(2)
        # plt.show()
