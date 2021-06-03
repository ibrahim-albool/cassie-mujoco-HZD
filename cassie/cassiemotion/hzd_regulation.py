import numpy as np


class CassieHZD:
    def __init__(self, cassie_env):
        self.env = cassie_env

    def periodic_process(self):
        env = self.env
        Kpx, Kdx, Kpy, Kdy = env.Kfp
        Kproll, Kdroll, Kppitch, Kdpitch = env.Kt

        # Kpx, Kdx = 0,0#-0.9, -0.5
        # print("kpx,kdx: " + str(Kpx) + ", " + str(Kdx))

        env.delta_sw_hpitch = Kpx * (env.v_x_k - env.v_x_desired) + Kdx * (env.v_x_k - env.v_x_k_1)
        # env.delta_sw_hpitch_d = Kdx * (env.v_x_k - env.v_x_k_1)

        # print("v_x_k, v_x_desired, taw: " + str([env.v_x_k, env.v_x_desired,env.taw])) print("kpx,kdx,
        # delta_sw_hpitch_p,delta_sw_hpitch_d: " + str(Kpx) + ", " + str(Kdx) + ", " + str(env.delta_sw_hpitch_p) +
        # ", " + str(env.delta_sw_hpitch_d))

        env.delta_sw_hroll = Kpy * (env.v_y_k - env.v_y_desired) + Kdy * (env.v_y_k - env.v_y_k_1)
        # env.delta_sw_hroll_d = Kdy * (env.v_y_k - env.v_y_k_1)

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

        ft_pos = np.zeros((6,))
        env.sim.foot_pos(ft_pos)
        s = (ft_pos[:2] + ft_pos[3:5]) / 2
        r = qpos[:2] - s
        r_x = r[0] * np.cos(env.psi) - r[1] * np.sin(env.psi)
        r_y = r[0] * np.sin(env.psi) + r[1] * np.cos(env.psi)
        env.r_x = r_x
        env.r_y = r_y

        # env.u_st_hroll *= 1.0
        # env.u_st_hpitch *= 1.

        # env.u_st_hroll += r_y * Kproll*0.5
        # env.u_st_hpitch += r_x * Kppitch*-1.
        env.u_st_hroll += r_y * Kr_y
        env.u_st_hpitch += r_x * Kr_x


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
        env.gamma_sw_foot = 200. * foot_theta
