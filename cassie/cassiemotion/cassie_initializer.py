import numpy as np
import os
from ..cassiemujoco import pd_in_t
from ..cassiemujoco.cassiemujoco_ctypes import cassie_user_in_t

class CassieInitializer:
    def __init__(self, cassie_env, dynamics_randomization=False):
        self.env = cassie_env
        self.initialize(dynamics_randomization)

    def initialize(self, dynamics_randomization):
        env = self.env

        env.sim.set_const()

        env.qpos_init = np.array(env.sim.qpos())
        env.qvel_init = np.zeros_like(env.sim.qvel())



        env.qpos_init = np.array(
            [0.18607161235141106, 0.0200044060772234, 0.8730149386876728, 0.9997991557513793, -0.015756165690627526,
             -0.011928444000251044, 0.003332210271218557, -0.006207757926454563, -0.005777367435468128,
             0.6466728203558499, 0.924111157851909, -0.014399958491725557, 0.03788402945728628, -0.3799684321639365,
             -1.5328839264855525, -0.046214936489505073, 1.8611300744672865, -0.029302760443227834, -1.7196217878462163,
             1.7011374550263716, -1.8256491134133739, 0.020111333294967507, 0.003069480469484468, 0.6147479225788108,
             0.9312548482041944, 0.0017853724948693082, -0.030446616409449633, -0.3630898286794243, -1.491064647870291,
             -0.05119440612044344, 1.844110094554692, -0.04263335685431664, -1.7065783055718189, 1.6881281608474872,
             -1.8129533656938435])

        env.sim.set_qpos(env.qpos_init.tolist())

        env.dynamics_randomization = dynamics_randomization

        # state_est_size = 46
        # clock_size     = 2
        # speed_size     = 1
        state_est_size = 12

        # env.observation_space = np.zeros(state_est_size + clock_size + speed_size)
        env.observation_space = np.zeros(state_est_size)
        env.action_space = np.zeros(43)
        #env.action_space = np.zeros(29)

        dirname = os.path.dirname(__file__)

        # traj_path = os.path.join(dirname, "trajectory", "stepdata.bin")

        env.simrate = 8  # simulate X mujoco steps with same pd target
        # 2 brings simulation from 2000Hz to 1000Hz
        env.time = 0  # number of time steps in current episode
        # env.phase = 0  # portion of the phase the robot is in
        env.counter = 0  # number of phase cycles completed in episode
        env.step_length = 87

        # NOTE: a reference trajectory represents ONE phase cycle
        # env.phaselen = floor(len(env.trajectory) / env.simrate) - 1

        # see include/cassiemujoco.h for meaning of these indices
        env.pos_idx = [7, 8, 9, 14, 20, 21, 22, 23, 28, 34]
        env.vel_idx = [6, 7, 8, 12, 18, 19, 20, 21, 25, 31]
        env.speed = 0
        env.phase_add = 1

        # Record default dynamics parameters
        env.default_damping = env.sim.get_dof_damping()
        env.default_mass = env.sim.get_body_mass()
        env.default_ipos = env.sim.get_body_ipos()


        env.step_time = 0.350  # 350ms
        env.step_const = 1.0 / env.step_time
        env.step_start_time = 0.0
        env.step_force_end_time = 1.0

        env.start_traj_sw_leg = np.zeros((4, 1))
        env.end_traj_sw_leg = np.zeros((4, 1))
        env.start_traj_st_leg = np.zeros((2, 1))
        env.end_traj_st_leg = np.zeros((2, 1))
        env.left_leg_swinging = True

        # includes positions and velocities of the four joints
        env.ref_traj_sw_leg = np.zeros((8,))
        # only includes position of yaw, knee and their velocities
        env.ref_traj_st_leg = np.zeros((4,))

        # swing joints limits                    LR         LY       LP      LK        LF      RR       RY       RP       RK      RF
        env.swing_joints_upper_limit = np.array(
            [0.05, 0.0767, 1.4200, -0.9090212650413219, -1.2494, 0.21743738927775602, 0.1090, 1.4200,-0.9090212650413219, -1.2494])
        env.swing_joints_lower_limit = np.array(
            [-0.21743738927775602, -0.1090, 0.0000, -2.7877338309715727, -2.2794, -0.05, -0.0767, 0.0000,-2.7877338309715727, -2.2794])

        # stance joints limits                      LR       LY      LP        LK       LF      RR      RY       RP       RK        RF
        env.stance_joints_upper_limit = np.array(
            [0.05, 0.0968 , 1.2728 , -0.9090212650413219, -1.3918, 0.21743738927775602, 0.0960 , 1.2728, -0.9090212650413219, -1.3918])
        env.stance_joints_lower_limit = np.array(
            [-0.21743738927775602, -0.0960, 0.0000, -1.5600, -1.8402,-0.05, -0.0968, 0.0000, -1.5600, -1.8402])



        # env.joints_torque_limit = np.array([160, 120, 160, 200, 45])
        env.joints_torque_limit = np.array([300, 300, 300, 400, 200])

        # Absolute limits
        # env.joint_offset = np.array([-0.27, -0.418, -0.899, -2.9, -2.51]).reshape(-1, 1)
        # env.joint_gain = np.array([0.54, 0.836, 2.319, 2.291, 2.056]).reshape(-1, 1)

        env.P_init = np.array([600, 600, 600., 1400., 0])
        env.D_max = np.array([45.0, 45.0, 45.0, 45.0, 25.0])

        env.D = np.array([15.0, 15.0, 15.0, 15., 5.0])

        # Kpx:-, Kdx:-/+, Kpy:-, Kdy:-/+
        env.Kfp = np.array([0.5, 0.5, 0.5, 0.5])
        env.x_sum_1 = 0
        env.x_err_1 = 0
        env.y_sum_1 = 0
        env.y_err_1 = 0
        env.hzd_x_fp_upper_thrsh = 0.8
        env.hzd_x_fp_lower_thrsh = -0.8
        env.hzd_y_fp_upper_thrsh = 0.085
        env.hzd_y_fp_lower_thrsh = -0.085

        # SMO Wider Ranges
        env.Kfp_max = np.array([0.6, 0.60, 0.95, 0.95])
        env.Kfp_min = np.array([0.00, 0.00, 0.00, 0.00])

        env.smox_max = np.array([0.3, 6.000, 8.00, 0.40])
        env.smox_min = np.array([0.00, 0.001, 0.00, 0.00])

        # Kproll:+, Kdroll:+, Kppitch:-, Kdpitch:-
        env.Kt = np.array([0.5, 0.5, -0.5, -0.5, 0.5, 0.5])
        env.Kt_max = np.array([3500.0, 45.0, -3000.0, -25.0, 3500.0, 45.0])

        env.delta_sw_hpitch = 0.
        env.delta_sw_hroll = 0.
        env.u_st_hroll = 0.
        env.u_st_hpitch = 0.
        env.u_st_hyaw = 0.
        env.gamma_sw_foot = 0.

        env.v_x_sum = 0.
        env.v_y_sum = 0.
        env.v_x_e_sum = 0.
        env.v_y_e_sum = 0.
        env.v_x_sums = np.zeros((env.step_length,)).tolist()
        env.v_y_sums = np.zeros((env.step_length,)).tolist()
        env.v_x_e_sums = np.zeros((env.step_length,)).tolist()
        env.v_y_e_sums = np.zeros((env.step_length,)).tolist()

        # env.vx_ref = 0.5
        # env.vy_ref = 0.
        env.v_x_desired = 0.
        env.v_y_desired = 0.
        env.v_x_ls = 0.
        env.v_y_ls = 0.
        env.v_x_avg = 0.
        env.v_y_avg = 0.
        env.v_x_avg_i = 0.
        env.v_y_avg_i = 0.
        env.e_v_x_avg = 0.
        env.e_v_y_avg = 0.
        env.e_v_x_avg_i = 0.
        env.e_v_y_avg_i = 0.

        env.v_x_k = 0.
        env.v_y_k = 0.
        env.v_x_k_1 = 0.
        env.v_y_k_1 = 0.

        env.v_k_counter = 0.


        env.fil_para_x = 0.08
        env.fil_para_y = 0.08
        # env.fil_para_y = 0.015

        env.fil_para_y_2 = 0.9

        env.init_lateral_velocity = 0.0
        env.lateral_velocity_weight = 1.
        env.tg_velocity_x_fil = 0.
        env.sagittal_offset = -0.01

        env.dq_b = np.zeros((3,))
        env.dqx_b_fil = 0.
        env.dqy_b_fil = 0.
        env.dqz_b_fil = 0.

        env.phi_desired = 0.
        env.phi_rate_desired = 0.
        env.theta_desired = 0.
        env.theta_rate_desired = 0.

        # roll
        env.phi = 0.

        # pitch
        env.theta = 0.

        # yaw
        env.psi = 0.

        # env.impact_filter_alpha = 0.015
        env.impact_filter_alpha = 0.6
        env.impact_filter_thrshld_heavy = -80.
        env.impact_filter_thrshld_light = -40.
        env.impact_left_filter_mmry = 0.
        env.impact_right_filter_mmry = 0.

        env.impact_delay_timer_active = False
        env.impact_delay_timer_counter = 0
        env.impact_delay_timer_buffer = False
        env.impact_delay_timer_count = 200

        env.steps_counter = 0

        env.states_normal_up_clip = np.array([
            1.0,
            0.3,
            1.5,
            1.5,
            0.8,
            0.8,
            0.5,  # np.pi,
            0.5,  # np.pi/2,
            0.5,  # np.pi,
            5.0,  # 15.0,
            5.0,  # 20.0,
            5.0  # 15.0
        ])

        env.states_normal_low_clip = np.array([
            -0.5,
            -0.3,
            -1.5,
            -1.5,
            -0.8,
            -0.8,
            -0.5,  # np.pi,
            -0.5,  # np.pi/2,
            -0.5,  # np.pi,
            -5.0,  # 15.0,
            -5.0,  # 20.0,
            -5.0  # 15.0
        ])

        env.states_normal_bias = -env.states_normal_low_clip

        env.states_normal_multp = 1 / (env.states_normal_up_clip - env.states_normal_low_clip)

        env.trigger_swinging = False
        env.countert = 0
        env.first_tick = True

        env.first_tick_ = True

        env.taw = 0.

        env.foot_rest_counter = 0.

        # env.cycle_in = 0.25
        # env.traj_pos = np.concatenate((np.arange(-0.899,1.42,0.001/env.cycle_in), np.arange(1.42,-0.899,-0.001/env.cycle_in)))
        # env.traj_vel = (env.traj_pos - np.concatenate((np.array([-0.899]),env.traj_pos[:-1])))/0.001

        # env.cntt_ = 0
        # env.trajectories = np.zeros((12, env.step_length))
        env.trajectories_sw = np.zeros((12, env.step_length))
        env.trajectories_cnt = 0

        env.trajectories_sw_ref = np.zeros((8, env.step_length))

        #left  roll,
        #      pitch,
        #right roll,
        #      pitch,
        #left  roll_rate,
        #      pitch_rate,
        #right roll_rate,
        #      pitch_rate
        env.trajectories_st = np.zeros((12, env.step_length))
        env.trajectories_st_ref = np.zeros((8, env.step_length))
        env.trajectories_orient = np.zeros((10, env.step_length))

        env.two_legs_impacts_counter = 0
        env.end_of_step_impact_is_ready = False
        env.both_impacts_has_occurred = False
        env.left_impacts_has_occurred = False
        env.right_impacts_has_occurred = False

        env.robot_is_initializing = True
        env.foot_init_pos = -1.87
        # env.foot_init_pos = -1.92
        env.reward_list = np.zeros((8,))
        # whether to start recording the rewards from the start of the episode or after the waiting period
        env.record_reward_from_start_of_episode = False

        env.abduction_com = 1
        env.thigh_compensation = 1
        env.knee_com = 1

        env.st_abduction_comp = 0.
        env.sw_abduction_comp = 0.
        env.st_thigh_comp = 0.
        env.sw_thigh_comp = 0.
        env.st_knee_comp = 0.
        env.sw_knee_comp = 0.

        env.uHip_gravity_2 = 1.2
        env.u_abduction_cp = 40.
        env.u_thigh_cp = -10.
        env.u_knee_cp = 120.

        env.stance_thre_lb = 88.
        env.stance_thre_ub = 135.

        env.s2 = 0.
        env.pitch_des_fil = 0.0
        env.roll_des_fil = 0.0
        env.LL_des_fil = 0.862
        env.lateral_shift = 0.
        env.Kp_lateral_stand = 2.
        env.Kd_lateral_stand = 0.025

        # env.stand_offset = 0.0225
        env.stand_offset = 0.1
        # env.stand_offset = 0
        env.standing_abduction_offset = 0.04

        env.fix_pelvis_translation = True
        env.fixing_height = 0.8606280830619402

        env.override_s_slow_fast = True
        # env.fixing_height = 0.920
        #env.fixing_height = 0.981
        self.inject_gains()
        self.reset_gains()

    def reset(self):
        env = self.env
        # env.phase = random.randint(0, env.phaselen)

        env.u = pd_in_t()
        # env.cassie_state = env.sim.step_pd(env.u)
        env.u_ = cassie_user_in_t()
        env.cassie_state = env.sim.step_w_state_out(env.u_)

        env.time = 0
        env.counter = 0

        qpos = env.qpos_init
        qvel = env.qvel_init

        env.sim.set_const()

        env.sim.set_qpos(qpos)
        # env.sim.set_qvel(qvel)

        env.steps_counter = 0

        env.first_tick = True

        env.foot_rest_counter = 0.

        env.trigger_swinging = False

        # env.trajectories = np.zeros((12, env.step_length))
        env.trajectories_sw = np.zeros((12, env.step_length))
        env.trajectories_sw_ref = np.zeros((8, env.step_length))
        env.trajectories_st = np.zeros((12, env.step_length))
        env.trajectories_st_ref = np.zeros((8, env.step_length))
        env.trajectories_orient = np.zeros((10, env.step_length))
        env.trajectories_cnt = 0

        env.two_legs_impacts_counter = 0
        env.end_of_step_impact_is_ready = False
        env.both_impacts_has_occurred = False
        env.left_impacts_has_occurred = False
        env.right_impacts_has_occurred = False

        env.robot_is_initializing = True

        env.impact_left_filter_mmry = 0.
        env.impact_right_filter_mmry = 0.

        env.ref_traj_st_leg = np.zeros((8,))

        # env.dynamics_randomization = True
        # Randomize dynamics:
        if env.dynamics_randomization:
            damp = env.default_damping
            # weak_factor = 0.5
            # strong_factor = 1.5
            weak_factor = 0.3
            strong_factor = 3.0
            pelvis_damp_range = [[damp[0], damp[0]],
                                 [damp[1], damp[1]],
                                 [damp[2], damp[2]],
                                 [damp[3], damp[3]],
                                 [damp[4], damp[4]],
                                 [damp[5], damp[5]]]  # 0->5

            hip_damp_range = [[damp[6] * weak_factor, damp[6] * strong_factor],
                              [damp[7] * weak_factor, damp[7] * strong_factor],
                              [damp[8] * weak_factor, damp[8] * strong_factor]]  # 6->8 and 19->21

            achilles_damp_range = [[damp[9] * weak_factor, damp[9] * strong_factor],
                                   [damp[10] * weak_factor, damp[10] * strong_factor],
                                   [damp[11] * weak_factor, damp[11] * strong_factor]]  # 9->11 and 22->24

            knee_damp_range = [[damp[12] * weak_factor, damp[12] * strong_factor]]  # 12 and 25
            shin_damp_range = [[damp[13] * weak_factor, damp[13] * strong_factor]]  # 13 and 26
            tarsus_damp_range = [[damp[14], damp[14]]]  # 14 and 27
            heel_damp_range = [[damp[15], damp[15]]]  # 15 and 28
            fcrank_damp_range = [[damp[16] * weak_factor, damp[16] * strong_factor]]  # 16 and 29
            prod_damp_range = [[damp[17], damp[17]]]  # 17 and 30
            foot_damp_range = [[damp[18] * weak_factor, damp[18] * strong_factor]]  # 18 and 31

            side_damp = hip_damp_range + achilles_damp_range + knee_damp_range + shin_damp_range + tarsus_damp_range + heel_damp_range + fcrank_damp_range + prod_damp_range + foot_damp_range
            damp_range = pelvis_damp_range + side_damp + side_damp
            damp_noise = [np.random.uniform(a, b) for a, b in damp_range]

            hi = 1.5
            lo = 0.5
            # hi = 1.0
            # lo = 1.0
            m = env.default_mass
            pelvis_mass_range = [[lo * m[1], hi * m[1]]]  # 1
            hip_mass_range = [[lo * m[2], hi * m[2]],  # 2->4 and 14->16
                              [lo * m[3], hi * m[3]],
                              [lo * m[4], hi * m[4]]]

            achilles_mass_range = [[lo * m[5], hi * m[5]]]  # 5 and 17
            knee_mass_range = [[lo * m[6], hi * m[6]]]  # 6 and 18
            knee_spring_mass_range = [[lo * m[7], hi * m[7]]]  # 7 and 19
            shin_mass_range = [[lo * m[8], hi * m[8]]]  # 8 and 20
            tarsus_mass_range = [[lo * m[9], hi * m[9]]]  # 9 and 21
            heel_spring_mass_range = [[lo * m[10], hi * m[10]]]  # 10 and 22
            fcrank_mass_range = [[lo * m[11], hi * m[11]]]  # 11 and 23
            prod_mass_range = [[lo * m[12], hi * m[12]]]  # 12 and 24
            foot_mass_range = [[lo * m[13], hi * m[13]]]  # 13 and 25

            side_mass = hip_mass_range + achilles_mass_range \
                        + knee_mass_range + knee_spring_mass_range \
                        + shin_mass_range + tarsus_mass_range \
                        + heel_spring_mass_range + fcrank_mass_range \
                        + prod_mass_range + foot_mass_range

            mass_range = [[0, 0]] + pelvis_mass_range + side_mass + side_mass
            mass_noise = [np.random.uniform(a, b) for a, b in mass_range]

            delta_y_min, delta_y_max = env.default_ipos[4] - 0.07, env.default_ipos[4] + 0.07
            delta_z_min, delta_z_max = env.default_ipos[5] - 0.04, env.default_ipos[5] + 0.04
            com_noise = [0, 0, 0] + [np.random.uniform(-0.25, 0.06)] + [np.random.uniform(delta_y_min, delta_y_max)] + [
                np.random.uniform(delta_z_min, delta_z_max)] + list(env.default_ipos[6:])

            env.sim.set_dof_damping(np.clip(damp_noise, 0, None))
            env.sim.set_body_mass(np.clip(mass_noise, 0, None))
            # env.sim.set_body_ipos(com_noise)
            env.sim.set_body_ipos(env.default_ipos)
        else:
            env.sim.set_dof_damping(env.default_damping)
            env.sim.set_body_mass(env.default_mass)
            env.sim.set_body_ipos(env.default_ipos)


        env.cassie_state = env.sim.step_pd(env.u)
        # env.cassie_state, env.u_ = env.sim.step_pd_(env.u)
        # if np.random.rand() > 0.4:
        #     env.v_x_desired = np.random.uniform(-0.5, 1.0)
        #     env.v_y_desired = 0.
        # else:
        #     env.v_x_desired = 0.
        #     env.v_y_desired = np.random.uniform(-0.3, 0.3)

        env.v_x_desired = 0.
        env.v_y_desired = 0.
        env.speed_is_initialized = False
        # self.init_desired_spd()
        # env.v_x_desired = np.random.uniform(-0.5, 1.0)
        # env.v_x_desired = np.random.uniform(0., 0.8)
        # env.v_x_desired = 0.
        # print(env.v_x_desired)

        # print("Robot state is reset")
        #if the robot is moving to the left, the first step is the left one
        # env.left_leg_swinging = env.v_y_desired > 0

        env.start_traj_sw_leg = np.zeros((4, 1))
        env.end_traj_sw_leg = np.zeros((4, 1))
        env.start_traj_st_leg = np.zeros((2, 1))
        env.end_traj_st_leg = np.zeros((2, 1))
        env.left_leg_swinging = True

        env.ref_traj_sw_leg = np.zeros((8,))
        env.ref_traj_st_leg = np.zeros((4,))

        # env.D = np.array([20.0, 15.0, 25.0, 12., 5.0])
        env.D = np.array([15.0, 15.0, 15.0, 15., 5.0])
        env.Kfp = np.array([-0.5, -0.5, -0.5, -0.5, -0.5, -0.5])
        env.x_sum_1 = 0
        env.x_err_1 = 0
        env.y_sum_1 = 0
        env.y_err_1 = 0
        env.Kt = np.array([0.5, 0.1, -0.5, -0.1, 0.5, 0.1])

        env.v_x_ls = 0.
        env.v_y_ls = 0.
        env.v_x_avg = 0.
        env.v_y_avg = 0.
        env.v_x_avg_i = 0.
        env.v_y_avg_i = 0.
        env.e_v_x_avg = 0.
        env.e_v_y_avg = 0.
        env.e_v_x_avg_i = 0.
        env.e_v_y_avg_i = 0.

        env.v_x_k = 0.
        env.v_y_k = 0.
        env.v_x_k_1 = 0.
        env.v_y_k_1 = 0.

        env.dq_b = np.zeros((3,))
        env.dqx_b_fil = 0.
        env.dqy_b_fil = 0.
        env.dqz_b_fil = 0.

        env.dqy_b_fil_2 = 0.
        env.dqy_b_fil_error = 0.

        env.tg_velocity_x_fil = 0.
        env.tg_velocity_x_fil_prev = 0.
        env.tg_velocity_x_fil_dot_prev = 0.
        env.tg_velocity_x_fil_dot_normalize = 1.0
        env.tg_velocity_x_is_transient = False
        env.lateral_move_fil = 0.
        env.v_final_avgy = 0.
        env.dqy_b_start = 0.

        env.v_x_sum = 0.
        env.v_y_sum = 0.
        env.v_x_e_sum = 0.
        env.v_y_e_sum = 0.
        env.v_x_sums = np.zeros((env.step_length,)).tolist()
        env.v_y_sums = np.zeros((env.step_length,)).tolist()
        env.v_x_e_sums = np.zeros((env.step_length,)).tolist()
        env.v_y_e_sums = np.zeros((env.step_length,)).tolist()
        env.reward_list = np.zeros((8,))

        # print("reset")
        env.x_v_list = []
        env.x_integ_list = []
        env.x_cntrl_list = []
        env.y_v_list = []
        env.y_integ_list = []
        env.y_cntrl_list = []

        env.height_list = []

        env.prev_counter = 0
        env.step_start_time = 0.0
        env.s = 0.
        env.s_index = 0
        env.s_prev = 0.
        env.s_unsat = 0.
        env.s_unsat_prev = 0.
        env.swap_legs = False
        env.trajectory_utils.calc_FK()

        env.st_abduction_comp = 0.
        env.sw_abduction_comp = 0.
        env.st_thigh_comp = 0.
        env.sw_thigh_comp = 0.
        env.st_knee_comp = 0.
        env.sw_knee_comp = 0.

        env.s_fast = 0.
        env.ds_fast = 0.
        env.s_slow = 0.
        env.ds_slow = 0.

        env.P_feedback_toe_fil = 0.

        env.knee_joint_list = []
        env.qsL_1 = []

        env.y_thigh_list = []
        env.y_knee_list = []
        env.y_abduction_list = []
        env.dy_thigh_list = []
        env.dy_knee_list = []
        env.dy_abduction_list = []

        env.s2 = 0.
        env.t2 = 0.
        env.pitch_des_fil = 0.0
        env.roll_des_fil = 0.0
        env.LL_des_fil = 0.862
        env.lateral_shift = 0.

        env.t1 = 0.
        env.s1 = 0.
        env.task_next = 2
        env.task = 2
        env.task_prev = 2

        env.shift_time = 0.3
        env.shift_distance = 0.317
        # env.shift_distance = 0.0
        env.time_to_go_walking = 0.31
        env.standing_switch_time = env.time_to_go_walking - env.shift_time

        env.swing_grf = 0.
        env.stance_grf = 0.

        env.x_vel = []
        env.x_vel_fltr = []
        env.x_des_fltr = []
        env.y_vel = []
        env.y_vel_2 = []
        env.y_vel_fltr = []
        env.y_des_fltr = []
        env.long_reward_lst = []

        #-------------------2-SMO params-----------
        env.integrator_long_u_prev = 0.
        env.integrator_long_y_prev = 0.
        env.long_s = 0.
        env.long_s_dot = 0.

        env.integrator_long_y_prev_2 = 0.
        env.integrator_long_u_prev_2 = 0.

        env.integrator_lat_y_prev_2 = 0.
        env.integrator_lat_u_prev_2 = 0.

        env.Kix = 0.
        # 0.6
        # env.long_beta =  1.5
        # env.long_omega = 0.80
        # env.long_lambda = 4.22
        # env.long_Ks = 2.5

        # 0.0
        env.long_beta =  1.5
        env.long_omega = 0.1
        env.long_lambda = 4.5
        env.long_Ks = 0.2
        env.smo = np.array([1.1, 0.9, 4.5, 2.5])

        env.long_list = []
        env.delta_sw_hpitch_list = []
        env.delta_sw_dhpitch_list = []
        env.dont_release = True

        self.reset_gains()

        env.update_prev_speed = False

        # for 2-SMC long debugging and observation
        env.long_s_list = []
        env.long_e_list = []
        env.long_e_dot_list = []
        env.long_integral_term_list = []
        env.long_s_dot_list = []
        env.long_s_term_list = []
        env.long_e_term_list = []
        env.long_e_dot_term_list = []
        env.long_integral_term_ki_list = []
        env.u_sw_list = []

        env.delta_sw_hpitch_list = []
        env.delta_sw_dhpitch_list = []
        env.vis_counter = 0
        # env.sim.randomize_terrain()

        # from scipy import signal
        # env.b_x, env.a_x = signal.butter(3, 33, fs=2000.)
        # zi = signal.lfilter_zi(env.b_x, env.a_x)
        # env.z_x = zi * 0

        env.desired_long_times_lst = [3.0, 8., 12., 17., 22., 27., 32., 37., 42.]
        env.desired_long_speeds_lst = [-0.1, -0.3, 0.0, 0.3, 0.6, 0.8, 0.5, 0.2, 0.]
        env.termination_time = 47.

        env.termination_time_raw = env.termination_time * 250
        env.desired_long_times_raw_lst = (np.array(env.desired_long_times_lst) * 250).tolist()



        return env.control_engine.get_full_state()

    def reset_gains(self):
        env = self.env
        env.swing_joints_offset = np.copy(env.swing_joints_lower_limit)
        env.swing_joints_offset[[1, 5]] = env.swing_joints_upper_limit[[1, 5]]
        env.swing_joints_gain = np.copy(env.swing_joints_upper_limit - env.swing_joints_lower_limit)
        env.swing_joints_gain[[1, 5]] *= -1

        env.stance_joints_offset = np.copy(env.stance_joints_lower_limit)
        env.stance_joints_offset[[1, 5]] = env.stance_joints_upper_limit[[1, 5]]
        env.stance_joints_gain = np.copy(env.stance_joints_upper_limit - env.stance_joints_lower_limit)
        env.stance_joints_gain[[1, 5]] *= -1

        env.Kfp_gain = env.Kfp_max - env.Kfp_min
        env.Kfp_offset = env.Kfp_min
        env.smox_gain = env.smox_max - env.smox_min
        env.smox_offset = env.smox_min

    def reset_w_params(self, hyperparams):
        env = self.env
        if hyperparams[0]["P_init"]:
            env.P_init = hyperparams[1][:5]
        if hyperparams[0]["D_max"]:
            env.D_max = hyperparams[1][5:10]
        if hyperparams[0]["Kfp"]:
            env.Kfp_max = hyperparams[1][10:14]
            env.Kfp_min = hyperparams[1][14:18]
        if hyperparams[0]["Kt_max"]:
            env.Kt_max = hyperparams[1][18:22]
        if hyperparams[0]["smox"]:
            env.smox_max = hyperparams[1][22:26]
            env.smox_min = hyperparams[1][26:30]
        if hyperparams[0]["swing_joints"]:
            env.swing_joints_max = hyperparams[1][30:40]
            env.swing_joints_min = hyperparams[1][40:50]
        if hyperparams[0]["stance_joints"]:
            env.stance_joints_max = hyperparams[1][50:60]
            env.stance_joints_min = hyperparams[1][60:70]
        if hyperparams[0]["fil_para_x"]:
            env.fil_para_x = hyperparams[1][70]
        if hyperparams[0]["fil_para_y"]:
            env.fil_para_y = hyperparams[1][71]
        return self.reset()

    def inject_gains(self):
        env = self.env
        # env.P_init[:4] = np.array([831.9210638785785, 2244.8575410555877, 571.8504673866058, 465.1914363035248])
        # env.D_max[:4] = np.array([52.662572587271356, 19.79423609474966, 55.515057322486406, 58.499842013715245])

        # env.Kt_max = np.array([3984.4017612049524, 18.576780413087384, -2586.3051870073245, -58.96870583915912])
        # print("injecting the gains")

        env.Kfp_max = np.array([1.0308661733726647, 0.3327626517038236, 1.1399298214025297, 0.3545236567489039])
        env.Kfp_min = np.array([0.23839290845164696, 0.10244900122810009, 0.0, 0.0])

        env.smox_max = np.array([0., 0.7563447763132847, 2.3534470389708124, 0.17695205508989287])
        env.smox_min = np.array([0., 0.002805867997130778, 1.9888454396175936, 0.02739938067847355])

        # env.fil_para_x = 0.06470452683733344
        env.fil_para_x = 0.080


        # env.swing_joints_upper_limit = np.array(
        #     [0.10385005066958909, 0.0767, 1.4200, -0.9090212650413219, -1.2494, 0.21743738927775602, 0.1090, 1.4200,
        #      -0.9090212650413219, -1.2494])
        # env.swing_joints_lower_limit = np.array(
        #     [-0.21743738927775602, -0.1090, 0.0000, -2.7877338309715727, -2.2794, -0.10385005066958909, -0.0767, 0.0000,
        #      -2.7877338309715727, -2.2794])

        # {
        #     "Kfp_px_max": 1.0308661733726647,
        #     "Kfp_dx_max": 0.3327626517038236,
        #     "Kfp_px_min": 0.23839290845164696,
        #     "Kfp_dx_min": 0.10244900122810009,
        #     "Kfp_ix_max": 0.7563447763132847,
        #     "smox_max_lmda": 2.3534470389708124,
        #     "smox_max_ks": 0.17695205508989287,
        #     "Kfp_ix_min": 0.002805867997130778,
        #     "smox_min_lmda": 1.9888454396175936,
        #     "smox_min_ks": 0.02739938067847355,
        #     "fil_para_x": 0.06470452683733344
        # }
