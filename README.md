# Robust Walking for the Cassie Robot

This project makes the two-legged robot Cassie walk at a commanded speed and recover from pushes, in simulation. It combines three ideas. A small neural network is trained with reinforcement learning. Hybrid zero dynamics gives the network a walking pattern to shape. A sliding mode controller decides how far each forward step lands, which helps the robot stay up when it is pushed.

<p align="center">
  <img src="media/cassie_walking.gif" alt="Cassie walking backward at 0.3 m/s, forward at 0.3 m/s and forward at 0.8 m/s" width="804">
</p>

[Watch the full video](https://www.youtube.com/watch?v=jpBJWOF3kiI) &nbsp;|&nbsp; [More projects](https://ibrahim-albool.github.io)

## Results

**Speed tracking.** One policy follows speed commands from 0.3 m/s backward to 0.8 m/s forward in a single 47-second run.

<p align="center">
  <img src="media/speed_tracking.png" alt="Commanded and measured forward speed over 47 seconds" width="700">
</p>

**Push recovery.** A force of 40 N hits the torso for 150 ms. It was tested in four cases. The robot is pushed backward while stepping in place and while walking at 0.8 m/s. It is pushed forward while stepping in place and while walking at 0.5 m/s. It stays up every time and settles back to its speed within about five seconds.

<p align="center">
  <img src="media/cassie_push_recovery.gif" alt="Cassie recovering from a backward push and a forward push" width="786">
</p>

| Pushed backward at 12.4 s | Pushed forward at 12.4 s |
|:---:|:---:|
| <img src="media/push_backward.png" alt="Forward speed before and after a backward push" width="400"> | <img src="media/push_forward.png" alt="Forward speed before and after a forward push" width="400"> |

Blue is the commanded speed and orange is the measured speed. The black box marks the push.

## How it works

<p align="center">
  <img src="media/controller.png" alt="Diagram of the controller. A policy network sets the gait shape and the feedback gains. The gait trajectories and feedback controllers drive the joints of Cassie in MuJoCo." width="830">
</p>

1. **The policy network** reads 12 values: the commanded speeds, the measured speeds, the speed errors, and the torso angles and rates. It runs 250 times per second.
2. **The gait trajectories** are smooth Bézier curves for the hip and knee joints. The network shapes the curves instead of moving each joint directly, so it can stay small. The default has four layers of 32 units.
3. **The feedback controllers** run 2,000 times per second. A second-order sliding mode controller sets the forward step from the speed error. A linear controller sets the sideways step, and a PD controller keeps the torso upright. The network also sets their gains.

## Code

| Path | What it does |
|---|---|
| `cassie/cassiemotion/hzd_regulation.py` | Sliding mode foot placement, sideways foot placement and torso control |
| `cassie/cassiemotion/step_engine.py` | Main control loop, policy inputs and early termination |
| `cassie/cassiemotion/reward_processor.py` | Training reward |
| `cassie/trajectory/` | Bézier gait curves and leg kinematics |
| `cassie/cassiemujoco/` | Cassie model and MuJoCo interface |
| `algos/`, `nn/` | PPO training and neural networks |

## Running it

The simulator needs Linux and MuJoCo 2.0. The [Oregon State repository](https://github.com/osudrl/RSS-2020-learning-memory-based-control) explains how to install it. Run these commands from the root folder.

```bash
# Train a policy
python3 main.py ppo --logdir logs/ppo

# Tune the controller ranges with Optuna
python3 main.py optuna --logdir logs/optuna

# Watch a trained policy
python3 main.py eval path/to/actor.pt
```

## Status

These are preliminary results from 2021. Everything here is in simulation and has not been tested on the real robot.

## Credits

This project was done by [Ibrahim Albool](https://ibrahim-albool.github.io) and supervised by Dr. Fares Abu-Dakka. Many thanks to him for his guidance and help.

- **Method.** The project started as a re-simulation of the paper below. The idea of shaping the gait with Bézier polynomials comes from it. This project adds a second-order sliding mode controller for the forward step.

  G. A. Castillo, B. Weng, W. Zhang and A. Hereid, [Hybrid Zero Dynamics Inspired Feedback Control Policy Design for 3D Bipedal Locomotion using Reinforcement Learning](https://arxiv.org/abs/1910.01748), 2019.

- **Code.** The code base is forked from the Oregon State University [RSS 2020 repository](https://github.com/osudrl/RSS-2020-learning-memory-based-control), which provides the PPO training code and the Cassie interface. The simulator is their [cassie-mujoco-sim](https://github.com/osudrl/cassie-mujoco-sim).

  J. Siekmann, S. Valluri, J. Dao, L. Bermillo, H. Duan, A. Fern and J. Hurst, [Learning Memory-Based Control for Human-Scale Bipedal Locomotion](https://arxiv.org/abs/2006.02402), RSS 2020.
