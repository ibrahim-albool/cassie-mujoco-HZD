"""
Contains the code implementing Proximal Policy Optimization (PPO),
with objective clipping and early termination if a KL threshold 
is exceeded.
"""

import os
import ray
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from torch.distributions import kl_divergence
from torch.nn.utils.rnn import pad_sequence
from copy import deepcopy
from time import time
import optuna
from optuna.trial import TrialState


class Buffer:
    """
    A class representing the replay buffer used in PPO. Used
    to states, actions, and reward/return, and then calculate
    advantage from discounted sum of returns.
    """

    def __init__(self, discount=0.99):
        self.discount = discount
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.returns = []
        self.advantages = []

        self.size = 0

        self.traj_idx = [0]
        self.buffer_ready = False

    def __len__(self):
        return len(self.states)

    def push(self, state, action, reward, value, done=False):
        self.states += [state]
        self.actions += [action]
        self.rewards += [reward]
        self.values += [value]

        self.size += 1

    def end_trajectory(self, terminal_value=0):
        self.traj_idx += [self.size]
        rewards = self.rewards[self.traj_idx[-2]:self.traj_idx[-1]]

        returns = []

        R = terminal_value
        for reward in reversed(rewards):
            R = self.discount * R + reward
            returns.insert(0, R)

        self.returns += returns

    def _finish_buffer(self):
        self.states = torch.Tensor(self.states)
        self.actions = torch.Tensor(self.actions)
        self.rewards = torch.Tensor(self.rewards)
        self.returns = torch.Tensor(self.returns)
        self.values = torch.Tensor(self.values)

        a = self.returns - self.values
        a = (a - a.mean()) / (a.std() + 1e-4)
        self.advantages = a
        self.buffer_ready = True

    def sample(self, batch_size=64, recurrent=False):
        if not self.buffer_ready:
            self._finish_buffer()

        if recurrent:
            """
            If we are returning a sample for a recurrent network, we should
            return a zero-padded tensor of size [traj_len, batch_size, dim],
            or a trajectory of batched states/actions/returns.
            """
            random_indices = SubsetRandomSampler(range(len(self.traj_idx) - 1))
            sampler = BatchSampler(random_indices, batch_size, drop_last=True)

            for traj_indices in sampler:
                states = [self.states[self.traj_idx[i]:self.traj_idx[i + 1]] for i in traj_indices]
                actions = [self.actions[self.traj_idx[i]:self.traj_idx[i + 1]] for i in traj_indices]
                returns = [self.returns[self.traj_idx[i]:self.traj_idx[i + 1]] for i in traj_indices]
                advantages = [self.advantages[self.traj_idx[i]:self.traj_idx[i + 1]] for i in traj_indices]

                traj_mask = [torch.ones_like(r) for r in returns]

                states = pad_sequence(states, batch_first=False)
                actions = pad_sequence(actions, batch_first=False)
                returns = pad_sequence(returns, batch_first=False)
                advantages = pad_sequence(advantages, batch_first=False)
                traj_mask = pad_sequence(traj_mask, batch_first=False)

                yield states, actions, returns, advantages, traj_mask

        else:
            """
            If we are returning a sample for a conventional network, we should
            return a tensor of size [batch_size, dim], or a batch of timesteps.
            """
            random_indices = SubsetRandomSampler(range(self.size))
            sampler = BatchSampler(random_indices, batch_size, drop_last=True)

            for i, idxs in enumerate(sampler):
                states = self.states[idxs]
                actions = self.actions[idxs]
                returns = self.returns[idxs]
                advantages = self.advantages[idxs]

                yield states, actions, returns, advantages, 1


@ray.remote
class PPO_Worker:
    """
    A class representing a parallel worker used to explore the
    environment.
    """

    def __init__(self, actor, critic, env_fn, gamma):
        torch.set_num_threads(1)
        self.gamma = gamma
        self.actor = deepcopy(actor)
        self.critic = deepcopy(critic)
        self.env = env_fn()

    def re_init(self, env_fn, gamma):
        self.gamma = gamma
        self.env = env_fn()

    def sync_policy(self, new_actor_params, new_critic_params, input_norm=None):
        for p, new_p in zip(self.actor.parameters(), new_actor_params):
            p.data.copy_(new_p)

        for p, new_p in zip(self.critic.parameters(), new_critic_params):
            p.data.copy_(new_p)

        if input_norm is not None:
            self.actor.state_mean, self.actor.state_mean_diff, self.actor.state_n = input_norm

    def collect_experience(self, max_traj_len, min_steps, hyperparams=None):
        with torch.no_grad():
            start = time()

            num_steps = 0
            memory = Buffer(self.gamma)
            actor = self.actor
            critic = self.critic

            while num_steps < min_steps:
                if hyperparams is None:
                    state = torch.Tensor(self.env.reset())
                else:
                    state = torch.Tensor(self.env.reset_w_params(hyperparams))

                done = False
                value = 0
                traj_len = 0

                if hasattr(actor, 'init_hidden_state'):
                    actor.init_hidden_state()

                if hasattr(critic, 'init_hidden_state'):
                    critic.init_hidden_state()

                while not done:  # and traj_len < max_traj_len:
                    state = torch.Tensor(state)
                    action = actor(state, False)
                    value = critic(state)

                    next_state, reward, done, _ = self.env.step(action.numpy())

                    reward = np.array([reward])

                    memory.push(state.numpy(), action.numpy(), reward, value.numpy())

                    state = next_state

                    traj_len += 1
                    num_steps += 1

                value = (not done) * critic(torch.Tensor(state)).numpy()
                memory.end_trajectory(terminal_value=value)

            return memory


class PPO:
    def __init__(self, actor, critic, env_fn, args):

        self.actor = actor
        self.old_actor = deepcopy(actor)
        self.critic = critic

        if actor.is_recurrent or critic.is_recurrent:
            self.recurrent = True
        else:
            self.recurrent = False

        self.actor_optim = optim.Adam(self.actor.parameters(), lr=args.a_lr, eps=args.eps)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=args.c_lr, eps=args.eps)
        self.env_fn = env_fn
        self.discount = args.discount
        self.grad_clip = args.grad_clip
        if not ray.is_initialized():
            ray.init(num_cpus=args.workers)

        if not hasattr(self, 'workers'):
            self.workers = [PPO_Worker.remote(actor, critic, env_fn, args.discount) for _ in range(args.workers)]
        else:
            if self.workers is not None:
                for w in self.workers:
                    w.re_init.remote(env_fn, args.discount)

    def re_init(self, actor, critic, env_fn, args):
        self.__init__(actor, critic, env_fn, args)

    def sync_policy(self, states, actions, returns, advantages, mask):
        with torch.no_grad():
            old_pdf = self.old_actor.pdf(states)
            old_log_probs = old_pdf.log_prob(actions).sum(-1, keepdim=True)

        pdf = self.actor.pdf(states)
        log_probs = pdf.log_prob(actions).sum(-1, keepdim=True)

        ratio = ((log_probs - old_log_probs)).exp()
        cpi_loss = ratio * advantages * mask
        clip_loss = ratio.clamp(0.8, 1.2) * advantages * mask
        actor_loss = -torch.min(cpi_loss, clip_loss).mean()

        critic_loss = 0.5 * ((returns - self.critic(states)) * mask).pow(2).mean()

        self.actor_optim.zero_grad()
        self.critic_optim.zero_grad()

        actor_loss.backward()
        critic_loss.backward()

        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=self.grad_clip)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=self.grad_clip)
        self.actor_optim.step()
        self.critic_optim.step()

        with torch.no_grad():
            return kl_divergence(pdf, old_pdf).mean().numpy(), ((actor_loss).item(), critic_loss.item())

    def merge_buffers(self, buffers):
        memory = Buffer()

        for b in buffers:
            offset = len(memory)

            memory.states += b.states
            memory.actions += b.actions
            memory.rewards += b.rewards
            memory.values += b.values
            memory.returns += b.returns

            memory.traj_idx += [offset + i for i in b.traj_idx[1:]]
            memory.size += b.size
        return memory

    def do_iteration(self, num_steps, max_traj_len, epochs, kl_thresh=0.02, verbose=True, batch_size=64):
        self.old_actor.load_state_dict(self.actor.state_dict())

        start = time()
        actor_param_id = ray.put(list(self.actor.parameters()))
        critic_param_id = ray.put(list(self.critic.parameters()))
        norm_id = ray.put([self.actor.state_mean, self.actor.state_mean_diff, self.actor.state_n])

        steps = max(num_steps // len(self.workers), max_traj_len)

        for w in self.workers:
            w.sync_policy.remote(actor_param_id, critic_param_id, input_norm=norm_id)

        if verbose:
            print("\t{:5.4f}s to copy policy params to workers.".format(time() - start))

        start = time()
        buffers = ray.get([w.collect_experience.remote(max_traj_len, steps) for w in self.workers])
        memory = self.merge_buffers(buffers)

        total_steps = len(memory)
        elapsed = time() - start
        if verbose:
            print("\t{:3.2f}s to collect {:6n} timesteps | {:3.2}k/s.".format(elapsed, total_steps,
                                                                              (total_steps / 1000) / elapsed))

        start = time()
        kls = []
        done = False
        for epoch in range(epochs):
            a_loss = []
            c_loss = []
            sum_of_returns = []
            for batch in memory.sample(batch_size=batch_size, recurrent=self.recurrent):
                states, actions, returns, advantages, mask = batch

                kl, losses = self.sync_policy(states, actions, returns, advantages, mask)
                kls += [kl]
                a_loss += [losses[0]]
                c_loss += [losses[1]]
                sum_of_returns.append(np.sum(returns.cpu().detach().numpy()))
                if max(kls) > kl_thresh:
                    done = True
                    print("\t\tbatch had kl of {} (threshold {}), stopping optimization early.".format(max(kls),
                                                                                                       kl_thresh))
                    break

            if verbose:
                print("\t\tepoch {:2d} kl {:4.3f}, actor loss {:6.3f}, critic loss {:6.3f}".format(epoch + 1,
                                                                                                   np.mean(kls),
                                                                                                   np.mean(a_loss),
                                                                                                   np.mean(c_loss)))
            if done:
                break

        if verbose:
            print("\t{:3.2f}s to update policy.".format(time() - start))
        return np.mean(kls), np.mean(a_loss), np.mean(c_loss), len(memory)

    def do_iteration_optuna(self, hyperparams, num_steps, max_traj_len, epochs, kl_thresh=0.02, verbose=True, batch_size=64):
        self.old_actor.load_state_dict(self.actor.state_dict())

        start = time()
        actor_param_id = ray.put(list(self.actor.parameters()))
        critic_param_id = ray.put(list(self.critic.parameters()))
        norm_id = ray.put([self.actor.state_mean, self.actor.state_mean_diff, self.actor.state_n])

        steps = max(num_steps // len(self.workers), max_traj_len)

        for w in self.workers:
            w.sync_policy.remote(actor_param_id, critic_param_id, input_norm=norm_id)

        if verbose:
            print("\t{:5.4f}s to copy policy params to workers.".format(time() - start))

        start = time()
        buffers = ray.get([w.collect_experience.remote(max_traj_len, steps, hyperparams) for w in self.workers])
        memory = self.merge_buffers(buffers)

        total_steps = len(memory)
        elapsed = time() - start
        if verbose:
            print("\t{:3.2f}s to collect {:6n} timesteps | {:3.2}k/s.".format(elapsed, total_steps,
                                                                              (total_steps / 1000) / elapsed))

        start = time()
        kls = []
        done = False
        for epoch in range(epochs):
            a_loss = []
            c_loss = []
            sum_of_returns = []
            for batch in memory.sample(batch_size=batch_size, recurrent=self.recurrent):
                states, actions, returns, advantages, mask = batch

                kl, losses = self.sync_policy(states, actions, returns, advantages, mask)
                kls += [kl]
                a_loss += [losses[0]]
                c_loss += [losses[1]]
                sum_of_returns.append(np.sum(returns.cpu().detach().numpy()))
                if max(kls) > kl_thresh:
                    done = True
                    print("\t\tbatch had kl of {} (threshold {}), stopping optimization early.".format(max(kls),
                                                                                                       kl_thresh))
                    break

            if verbose:
                print("\t\tepoch {:2d} kl {:4.3f}, actor loss {:6.3f}, critic loss {:6.3f}".format(epoch + 1,
                                                                                                   np.mean(kls),
                                                                                                   np.mean(a_loss),
                                                                                                   np.mean(c_loss)))
            if done:
                break

        if verbose:
            print("\t{:3.2f}s to update policy.".format(time() - start))
        return np.mean(kls), np.mean(a_loss), np.mean(c_loss), len(memory)




def run_experiment(args):
    torch.set_num_threads(1)

    from util import create_logger, env_factory, eval_policy, train_normalizer

    from nn.critic import FF_V, LSTM_V
    from nn.actor import FF_Stochastic_Actor, LSTM_Stochastic_Actor

    import locale, os
    locale.setlocale(locale.LC_ALL, '')

    # wrapper function for creating parallelized envs
    env_fn = env_factory(args.randomize)
    obs_dim = env_fn().observation_space.shape[0]
    action_dim = env_fn().action_space.shape[0]
    layers = [int(x) for x in args.layers.split(',')]

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.recurrent:
        policy = LSTM_Stochastic_Actor(obs_dim, action_dim, \
                                       layers=layers,
                                       dynamics_randomization=args.randomize,
                                       fixed_std=torch.ones(action_dim) * args.std)
        critic = LSTM_V(obs_dim, layers=layers)
    else:
        policy = FF_Stochastic_Actor(obs_dim, action_dim, \
                                     layers=layers,
                                     dynamics_randomization=args.randomize,
                                     fixed_std=torch.ones(action_dim) * args.std)
        critic = FF_V(obs_dim, layers=layers)

    env = env_fn()

    policy.train(0)
    critic.train(0)

    print("Collecting normalization statistics with {} states...".format(args.prenormalize_steps))
    train_normalizer(policy, args.prenormalize_steps, max_traj_len=args.traj_len, noise=1)
    critic.copy_normalizer_stats(policy)

    algo = PPO(policy, critic, env_fn, args)

    # create a tensorboard logging object
    if not args.nolog:
        logger = create_logger(args)
    else:
        logger = None

    if args.save_actor is None and logger is not None:
        args.save_actor = os.path.join(logger.dir, 'actor.pt')

    if args.save_critic is None and logger is not None:
        args.save_critic = os.path.join(logger.dir, 'critic.pt')

    print()
    print("Proximal Policy Optimization:")
    print("\tseed:               {}".format(args.seed))
    print("\ttimesteps:          {:n}".format(int(args.timesteps)))
    print("\titeration steps:    {:n}".format(int(args.sample)))
    print("\tprenormalize steps: {}".format(int(args.prenormalize_steps)))
    print("\ttraj_len:           {}".format(args.traj_len))
    print("\tdiscount:           {}".format(args.discount))
    print("\tactor_lr:           {}".format(args.a_lr))
    print("\tcritic_lr:          {}".format(args.c_lr))
    print("\tgrad clip:          {}".format(args.grad_clip))
    print("\tbatch size:         {}".format(args.batch_size))
    print("\tepochs:             {}".format(args.epochs))
    print("\trecurrent:          {}".format(args.recurrent))
    print("\tdynamics rand:      {}".format(args.randomize))
    print("\tworkers:            {}".format(args.workers))
    print()

    itr = 0
    timesteps = 0
    best_reward = None
    while timesteps < args.timesteps:
        kl, a_loss, c_loss, steps = algo.do_iteration(args.sample, args.traj_len, args.epochs,
                                                      batch_size=args.batch_size, kl_thresh=args.kl)
        eval_reward = eval_policy(algo.actor, env, episodes=3, max_traj_len=args.traj_len, verbose=False,
                                  visualize=False)

        timesteps += steps
        print("iter {:4d} | return: {:5.2f} | KL {:5.4f} | timesteps {:n}".format(itr, eval_reward, kl, timesteps))

        if best_reward is None or eval_reward > best_reward:
            print("\t(best policy so far! saving to {})".format(args.save_actor))
            best_reward = eval_reward
            if args.save_actor is not None:
                torch.save(algo.actor, args.save_actor)

            if args.save_critic is not None:
                torch.save(algo.critic, args.save_critic)

        if logger is not None:
            save_crnt_actor = os.path.join(logger.dir, 'actor_current.pt')
            torch.save(algo.actor, save_crnt_actor)

        if logger is not None:
            logger.add_scalar('cassie/kl', kl, itr)
            logger.add_scalar('cassie/return', eval_reward, itr)
            logger.add_scalar('cassie/actor_loss', a_loss, itr)
            logger.add_scalar('cassie/critic_loss', c_loss, itr)
        itr += 1
    print("Finished ({} of {}).".format(timesteps, args.timesteps))


def run_experiment_with_optuna(args):

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=args.seed))

    # repeat the optimization
    number_of_repetitions = 5
    for s_num in range(number_of_repetitions):
        study.optimize(lambda trial: objective(args, trial), n_trials=5000)

        pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
        complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

        print("Study statistics {}: ".format(s_num))
        print("  Number of finished trials: ", len(study.trials))
        print("  Number of pruned trials: ", len(pruned_trials))
        print("  Number of complete trials: ", len(complete_trials))


        print("Best trial:")
        trial = study.best_trial

        print("  Value: ", trial.value)

        print("  Params: ")
        for key, value in trial.params.items():
            print("    {}: {}".format(key, value))

algo = None
best_reward = None

def objective(args, trial):
    torch.set_num_threads(1)

    from util import create_logger, env_factory, eval_policy_optuna, train_normalizer_optuna

    from nn.critic import FF_V, LSTM_V
    from nn.actor import FF_Stochastic_Actor, LSTM_Stochastic_Actor

    import locale, os
    locale.setlocale(locale.LC_ALL, '')

    # wrapper function for creating parallelized envs
    env_fn = env_factory(args.randomize)

    obs_dim = env_fn().observation_space.shape[0]
    action_dim = env_fn().action_space.shape[0]
    layers = [int(x) for x in args.layers.split(',')]

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.recurrent:
        policy = LSTM_Stochastic_Actor(obs_dim, action_dim, \
                                       layers=layers,
                                       dynamics_randomization=args.randomize,
                                       fixed_std=torch.ones(action_dim) * args.std)
        critic = LSTM_V(obs_dim, layers=layers)
    else:
        policy = FF_Stochastic_Actor(obs_dim, action_dim, \
                                     layers=layers,
                                     dynamics_randomization=args.randomize,
                                     fixed_std=torch.ones(action_dim) * args.std)
        critic = FF_V(obs_dim, layers=layers)



    env = env_fn()

    policy.train(0)
    critic.train(0)

    hyperparams = prepare_hyperparams(trial)

    print("Collecting normalization statistics with {} states...".format(args.prenormalize_steps))
    train_normalizer_optuna(hyperparams, policy, args.prenormalize_steps, max_traj_len=args.traj_len, noise=1)
    critic.copy_normalizer_stats(policy)
    global algo
    if algo is None:
        algo = PPO(policy, critic, env_fn, args)
    else:
        algo.re_init(policy, critic, env_fn, args)

    # create a tensorboard logging object
    if not args.nolog:
        logger = create_logger(args)
    else:
        logger = None

    if args.save_actor is None and logger is not None:
        args.save_actor = os.path.join(logger.dir, 'actor.pt')

    if args.save_critic is None and logger is not None:
        args.save_critic = os.path.join(logger.dir, 'critic.pt')


    global best_reward
    best_reward_local = None
    itr = 0
    timesteps = 0
    while itr < 10:
        kl, a_loss, c_loss, steps = algo.do_iteration_optuna(hyperparams, args.sample, args.traj_len, args.epochs,
                                                             batch_size=args.batch_size, kl_thresh=args.kl)
        eval_reward = eval_policy_optuna(hyperparams, algo.actor, env, episodes=2, max_traj_len=args.traj_len, verbose=False,
                                  visualize=False)

        timesteps += steps
        print("iter {:4d} | return: {:5.2f} | KL {:5.4f} | timesteps {:n}".format(itr, eval_reward, kl, timesteps))

        trial.report(eval_reward, itr)

        # Handle pruning based on the intermediate value.
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        if best_reward_local is None or eval_reward > best_reward_local:
            best_reward_local = eval_reward

        if best_reward is None or eval_reward > best_reward:
            print("\t(best policy so far! saving to {})".format(args.save_actor))
            best_reward = eval_reward
            if args.save_actor is not None:
                torch.save(algo.actor, args.save_actor)

            if args.save_critic is not None:
                torch.save(algo.critic, args.save_critic)

        if logger is not None:
            save_crnt_actor = os.path.join(logger.dir, 'actor_current.pt')
            torch.save(algo.actor, save_crnt_actor)

        if logger is not None:
            logger.add_scalar('cassie/kl', kl, itr)
            logger.add_scalar('cassie/return', eval_reward, itr)
            logger.add_scalar('cassie/actor_loss', a_loss, itr)
            logger.add_scalar('cassie/critic_loss', c_loss, itr)
        itr += 1
    return best_reward_local


def prepare_hyperparams(trial):
    params_dict = {
        "P_init": False,
        "D_max": False,
        "Kfp": True,
        "Kt_max": False,
        "smox": True,
        "swing_joints": False,
        "stance_joints": False,
        "fil_para_x": False,
        "fil_para_y": False
    }
    hyperparams = np.zeros((72,))
    tflt = trial.suggest_float
    if params_dict["P_init"]:
        hyperparams[:5] = np.array([
            tflt("P_init_r", 10., 3000.),
            tflt("P_init_y", 10., 3000.),
            tflt("P_init_p", 10., 3000.),
            tflt("P_init_k", 10., 3000.),
            0.  # tflt("P_init_4", 10., 3000.)
        ])
    if params_dict["D_max"]:
        hyperparams[5:10] = np.array([
            tflt("D_max_r", 0.5, 60.),
            tflt("D_max_y", 0.5, 60.),
            tflt("D_max_p", 0.5, 60.),
            tflt("D_max_k", 0.5, 60.),
            25.  # tflt("D_max_4", 0.5, 60.)
        ])
    if params_dict["Kfp"]:
        hyperparams[10:14] = np.array([
            tflt("Kfp_px_max", 0., 2.),
            tflt("Kfp_dx_max", 0., 0.8),
            tflt("Kfp_py_max", 0., 2.),
            tflt("Kfp_dy_max", 0., 1.0)
        ])
        hyperparams[14:18] = np.array([
            tflt("Kfp_px_min", 0., hyperparams[10]),
            tflt("Kfp_dx_min", 0., hyperparams[11]),
            tflt("Kfp_py_min", 0., hyperparams[12]),
            tflt("Kfp_dy_min", 0., hyperparams[13])
        ])
    if params_dict["Kt_max"]:
        hyperparams[18:22] = np.array([tflt("Kt_max_pr", 0., 4000.),
                                       tflt("Kt_max_dr", 0., 80.),
                                       tflt("Kt_max_pp", -4000., 0.),
                                       tflt("Kt_max_dp", -80., 0.)])
    if params_dict["smox"]:
        hyperparams[22:26] = np.array([
            0.,  # tflt("Kfp_iy_max", 0., 0.4),
            tflt("Kfp_ix_max", 0., 1.0),
            tflt("smox_max_lmda", 0., 8.),
            0.  # tflt("smox_max_ks", 0., 0.4)
        ])
        hyperparams[26:30] = np.array([
            0.,  # tflt("Kfp_iy_min", 0., hyperparams[22]),
            tflt("Kfp_ix_min", 0., hyperparams[23]),
            tflt("smox_min_lmda", 0., hyperparams[24]),
            0.  # tflt("smox_min_ks", 0., hyperparams[25])
        ])
    if params_dict["swing_joints"]:
        hyperparams[30:35] = np.array([
            tflt("swing_joints_max_roll", -0.270, 0.401),
            0.0767,  # tflt("swing_joints_max_yaw", -0.418, 0.418),
            1.4200,  # tflt("swing_joints_max_pitch", -0.899, 1.420),
            -1.000,  # tflt("swing_joints_max_knee", -2.900, -0.609),
            -1.2494
        ])
        hyperparams[40:45] = np.array([
            tflt("swing_joints_min_roll", -0.270, hyperparams[30]),
            - 0.1090,  # tflt("swing_joints_min_yaw", -0.418, hyperparams[31]),
            0.0000,  # tflt("swing_joints_min_pitch", -0.899, hyperparams[32]),
            -2.9000,  # tflt("swing_joints_min_knee", -2.900, hyperparams[33]),
            -2.2794
        ])
        hyperparams[35:40] = np.array([
            max(-hyperparams[30], -hyperparams[40]),
            max(-hyperparams[31], -hyperparams[41]),
            hyperparams[32],
            hyperparams[33],
            -1.2494
        ])
        hyperparams[45:50] = np.array([
            min(-hyperparams[30], -hyperparams[40]),
            min(-hyperparams[31], -hyperparams[41]),
            hyperparams[42],
            hyperparams[43],
            -2.2794
        ])
    if params_dict["stance_joints"]:
        hyperparams[50:55] = np.array([
            0.0000,
            0.0968,
            1.2728,
            tflt("stance_joint_max_knee", -2.900, -0.609),
            -1.3918])
        hyperparams[55:60] = np.array([
            0.1500,
            0.0960,
            1.2728,
            hyperparams[53],
            -1.3918
        ])
        hyperparams[60:65] = np.array([
            -0.1500,
            -0.0960,
            0.0000,
            tflt("stance_joint_min_knee", -2.900, hyperparams[53]),
            -1.8402])
        hyperparams[65:70] = np.array([
            0.0000,
            -0.0968,
            0.0000,
            hyperparams[63],
            -1.8402
        ])
    if params_dict["fil_para_x"]:
        hyperparams[70] = tflt("fil_para_x", 0.001, 0.1)
    if params_dict["fil_para_y"]:
        hyperparams[71] = tflt("fil_para_y", 0.001, 0.1)

    return [params_dict, hyperparams]