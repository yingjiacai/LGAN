import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
from open_spiel.python import rl_agent

from .models import LegalAttentionNet, ActorCriticNet, CNNActorCriticNet, ResNetActorCriticNet

class PGAgent:
    def __init__(self, params: dict = None):
        """
        params: dict, contains the parameters for the agent and the experiment
        """
        print("Initializing " + type(self).__name__ + " with parameters:", params)
        self.params = params
        self.player_id = params.get('player_id', 0)
        self.num_actions = params.get('num_actions', 4)
        self.state_dim = params.get('state_dim', 16)
        self.gamma = params.get('gamma', 0.99)
        self.lam = params.get('lam', 0.95)
        self.batch_size = params.get('batch_size', 128)
        self.d_model = params.get('d_model', 128)
        self.lr = params.get('lr', 0.001)
        self.device = torch.device(params.get('device', "cuda"))

        self.entropy_coef = params.get('entropy_coef', 0.001)
        self.value_loss_coef = params.get('value_loss_coef', 0.5)
        self.clip_max_norm = params.get('clip_max_norm', 0.5)

        self.game = params.get('game', None)
        self._fix_othello = 'othello' in str(self.game) if self.game else False
        self.stored_state_dim = self.state_dim  # LGAN subclasses override to state_dim + num_actions

        self.trajectory_buffer = self.TrajectoryBuffer()
        self.train_buffer = self.PGTrainBuffer(self.stored_state_dim, self.num_actions, self.batch_size, self.device)
        self.critic_loss = nn.MSELoss()
        self.value_loss_history = []
        self.policy_loss_history = []
        self.entropy_loss_history = []
        self.prediction_history = []
        self.return_history = []
        self.new_probs_history = []
    
    def learn(self):
        states, actions, _, advantages, returns, _, legal_masks = self.train_buffer.get()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        logits, pred_state_values = self.net(states)
        critic_loss = self.critic_loss(pred_state_values.view(-1), returns)
        # MLP: mask illegal logits. LGAN: model handles it natively.
        if self.stored_state_dim == self.state_dim:
            masked_logits = logits.masked_fill(~legal_masks, -1e9)
        else:
            masked_logits = logits
        action_categorical = torch.distributions.Categorical(logits = masked_logits)
        new_log_probs = action_categorical.log_prob(actions)
        actor_loss = -(new_log_probs * advantages.detach()).mean()
        entropy_loss = - self.entropy_coef * action_categorical.entropy().mean()
        critic_loss = self.value_loss_coef * critic_loss
        loss = actor_loss + critic_loss + entropy_loss
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=self.clip_max_norm)
        self.optimizer.step()
        with torch.no_grad():
            self.value_loss_history.append(critic_loss.cpu().detach().numpy().item())
            self.policy_loss_history.append(actor_loss.item())
            self.entropy_loss_history.append(entropy_loss.cpu().detach().numpy().item())
            self.prediction_history.append(pred_state_values.mean().item())
            self.return_history.append(returns.mean().item())
            self.new_probs_history.append(torch.exp(new_log_probs).mean().item())
        self.train_buffer.clear()

    def finish_trajectory(self):
        if len(self.trajectory_buffer.states) == 0:
            return
        traj_states, traj_actions, traj_rewards, traj_log_prob_tensor_list, traj_legal_masks = self.trajectory_buffer.get()
        states_tensor = torch.tensor(traj_states, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            _, state_values_tensor = self.net(states_tensor)
        state_values = state_values_tensor.cpu().numpy().flatten()
        advantages = np.zeros_like(state_values)
        gae = 0
        next_value = 0.0
        for i in reversed(range(len(traj_rewards))):
            # δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
            delta = traj_rewards[i] + self.gamma * next_value - state_values[i]
            # A_t = δ_t + γ * λ * A_{t+1}
            gae = delta + self.gamma * self.lam * gae
            advantages[i] = gae
            next_value = state_values[i]
        returns = advantages + state_values

        for i in range(len(traj_states)):
            lm = traj_legal_masks[i] if i < len(traj_legal_masks) else None
            if self.train_buffer.add(traj_states[i], traj_actions[i], state_values[i], advantages[i], returns[i], traj_log_prob_tensor_list[i], legal_mask=lm):
                self.learn()
        self.trajectory_buffer.clear()

    def choose_action(self, state, legal_mask):
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.net(state_tensor)
        legal_mask_t = torch.tensor(legal_mask, dtype=torch.bool).to(self.device)
        masked_logits = logits.masked_fill(~legal_mask_t, -1e9).flatten()
        dist = torch.distributions.Categorical(logits=masked_logits)
        action = dist.sample()
        #legal_prob = legal_prob / legal_prob.sum()
        #action = random.choices(range(self.num_actions), weights = legal_prob)
        return action, dist
        
    def _process_state(self, state, legal_mask):
        """Override to control how legal_mask is combined with state.
        Default (MLP/CNN): return clean state — mask is passed separately.
        LGAN override: return np.concatenate((legal_mask, state)).
        """
        return state

    def step(self, time_step, is_evaluation=False):
        '''
        time_step: open_spiel.python.TimeStep
        '''
        # Observation is always fixed at player 0's perspective.
        if time_step.last():
            if is_evaluation:
                return
            self.trajectory_buffer.set_reward(time_step.rewards[self.player_id])
            self.finish_trajectory()
            return
        state = np.asarray(time_step.observations["info_state"][0])
        legal_actions = time_step.observations["legal_actions"][self.player_id]
        legal_mask = np.zeros(self.num_actions, dtype=np.float32)
        legal_mask[legal_actions] = 1.0
        # Fix Othello perspective: always view from player 0
        if self._fix_othello and self.player_id == 1:
            state = state.copy()
            ch = self.state_dim // 3
            state[:ch], state[ch:2*ch] = state[ch:2*ch], state[:ch]
            state[2*ch:] = 1.0
        state = self._process_state(state, legal_mask)  # LGAN prepends mask; MLP/CNN keep clean
        action, dist = self.choose_action(state=state, legal_mask=legal_mask)
        log_prob = dist.log_prob(action).detach()
        if not is_evaluation:
            if len(self.trajectory_buffer.rewards) > 0 :
                self.trajectory_buffer.set_reward(time_step.rewards[self.player_id])
            self.trajectory_buffer.append(state, action.item(), log_prob, legal_mask=legal_mask)
        return rl_agent.StepOutput(action=action.item(), probs=dist.probs.cpu().detach().numpy())

    def save_model(self, path='model.pth'):
        torch.save(self.net.state_dict(), path)

    def load_model(self, path='model.pth'):
        self.net.load_state_dict(torch.load(path, map_location=self.device))
        self.net.to(self.device)

    class TrajectoryBuffer:
        def __init__(self):
            self.states = []
            self.actions = []
            self.rewards = []
            self.log_probs = []
            self.legal_masks = []

        def append(self, state, action, log_prob, reward=0, legal_mask=None):
            self.states.append(state)
            self.actions.append(action)
            self.rewards.append(reward)
            self.log_probs.append(log_prob)
            self.legal_masks.append(legal_mask)

        def set_reward(self, reward):
            self.rewards[-1] = reward

        def clear(self):
            self.states.clear()
            self.actions.clear()
            self.rewards.clear()
            self.log_probs.clear()
            self.legal_masks.clear()

        def get(self):
            return np.asarray(self.states), np.asarray(self.actions), np.asarray(self.rewards), self.log_probs, self.legal_masks
        
    class PGTrainBuffer:
        def __init__(self, stored_state_dim, num_actions, batch_size, device = "cuda"):
            self.batch_size = batch_size
            self.device = device
            self.states = torch.zeros((batch_size, stored_state_dim), dtype=torch.float32).to(device)
            self.legal_masks = torch.zeros((batch_size, num_actions), dtype=torch.bool).to(device)
            self.actions = torch.zeros((batch_size,), dtype=torch.int32).to(device)
            self.state_values = torch.zeros((batch_size,), dtype=torch.float32).to(device)
            self.advantages = torch.zeros((batch_size,), dtype=torch.float32).to(device)
            self.returns = torch.zeros((batch_size,), dtype=torch.float32).to(device)
            self.log_probs = torch.zeros((batch_size,), dtype=torch.float32).to(device)
            self.count = torch.tensor(0, dtype=torch.int64).to(device)

        def add(self, state, action, state_val, advantage, ret, log_prob, legal_mask=None):
            if self.count >= self.batch_size:
                raise ValueError("Train buffer is full, cannot add more data")
            self.states[self.count] = torch.from_numpy(state).to(self.device)
            self.actions[self.count] = torch.tensor(action, dtype=torch.int64).to(self.device)
            self.state_values[self.count] = torch.tensor(state_val, dtype=torch.float32).to(self.device)
            self.advantages[self.count] = torch.tensor(advantage, dtype=torch.float32).to(self.device)
            self.returns[self.count] = torch.tensor(ret, dtype=torch.float32).to(self.device)
            self.log_probs[self.count] = log_prob
            if legal_mask is not None:
                self.legal_masks[self.count] = torch.tensor(legal_mask, dtype=torch.bool).to(self.device)
            self.count += 1
            if self.count == self.batch_size:
                return True
            return False

        def clear(self):
            self.states.zero_()
            self.legal_masks.zero_()
            self.actions.zero_()
            self.state_values.zero_()
            self.advantages.zero_()
            self.returns.zero_()
            self.log_probs.zero_()
            self.count = 0

        def get(self):
            return self.states, self.actions, self.state_values, self.advantages, self.returns, self.log_probs, self.legal_masks

class A2CAgent(PGAgent):
    def __init__(self, params: dict = None):
        super().__init__(params)
        self.net = ActorCriticNet(self.state_dim, self.num_actions, d_model=self.d_model).to(self.device)
        self.critic_loss = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        
class CNNA2CAgent(A2CAgent):
    def __init__(self, params: dict = None):
        super().__init__(params)
        self.num_layers = params.get('num_layers', 4)
        self.grid_size = int(math.sqrt((self.state_dim // self.num_layers)))
        self.net = CNNActorCriticNet(
            num_actions=self.num_actions,
            num_layers=self.num_layers,
            grid_size=self.grid_size,
            d_model=self.d_model
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

class ResNetA2CAgent(A2CAgent):
    def __init__(self, params: dict = None):
        super().__init__(params)
        self.in_channels = params.get('num_layers', 4)
        self.height = int(math.sqrt((self.state_dim // self.in_channels)))
        self.width = int(math.sqrt((self.state_dim // self.in_channels)))
        self.num_res_blocks = params.get('num_res_blocks', 6)
        self.net = ResNetActorCriticNet(
            num_actions=self.num_actions,
            in_channels=self.in_channels,
            height=self.height,
            width=self.width,
            num_res_blocks=self.num_res_blocks,
            d_model=self.d_model
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

class LGAN_A2CAgent(PGAgent):
    def __init__(self, params):
        super().__init__(params)
        # LGAN stores augmented state
        self.stored_state_dim = self.state_dim + self.num_actions
        self.train_buffer = self.PGTrainBuffer(self.stored_state_dim, self.num_actions, self.batch_size, self.device)
        self.num_heads = params.get('num_heads', 8)
        self.k_embedding_dim = params.get('k_embedding_dim', 16)
        self.net = LegalAttentionNet(input_dim=self.state_dim, num_actions=self.num_actions,
                    d_model=self.d_model, num_heads=self.num_heads, k_embedding_dim=self.k_embedding_dim,
                    num_layers=params.get('num_layers', 1), average_func=params.get('average_func', 'mlp'),
                    critic=True).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

    def _process_state(self, state, legal_mask):
        """LGAN prepends legal mask — the model uses it to zero illegal action embeddings."""
        return np.concatenate((legal_mask, state), axis=0)

    def choose_action(self, state, legal_mask):
        # LGAN state already includes mask; model handles illegal actions natively.
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.net(state_tensor)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action, dist



