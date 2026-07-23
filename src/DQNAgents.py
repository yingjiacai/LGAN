import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from open_spiel.python import rl_agent

from .models import MLP, ResNet, CNNNet, LegalAttentionNet

class DQNAgent:
    def __init__(self, params):
        """
        params: dict, contains the parameters for the agent
        """
        print("Initializing " + type(self).__name__ + " with parameters:", params)
        self.game = params.get('game', None)                  # e.g. "othello", "breakthrough(rows=8,columns=8)"
        self.player_id = params.get('player_id', None) # None means agent needs to get the player_id from the environment
        self.num_actions = params.get('num_actions', 9)
        self.state_dim = params.get('state_dim', 27)
        self.gamma = params.get('gamma', 0.99)
        self.epsilon_start = params.get('epsilon_start', 1)
        self.epsilon_decay_duration  = params.get('epsilon_decay_duration', int(1e5))
        self.epsilon_end = params.get('epsilon_end', 0.1)
        self.buffer_size = params.get('buffer_size', 10000)
        self.min_buffer_size_to_learn = params.get('min_buffer_size_to_learn', 1000)
        self.batch_size = params.get('batch_size', 128)
        self.d_model = params.get('d_model', 64)
        self.lr = params.get('lr', 0.001)
        self.train_interval = params.get('train_interval', 10) # every x step
        self.target_net_update_interval = params.get('target_net_update_interval', 1000) # every x step
        self.step_counter = 0
        self.train_counter = 0
        self.device = torch.device(params.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        # stored_state_dim: size of state vector that flows through the agent.
        # Base (MLP/CNN): clean state_dim. LGAN subclasses override to state_dim + num_actions.
        self.stored_state_dim = self.state_dim
        self._fix_othello = 'othello' in str(self.game) if self.game else False
        self.buffer = self.DQNbuffer(self.stored_state_dim, self.num_actions, self.buffer_size, self.batch_size, self.device)

        self.loss = nn.MSELoss(reduction='mean')
        self.loss_history = []
        self.q_max_history = []
        self.q_min_history = []
        self.q_mean_history = []
        self.last_move_buffer = {'id': None, 'state': None, 'action': None, 'next_state': None, 'reward': None, 'done': None}
        # for step in OpenSpiel, we need to store the data of the last step


    def _process_state(self, state, legal_mask):
        """Override to control how legal_mask is combined with state.
        Default (MLP/CNN): return clean state — mask is passed separately.
        LGAN override: return np.concatenate((legal_mask, state)).
        """
        return state

    def add_to_train_buff(self, state, action, reward, next_state, done, legal_mask=None, next_legal_mask=None):
        self.buffer.add(state=state, action=action, next_state=next_state, reward=reward, done=done,
                        legal_mask=legal_mask, next_legal_mask=next_legal_mask)
        self.step_counter += 1
        if self.step_counter < self.min_buffer_size_to_learn:
            return
        if self.step_counter % self.train_interval == 0:
            self.train()
        if self.step_counter % self.target_net_update_interval == 0:
            self.update_target_net()

    def get_epsilon(self, power=1.0):
        """
        Returns the evaluation or decayed epsilon value. 
        modified from open_spiel/open_spiel/python/jax/dqn.py
        """
        decay_steps = min(self.step_counter, self.epsilon_decay_duration)
        decayed_epsilon = (
            self.epsilon_end + (self.epsilon_start - self.epsilon_end) *
            (1 - decay_steps / self.epsilon_decay_duration) ** power)
        return decayed_epsilon

    def choose_action(self, state, deterministic=False):
        raise NotImplementedError
    
    def train(self):
        raise NotImplementedError("Subclasses must override train()")

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def save_model(self, path='model.pth'):
        torch.save(self.policy_net.state_dict(), path)

    def load_model(self, path='model.pth'):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.policy_net.to(self.device)

    def step(self, time_step, is_evaluation=False):
        '''
        time_step: open_spiel.python.TimeStep
        '''
        # Observation is always fixed at player 0's perspective.
        # For Othello, player 1's observation is flipped back to p0 view below.
        if time_step.last():
            if is_evaluation:
                return
            self.last_move_buffer['next_state'] = np.ones(self.stored_state_dim, dtype=np.float32) * 1
            # there must have legal actions, otherwise the net will output NaN
            self.last_move_buffer['reward'] = time_step.rewards[self.player_id]
            self.last_move_buffer['done'] = 1
            self.add_to_train_buff(
                state=self.last_move_buffer['state'],
                action=self.last_move_buffer['action'],
                next_state=self.last_move_buffer['next_state'],
                reward=self.last_move_buffer['reward'],
                done=self.last_move_buffer['done'],
                legal_mask=self.last_move_buffer.get('legal_mask'),
                next_legal_mask=self.last_move_buffer.get('legal_mask'),  # terminal: same mask
            )
            self.last_move_buffer['state'] = None # reset for the next trajectory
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
        if is_evaluation:
            action = self.choose_action(state=state, legal_mask=legal_mask, deterministic=True)
            probs = np.zeros(self.num_actions)
            probs[action] = 1.0
            return rl_agent.StepOutput(action=action, probs=probs)
        action = self.choose_action(state, legal_mask)
        probs = np.zeros(self.num_actions)
        probs[action] = 1.0

        if self.last_move_buffer['state'] is not None:
            self.last_move_buffer['next_state'] = state
            self.last_move_buffer['next_legal_mask'] = legal_mask
            self.last_move_buffer['reward'] = time_step.rewards[self.player_id]
            self.last_move_buffer['done'] = 0
            if not is_evaluation:
                self.add_to_train_buff(
                    state=self.last_move_buffer['state'],
                    action=self.last_move_buffer['action'],
                    next_state=self.last_move_buffer['next_state'],
                    reward=self.last_move_buffer['reward'],
                    done=self.last_move_buffer['done'],
                    legal_mask=self.last_move_buffer.get('legal_mask'),
                    next_legal_mask=self.last_move_buffer.get('next_legal_mask'),
                )
        self.last_move_buffer['state'] = state
        self.last_move_buffer['legal_mask'] = legal_mask
        self.last_move_buffer['action'] = action
        return rl_agent.StepOutput(action=action, probs=probs)

    class DQNbuffer:
        def __init__(self, stored_state_dim, num_actions, buffer_size, batch_size, device):
            self.batch_size = batch_size
            self.device = device
            self.count = 0
            self.index = 0
            self.states = np.zeros((buffer_size, stored_state_dim), dtype=np.float32)
            self.next_states = np.zeros((buffer_size, stored_state_dim), dtype=np.float32)
            self.actions = np.zeros((buffer_size,), dtype=np.int32)
            self.rewards = np.zeros((buffer_size,), dtype=np.float32)
            self.dones = np.zeros((buffer_size,), dtype=np.float32)
            self.legal_masks = np.zeros((buffer_size, num_actions), dtype=np.float32)
            self.next_legal_masks = np.zeros((buffer_size, num_actions), dtype=np.float32)

        def add(self, state, action, next_state, reward, done, legal_mask=None, next_legal_mask=None):
            self.states[self.index, :] = np.asarray(state)
            self.next_states[self.index, :] = np.asarray(next_state)
            self.actions[self.index] = action
            self.rewards[self.index] = reward
            self.dones[self.index] = done
            if legal_mask is not None:
                self.legal_masks[self.index, :] = np.asarray(legal_mask)
            if next_legal_mask is not None:
                self.next_legal_masks[self.index, :] = np.asarray(next_legal_mask)
            self.count += 1
            self.index += 1
            self.index = self.index % len(self.rewards)

        def clear(self):
            self.count = 0
            self.index = 0

        def get(self):
            assert self.count >= self.batch_size, "Not enough data in buffer"
            indices = np.random.choice(min(self.count, len(self.rewards)), self.batch_size)
            states = torch.tensor(self.states[indices, :], dtype=torch.float32, device=self.device)
            next_states = torch.tensor(self.next_states[indices, :], dtype=torch.float32, device=self.device)
            actions = torch.tensor(self.actions[indices], dtype=torch.long, device=self.device)
            rewards = torch.tensor(self.rewards[indices], dtype=torch.float32, device=self.device)
            dones = torch.tensor(self.dones[indices], dtype=torch.float32, device=self.device)  # 1.0 if done else 0.0
            legal_masks = torch.tensor(self.legal_masks[indices, :], dtype=torch.bool, device=self.device)
            next_legal_masks = torch.tensor(
                self.next_legal_masks[indices, :], dtype=torch.bool, device=self.device)
            return (states, next_states, actions, rewards, dones,
                    legal_masks, next_legal_masks)

class Unmasked_DQNAgent(DQNAgent):
    def __init__(self, params):
        super().__init__(params)
        self.policy_net = MLP(self.state_dim, self.d_model, self.num_actions).to(self.device)
        self.target_net = copy.deepcopy(self.policy_net)
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.lr)
       
    def train(self):
        # DDQN: next action is selected by policy_net, value is from target_net
        states, next_states, actions, rewards, dones, _, _ = self.buffer.get()
        self.optimizer.zero_grad()
        q_pred = self.policy_net(states)[np.arange(self.batch_size), actions]
        with torch.no_grad():
            q_next_policy = self.policy_net(next_states)
            next_actions = torch.argmax(q_next_policy, dim=1)
            q_next_target = self.target_net(next_states)
            q_next_pred = q_next_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
        q_target = rewards + self.gamma * q_next_pred * (1 - dones)
        loss = self.loss(q_pred, q_target).to(self.device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.train_counter += 1
        self.loss_history.append(loss.item())
        self.q_max_history.append(q_pred.max().item())
        self.q_min_history.append(q_pred.min().item())
        self.q_mean_history.append(q_pred.mean().item())

    def choose_action(self, state, legal_mask, deterministic=False):
        legal_actions = np.nonzero(legal_mask)[0]
        if not deterministic and random.random() < self.get_epsilon():
            action = random.choice(legal_actions)
        else:
            state_tensor = torch.tensor(state, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                q_vals = self.policy_net(state_tensor).flatten()
            legal_mask_tensor = torch.tensor(legal_mask, dtype=torch.bool, device=self.device)
            q_vals.masked_fill_(~legal_mask_tensor, float('-inf'))
            action = torch.argmax(q_vals).item()
        return action

class Masked_DQNAgent(Unmasked_DQNAgent):
    def __init__(self, params):
        super().__init__(params)

    def train(self):
        # DDQN: next action is selected by policy_net, value is from target_net
        states, next_states, actions, rewards, dones, _, next_legal_masks = self.buffer.get()
        self.optimizer.zero_grad()
        q_pred = self.policy_net(states)[np.arange(self.batch_size), actions]
        with torch.no_grad():
            q_next_policy = self.policy_net(next_states)
            q_next_policy[~next_legal_masks] = float('-inf')
            next_actions = torch.argmax(q_next_policy, dim=1)
            q_next_target = self.target_net(next_states)
            q_next_pred = q_next_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
        q_target = rewards + self.gamma * q_next_pred * (1 - dones)
        loss = self.loss(q_pred, q_target).to(self.device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.train_counter += 1
        self.loss_history.append(loss.item())
        self.q_max_history.append(q_pred.max().item())
        self.q_min_history.append(q_pred.min().item())
        self.q_mean_history.append(q_pred.mean().item())

class ResNetDQNAgent(Masked_DQNAgent):
    def __init__(self, params: dict = None):
        super().__init__(params)
        self.in_channels = params.get('num_layers', 4)
        self.height = int(math.sqrt((self.state_dim // self.in_channels)))
        self.width = int(math.sqrt((self.state_dim // self.in_channels)))
        self.num_res_blocks = params.get('num_res_blocks', 6)
        
        self.policy_net = ResNet(
            num_actions=self.num_actions,
            in_channels=self.in_channels,
            height=self.height,
            width=self.width,
            num_res_blocks=self.num_res_blocks,
            d_model=self.d_model
        ).to(self.device)
        self.target_net = copy.deepcopy(self.policy_net)
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.lr)

class CNNDQNAgent(Masked_DQNAgent):
    def __init__(self, params: dict = None):
        super().__init__(params)
        self.num_layers = params.get('num_layers', 4)
        self.grid_size = int(math.sqrt(self.state_dim // self.num_layers))

        self.policy_net = CNNNet(
            input_dim=self.state_dim,
            num_layers=self.num_layers,
            grid_size=self.grid_size,
            d_model=self.d_model,
            output_dim=self.num_actions,
        ).to(self.device)
        self.target_net = copy.deepcopy(self.policy_net)
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.lr)


class LGAN_DQNAgent(DQNAgent):
    def __init__(self, params):
        super().__init__(params)
        # LGAN stores augmented state (legal_mask + observation)
        self.stored_state_dim = self.state_dim + self.num_actions
        self.buffer = self.DQNbuffer(self.stored_state_dim, self.num_actions, self.buffer_size, self.batch_size, self.device)
        self.num_heads = params.get('num_heads', 8)
        self.k_embedding_dim = params.get('k_embedding_dim', 16)
        self.policy_net = LegalAttentionNet(input_dim=self.state_dim, num_actions=self.num_actions,
                    d_model=self.d_model, num_heads=self.num_heads, k_embedding_dim=self.k_embedding_dim,
                    num_layers=params.get('num_layers', 1), average_func=params.get('average_func', 'mlp')).to(self.device)
        self.target_net = copy.deepcopy(self.policy_net)
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.lr)

    def _process_state(self, state, legal_mask):
        """LGAN prepends legal mask — the model uses it to zero illegal action embeddings."""
        return np.concatenate((legal_mask, state), axis=0)

    def choose_action(self, state, legal_mask, deterministic=False):
        # LGAN state already includes legal_mask via _process_state;
        # the model handles illegal actions natively (→ -inf via log).
        if not deterministic and random.random() < self.get_epsilon():
            legal_actions = np.nonzero(legal_mask)[0]
            action = random.choice(legal_actions)
        else:
            state_tensor = torch.tensor(state, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                q_val = self.policy_net(state_tensor)
            action = torch.argmax(q_val).item()
        return action

    def train(self):
        # Buffer stores augmented state (legal_mask + observation).
        states, next_states, actions, rewards, dones, _, _ = self.buffer.get()
        self.optimizer.zero_grad()
        q_pred = self.policy_net(states)[np.arange(self.batch_size), actions]
        with torch.no_grad():
            next_actions = torch.argmax(self.policy_net(next_states), dim=1)
            q_next_pred = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
        q_target = rewards + self.gamma * q_next_pred * (1 - dones)
        loss = self.loss(q_pred, q_target).to(self.device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.train_counter += 1
        self.loss_history.append(loss.item())
        self.q_max_history.append(q_pred.max().item())
        self.q_min_history.append(q_pred.min().item())
        self.q_mean_history.append(q_pred.mean().item())


