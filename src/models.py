"""Pure neural network model definitions for LGAN4.

All nn.Module subclasses live here, separated from RL agent logic.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Positional Encoding (module-level utilities) ───────────────────────────

def build_sincos_pe(input_dim, d_pe):
    """1D sinusoidal positional encoding for flat state vectors."""
    assert d_pe % 2 == 0, "d_pe must be even for sin+cos"
    pos = torch.arange(input_dim).unsqueeze(1)                      # (input_dim, 1)
    i = torch.arange(d_pe // 2).unsqueeze(0)                        # (1, d_pe//2)
    base = 2 * input_dim
    angle = pos / (base ** (2 * i / d_pe))                          # (input_dim, d_pe//2)
    pe = torch.zeros(input_dim, d_pe)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe.unsqueeze(0)                                          # (1, input_dim, d_pe)


def build_sincos_pe_3d(input_dim, d_pe, num_layers):
    """3D sinusoidal positional encoding for grid games (layer, row, col)."""
    assert d_pe > 4, "check d_pe."
    assert (d_pe - 4) % 2 == 0, "check d_pe."
    assert input_dim % num_layers == 0, "input_dim must be divisible by num_layer."
    layer_size = input_dim // num_layers
    grid_size_float = math.sqrt(layer_size)
    assert grid_size_float == int(grid_size_float), "Each layer's size must be a perfect square."
    grid_size = int(grid_size_float)

    d_layer = 4
    d_remain = d_pe - d_layer
    d_x = d_remain // 2
    d_y = d_remain // 2
    pe_z = build_sincos_pe(num_layers, d_layer).squeeze(0)   # (L, d_layer)
    pe_x = build_sincos_pe(grid_size, d_x).squeeze(0)        # (H, d_x)
    pe_y = build_sincos_pe(grid_size, d_y).squeeze(0)        # (W, d_y)
    pe_z = pe_z[:, None, None, :].expand(num_layers, grid_size, grid_size, d_layer)
    pe_x = pe_x[None, :, None, :].expand(num_layers, grid_size, grid_size, d_x)
    pe_y = pe_y[None, None, :, :].expand(num_layers, grid_size, grid_size, d_y)

    pe = torch.cat([pe_z, pe_x, pe_y], dim=-1)  # (L, H, W, d_pe)
    pe = pe.reshape(1, input_dim, d_pe)         # flatten to (1, input_dim, d_pe)
    return pe


# ─── MLP-based models ───────────────────────────────────────────────────────

class MLP(nn.Module):
    """Simple 3-layer MLP for DQN value head (no internal mask-stripping)."""
    def __init__(self, input_dim, d_model, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class ActorCriticNet(nn.Module):
    """MLP actor-critic with shared backbone, separate actor/value heads."""
    def __init__(self, state_dim, num_actions, d_model=128):
        super().__init__()
        self.num_actions = num_actions
        self.shared_base = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(d_model, num_actions)
        self.critic_head = nn.Linear(d_model, 1)

    def forward(self, state):
        # State arrives clean (no mask prepended).
        base_output = self.shared_base(state)
        logits = self.actor_head(base_output)
        state_value = self.critic_head(base_output).squeeze(-1)
        return logits, state_value


class CNNNet(nn.Module):
    """CNN for DQN (Q-value output, no internal mask-stripping — caller handles it)."""
    def __init__(self, input_dim, num_layers, grid_size, d_model, output_dim):
        super().__init__()
        self.num_layers = num_layers
        self.grid_size = grid_size
        self.conv_base = nn.Sequential(
            nn.Conv2d(num_layers, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        conv_out_h = grid_size // 2
        conv_out_w = grid_size // 2
        flattened_size = 64 * conv_out_h * conv_out_w
        self.fc = nn.Sequential(
            nn.Linear(flattened_size, d_model),
            nn.ReLU(),
            nn.Dropout(p=0.3),
        )
        self.output = nn.Linear(d_model, output_dim)

    def forward(self, x):
        x = x.view(-1, self.num_layers, self.grid_size, self.grid_size)
        conv_out = self.conv_base(x)
        fc_out = self.fc(conv_out.view(conv_out.size(0), -1))
        return self.output(fc_out)


class CNNActorCriticNet(nn.Module):
    """CNN actor-critic for grid games."""
    def __init__(self, num_actions, num_layers, grid_size, d_model=128):
        super().__init__()
        self.num_layers = num_layers
        self.grid_size = grid_size
        self.num_actions = num_actions
        self.conv_base = nn.Sequential(
            nn.Conv2d(num_layers, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        conv_out_h = grid_size // 2
        conv_out_w = grid_size // 2
        flattened_size = 64 * conv_out_h * conv_out_w
        self.shared_fc = nn.Sequential(
            nn.Linear(flattened_size, d_model),
            nn.ReLU(),
            nn.Dropout(p=0.3),
        )
        self.actor_head = nn.Linear(d_model, num_actions)
        self.critic_head = nn.Linear(d_model, 1)

    def forward(self, state):
        # State arrives clean (no mask prepended) — mask stripping was moved to the agent level.
        reshaped_state = state.view(-1, self.num_layers, self.grid_size, self.grid_size)
        conv_features = self.conv_base(reshaped_state)
        flattened_features = conv_features.view(conv_features.size(0), -1)
        shared_output = self.shared_fc(flattened_features)
        logits = self.actor_head(shared_output)
        state_value = self.critic_head(shared_output).squeeze(-1)
        return logits, state_value


# ─── ResNet-based models ────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """Residual conv block with skip connection. Shared by ResNet and ResNetActorCriticNet."""
    def __init__(self, num_filters):
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """ResNet CNN for DQN (Q-value output, no internal mask-stripping)."""
    def __init__(self, num_actions, in_channels, height, width, num_res_blocks, d_model=128):
        super().__init__()
        self.num_actions = num_actions
        self.in_channels = in_channels
        self.height = height
        self.width = width
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, d_model, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(),
        )
        res_blocks = [ResidualBlock(d_model) for _ in range(num_res_blocks)]
        self.res_body = nn.Sequential(*res_blocks)

        with torch.no_grad():
            dummy_input = torch.zeros(1, in_channels, height, width)
            dummy_output = self.res_body(self.stem(dummy_input))
            flattened_size = dummy_output.view(1, -1).size(1)

        self.output = nn.Linear(flattened_size, self.num_actions)

    def forward(self, board_state):
        reshaped_board = board_state.view(
            -1, self.in_channels, self.height, self.width
        )
        stem_out = self.stem(reshaped_board)
        res_out = self.res_body(stem_out)
        flattened_output = res_out.view(res_out.size(0), -1)
        q_pred = self.output(flattened_output)
        return q_pred


class ResNetActorCriticNet(nn.Module):
    """ResNet CNN for A2C (actor+critic heads, internal mask-stripping)."""
    def __init__(self, num_actions, in_channels, height, width, num_res_blocks, d_model=128):
        super().__init__()
        self.num_actions = num_actions
        self.in_channels = in_channels
        self.height = height
        self.width = width
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, d_model, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(),
        )
        res_blocks = [ResidualBlock(d_model) for _ in range(num_res_blocks)]
        self.res_body = nn.Sequential(*res_blocks)

        with torch.no_grad():
            dummy_input = torch.zeros(1, in_channels, height, width)
            dummy_output = self.res_body(self.stem(dummy_input))
            flattened_size = dummy_output.view(1, -1).size(1)

        self.actor_head = nn.Linear(flattened_size, num_actions)
        self.critic_head = nn.Linear(flattened_size, 1)

    def forward(self, flat_state):
        # State arrives clean (no mask prepended).
        reshaped_board = flat_state.view(
            -1, self.in_channels, self.height, self.width
        )
        stem_out = self.stem(reshaped_board)
        res_out = self.res_body(stem_out)
        flattened_output = res_out.view(res_out.size(0), -1)
        logits = self.actor_head(flattened_output)
        state_value = self.critic_head(flattened_output)
        return logits, state_value


# ─── LGAN Attention model ───────────────────────────────────────────────────

class LegalAttentionNet(nn.Module):
    """Cross-attention between legal actions (queries) and board features (keys/values).

    Unified for DQN (critic=False, returns Q-values only) and A2C (critic=True,
    returns logits + state_value).
    """
    def __init__(self, input_dim, num_actions, d_model=512, num_heads=8,
                 k_embedding_dim=16, num_layers=1, average_func='mlp',
                 critic=False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_actions = num_actions
        self.input_dim = input_dim
        self.d_model = d_model
        self.k_proj = nn.Linear(1 + k_embedding_dim, d_model)
        self.temperature1 = math.sqrt(d_model)
        self.d_head = d_model // num_heads
        self.num_heads = num_heads
        self.q_embedding = nn.Embedding(num_actions, d_model)
        self.register_buffer('action_indices', torch.arange(num_actions))
        self.head_mlp = nn.Linear(num_heads, 1, bias=False)
        nn.init.constant_(self.head_mlp.weight, 1.0)

        # Positional encoding
        if num_layers == 0:
            raise NotImplementedError("learnable PE does not work, forbidden for now.")
            self.k_embedding = nn.Embedding(input_dim, k_embedding_dim).weight
        elif num_layers == 1:
            self.register_buffer("k_embedding", build_sincos_pe(input_dim, k_embedding_dim))
        else:
            self.register_buffer("k_embedding", build_sincos_pe_3d(input_dim, k_embedding_dim, num_layers))

        # Head aggregation
        if average_func == 'mean':
            self.average_func = lambda x: torch.mean(x, dim=-1)
        elif average_func == 'mlp':
            self.average_func = lambda x: self.head_mlp(torch.relu(x)).squeeze(-1)

        # Optional critic head (A2C mode)
        self.critic = critic
        if critic:
            self.critic_1 = nn.Linear(d_model, 1)
            self.critic_2 = nn.Linear(input_dim, 1)

    def forward(self, x):
        # B: batch size
        # S: length of the input (state features only, input_dim - num_actions? No — see below)
        #    Actually x has shape (B, input_dim) where input_dim = num_actions + state_features.
        #    The state features S = input_dim (the PE is built over the full input_dim).
        # A: number of actions
        # d_model: number of latent variables
        # h: number of heads
        # d_head: d_model // h

        if x.dim() == 1:
            x = x.unsqueeze(0)                                                                          # inference

        batch_size = x.size(0)
        legal_mask = x[:, :self.num_actions]                                                            # (B, A)

        # Queries: action embeddings, zeroed for illegal actions
        Q = self.q_embedding(self.action_indices).unsqueeze(0).expand(batch_size, -1, -1)               # (B, A, d_model)
        Q = Q * legal_mask.unsqueeze(-1)                                                                # (B, A, d_model)
        Q = Q.reshape(batch_size, self.num_actions, self.num_heads, self.d_head).transpose(1, 2)        # (B, h, A, d_head)

        # Keys: state features + positional encoding
        K = x[:, self.num_actions:].unsqueeze(-1)                                                       # (B, S, 1)
        K_pos_vectors = self.k_embedding.repeat(batch_size, 1, 1)                                       # (B, S, k_embedding_dim)
        K = torch.cat([K, K_pos_vectors], dim=-1)                                                       # (B, S, 1 + k_embedding_dim)
        K_proj = self.k_proj(K)                                                                         # (B, S, d_model) — preserved for critic
        K_attn = K_proj.reshape(batch_size, self.num_heads, self.d_head, -1)                            # (B, h, d_head, S)

        # Scaled dot-product attention
        attn_scores = torch.matmul(Q, K_attn) / self.temperature1                                       # (B, h, A, S)
        attn_scores = attn_scores.permute(0, 2, 3, 1)                                                   # (B, A, S, h)
        attn_weights = torch.relu(self.average_func(attn_scores))                                       # (B, A, S)

        # Aggregate values weighted by attention
        V = x[:, self.num_actions:].unsqueeze(-1)                                                       # (B, S, 1)
        z = torch.relu(torch.matmul(attn_weights, V).squeeze(-1))                                       # (B, A)
        z = z + legal_mask * 1e-8
        logits = torch.log(z)                                                                            # (B, A)
        # log(z) serves two purposes:
        #  - DQN: maps [0,∞) → (-∞,∞) for MSE Q-value regression
        #  - A2C: illegal actions → -inf, so softmax(log(z)) ∝ z (linear proportion)

        if self.critic:
            state_value = torch.relu(self.critic_1(K_proj)).squeeze(-1)                                 # (B, S)
            state_value = self.critic_2(state_value).squeeze(-1)                                        # (B,)
            return logits, state_value

        return logits

    def get_attn_weights(self, x):
        """Return attention weights (A, S) for a single state vector (inference only)."""
        # shape(x) = (S, )
        legal_mask = x[:self.num_actions].unsqueeze(-1)                                                 # (A, 1)
        action_indices = torch.arange(self.num_actions, device=x.device)
        Q = self.q_embedding(action_indices)
        Q = Q * legal_mask
        Q = Q.reshape(self.num_actions, self.num_heads, self.d_head).permute(1, 0, 2)                   # (h, A, d_head)

        K = x[self.num_actions:].unsqueeze(-1)                                                          # (S, 1)
        K_pos_vectors = self.k_embedding.squeeze(0)
        K = torch.cat([K, K_pos_vectors], dim=-1)                                                       # (S, 1 + k_embedding_dim)
        K = self.k_proj(K)                                                                              # (S, d_model)
        K = K.reshape(self.num_heads, self.d_head, -1)                                                  # (h, d_head, S)

        attn_scores = torch.matmul(Q, K) / self.temperature1                                            # (h, A, S)
        attn_scores = attn_scores.permute(1, 2, 0)                                                      # (A, S, h)
        attn_weights = torch.relu(self.average_func(attn_scores))                                       # (A, S)
        return attn_weights.detach().cpu().numpy()
