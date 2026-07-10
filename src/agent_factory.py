"""Agent factory — centralized agent creation for DQN and A2C agent types."""

from .DQNAgents import (
    LGAN_DQNAgent, Unmasked_DQNAgent, Masked_DQNAgent, ResNetDQNAgent, CNNDQNAgent
)
from .A2CAgents import (
    LGAN_A2CAgent, A2CAgent, CNNA2CAgent, ResNetA2CAgent
)


def create_agent(agent_class_name, params):
    """Create an RL agent by class name. Supports both DQN and A2C variants."""
    match agent_class_name:
        # DQN variants
        case 'LGAN_DQN':
            return LGAN_DQNAgent(params)
        case 'Unmasked_DQN':
            return Unmasked_DQNAgent(params)
        case 'Masked_DQN':
            return Masked_DQNAgent(params)
        case 'RES_DQN':
            return ResNetDQNAgent(params)
        case 'CNN_DQN':
            return CNNDQNAgent(params)
        # A2C variants
        case 'LGAN_A2C':
            return LGAN_A2CAgent(params)
        case 'A2C':
            return A2CAgent(params)
        case 'CNN_A2C':
            return CNNA2CAgent(params)
        case 'RES_A2C':
            return ResNetA2CAgent(params)
        case _:
            raise ValueError(f"Unknown agent: {agent_class_name}")
