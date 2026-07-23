"""Helpers for switching agent models between training and evaluation modes."""

from contextlib import contextmanager


def _agent_model(agent):
    if hasattr(agent, 'policy_net'):
        return agent.policy_net
    return getattr(agent, 'net', None)


@contextmanager
def agents_in_eval_mode(agents):
    """Set available agent models to eval mode and restore prior modes."""
    models_and_modes = []
    for agent in agents:
        model = _agent_model(agent)
        if model is not None:
            models_and_modes.append((model, model.training))
            model.eval()
    try:
        yield
    finally:
        for model, was_training in models_and_modes:
            model.train(was_training)
