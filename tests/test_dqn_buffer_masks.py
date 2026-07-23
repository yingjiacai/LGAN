import unittest

try:
    import numpy as np
    import torch
    from src.DQNAgents import DQNAgent, Masked_DQNAgent
except ModuleNotFoundError as exc:  # Allow lightweight source check environments.
    np = None
    torch = None
    DQNAgent = None
    Masked_DQNAgent = None
    MISSING_DEPENDENCY = str(exc)
else:
    MISSING_DEPENDENCY = None


@unittest.skipIf(DQNAgent is None, f"ML dependencies unavailable: {MISSING_DEPENDENCY}")
class DQNBufferMaskTest(unittest.TestCase):
    def test_current_and_next_legal_masks_are_stored_separately(self):
        buffer = DQNAgent.DQNbuffer(
            stored_state_dim=2,
            num_actions=3,
            buffer_size=1,
            batch_size=1,
            device=torch.device('cpu'),
        )
        buffer.add(
            state=np.array([1.0, 0.0], dtype=np.float32),
            action=0,
            next_state=np.array([0.0, 1.0], dtype=np.float32),
            reward=0.0,
            done=0.0,
            legal_mask=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            next_legal_mask=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )

        *_, current_mask, next_mask = buffer.get()
        self.assertTrue(torch.equal(current_mask[0], torch.tensor([True, False, False])))
        self.assertTrue(torch.equal(next_mask[0], torch.tensor([False, True, False])))

    def test_masked_training_uses_next_state_legal_mask(self):
        class FixedNet(torch.nn.Module):
            def __init__(self, values):
                super().__init__()
                self.values = torch.nn.Parameter(
                    torch.tensor(values, dtype=torch.float32))

            def forward(self, states):
                return self.values.unsqueeze(0).expand(states.shape[0], -1)

        class FixedBuffer:
            def get(self):
                return (
                    torch.zeros((1, 2)),
                    torch.ones((1, 2)),
                    torch.tensor([0]),
                    torch.tensor([0.0]),
                    torch.tensor([0.0]),
                    torch.tensor([[True, False, False]]),
                    torch.tensor([[False, True, False]]),
                )

        agent = object.__new__(Masked_DQNAgent)
        agent.batch_size = 1
        agent.gamma = 1.0
        agent.device = torch.device('cpu')
        agent.buffer = FixedBuffer()
        agent.policy_net = FixedNet([0.0, 5.0, 0.0])
        agent.target_net = FixedNet([10.0, 20.0, 30.0])
        agent.optimizer = torch.optim.SGD(agent.policy_net.parameters(), lr=0.0)
        agent.loss = torch.nn.MSELoss()
        agent.train_counter = 0
        agent.loss_history = []
        agent.q_max_history = []
        agent.q_min_history = []
        agent.q_mean_history = []

        agent.train()

        self.assertEqual(agent.loss_history, [400.0])


if __name__ == '__main__':
    unittest.main()
