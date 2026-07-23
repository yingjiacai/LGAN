import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).parents[1] / 'src' / 'evaluation.py'
SPEC = importlib.util.spec_from_file_location('evaluation', MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
agents_in_eval_mode = MODULE.agents_in_eval_mode


class FakeModel:
    def __init__(self, training):
        self.training = training

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = mode


class FakeAgent:
    def __init__(self, attr_name, training):
        setattr(self, attr_name, FakeModel(training))


class EvaluationModeTest(unittest.TestCase):
    def test_modes_are_restored(self):
        dqn = FakeAgent('policy_net', training=True)
        a2c = FakeAgent('net', training=False)

        with agents_in_eval_mode([dqn, a2c]):
            self.assertFalse(dqn.policy_net.training)
            self.assertFalse(a2c.net.training)

        self.assertTrue(dqn.policy_net.training)
        self.assertFalse(a2c.net.training)

    def test_modes_are_restored_after_exception(self):
        agent = FakeAgent('policy_net', training=True)

        with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
            with agents_in_eval_mode([agent]):
                self.assertFalse(agent.policy_net.training)
                raise RuntimeError('evaluation failed')

        self.assertTrue(agent.policy_net.training)


if __name__ == '__main__':
    unittest.main()
