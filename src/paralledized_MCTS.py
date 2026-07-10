import os
os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"

import ray
import math
import random
import time
import pyspiel
import numpy as np
from collections import defaultdict
from open_spiel.python import rl_agent


class MCTSNode:
    __slots__ = ['parent', 'action', 'children', 'visit_count', 'total_reward',
                 'untried_actions', 'player']

    def __init__(self, state, parent=None, action=None):
        self.parent = parent
        self.action = action
        self.children = {}
        self.visit_count = 0
        self.total_reward = 0.0
        self.player = state.current_player()
        self.untried_actions = list(state.legal_actions()) if not state.is_terminal() else []


def mcts_search(state, num_simulations, uct_c, rng):
    """Run UCT MCTS from the given state and return visit counts for root's children."""
    root = MCTSNode(state)

    for _ in range(num_simulations):
        node = root
        sim_state = state.clone()

        # Selection: traverse fully-expanded nodes via UCB1
        while not node.untried_actions and node.children:
            node = _select_child(node, uct_c)
            sim_state.apply_action(node.action)

        # Expansion: add one child for an untried action
        if node.untried_actions:
            action = rng.choice(node.untried_actions)
            node.untried_actions.remove(action)
            sim_state.apply_action(action)
            child = MCTSNode(sim_state, parent=node, action=action)
            node.children[action] = child
            node = child

        # Simulation: random rollout to terminal
        rollout_state = sim_state.clone()
        while not rollout_state.is_terminal():
            rollout_state.apply_action(rng.choice(rollout_state.legal_actions()))
        returns = rollout_state.returns()

        # Backpropagation: reward from the perspective of the player who chose the action
        while node is not None:
            node.visit_count += 1
            if node.parent is not None:
                node.total_reward += returns[node.parent.player]
            node = node.parent

    return {action: child.visit_count for action, child in root.children.items()}


def _select_child(node, uct_c):
    """Select child with highest UCB1 value."""
    log_parent = math.log(node.visit_count)
    best_child = None
    best_value = -float('inf')
    for child in node.children.values():
        value = (child.total_reward / child.visit_count
                 + uct_c * math.sqrt(log_parent / child.visit_count))
        if value > best_value:
            best_value = value
            best_child = child
    return best_child


@ray.remote(num_cpus=1)
class MCTSRootWorker:
    """Ray actor: runs independent MCTS search on a deserialized game state."""

    def __init__(self, worker_id, sims_per_worker, uct_c=2.0, random_seed=0):
        self.worker_id = worker_id
        self.num_simulations = sims_per_worker
        self.uct_c = uct_c
        self.rng = random.Random(random_seed + worker_id)

    def search(self, serialized_state):
        _, state = pyspiel.deserialize_game_and_state(serialized_state)
        return mcts_search(state, self.num_simulations, self.uct_c, self.rng)


class RootParallelMCTSAgent:
    """Root-parallel MCTS agent using Ray, compatible with OpenSpiel rl_environment."""

    def __init__(self, game, player_id, num_workers=4, total_simulations=1000,
                 uct_c=2.0, random_seed=0):
        num_workers = max(1, int(num_workers))
        if not ray.is_initialized():
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                log_to_driver=False,
            )

        self.player_id = player_id
        self.num_actions = game.num_distinct_actions()
        base_sims_per_worker = total_simulations // num_workers
        simulation_remainder = total_simulations % num_workers

        self.workers = [
            MCTSRootWorker.remote(
                worker_id=i,
                sims_per_worker=base_sims_per_worker + (1 if i < simulation_remainder else 0),
                uct_c=uct_c,
                random_seed=random_seed
            )
            for i in range(num_workers)
        ]

    def step(self, time_step, is_evaluation=False):
        if time_step.last():
            return rl_agent.StepOutput(action=None, probs=[])

        serialized = time_step.observations["serialized_state"]
        futures = [w.search.remote(serialized) for w in self.workers]
        results = ray.get(futures)

        # Aggregate visit counts from all workers
        aggregated = defaultdict(int)
        for counts in results:
            for action, count in counts.items():
                aggregated[action] += count

        best_action = max(aggregated, key=aggregated.get)

        probs = np.zeros(self.num_actions)
        total = sum(aggregated.values())
        if total > 0:
            for action, count in aggregated.items():
                probs[action] = count / total

        return rl_agent.StepOutput(action=best_action, probs=probs)

    def close(self):
        """Kill all MCTS worker actors to free Ray resources."""
        for w in self.workers:
            ray.kill(w)
        self.workers = []


if __name__ == "__main__":
    from open_spiel.python import rl_environment

    game = pyspiel.load_game("breakthrough(rows=8,columns=8)")
    cpu_count = os.cpu_count() or 1
    total_simulations = 1200
    benchmark_steps = 6
    worker_candidates = []
    for worker_count in [1, 2, 4, 8, 16, cpu_count]:
        worker_count = min(worker_count, cpu_count)
        if worker_count not in worker_candidates:
            worker_candidates.append(worker_count)

    print(f"Game: breakthrough(rows=8,columns=8)")
    print(f"CPU count: {cpu_count}")
    print(f"Total simulations per decision: {total_simulations}")
    print(f"Benchmark steps per setting: {benchmark_steps}")
    print("=" * 80)

    baseline_avg = None
    for worker_count in worker_candidates:
        if ray.is_initialized():
            ray.shutdown()
        env = rl_environment.Environment(game, include_full_state=True)
        agent = RootParallelMCTSAgent(
            game=game,
            player_id=0,
            num_workers=worker_count,
            total_simulations=total_simulations,
            random_seed=0,
        )
        time_step = env.reset()
        step_times = []
        action_list = []
        for _ in range(benchmark_steps):
            if time_step.last():
                time_step = env.reset()
            start_time = time.perf_counter()
            output = agent.step(time_step, is_evaluation=True)
            elapsed = time.perf_counter() - start_time
            step_times.append(elapsed)
            action_list.append(output.action)
            time_step = env.step([output.action])
        total_time = sum(step_times)
        avg_time = total_time / len(step_times)
        if baseline_avg is None:
            baseline_avg = avg_time
        speedup = baseline_avg / avg_time if avg_time > 0 else float('inf')
        print(
            f"workers={worker_count:>2} | total_time={total_time:>7.3f}s | "
            f"avg_step={avg_time:>6.3f}s | speedup={speedup:>5.2f}x | "
            f"actions={action_list}"
        )

    print("=" * 80)
    print("Benchmark finished.")
    ray.shutdown()