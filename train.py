import pandas as pd
import pyspiel
import numpy as np
import random
import os
import torch
from src.agent_factory import create_agent
import json
from src.experiments import *
from open_spiel.python.algorithms import random_agent
from open_spiel.python import rl_environment
from datetime import datetime
import argparse
import hashlib
import ray
import csv

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")


EVAL_SEEDS = list(range(20))

@ray.remote(num_cpus=1)
def _eval_one_seed(model_state, params_dict, seed, num_games, game_str,
                   dqn_pid, mcts_pid, agent_class_name, mcts_sims, num_mcts_workers):
    """Ray task: evaluate one seed's worth of games (DQN agent vs MCTS)."""
    import numpy as np
    import torch
    import pyspiel
    from open_spiel.python import rl_environment
    from src.agent_factory import create_agent
    from src.evaluation import agents_in_eval_mode
    from src.paralledized_MCTS import RootParallelMCTSAgent

    # Deterministic settings (Ray workers don't inherit module-level config)
    torch.use_deterministic_algorithms(True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    g = pyspiel.load_game(game_str)

    # Create agent on CPU (DQN uses policy_net, A2C uses net)
    agent = create_agent(agent_class_name, params_dict)
    model_attr = 'policy_net' if hasattr(agent, 'policy_net') else 'net'
    getattr(agent, model_attr).load_state_dict(model_state)
    agent.player_id = dqn_pid

    # Create MCTS opponent
    mcts = RootParallelMCTSAgent(
        game=g, player_id=mcts_pid,
        num_workers=num_mcts_workers,
        total_simulations=mcts_sims,
        random_seed=seed
    )

    if dqn_pid == 0:
        agents_list = [agent, mcts]
    else:
        agents_list = [mcts, agent]

    env = rl_environment.Environment(g, include_full_state=True)
    p1_rewards = []
    p2_rewards = []
    try:
        with agents_in_eval_mode([agent]):
            for _ in range(num_games):
                ts = env.reset()
                while not ts.last():
                    cur = ts.observations["current_player"]
                    out = agents_list[cur].step(ts, is_evaluation=True)
                    ts = env.step([out.action])
                p1_rewards.append(ts.rewards[0])
                p2_rewards.append(ts.rewards[1])
    finally:
        mcts.close()

    winrate_p1 = float(np.mean(np.array(p1_rewards) > 0))
    winrate_p2 = float(np.mean(np.array(p2_rewards) > 0))
    draw_rate = float(1.0 - winrate_p1 - winrate_p2)

    return {
        'seed': seed,
        'p1_winrate': winrate_p1,
        'p2_winrate': winrate_p2,
        'draw_rate': draw_rate
    }


def run_mcts_evaluation(model_path, params, test_group_size):
    test_group_size = max(1, int(test_group_size))
    max_jobs = min(len(EVAL_SEEDS), test_group_size)
    parallel_jobs = min(max_jobs, params.get('mcts_parallel_jobs', 1))
    games_per_job = test_group_size // max_jobs
    remainder_games = test_group_size % max_jobs

    active_seeds = EVAL_SEEDS[:max_jobs]

    # Determine DQN player from model path (p1 or p2)
    dqn_player_id = 0 if "_p1_" in model_path else 1
    mcts_player_id = 1 - dqn_player_id

    # Build eval params (always CPU)
    game = pyspiel.load_game(params['game'])
    eval_params = dict(params)
    eval_params['device'] = 'cpu'
    eval_params['num_actions'] = game.num_distinct_actions()
    eval_params['state_dim'] = game.observation_tensor_size()

    mcts_simulations = params.get('mcts_simulations', 1000)
    num_mcts_workers = params.get('mcts_workers_per_seed', 4)

    # Load model state dict once, share via Ray object store
    model_file = os.path.join(OUTPUTS_DIR, model_path, "model.pth")
    model_state_dict = torch.load(model_file, map_location='cpu')
    model_ref = ray.put(model_state_dict)
    params_ref = ray.put(eval_params)

    all_results = []
    for batch_start in range(0, len(active_seeds), parallel_jobs):
        batch_seeds = active_seeds[batch_start: batch_start + parallel_jobs]
        futures = []
        for i, seed in enumerate(batch_seeds):
            seed_idx = batch_start + i
            n_games = games_per_job + (1 if seed_idx < remainder_games else 0)
            if n_games <= 0:
                continue
            futures.append(
                _eval_one_seed.remote(
                    model_ref, params_ref, seed, n_games,
                    params['game'], dqn_player_id, mcts_player_id,
                    params['agent'], mcts_simulations, num_mcts_workers
                )
            )
        batch_results = ray.get(futures)
        all_results.extend(batch_results)

    # Write result.csv (backward-compatible format)
    output_dir = os.path.join(OUTPUTS_DIR, model_path)
    os.makedirs(output_dir, exist_ok=True)
    csv_file = os.path.join(output_dir, "result.csv")
    fieldnames = ['p1_winrate', 'p2_winrate', 'draw_rate']
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(all_results, key=lambda x: x['seed']):
            writer.writerow({
                'p1_winrate': r['p1_winrate'],
                'p2_winrate': r['p2_winrate'],
                'draw_rate': r['draw_rate']
            })

def default(params, random_seed=0, folder=None):
    # self-play but two models for two players
    game = pyspiel.load_game(params['game'])
    params['num_actions'] = game.num_distinct_actions()
    params['state_dim'] = game.observation_tensor_size()
    params.setdefault('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    # replay buffer = 20 groups worth of steps
    params['buffer_size'] = params['train_group_size'] * 20
    p1 = create_agent(params['agent'], params)
    p2 = create_agent(params['agent'], params)
    p1.player_id = 0
    p2.player_id = 1
    if 'p1_model' in params.keys():
        p1.load_model(params['p1_model'])
        p1.epsilon_start = 0.1
    if 'p2_model' in params.keys():
        p2.load_model(params['p2_model'])
        p2.epsilon_start = 0.1
    agents = [p1, p2]
    env = rl_environment.Environment(game, include_full_state = True) # MCTS needs include_full_state = True
    train_group_size = params['train_group_size']
    test_group_size = params.get('test_group_size', 1000)
    best_res_p1 = -np.inf
    best_p1_model = None
    best_res_p2 = -np.inf
    best_p2_model = None
    time_stamp_str = datetime.now().strftime("%d_%H_%M_%S")
    patience_counter = 0
    if folder is None:
        folder = time_stamp_str + "/"
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # Initialize Ray once for all MCTS evaluations in this training run
    # Use a short hashed temp dir to avoid AF_UNIX 107-byte path limit
    if not ray.is_initialized():
        temp_dir = f"/tmp/r_{hashlib.md5(folder.encode()).hexdigest()[:8]}"
        ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False,
                 _temp_dir=temp_dir)

    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024**3
        resv = torch.cuda.memory_reserved() / 1024**3
        print(f"[GPU] Start of training — allocated: {alloc:.3f} GB, reserved: {resv:.3f} GB")

    for i in range(30):
        flag = False
        simulate(agents, env, group_size=train_group_size, num_groups=5)

        model_path = folder + params['game'] + "_p1_round_%d" % i
        save_information_breakthrough(agents[0], model_path)
        run_mcts_evaluation(model_path, params, test_group_size=test_group_size)

        csv_file = os.path.join(OUTPUTS_DIR, model_path, "result.csv")
        if not os.path.exists(csv_file):
            raise FileNotFoundError 
        df = pd.read_csv(csv_file)
        avg_p1_winrate = df['p1_winrate'].mean() * 100
        if best_res_p1 < avg_p1_winrate:
            best_res_p1 = avg_p1_winrate
            best_p1_model = model_path
            flag = True

        model_path = folder + params['game'] + "_p2_round_%d" % i
        save_information_breakthrough(agents[1], model_path)
        run_mcts_evaluation(model_path, params, test_group_size=test_group_size)

        csv_file = os.path.join(OUTPUTS_DIR, model_path, "result.csv")
        if not os.path.exists(csv_file):
            raise FileNotFoundError 
        df = pd.read_csv(csv_file)
        avg_p2_winrate = df['p2_winrate'].mean() * 100
        if best_res_p2 < avg_p2_winrate:
            best_res_p2 = avg_p2_winrate
            best_p2_model = model_path
            flag = True
        
        print("Avg_p1_winrate: %.1f" % avg_p1_winrate + "   Avg_p2_winrate: %.1f" %avg_p2_winrate)
        if best_res_p1 == -np.inf and best_res_p2 == -np.inf and i > 5:
            print("Model is not learning, check setting.")

        # Early stopping: tolerate 1 round of no improvement, stop on the 2nd consecutive.
        # Reset counter when improvement is seen (flag=True).
        if flag:
            patience_counter = 0
        elif max(best_res_p1, best_res_p2) >= 0:
            patience_counter += 1
            print(f"No improvement in round {i}. Consecutive patience: {patience_counter}")

        if patience_counter > params.get('early_stop_patience', 1):
            print(f"No improvement for {patience_counter} consecutive rounds, stopping training.")
            print("Best winrate for p1: %.2f, p2: %.2f" % (best_res_p1, best_res_p2))
            print("Best model for p1:", best_p1_model)
            print("Best model for p2:", best_p2_model)
            print("======================End of training.======================")
            break

    if ray.is_initialized():
        ray.shutdown()
    return [best_res_p1, best_res_p2]

def ttt(params, random_seed=0, folder=None):
    # self-play but output ttt information
    game = pyspiel.load_game(params['game'])
    params['num_actions'] = game.num_distinct_actions()
    params['state_dim'] = game.observation_tensor_size()
    params.setdefault('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    # replay buffer = 20 groups worth of steps
    params['buffer_size'] = params['train_group_size'] * 20
    p1 = create_agent(params['agent'], params)
    p2 = create_agent(params['agent'], params)

    p1.player_id = 0
    p2.player_id = 1
    if 'p1_model' in params.keys():
        p1.load_model(params['p1_model'])
        p1.epsilon_start = 0.1
    p2_random = random_agent.RandomAgent(player_id=1, num_actions = game.num_distinct_actions())
    agents = [p1, p2]
    env = rl_environment.Environment(game, include_full_state = True) # MCTS needs include_full_state = True
    train_group_size = params['train_group_size']
    test_group_size = 1000
    best_res_p1 = -np.inf
    time_stamp_str = datetime.now().strftime("%d_%H_%M_%S")
    if folder is None:
        folder = time_stamp_str + "/"
    for i in range(30):
        simulate(agents, env, group_size=train_group_size, num_groups=5)
        [winrate_p1, winrate_p2] = test_p1_vs_p2([p1, p2_random], env, test_group_size=test_group_size, verbose=True)
        if best_res_p1 < winrate_p1 - winrate_p2:
            best_res_p1 = winrate_p1 - winrate_p2
        save_information_TTT(p1, folder + str(i) + "_%.1f" % ((winrate_p1 - winrate_p2) * 100) + "/")
    return [best_res_p1, None]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run self-play experiments.")
    parser.add_argument(
        "--experiment_file",
        type=str,
        default="experiment_setting.json",
        help="Path to the experiment setting JSON file."
    )
    parser.add_argument(
        "--name",
        type=str,
        default="ttt_LGAN",
        help="Experiment name."
    )
    parser.add_argument(
        "--seed",
        type=str,
        default="0",
        help="Seed for random number generators."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="default",
        help="Mode of training (default, ttt)."
    )
    args = parser.parse_args()
    
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(args.seed))
        torch.cuda.manual_seed_all(int(args.seed))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
    torch.use_deterministic_algorithms(True)

    result_list = []
    experiment_file = args.experiment_file
    if not os.path.isabs(experiment_file):
        experiment_file = os.path.join(PROJECT_DIR, experiment_file)
    with open(experiment_file, 'r') as f:
        experiments_setting = json.load(f)

    params = experiments_setting['self_play_experiments'][args.name]
    print("Experiment setting:")
    print(params)
    print("=" * 80)

    # Dump experiment config to output directory
    output_dir = os.path.join(OUTPUTS_DIR, args.name + "_seed_" + args.seed)
    os.makedirs(output_dir, exist_ok=True)
    config_out = {args.name: params}
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump(config_out, f, indent=2)
    print(f"Config dumped to {config_path}")

    match args.mode:
        case "default":
            default(params, folder=args.name+"_seed_"+args.seed+"/" , random_seed=int(args.seed))
        case "ttt":
            ttt(params, folder=args.name+"_seed_"+args.seed+"/", random_seed=int(args.seed))
        case _:
            raise NotImplementedError(f"Unknown mode: {args.mode}")
