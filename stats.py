#!/usr/bin/env python3
"""统计 outputs/ 下各实验的 MCTS 评估结果（均值 ± 标准差）。

用法:
    python stats.py                    # 统计所有实验，按 best round
    python stats.py --latest           # 统计所有实验，按 latest round
    python stats.py --exp Breakthrough # 只统计名字包含 Breakthrough 的实验
"""

import os
import sys
import csv
import argparse
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")


def find_experiments(filter_str=None):
    """扫描 outputs/ 下的 <exp>_seed_<N> 目录，按实验名分组。

    Returns: {exp_name: [seed_dir_path, ...]}
    """
    experiments = {}
    if not os.path.isdir(OUTPUTS_DIR):
        return experiments
    for entry in os.listdir(OUTPUTS_DIR):
        path = os.path.join(OUTPUTS_DIR, entry)
        if not os.path.isdir(path):
            continue
        # 匹配 <exp>_seed_<N> 模式
        if "_seed_" not in entry:
            continue
        parts = entry.rsplit("_seed_", 1)
        if len(parts) != 2:
            continue
        exp_name = parts[0]
        seed_str = parts[1]
        if not seed_str.isdigit():
            continue
        if filter_str and filter_str.lower() not in exp_name.lower():
            continue
        experiments.setdefault(exp_name, []).append(path)
    return experiments


def get_rounds(seed_dir):
    """获取 seed 目录下所有 round 子目录，按 round 编号排序。

    Returns: [(round_num, p1_result_csv_path, p2_result_csv_path), ...]
    """
    rounds = []
    for entry in os.listdir(seed_dir):
        path = os.path.join(seed_dir, entry)
        if not os.path.isdir(path):
            continue
        # 匹配 <game>_p1_round_<i> 或 <game>_p2_round_<i>
        if "_p1_round_" in entry:
            try:
                rn = int(entry.rsplit("_p1_round_", 1)[1])
            except ValueError:
                continue
            p1_csv = os.path.join(path, "result.csv")
            if os.path.isfile(p1_csv):
                rounds.append((rn, p1_csv, None))
        elif "_p2_round_" in entry:
            try:
                rn = int(entry.rsplit("_p2_round_", 1)[1])
            except ValueError:
                continue
            p2_csv = os.path.join(path, "result.csv")
            if os.path.isfile(p2_csv):
                # 找到同 round 的 p1 了吗
                found = False
                for j, (r, p1, p2) in enumerate(rounds):
                    if r == rn:
                        rounds[j] = (r, p1, p2_csv)
                        found = True
                        break
                if not found:
                    rounds.append((rn, None, p2_csv))
    rounds.sort(key=lambda x: x[0])
    return rounds


def read_result_csv(csv_path):
    """读取 result.csv，返回 mean(p1_winrate), mean(p2_winrate), mean(draw_rate)。"""
    if csv_path is None or not os.path.isfile(csv_path):
        return None
    p1 = []
    p2 = []
    draw = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            p1.append(float(row["p1_winrate"]))
            p2.append(float(row["p2_winrate"]))
            draw.append(float(row["draw_rate"]))
    if not p1:
        return None
    return {
        "p1_winrate": np.mean(p1),
        "p2_winrate": np.mean(p2),
        "draw_rate": np.mean(draw),
    }


def collect_results(experiments, mode="best"):
    """收集所有实验的统计结果。

    Args:
        experiments: {exp_name: [seed_dir, ...]}
        mode: "best" 选每 seed 最优 round, "latest" 选每 seed 最后的 round

    Returns: [(exp_name, best_means, best_stds, num_seeds, num_complete), ...]
    """
    results = []
    for exp_name in sorted(experiments.keys()):
        seed_dirs = experiments[exp_name]
        # 筛选有 at least one valid round 的 seed
        seed_results_p1 = []   # list of {p1_winrate, p2_winrate, draw_rate}
        seed_results_p2 = []
        num_complete = 0

        for sd in seed_dirs:
            if os.path.isfile(os.path.join(sd, ".complete")):
                num_complete += 1
            rounds = get_rounds(sd)
            if not rounds:
                continue
            if mode == "best":
                # 选 p1 model 的 best p1_winrate，p2 model 同理
                best_p1 = None
                best_p2 = None
                for rn, p1_csv, p2_csv in rounds:
                    r_p1 = read_result_csv(p1_csv)
                    r_p2 = read_result_csv(p2_csv)
                    if r_p1 and (best_p1 is None or r_p1["p1_winrate"] > best_p1["p1_winrate"]):
                        best_p1 = r_p1
                    if r_p2 and (best_p2 is None or r_p2["p2_winrate"] > best_p2["p2_winrate"]):
                        best_p2 = r_p2
                if best_p1:
                    seed_results_p1.append(best_p1)
                if best_p2:
                    seed_results_p2.append(best_p2)
            elif mode == "latest":
                last_round = rounds[-1][0]
                for rn, p1_csv, p2_csv in rounds:
                    if rn == last_round:
                        r_p1 = read_result_csv(p1_csv)
                        r_p2 = read_result_csv(p2_csv)
                        if r_p1:
                            seed_results_p1.append(r_p1)
                        if r_p2:
                            seed_results_p2.append(r_p2)

        # 聚合 p1 model 统计
        p1_stats = _compute_stats(seed_results_p1) if seed_results_p1 else None
        p2_stats = _compute_stats(seed_results_p2) if seed_results_p2 else None
        results.append((exp_name, p1_stats, p2_stats, len(seed_dirs), num_complete))
    return results


def _compute_stats(results_list):
    """从 [{p1_winrate, p2_winrate, draw_rate}, ...] 计算 mean±std。"""
    if not results_list:
        return None
    n = len(results_list)
    keys = ["p1_winrate", "p2_winrate", "draw_rate"]
    stats = {}
    for k in keys:
        vals = [r[k] for r in results_list]
        stats[k] = {
            "mean": np.mean(vals),
            "std": np.std(vals, ddof=1) if n > 1 else 0.0,
        }
    stats["n"] = n
    return stats


def print_results(results, mode_label):
    """格式化打印统计结果。"""
    print(f"{'=' * 90}")
    print(f"  Mode: {mode_label}  |  p1 = agent plays as player 1 vs MCTS")
    print(f"{'=' * 90}")

    if not results:
        print("  (没有找到任何结果)")
        return

    for exp_name, p1_stats, p2_stats, n_seeds, n_complete in results:
        if p1_stats is None and p2_stats is None:
            continue
        print(f"\n── {exp_name}  ({n_seeds} seeds, {n_complete} complete)")

        if p1_stats is not None:
            s = p1_stats
            print(f"   p1 model  ({s['n']} seeds)")
            print(f"     win vs MCTS:  {s['p1_winrate']['mean']:.4f} ± {s['p1_winrate']['std']:.4f}")
            print(f"     draw:         {s['draw_rate']['mean']:.4f} ± {s['draw_rate']['std']:.4f}")
            # p2_winrate here = MCTS's winrate, less relevant but show it
        if p2_stats is not None:
            s = p2_stats
            print(f"   p2 model  ({s['n']} seeds)")
            print(f"     win vs MCTS:  {s['p2_winrate']['mean']:.4f} ± {s['p2_winrate']['std']:.4f}")
            print(f"     draw:         {s['draw_rate']['mean']:.4f} ± {s['draw_rate']['std']:.4f}")

        # overall: p1_model's p1_winrate + p2_model's p2_winrate
        if p1_stats is not None and p2_stats is not None:
            overall_mean = (p1_stats["p1_winrate"]["mean"] + p2_stats["p2_winrate"]["mean"]) / 2
            print(f"   overall avg win: {overall_mean:.4f}")

    print(f"\n{'=' * 90}")


def main():
    parser = argparse.ArgumentParser(description="统计实验 MCTS 评估结果")
    parser.add_argument("--latest", action="store_true",
                        help="取最后一个 round（默认取每 seed 最优 round）")
    parser.add_argument("--exp", type=str, default=None,
                        help="只统计名称包含此字符串的实验")
    args = parser.parse_args()

    mode = "latest" if args.latest else "best"
    experiments = find_experiments(filter_str=args.exp)
    if not experiments:
        print("没有找到任何实验输出。请先运行 train.py。")
        sys.exit(0)

    results = collect_results(experiments, mode=mode)
    mode_label = "latest round" if mode == "latest" else "best round per seed"
    print_results(results, mode_label)


if __name__ == "__main__":
    main()
