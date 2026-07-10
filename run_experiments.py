"""Experiment runner module for LGAN4 self-play experiments.

Provides run_batch() — the single entry point for running experiments sequentially.
Import this from a control script that defines the experiment list.

Usage (from a control script):
    from run_experiments import run_batch

    EXPERIMENTS = ["Breakthrough_LGAN_DQN_512_4_24_mean", ...]
    SEEDS = [0]
    MODE = "default"

    run_batch(EXPERIMENTS, SEEDS, MODE, skip_completed=True, dry_run=False)
"""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")
TRAIN_SCRIPT = os.path.join(PROJECT_DIR, "train.py")
EXPERIMENT_FILE = os.path.join(PROJECT_DIR, "experiment_setting.json")

COMPLETION_MARKER = ".complete"


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _load_experiment_config():
    with open(EXPERIMENT_FILE, 'r') as f:
        return json.load(f)['self_play_experiments']


def _is_completed(exp_name, seed):
    output_dir = os.path.join(OUTPUTS_DIR, f"{exp_name}_seed_{seed}")
    return os.path.exists(os.path.join(output_dir, COMPLETION_MARKER))


def _mark_completed(exp_name, seed):
    output_dir = os.path.join(OUTPUTS_DIR, f"{exp_name}_seed_{seed}")
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, COMPLETION_MARKER), 'w') as f:
        f.write(datetime.now().isoformat() + "\n")


def _log_skipped(exp_name, seed):
    output_dir = os.path.join(OUTPUTS_DIR, f"{exp_name}_seed_{seed}")
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "train_log.txt")
    with open(log_file, 'a') as f:
        f.write(f"\n{'='*80}\n")
        f.write(f"Skipped at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Reason: .complete marker already exists\n")
        f.write(f"{'='*80}\n")


# ──────────────────────────────────────────────
# Core: run a single experiment via subprocess
# ──────────────────────────────────────────────

def _run_experiment(exp_name, seed, mode):
    """Run one experiment via train.py subprocess.

    Returns (success: bool, info: dict).
    """
    output_dir = os.path.join(OUTPUTS_DIR, f"{exp_name}_seed_{seed}")
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(output_dir, "train_log.txt")
    cmd = [
        sys.executable, "-u", TRAIN_SCRIPT,
        "--name", exp_name,
        "--seed", str(seed),
        "--mode", mode,
    ]

    start_time = time.time()
    start_dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(log_file, 'a') as f:
        f.write(f"\n{'='*80}\n")
        f.write(f"Run started: {start_dt}\n")
        f.write(f"Command: {' '.join(cmd)}\n")
        f.write(f"{'='*80}\n\n")

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=PROJECT_DIR,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": str(seed),
                 "RAY_TMPDIR": f"/tmp/r_{hashlib.md5(f'{exp_name}_{seed}'.encode()).hexdigest()[:8]}"},
        )
    except Exception as e:
        with open(log_file, 'a') as f:
            f.write(f"ERROR: Failed to start process: {e}\n")
        return False, {"error": str(e), "output_dir": output_dir}

    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        with open(log_file, 'a') as f:
            f.write(line)

    process.wait()
    elapsed = time.time() - start_time
    end_dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    success = process.returncode == 0

    with open(log_file, 'a') as f:
        f.write(f"\n{'='*80}\n")
        f.write(f"Run finished: {end_dt}\n")
        f.write(f"Exit code: {process.returncode}\n")
        f.write(f"Elapsed: {elapsed/60:.1f} min ({elapsed:.0f}s)\n")
        f.write(f"{'='*80}\n")

    if success:
        _mark_completed(exp_name, seed)

    info = {
        "output_dir": output_dir,
        "elapsed": elapsed,
        "exit_code": process.returncode,
        "start_time": start_dt,
        "end_time": end_dt,
    }
    return success, info


# ──────────────────────────────────────────────
# Experiment Runner
# ──────────────────────────────────────────────

class _ExperimentRunner:
    def __init__(self, skip_completed):
        self.results = []
        self.skip_completed = skip_completed
        self._current_process = None
        self._interrupted = False

        signal.signal(signal.SIGINT, self._handle_interrupt)
        signal.signal(signal.SIGTERM, self._handle_interrupt)

    def _handle_interrupt(self, signum, frame):
        if self._interrupted:
            print("\nForce exiting.", file=sys.stderr)
            os._exit(1)
        self._interrupted = True
        sig_name = signal.Signals(signum).name
        print(f"\n\n[{sig_name}] Shutting down gracefully...")
        if self._current_process and self._current_process.poll() is None:
            print(f"[{sig_name}] Terminating current experiment...")
            self._current_process.terminate()
            try:
                self._current_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                print(f"[{sig_name}] Force killing...")
                self._current_process.kill()
        print(f"[{sig_name}] Partial summary:")
        self._print_summary()
        sys.exit(1)

    def run(self, experiments, seeds, mode):
        total = len(experiments) * len(seeds)
        completed = 0
        skipped = 0
        failed = 0

        print(f"Experiment Runner — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Mode: {mode}  |  Experiments: {len(experiments)}  |  "
              f"Seeds: {seeds}  |  Total runs: {total}")
        if self.skip_completed:
            print("Skip completed: ON (will skip runs with .complete marker)")
        print("=" * 80)

        for i, exp_name in enumerate(experiments):
            for j, seed in enumerate(seeds):
                run_num = i * len(seeds) + j + 1
                print(f"\n[{run_num}/{total}] {exp_name}  seed={seed}  "
                      f"({datetime.now().strftime('%H:%M:%S')})")

                if self.skip_completed and _is_completed(exp_name, seed):
                    print(f"  SKIPPED — already completed")
                    skipped += 1
                    self.results.append((exp_name, seed, True,
                                         {"skipped": True}))
                    _log_skipped(exp_name, seed)
                    continue

                sys.stdout.flush()
                success, info = _run_experiment(exp_name, seed, mode)
                self.results.append((exp_name, seed, success, info))

                if success:
                    completed += 1
                    elapsed_str = f"{info.get('elapsed', 0)/60:.1f} min"
                    print(f"  OK  ({elapsed_str})")
                else:
                    failed += 1
                    code = info.get('exit_code', '?')
                    print(f"  FAILED (exit code: {code})")

        print("\n" + "=" * 80)
        print("ALL EXPERIMENTS FINISHED")
        self._print_summary()

    def _print_summary(self):
        if not self.results:
            return
        print("\n" + "-" * 40)
        print("SUMMARY")
        print("-" * 40)

        successes = sum(1 for _, _, s, _ in self.results if s)
        failures = len(self.results) - successes

        for exp_name, seed, success, info in self.results:
            status = "OK" if success else "FAIL"
            if info.get("skipped"):
                elapsed_str = "skipped"
            elif info.get("elapsed"):
                elapsed_str = f"{info['elapsed']/60:.1f} min"
            else:
                elapsed_str = "N/A"
            print(f"  [{status}] {exp_name}  seed={seed}  {elapsed_str}")

        total_elapsed = sum(
            info.get("elapsed", 0) for _, _, _, info in self.results
            if not info.get("skipped")
        )
        print(f"\n  {successes} succeeded, {failures} failed, "
              f"{successes + failures} total")
        if total_elapsed > 0:
            print(f"  Total wall time: {total_elapsed/60:.1f} min "
                  f"({total_elapsed/3600:.1f} h)")


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def run_batch(experiments, seeds, mode="default"):
    """Run a batch of experiments sequentially.

    Always skips experiments that have a .complete marker (safe to re-run).

    Args:
        experiments: list of experiment names (must exist in experiment_setting.json).
        seeds: list of integer random seeds.
        mode: "default" (Breakthrough self-play) or "ttt" (TicTacToe vs random).
    """
    # Validate
    config = _load_experiment_config()
    for exp in experiments:
        if exp not in config:
            print(f"ERROR: Experiment '{exp}' not found in {EXPERIMENT_FILE}.")
            print(f"Available: {', '.join(sorted(config.keys()))}")
            sys.exit(1)

    if not os.path.isfile(TRAIN_SCRIPT):
        print(f"ERROR: train.py not found at {TRAIN_SCRIPT}")
        sys.exit(1)

    runner = _ExperimentRunner(skip_completed=True)
    runner.run(experiments, seeds, mode)


# ──────────────────────────────────────────────
# CLI entry point  (e.g. shell script → python run_experiments.py --exps ... --seeds ...)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Run self-play experiments")
    p.add_argument("--exps", nargs="+", required=True,
                   help="Experiment names (must exist in experiment_setting.json)")
    p.add_argument("--seeds", nargs="+", type=int, required=True,
                   help="Random seeds")
    p.add_argument("--mode", default="default",
                   help="Mode: 'default' (Breakthrough) or 'ttt' (TicTacToe)")
    args = p.parse_args()
    run_batch(args.exps, args.seeds, args.mode)
