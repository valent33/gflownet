"""Runner for standalone ContinuousPlasma inverse-temperature (beta) sweep experiments."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


_EXP_BASE_OVERRIDES = [
    "env=cplasma",
    "env.n_comp=5",
    "proxy=cplasma",
    "proxy.reward_function=exponential",
    "+proxy.reward_function_kwargs.alpha=1.0",
    "gflownet=trajectorybalance",
    "loss=trajectorybalance",
    "policy=mlp_trajectorybalance",
    "policy.forward.n_hid=256",
    "policy.forward.n_layers=3",
    "policy.backward.shared_weights=False",
    "+policy.backward.type=mlp",
    "+policy.backward.n_hid=256",
    "+policy.backward.n_layers=3",
    "gflownet.random_action_prob=0.1",
    "gflownet.optimizer.batch_size.forward=64",
    "gflownet.optimizer.lr=0.0001",
    "gflownet.optimizer.lr_z_mult=100",
    "evaluator.checkpoints_period=1000",
]

PRESETS: Dict[str, List[str]] = {
    "identity_15k": [
        "env=cplasma",
        "proxy=cplasma",
        "proxy.reward_function=identity",
        "gflownet=trajectorybalance",
        "loss=trajectorybalance",
        "policy=mlp_trajectorybalance",
        "gflownet.optimizer.lr=0.0001",
        "gflownet.optimizer.lr_z_mult=10",
        "gflownet.optimizer.batch_size.forward=10",
        "gflownet.optimizer.n_train_steps=15000",
        "evaluator.checkpoints_period=1000",
        "buffer.replay_capacity=0",
        "gflownet.optimizer.batch_size.backward_replay=0",
    ],
    "exp_b8": [
        *_EXP_BASE_OVERRIDES,
        "+proxy.reward_function_kwargs.beta=8.0",
        "gflownet.optimizer.n_train_steps=15000",
        "buffer.replay_capacity=1000",
        "gflownet.optimizer.batch_size.backward_replay=16",
    ],
    "exp_b9_5_noreplay": [
        *_EXP_BASE_OVERRIDES,
        "+proxy.reward_function_kwargs.beta=9.5",
        "gflownet.optimizer.n_train_steps=10000",
        "buffer.replay_capacity=0",
        "gflownet.optimizer.batch_size.backward_replay=0",
        "n_samples=0",
    ],
    "exp_b10_5_noreplay": [
        *_EXP_BASE_OVERRIDES,
        "+proxy.reward_function_kwargs.beta=10.5",
        "gflownet.optimizer.n_train_steps=10000",
        "buffer.replay_capacity=0",
        "gflownet.optimizer.batch_size.backward_replay=0",
        "n_samples=0",
    ],
    "exp_b12_noreplay": [
        *_EXP_BASE_OVERRIDES,
        "+proxy.reward_function_kwargs.beta=12.0",
        "gflownet.optimizer.n_train_steps=10000",
        "buffer.replay_capacity=0",
        "gflownet.optimizer.batch_size.backward_replay=0",
    ],
    "exp_b12_lowreplay": [
        *_EXP_BASE_OVERRIDES,
        "+proxy.reward_function_kwargs.beta=12.0",
        "gflownet.optimizer.n_train_steps=10000",
        "buffer.replay_capacity=200",
        "buffer.check_diversity=True",
        "buffer.diversity_check_reward_similarity=0.1",
        "gflownet.optimizer.batch_size.backward_replay=4",
        "n_samples=0",
    ],
    "exp_b12_divreplay": [
        *_EXP_BASE_OVERRIDES,
        "+proxy.reward_function_kwargs.beta=12.0",
        "gflownet.optimizer.n_train_steps=10000",
        "buffer.replay_capacity=500",
        "buffer.check_diversity=True",
        "buffer.diversity_check_reward_similarity=-1",
        "gflownet.optimizer.batch_size.backward_replay=16",
    ],
    "exp_b16_divreplay": [
        *_EXP_BASE_OVERRIDES,
        "+proxy.reward_function_kwargs.beta=16.0",
        "gflownet.optimizer.n_train_steps=10000",
        "buffer.replay_capacity=500",
        "buffer.check_diversity=True",
        "buffer.diversity_check_reward_similarity=-1",
        "gflownet.optimizer.batch_size.backward_replay=16",
    ],
}


def build_train_overrides(
    name: str,
    run_dir: Path,
    device: str = "cpu",
    seed: int = 0,
    steps: Optional[int] = None,
    use_wandb: bool = False,
    wandb_project: str = "plasma-gflownet",
    wandb_entity: Optional[str] = None,
) -> List[str]:
    """Build Hydra override arguments for a named beta-sweep preset."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available: {list(PRESETS)}")

    overrides = list(PRESETS[name])
    if steps is not None:
        overrides = [
            o for o in overrides if not o.startswith("gflownet.optimizer.n_train_steps=")
        ]
        overrides.append(f"gflownet.optimizer.n_train_steps={steps}")

    overrides.extend([
        f"device={device}",
        f"seed={seed}",
        f"logger.do.online={use_wandb}",
        f"hydra.run.dir={run_dir.resolve().as_posix()}",
    ])
    if use_wandb:
        overrides.append(f"logger.project_name={wandb_project}")
        overrides.append(f"logger.run_name={name}")
        if wandb_entity:
            overrides.append(f"logger.entity={wandb_entity}")
    return overrides


def main():
    parser = argparse.ArgumentParser(
        description="Run standalone ContinuousPlasma beta-sweep experiments and diagnostics."
    )
    parser.add_argument("--list", action="store_true", help="List available presets and exit")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Subset of preset names to run (defaults to all 8 presets)",
    )
    parser.add_argument("--output-root", type=str, default="./logs/local")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--steps", type=int, default=None, help="Override n_train_steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--wandb-project", type=str, default="plasma-gflownet")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--skip-diagnostics", action="store_true")
    parser.add_argument(
        "--out-json",
        type=str,
        default="./logs/local/combined_experiments_diagnostics.json",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.list:
        for name in PRESETS:
            print(name)
        return

    selected = args.only if args.only else list(PRESETS.keys())
    unknown = [s for s in selected if s not in PRESETS]
    if unknown:
        parser.error(f"Unknown preset(s): {unknown}. Available: {list(PRESETS)}")

    repo_root = Path(__file__).resolve().parent
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = repo_root / output_root

    completed_dirs: List[Path] = []
    for name in selected:
        run_dir = output_root / name
        overrides = build_train_overrides(
            name=name,
            run_dir=run_dir,
            device=args.device,
            seed=args.seed,
            steps=args.steps,
            use_wandb=args.wandb,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
        )
        cmd = [sys.executable, str(repo_root / "train.py"), *overrides]
        print(f"[{name}] $ {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, cwd=repo_root, check=True)
            completed_dirs.append(run_dir)

    if args.skip_diagnostics or args.dry_run or not completed_dirs:
        return

    out_json = Path(args.out_json)
    if not out_json.is_absolute():
        out_json = repo_root / out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)

    diag_cmd = [
        sys.executable,
        str(repo_root / "diagnostics.py"),
        "--rundir",
        *[str(d) for d in completed_dirs],
        "--device",
        args.device,
        "--out-json",
        str(out_json),
    ]
    if args.wandb:
        diag_cmd.extend(["--wandb", "--wandb-project", args.wandb_project])
        if args.wandb_entity:
            diag_cmd.extend(["--wandb-entity", args.wandb_entity])
    print(f"[diagnostics] $ {' '.join(diag_cmd)}")
    subprocess.run(diag_cmd, cwd=repo_root, check=True)
    if out_json.exists():
        data = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"Wrote diagnostics for {len(data)} run(s) -> {out_json}")


if __name__ == "__main__":
    main()
