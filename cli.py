from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from mechst_v2.analysis.interpretability import run_interpret
from mechst_v2.config import ExperimentConfig
from mechst_v2.models.baselines import run_benchmark
from mechst_v2.run_smoke_test import run_smoke
from mechst_v2.trainers.stage1_cell_pretrain import run_stage1
from mechst_v2.trainers.stage2_patient_mono import run_stage2
from mechst_v2.trainers.stage3_patient_combo import run_stage3


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate MechST-V2.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stage1", "stage2", "stage3", "benchmark", "interpret", "smoke"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, help="Experiment JSON.")
        if name in {"stage2", "stage3", "interpret"}:
            command.add_argument("--checkpoint", type=Path)
        if name == "stage3":
            command.add_argument("--mode", choices=["zero_shot", "finetune_cancer_heads"], required=True)
        if name == "interpret":
            command.add_argument("--ig-steps", type=int, default=32)
        if name == "smoke":
            command.add_argument("--benchmark", action="store_true")
            command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    config = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    if args.command == "stage1":
        run_stage1(config)
    elif args.command == "stage2":
        run_stage2(config, args.checkpoint)
    elif args.command == "stage3":
        run_stage3(config, args.mode, args.checkpoint)
    elif args.command == "benchmark":
        run_benchmark(config)
    elif args.command == "interpret":
        run_interpret(config, args.checkpoint, args.ig_steps)
    elif args.command == "smoke":
        run_smoke(config if args.config else ExperimentConfig(exp_name="smoke", seed=args.seed, device="cpu"), args.benchmark)


if __name__ == "__main__":
    main()
