from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from mechst_v2.analysis.interpretability import run_interpret
from mechst_v2.config import DataConfig, ExperimentConfig, TrainConfig
from mechst_v2.features.rank_scoring import RankScorer
from mechst_v2.models.baselines import run_benchmark
from mechst_v2.trainers.stage1_cell_pretrain import run_stage1
from mechst_v2.trainers.stage2_patient_mono import run_stage2
from mechst_v2.trainers.stage3_patient_combo import run_stage3
from mechst_v2.utils import get_logger, write_json


def generate_mock_data(root: Path, seed: int) -> list[str]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    genes = [f"SIM_GENE_{i:03d}" for i in range(250)]
    pathways = {
        f"SIM_PATHWAY_{i + 1:02d}": genes[4 * i:4 * i + 4] for i in range(50)
    }
    drift = np.arange(15)
    drug_ids = [f"SIM_DRUG_{i:02d}" for i in range(36)]
    selected = [rng.choice(50, 10, replace=False) for _ in drug_ids]
    targets = {drug: [genes[i * 4] for i in chosen] for drug, chosen in zip(drug_ids, selected)}
    mechanism = np.stack([np.isin(np.arange(50), chosen) for chosen in selected])  # (N_drugs, 50)
    scorer = RankScorer(genes, pathways)
    weights = rng.choice([-1.0, 1.0], size=50)
    write_json(root / "hallmark.json", pathways)
    write_json(root / "drug_targets.json", targets)

    def expression(prefix: str, n: int, patient: bool) -> tuple[list[str], np.ndarray]:
        effects = rng.normal(0, 0.65, (n, 50))
        if patient:
            effects[:, drift] += 1.9
        x = rng.normal(0, 0.55, (n, len(genes)))
        x[:, :200] += np.repeat(effects, 4, axis=1)
        ids = [f"{prefix}_{i:04d}" for i in range(n)]
        frame = pd.DataFrame(x, columns=genes)
        frame.insert(0, "sample_id", ids)
        filename = "patient_expression.csv" if patient else "cell_expression.csv"
        frame.to_csv(root / filename, index=False, float_format="%.7f")
        return ids, scorer.transform(x)

    def mono(p: np.ndarray, drug: np.ndarray, patient: bool) -> np.ndarray:
        effects = weights.copy()
        if patient:
            effects[drift] = 0.1 * effects[drift]
        return (p * mechanism[drug] * effects).sum(axis=1)

    def synergy(p: np.ndarray, a: np.ndarray, b: np.ndarray, patient: bool) -> np.ndarray:
        left, right = mono(p, a, patient), mono(p, b, patient)
        return 0.65 * (left + right) + 0.3 * left * right

    n_cell, n_mono, n_per_cancer = 1400, 1050, 72
    n_combo = n_per_cancer * 4
    cell_ids, cell_p = expression("SIM_CELL", n_cell, patient=False)
    patient_ids, patient_p = expression("SIM_PATIENT", n_mono + n_combo, patient=True)
    rows = rng.integers(n_cell, size=6800)
    a = rng.integers(len(drug_ids), size=len(rows))
    b = (a + rng.integers(1, len(drug_ids), size=len(rows))) % len(drug_ids)
    sa, sb = mono(cell_p[rows], a, False), mono(cell_p[rows], b, False)
    sa[rng.random(len(rows)) < 0.1] = np.nan
    sb[rng.random(len(rows)) < 0.1] = np.nan
    pd.DataFrame({
        "sample_id": np.asarray(cell_ids)[rows], "drug_a": np.asarray(drug_ids)[a],
        "drug_b": np.asarray(drug_ids)[b], "synergy": synergy(cell_p[rows], a, b, False),
        "mono_a": sa, "mono_b": sb,
    }).to_csv(root / "cell_combo.csv", index=False)

    rows = np.repeat(np.arange(n_mono), 4)
    a = rng.integers(len(drug_ids), size=len(rows))
    pd.DataFrame({
        "patient_id": np.asarray(patient_ids)[rows], "drug_id": np.asarray(drug_ids)[a],
        "mono_response": mono(patient_p[rows], a, True),
    }).to_csv(root / "patient_mono.csv", index=False)

    a = rng.integers(len(drug_ids), size=n_combo)
    b = (a + rng.integers(1, len(drug_ids), size=n_combo)) % len(drug_ids)
    latent = synergy(patient_p[n_mono:], a, b, True)
    combo = pd.DataFrame({
        "patient_id": patient_ids[n_mono:], "drug_a": np.asarray(drug_ids)[a], "drug_b": np.asarray(drug_ids)[b],
        "cancer_type": np.repeat(["CRC", "BRCA", "NSCLC", "AML"], n_per_cancer),
        "endpoint": np.repeat(["pfs", "binary", "binary", "binary"], n_per_cancer),
    })
    crc = combo["cancer_type"].eq("CRC")
    event_time = rng.exponential(12 * np.exp(latent[crc]))
    censor_time = rng.exponential(23, crc.sum())
    combo.loc[crc, "pfs_months"] = np.minimum(event_time, censor_time)
    combo.loc[crc, "pfs_event"] = (event_time <= censor_time).astype(int)
    combo.loc[crc, "PFS_target_line"] = True
    combo.loc[combo.index[0], "PFS_target_line"] = False
    combo.loc[~crc, "response"] = (latent[~crc] + rng.normal(0, 0.18, (~crc).sum()) > 0).astype(int)
    combo.to_csv(root / "patient_combo.csv", index=False)
    return np.asarray(list(pathways))[drift].tolist()


def run_smoke(
    config: Optional[ExperimentConfig] = None, benchmark: bool = False,
) -> dict:
    base = config or ExperimentConfig(exp_name="smoke", device="cpu")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 2))
    try:
        root = base.output_dir / "synthetic_data"
        drift = generate_mock_data(root, base.seed)
        config = replace(
            base, data=DataConfig(root=str(root)), folds=3,
            stage1=TrainConfig(epochs=30, lr=0.001, batch_size=128),
            stage2=TrainConfig(epochs=35, lr=0.025, batch_size=256),
            stage3=TrainConfig(epochs=12, lr=0.01, batch_size=64), alpha_penalty=0.00005,
        )
        write_json(config.output_dir / "smoke_config.json", config.to_dict())
        run_stage1(config)
        run_stage2(config)
        zero = run_stage3(config, "zero_shot")
        fine = run_stage3(config, "finetune_cancer_heads")
        run_interpret(config, steps=16)
        gates = pd.read_csv(config.output_dir / "stage2/gates.csv")
        drift_mask = gates["pathway"].isin(drift)
        drift_mean = float(gates.loc[drift_mask, "mean_gate"].mean())
        stable_mean = float(gates.loc[~drift_mask, "mean_gate"].mean())
        report = {
            "synthetic": True, "drift_pathways": drift, "drift_mean_gate": drift_mean,
            "stable_mean_gate": stable_mean, "initial_gate": float(torch.sigmoid(torch.tensor(2.0))),
            "drift_attenuated": drift_mean < stable_mean and drift_mean < 0.880797,
            "zero_shot": zero, "finetune_cancer_heads": fine,
        }
        if benchmark:
            report["transfer_metrics"] = run_benchmark(config)
        write_json(config.output_dir / "smoke_metrics.json", report)
        if not report["drift_attenuated"]:
            raise AssertionError(f"Synthetic attenuation failed: drift={drift_mean:.4f}, stable={stable_mean:.4f}.")
        get_logger().info("Synthetic smoke passed | drift gates %.4f | stable gates %.4f", drift_mean, stable_mean)
        return report
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    run_smoke()
