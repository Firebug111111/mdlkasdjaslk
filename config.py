from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    n_pathways: int = 50
    concat_mode: str = "interaction"
    dropout: float = 0.2
    cancer_types: tuple[str, ...] = ("CRC", "BRCA", "NSCLC", "AML", "OTHER")

    def __post_init__(self) -> None:
        self.cancer_types = tuple(self.cancer_types)
        if self.n_pathways != 50 or self.concat_mode not in {"interaction", "basic"}:
            raise ValueError("MechST-V2 requires 50 pathways and interaction/basic concatenation.")
        if len(set(self.cancer_types)) != len(self.cancer_types) or "OTHER" not in self.cancer_types:
            raise ValueError("Cancer heads must have unique names and include OTHER.")


@dataclass
class DataConfig:
    root: str = "data"
    hallmark: str = ""
    drug_targets: str = ""
    cell_expression: str = ""
    patient_expression: str = ""
    cell_combo: str = ""
    cell_mono: str = ""
    cell_extra_mono: str = ""
    extra_cell_expression: str = ""
    patient_mono: str = ""
    patient_combo: tuple[str, ...] = ()
    include_non_target_line_crc: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.patient_combo, str):
            self.patient_combo = (self.patient_combo,)
        else:
            self.patient_combo = tuple(self.patient_combo)


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 0.001
    batch_size: int = 64

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.lr <= 0 or self.batch_size < 1:
            raise ValueError("epochs, lr and batch_size must be positive.")


@dataclass
class ExperimentConfig:
    exp_name: str = "default"
    output_root: str = "outputs/mechst_v2"
    seed: int = 42
    device: str = "auto"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    stage1: TrainConfig = field(default_factory=TrainConfig)
    stage2: TrainConfig = field(default_factory=lambda: TrainConfig(lr=0.02))
    stage3: TrainConfig = field(default_factory=TrainConfig)
    synergy_loss: str = "auto"
    cell_mono_loss: str = "auto"
    patient_mono_loss: str = "auto"
    mono_weight: float = 1.0
    alpha_penalty: float = 0.001
    cell_validation_fraction: float = 0.2
    folds: int = 5
    cox_full_risk_set: bool = True
    positive_class_weight: float = 1.0
    alignment_weight: float = 1.0
    transferability_scores: str = ""
    zero_shot_pfs_direction: str = "benefit"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.exp_name):
            raise ValueError("exp_name must contain only letters, digits, hyphens or underscores.")
        if min(self.mono_weight, self.alpha_penalty, self.alignment_weight) < 0 or self.positive_class_weight <= 0:
            raise ValueError("Loss weights must be nonnegative; positive_class_weight must be positive.")
        if self.folds < 2 or not 0 < self.cell_validation_fraction < 1:
            raise ValueError("Use at least two folds and a cell validation fraction between 0 and 1.")
        if self.zero_shot_pfs_direction not in {"benefit", "risk"}:
            raise ValueError("zero_shot_pfs_direction must be benefit or risk.")

    @property
    def output_dir(self) -> Path:
        output = (Path(self.output_root) / self.exp_name).resolve()
        for raw in (Path("data/raw").resolve(), (Path(self.data.root) / "raw").resolve()):
            if output.is_relative_to(raw):
                raise ValueError(f"Output directory cannot be inside {raw}.")
        return output

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        for key, config_type in (
            ("model", ModelConfig), ("data", DataConfig), ("stage1", TrainConfig),
            ("stage2", TrainConfig), ("stage3", TrainConfig),
        ):
            if key in values:
                defaults = asdict(getattr(cls(), key))
                values[key] = config_type(**(defaults | values[key]))
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
