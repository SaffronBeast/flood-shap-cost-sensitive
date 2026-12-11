from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class Config:
    seed: int
    subsample_size: int
    split_ratio: list
    target_column: str
    drop_columns: list
    data_dir: Path
    results_dir: Path
    figures_dir: Path
    models_dir: Path


def load_config(path: str = "config/default.yaml") -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(
        seed=raw["seed"],
        subsample_size=raw["data"]["subsample_size"],
        split_ratio=raw["data"]["split_ratio"],
        target_column=raw["data"]["target_column"],
        drop_columns=raw["data"]["drop_columns"],
        data_dir=Path(raw["paths"]["data_dir"]),
        results_dir=Path(raw["paths"]["results_dir"]),
        figures_dir=Path(raw["paths"]["figures_dir"]),
        models_dir=Path(raw["paths"]["models_dir"]),
    )
