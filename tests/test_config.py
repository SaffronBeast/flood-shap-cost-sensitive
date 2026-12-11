import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("repo_config", Path("code/config.py"))
repo_config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repo_config)


def test_load_default_config():
    cfg = repo_config.load_config("config/default.yaml")
    assert cfg.seed == 42
    assert cfg.subsample_size == 50000
    assert cfg.target_column == "FloodProbability"
