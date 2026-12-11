from code.config import load_config


def test_load_default_config():
    cfg = load_config("config/default.yaml")
    assert cfg.seed == 42
    assert cfg.subsample_size == 50000
    assert cfg.target_column == "FloodProbability"
