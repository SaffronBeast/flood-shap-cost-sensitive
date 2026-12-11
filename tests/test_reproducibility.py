import json
from pathlib import Path


def test_results_json_exists_and_valid():
    res_path = Path("results/results.json")
    assert res_path.exists(), "results/results.json is missing"
    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, dict) and len(data) > 0


def test_required_artifacts_present():
    required = [
        "results/model_metrics.csv",
        "results/shap_agreement.csv",
        "results/stability_table.csv",
        "results/threshold_results.csv",
        "results/macros.tex",
        "paper/paper.pdf",
        "paper/paper.docx",
    ]
    for path in required:
        assert Path(path).exists(), f"Missing required artifact: {path}"
