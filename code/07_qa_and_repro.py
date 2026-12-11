import json
import os
import re
import subprocess
import pandas as pd


def qa_audit():
    with open("outputs/results.json") as f:
        res = json.load(f)
    with open("outputs/macros.tex") as f:
        macros_txt = f.read()
    with open("paper/paper.tex") as f:
        tex = f.read()
    with open("paper/refs.bib") as f:
        bib = f.read()

    # 1. Claim audit: every macro in macros.tex
    macro_defs = re.findall(r"\\providecommand\{\\(\w+)\}\{([^}]*)\}", macros_txt)
    audit_rows = []
    for name, val in macro_defs:
        used_in_paper = f"\\{name}" in tex
        audit_rows.append({
            "macro": name,
            "value": val,
            "used_in_paper": used_in_paper,
            "status": "PASS" if used_in_paper else "UNUSED"
        })
    pd.DataFrame(audit_rows).to_csv("outputs/claim_audit.csv", index=False)
    unused = [r["macro"] for r in audit_rows if not r["used_in_paper"]]
    print(f"Claim audit: {len(audit_rows)} macros, {len(unused)} unused.")

    # 2. Check synthetic disclosure in Abstract, Methods, Limitations
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert abs_m and "synthetic" in abs_m.group(1).lower(), "Missing synthetic disclosure in Abstract"
    assert "synthetically generated" in tex.lower(), "Missing synthetic disclosure in Methods"
    assert "\\section{Limitations}" in tex, "Missing Limitations section"

    # 3. Check citations
    cites = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
        for c in grp.split(","):
            cites.add(c.strip())
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    missing_cites = cites - bib_keys
    assert not missing_cites, f"Missing bib keys: {missing_cites}"
    print(f"Citations verified: {len(cites)} cited, all in refs.bib.")

    # 4. Check figures & tables referenced
    for lbl in ["fig:shap_top10", "fig:stability_heatmap", "fig:pr_curves", "fig:cost_curve", "fig:threshold_vs_k",
                "tab:main_metrics", "tab:shap_agreement", "tab:stability", "tab:threshold"]:
        assert f"\\ref{{{lbl}}}" in tex, f"Unreferenced label: {lbl}"
    print("All 5 figures and 4 tables referenced in text.")

    # 5. Word count (body excluding abstract and refs)
    body = tex.split("\\section{Introduction}")[1].split("\\bibliographystyle")[0]
    body_clean = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", " ", body)
    body_clean = re.sub(r"\\[a-zA-Z]+", " ", body_clean)
    words = len(re.findall(r"\b\w+\b", body_clean))
    print(f"Approximate body word count: {words}")


def repro_spot_check():
    print("Running Phase 7.5 reproducibility spot-check (refit-only)...")
    subprocess.run(["python", "code/02_train_models.py", "--refit-only", "--metrics-out", "outputs/repro_model_metrics.csv"], check=True)
    subprocess.run(["python", "code/05_threshold_analysis.py", "--refit-only", "--out-csv", "outputs/repro_threshold_results.csv"], check=True)

    with open("outputs/results.json") as f:
        res = json.load(f)
    repro_m = pd.read_csv("outputs/repro_model_metrics.csv").set_index("model")
    repro_th = pd.read_csv("outputs/repro_threshold_results.csv")
    repro_p80 = repro_th[(repro_th["label"] == "p80") & (repro_th["variant"] == "uncalibrated")].set_index("model")

    rows = []
    tol = 1e-4
    for m in ["Ridge", "RandomForest", "XGBoost", "LightGBM"]:
        orig = res["regression"][m]["test_r2"]
        new = float(repro_m.loc[m, "test_r2"])
        rel_err = abs(orig - new) / max(abs(orig), 1e-12)
        rows.append({"metric": f"{m}_test_r2", "original": orig, "repro": new, "rel_err": rel_err, "pass": rel_err <= tol})

    for m in ["RandomForest", "XGBoost", "LogisticRegression"]:
        for col in ["auc_pr", "opt_threshold_k5", "cost_opt_k5"]:
            orig = res["threshold_p80"][m][col]
            new = float(repro_p80.loc[m, col])
            rel_err = abs(orig - new) / max(abs(orig), 1e-12)
            rows.append({"metric": f"{m}_{col}", "original": orig, "repro": new, "rel_err": rel_err, "pass": rel_err <= tol})

    df_repro = pd.DataFrame(rows)
    df_repro.to_csv("outputs/repro_check.csv", index=False)
    print(df_repro.to_string(index=False))
    assert df_repro["pass"].all(), "Reproducibility check failed for some metrics!"
    print("Phase 7.5 reproducibility spot-check: ALL PASSED (rel_err <= 1e-4).")


if __name__ == "__main__":
    qa_audit()
    repro_spot_check()
