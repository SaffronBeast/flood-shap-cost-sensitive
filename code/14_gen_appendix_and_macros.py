import pandas as pd

s5 = pd.read_csv("outputs/subsample_500k_results.csv").set_index("model")
nl3 = pd.read_csv("outputs/nonlinear_3scenarios.csv")
macros = []
for k, p in [("Ridge", "FiveRidge"), ("RandomForest", "FiveRf"), ("XGBoost", "FiveXgb"), ("LightGBM", "FiveLgb")]:
    val = s5.loc[k, "test_r2_500k"]
    macros.append(f"\\providecommand{{\\{p}Rsq}}{{{val:.3f}}}")

for sc, sp in [("A_Mild", "ScA"), ("B_Moderate", "ScB"), ("C_Strong", "ScC")]:
    sub = nl3[nl3["scenario"] == sc].set_index("model")
    for m, mp in [("Ridge", "Ridge"), ("RandomForest", "Rf"), ("XGBoost", "Xgb"), ("LightGBM", "Lgb")]:
        val = sub.loc[m, "test_r2"]
        macros.append(f"\\providecommand{{\\{sp}{mp}Rsq}}{{{val:.3f}}}")

with open("outputs/macros.tex", "a") as f:
    f.write("\n".join(macros) + "\n")

sh = pd.read_csv("outputs/shap_rankings.csv").set_index("feature")
pm = pd.read_csv("outputs/perm_importance.csv").set_index("feature")
lines = []
for feat in sh.index:
    r_sh = sh.loc[feat]
    r_pm = pm.loc[feat]
    lines.append(
        f"{feat} & {int(r_sh['rf_rank'])} & {r_sh['rf_mean_abs_shap']:.5f} & "
        f"{int(r_sh['xgb_rank'])} & {r_sh['xgb_mean_abs_shap']:.5f} & "
        f"{r_pm['rf_perm_mean']:.5f} & {r_pm['xgb_perm_mean']:.5f} \\\\"
    )
with open("outputs/appendix_b_tables.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
print("Updated macros.tex and generated appendix_b_tables.tex")
