# Post-Upload GitHub & Zenodo Checklist

- [ ] GitHub repository created with name `flood-shap-cost-sensitive`
- [ ] Local repo pushed to `main` branch
- [ ] Description set: "Code and results for 'Explainable and Cost-Sensitive Flood Probability Prediction'"
- [ ] Topics set: `flood-prediction`, `explainable-ai`, `shap`, `cost-sensitive-learning`, `calibration`, `reproducibility`
- [ ] README badges rendered correctly
- [ ] LICENSE files detected by GitHub (`MIT` + `CC-BY-4.0`)
- [ ] Zenodo integration enabled (Settings -> Webhooks -> Zenodo)
- [ ] GitHub Release `v1.0.0` created -> Zenodo archives it -> DOI generated
- [ ] DOI added to `README.md` badge and `CITATION.cff`
- [ ] DOI added to paper's Code Availability section
- [ ] Paper `.tex` recompiled with the real GitHub URL and DOI
- [ ] Repository is public
- [ ] CI workflow runs green on push
- [ ] `data/raw/train.csv` NOT committed (verified by checking file tree on GitHub)
- [ ] `models/` empty on GitHub (verified)
- [ ] Repository size < 20 MB (verified on GitHub -> Settings -> General)
