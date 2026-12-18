# Data & Model Calibration Provenance (`Phase C3`)

## Source Status & Epistemic Scope
- **Empirical Field Data:** This public repository contains **no proprietary CCTV, radar, or induction-loop trajectory datasets**. All nominal parameters in `configs/literature_parameters.json` are anchored to published transportation-engineering ranges (Anusha, Verma & Kavitha, *ASCE J. Transp. Eng.* 2013; IRC:106 / Indo-HCM PCU factors) rather than local empirical trajectory fitting.
- **Cross-Simulator Validation Reference:** When `eclipse-sumo`, `traci`, and `sumolib` are installed, `src/seepagerl/model/validation.py` runs an independent **Eclipse SUMO Sublane Model** (`--lateral-resolution 0.2`) 4-arm intersection via TraCI to measure how well the parametric predictor and 1-second environment capture continuous sublane filtering and where discrepancies arise.
- **Strict Limitation:** Cross-simulator alignment against SUMO Sublane establishes **independent cross-model verification**, not field calibration or real-world deployment proof. Any future external field dataset added under `data/raw/` must document source, license, collection site, and disjoint train/validation/test splits here before training or calibration scripts read it.

## Folder Policy
- `configs/literature_parameters.json`: Published `v6` parameter priors, physical units, and SUMO `vType` specifications (`MIT` project configuration).
- `configs/v2_calibration_anchors.json`: Verified SUMO `1.29.0` `HBEFA4` emission classes, `Indo-HCM (2017)` Ch. 6 $SF_0(w)$ capacity targets, and published Chennai/pNEUMA reference bands (raw trajectory CSVs are not stored under `data/raw/`).
- `artifacts/runs/<run_id>/`: Versioned calibration fits, cross-model validation reports, and experiment run bundles with full source/seed manifests (`artifacts/runs_catalog.parquet`).
