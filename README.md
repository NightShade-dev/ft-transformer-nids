<div align="center">

# FT-Transformer NIDS

**Explainable Transformer-Based Intrusion Detection with Hybrid Data Balancing:<br>A Leakage-Controlled Two-Dataset Evaluation**

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24555455-1682D4)](https://doi.org/10.5281/zenodo.24555455)
[![License](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey)](LICENSE)
![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)

</div>

This repository holds the code for a paper that tests an FT-Transformer against tree ensembles for flow-based network intrusion detection. Splits are grouped by source file and five-minute window, identifier fields are excluded, and the test set is never used for model selection. SHAP is used to explain the predictions.

## Results

CSE-CIC-IDS2018, 15 classes, mean ± SD over training seeds 42, 43 and 44:

| Model | Macro-F1 | Accuracy |
|---|---|---|
| FT-Transformer | 0.678 ± 0.015 | 0.785 ± 0.022 |
| Random Forest | 0.674 ± 0.013 | **0.875 ± 0.000** |
| XGBoost | **0.684 ± 0.009** | 0.855 ± 0.003 |

- **Macro-F1 is a tie.** The FT-Transformer does not differ significantly from either tree model on any seed, and both trees are significantly more accurate.
- **On CIC-IDS2017 the trees win.** Random Forest reaches 0.884 observed-support Macro-F1, against 0.573 for the FT-Transformer.
- **Nothing transfers.** Models trained on the 2018 data score 0.20–0.25 Macro-F1 on the 2017 data.
- **Capped SMOTE gives no measurable gain.**
- **`Src Port` leaks provenance.** Only one source file has the column, so it partly identifies the file.

## Layout

| Path | Purpose |
|---|---|
| [`notebooks/CICIDS2018_FTTransformer.ipynb`](notebooks/CICIDS2018_FTTransformer.ipynb) | Main pipeline: data, split, training, evaluation, SHAP, figures |
| [`scripts/revision_analyses.py`](scripts/revision_analyses.py) | XGBoost baseline, Infiltration errors, extra SHAP, timing |
| [`scripts/seed_repeats.py`](scripts/seed_repeats.py) | Repeats over three training seeds |
| [`scripts/srcport_check.py`](scripts/srcport_check.py) | `Src Port` audit and retraining without it |
| [`scripts/cross_dataset.py`](scripts/cross_dataset.py) | Train on 2018, test on 2017 |
| [`scripts/cicids2017_replication.py`](scripts/cicids2017_replication.py) | Full protocol repeated on CIC-IDS2017 |

## How to run

The code targets Google Colab with a T4 GPU. Recorded versions are in [`requirements.txt`](requirements.txt) and [`environment.json`](environment.json).

```mermaid
flowchart LR
    N[Main notebook] --> A[revision_analyses]
    N --> B[seed_repeats]
    N --> C[srcport_check]
    N --> D[cross_dataset]
    F[Fresh session] --> E[cicids2017_replication]
```

1. Open the notebook in Colab and choose **Run all**. It downloads CSE-CIC-IDS2018 from the public AWS bucket.
2. For a follow-up script, set `RUN_VALIDATION_ABLATION = False` first, upload the script to `/content/`, run the notebook, then add a cell: `%run -i /content/seed_repeats.py`
3. Run `cicids2017_replication.py` in a **fresh** session, with the notebook file uploaded beside it.

Each script's header lists its inputs and extra runtime. `revision_analyses.py` also needs the model checkpoint saved by an earlier notebook run.

## Data

The datasets are not included here.

- [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html)
- [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html): use `GeneratedLabelledFlows.zip`, the version with timestamps

## Citation

Use **Cite this repository** in the sidebar, or cite [10.5281/zenodo.24555455](https://doi.org/10.5281/zenodo.24555455). The notebook, scripts and environment files match Zenodo v5 exactly.

## License

[CC BY 4.0](LICENSE)
