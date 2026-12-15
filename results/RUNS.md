# Experiment log

Add one row per run. Copy `outputs/<name>/results.json` to `results/<name>.json`.

The headline columns are for **2024 test blocks** (an area and year the model never saw).

| Date | Name | Command | AUC-ROC | AUC-PR | F1 | IoU | Notes |
|---|---|---|---|---|---|---|---|
| | gbm | `python baseline_gbm.py` | | | | | |
| | unet | `python train.py --model unet --name unet` | | | | | |
| | hybrid | `python train.py --model hybrid --name hybrid` | | | | | |
