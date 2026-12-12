## License

© 2026 Priya Arumugam. All rights reserved.

This repository is shared for portfolio viewing only. You may read the code,
but please do not copy, modify, or reuse it without my written permission.


# Operating-point and subgroup evaluation for medical image classifiers

Evaluation step of my M.Sc. thesis at TU Munich on **de-biasing breast cancer classification**
(EMBED mammography). Takes a model's test-set predictions and reports:

- the ROC curve and AUC
- a decision **threshold chosen for a target false-positive rate** (default 20%), the way a screening
  model would be configured in practice
- TPR and FPR at that one shared threshold, **overall and per demographic subgroup**, with the gap to
  the overall rate

A model can have a good overall AUC and still miss far more cancers in one group than another at the
threshold it is actually deployed with. The subgroup table makes those gaps visible.

## Run it

```bash
pip install -r requirements.txt
python -m src.evaluate --preds outputs/predictions.test.csv --label 0 --label-name Healthy --target-fpr 0.2
# with subgroups (CSV aligned row-by-row with the predictions):
python -m src.evaluate --preds outputs/predictions.test.csv --groups data/sample_test.csv --group-cols race age_group
pytest -q
```

Outputs: `outputs/roc_test.png`, `outputs/evaluation.json`, `outputs/subgroup_metrics.csv`.
Subgroups with fewer than 30 test images are skipped, because their rates would be too noisy.

## History

Originally a Colab notebook computing the global operating point and ROC plot; the per-subgroup analysis
was sketched there but commented out. Restructured in 2026 into a CLI with the subgroup analysis
completed and tested on synthetic data.

## Related repos (thesis)

- [embed-data-preprocess](https://github.com/PriyaASiva/embed-data-preprocess): cohort and patient-level splits
- [data-visualisation](https://github.com/PriyaASiva/data-visualisation): exploratory analysis of the cohort
- [densenet-chexpert](https://github.com/PriyaASiva/densenet-chexpert): DenseNet-121 baseline on chest X-rays
