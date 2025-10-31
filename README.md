# Forest-Fire-Prediction

A machine learning project to predict the occurrence and severity of forest fires using environmental, meteorological, and spatial features. This repository contains data preprocessing, exploratory data analysis, model training, evaluation, and inference code aimed at producing reliable predictions and insights to help with early-warning systems and resource allocation.

## About
Forest Fire Prediction builds and evaluates models to predict whether a forest fire will occur and—when applicable—its severity/area burned. It is intended as a research / demonstration project for data scientists, students, and practitioners interested in environmental ML and early-warning systems.

## Demo
<img width="907" height="770" alt="image" src="https://github.com/user-attachments/assets/239b42cd-a08c-498c-93e3-3f0949644f11" />

<img width="1141" height="678" alt="image" src="https://github.com/user-attachments/assets/977fab0c-d74d-4678-a02c-02cb588242d7" />

## Features & Dataset
Typical features include:
- Meteorological: temperature, relative humidity, wind, rain
- Fire danger indices (if available)
- Spatial: coordinates, elevation, vegetation type / fuel
- Temporal: month, day-of-week, season

Common datasets:
- UCI Forest Fires dataset (small, common for demos)
- Regional or national fire incident datasets (if available)

Note: Be sure to follow licenses and privacy rules for any real-world dataset. If you include proprietary or sensitive data, keep it out of the public repository and provide instructions for obtaining it.

## Installation
1. Clone the repository:
   git clone https://github.com/TheCodeReaper/Forest-Fire-Prediction.git
   cd Forest-Fire-Prediction

2. Create a Python environment (recommended):
   python -m venv .venv
   source .venv/bin/activate    # macOS / Linux
   .venv\Scripts\activate       # Windows

3. Install dependencies:
   pip install -r requirements.txt

If you use conda:
   conda create -n ffpred python=3.10
   conda activate ffpred
   pip install -r requirements.txt

## Quick start

### 1) Data preparation
Place the raw dataset files into data/raw/ (or point to them via config). Then run the preprocessing script:

   python src/data.py --input-dir data/raw --output-dir data/processed

This will:
- validate input files
- handle missing values
- create derived features (e.g., month, season)
- save train/test splits and processed files in data/processed/

Adjust flags for custom splits or feature choices.

### 2) Train a model
Run the training pipeline:

   python src/train.py --data-dir data/processed --model-dir models/ --config configs/train.yaml

Common options:
- choice of model (RandomForest, XGBoost, LightGBM, neural network)
- hyperparameters and cross-validation settings
- random seed for reproducibility

Example (train RandomForest with defaults):

   python src/train.py --data-dir data/processed --model-dir models/

Trained model artifacts, preprocessing pipeline (scalers/encoders), and training logs will be persisted under models/.

### 3) Evaluate
Evaluate a saved model on the test set:

   python src/evaluate.py --model-path models/<model-file> --data-dir data/processed --report-dir reports/

This script will produce:
- classification metrics (accuracy, precision, recall, F1, ROC AUC) for occurrence prediction
- regression metrics (MAE, RMSE, R2) for burned area prediction (if using continuous labels)
- confusion matrix and other diagnostic plots saved to reports/

### 4) Predict / Inference
Make predictions on new data:

   python src/predict.py --model-path models/<model-file> --input data/new_samples.csv --output predictions.csv

The prediction script loads the preprocessing pipeline and model, applies transforms, and returns predictions with optional probability/confidence scores.


## Model explanations
Explainability and interpretability scripts:
- Permutation importance / feature importance (built-in for tree models)
- SHAP summaries and dependence plots (if SHAP is installed)
- Partial dependence plots

To produce SHAP explanations (example):

   python notebooks/06_shap_explanations.ipynb

Note: SHAP can be computationally expensive for large datasets or complex models—use sampling.

## Results & Metrics
Store experiment results in reports/ or a tracking system (e.g., MLflow or Weights & Biases). Include:
- best model and hyperparameters
- performance on held-out test set
- calibration assessment and class imbalance handling notes

Typical metrics to report:
- Fire occurrence (classification): precision, recall (sensitivity), F1-score, ROC-AUC
- Burned area (regression): MAE, RMSE, R2
- Confusion matrix and PR curves for imbalanced data

## Best practices & notes
- Address class imbalance (resampling, class-weighting, focal loss, or threshold tuning).
- Use temporal cross-validation if the dataset has strong time dependencies.
- When predicting burned area, consider log-transforming area (skewed distribution) and reporting back-transformed metrics.
- Consider geospatial cross-validation to avoid spatial leakage when data points are correlated by location.
- Monitor model drift and update models regularly with new data.

## Contributing
Contributions are welcome! Typical areas:
- Add more models or baselines
- Improve preprocessing and feature engineering
- Add more notebooks / reproducible experiments
- Add unit tests and CI workflows

Steps to contribute:
1. Fork the repository
2. Create a feature branch: git checkout -b feat/my-change
3. Make changes and add tests where applicable
4. Open a pull request with a clear description of the change

Please follow the repository's code style and include reproducible examples for changes that affect modeling or results.

## License
This project is distributed under the MIT License. See LICENSE for details. If you intend to use dataset(s) with their own licenses, follow those licenses' restrictions.

## Contact
Maintainer: TheCodeReaper

If you want the README tailored to the exact files and scripts in the repository (for example adding exact command-line flags, config file examples, or making the structure reflect the real tree), tell me and I'll inspect the repo and update the README to match precisely.
