# Explainable AI-Driven Sparse Hyperspectral Modeling for Cocoyam Moisture Forecasting

This repository contains the full codebase for the study on non-destructive, real-time moisture prediction during cocoyam drying using hyperspectral imaging (HSI), CNN-LSTM deep learning models, and the shifted-window integrated-gradients (SWING) explainability framework. The pipeline covers data preprocessing, model training, explainability-driven wavelength selection, ablation studies, and post-training INT8 quantization for edge deployment.

## Overview

Cocoyam tubers were dried under controlled conditions across sixteen independent drying batches, with hyperspectral images (112 bands) and process metadata (drying temperature, air velocity, elapsed drying time) collected throughout drying. This codebase implements the full analysis pipeline used to:

- Train CNN-LSTM models on full-spectrum HSI and metadata to predict moisture content
- Apply SWING attribution to identify physically relevant wavelengths and metadata features
- Construct and evaluate reduced-input models (single-wavelength, 3-band, 8-band, 4-band) guided by attribution results
- Run an input-modality ablation study (HSI-only, metadata-only, HSI+metadata)
- Quantize the best-performing compact model (INT8) for embedded deployment
- Evaluate all models under leave-one-batch-out (LOBO) cross-validation


## Data availability

The hyperspectral imaging dataset is available on [Zenodo (version v010)](https://doi.org/10.5281/zenodo.22025438). It contains hyperspectral cubes, process metadata, moisture targets and wavelengths. The `Reference` column in `meta_data.csv` identifies measured (`1`) and imputed (`0`) targets; use only measured targets for reported evaluation metrics.

Please cite the dataset:

Ndisya, J. M., Babor, M., Dey, R., Alsatouf, A., Arefi, A., Sturm, B., & Höhne, M. (2026). Hyperspectral Imaging Dataset for Moisture-Content Prediction during Cocoyam (Colocasia esculenta (L.) Schott) Drying (Version v010) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.22025438

## Installation

```bash
git clone https://github.com/majharB/DryingCocoyam.git
cd DryingCocoyam
pip install -r requirements.txt
```

Requires Python 3.9+, TensorFlow or PyTorch (specify version used), NumPy, SciPy, scikit-learn, and Captum (for integrated gradients).

## Usage

**1. Train full-spectrum model**
```bash
python src/train/train_cnnlstm.py
```


## 📝 Citation

BibTeX

```bibtex
@article{babor2027moisture,
  title = {Moisture forecasting during cocoyam drying: Explainable sparse hyperspectral modeling},
  author = {Babor, Majharulislam and Dey, Rishab and Alsatouf, Abdulrahman and Ndisya, John and Arefi, Arman and Sturm, Barbara and H{\"o}hne, Marina M.-C.},
  journal = {Journal of Food Engineering},
  volume = {427},
  pages = {113406},
  year = {2027},
  doi = {10.1016/j.jfoodeng.2026.113406}
}
```

APA

```text
Babor, M., Dey, R., Alsatouf, A., Ndisya, J., Arefi, A., Sturm, B., & Höhne, M. M.-C. (2027). Moisture forecasting during cocoyam drying: Explainable sparse hyperspectral modeling. Journal of Food Engineering, 427, 113406. https://doi.org/10.1016/j.jfoodeng.2026.113406
```


## License


## Contact

For questions, please open an issue or contact the corresponding author.
