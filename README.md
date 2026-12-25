# Demo: Subseasonal-to-Seasonal Global Crop Yield Forecasting

This repository provides a reproducible demonstration of the LSTM-based workflow for forecasting **2018 winter wheat yield in India (Region I)**, along with the plotting scripts used to reproduce the **six main figures** in the manuscript.

## 1. Overview

The repository consists of two main components:

1. **Modeling & Forecasting Pipeline (`code_modeling/`)**:
   - Hyperparameter optimization of the LSTM model (5-fold cross-validation via Optuna)
   - LSTM model construction, training, validation, and testing (including Null baseline comparison and PFI)
   - Dynamic yield forecasting using historical-week (`Hist`) datasets
   - Dynamic yield forecasting using ECMWF subseasonal-to-seasonal (`S2S`) reforecast datasets
   - Model interpretability analysis using SHAP (`GradientExplainer`)
2. **Manuscript Figure Generation (`code_figures/`)**:
   - Scripts organized by figure (`Figure 1`–`Figure 6`) to reproduce the six main figures in the manuscript.

## 2. Repository Structure

```text
DL-Subseasonal-to-Seasonal-Global-Crop-Yield-Forecasting/
├── code_modeling/                                                # Core modeling, forecasting & SHAP pipeline
│   ├── 01_LSTM_Hyperparameter_Optimization.ipynb                 # Optuna 5-fold CV hyperparameter tuning
│   ├── 02_LSTM_Model_Training_and_Evaluation.ipynb               # Model training, evaluation & PFI
│   ├── 03_Apply_Trained_LSTM_to_Dynamic_Hist_Yield_Forecast.ipynb# Dynamic forecasting (Historical-week)
│   ├── 04_Apply_Trained_LSTM_to_Dynamic_S2S_Yield_Forecast.ipynb # Dynamic forecasting (ECMWF S2S)
│   └── 05_LSTM_Shapley_Factor_Importance.ipynb                   # SHAP feature attribution analysis
│
├── code_figures/                                              # Plotting scripts for the 6 main figures
│   ├── Figure 1/                                            
│   ├── Figure 2/                                              
│   ├── Figure 3/                                     
│   ├── Figure 4/                                              
│   ├── Figure 5/                                             
│   └── Figure 6/                                              
│
├── dataset/
│   ├── 01_inputdata/                                          # Processed input features & growth stages (2001–2018)
│   └── 02_ForecastData/
│       ├── Hist/I/                                            # Historical-week forecast inputs
│       └── S2S/I/                                             # ECMWF S2S forecast inputs
│
├── best_params/                                               # Saved optimal hyperparameters (*.json)
├── Trained model/                                             # Pre-trained LSTM model (*.keras)
├── package information/                                       # Environment & package version details
├── results/                                                   # Generated predictions, accuracy metrics & SHAP outputs
│   ├── LSTM/I/
│   ├── Forecast/
│   │   ├── Hist/I/
│   │   └── S2S/I/
│   └── SHAP/I/
├── figure/                                                    # Generated diagnostic & evaluation plots
└── README.md
```

## 3. Computing Environment & Runtime

- **Full-scale global training**: Offline hyperparameter optimization and cross-validation across all 50 crop–region systems were conducted on an HPC cluster equipped with NVIDIA A800 GPUs (80 GB memory), requiring >120 GPU-hours in total.
- **Single-region demonstration**: The demonstration scripts in `code_modeling/` (2018 winter wheat in India, Region I) have been tested and verified on a standard local CPU, and will automatically utilize a CUDA-enabled GPU if available in your TensorFlow environment.
- **Software dependencies**: Please refer to `package information/` for the Python and R package versions used to run the modeling and figure-generation workflows.

## 4. Usage

Run the notebooks in `code_modeling/` sequentially (`01` through `05`) to reproduce the modeling, dynamic forecasting, and SHAP interpretability pipeline for the demonstration region. To reproduce the manuscript figures, run the corresponding plotting scripts inside each `code_figures/Figure 1`–`Figure 6` subfolder.
