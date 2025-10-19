# EV Battery Quality Analytics Project

This project implements a predictive quality analytics system for EV battery components using NASA's Li-ion battery aging dataset. The system analyzes battery performance data to predict failures and improve product reliability.

## Project Structure

```
EV Project/
│
├── data/
│   ├── raw/           # Raw NASA battery dataset
│   └── processed/     # Processed and transformed data
│
├── notebooks/         # Jupyter notebooks for analysis
│
├── src/              # Source code
│   ├── data_loader.py       # Data loading and preprocessing
│   ├── battery_predictor.py # ML models for prediction
│   └── visualization.py     # Visualization functions
│
├── models/           # Saved ML models
│
└── visualizations/   # Saved plots and dashboards
```

## Setup

1. Install required packages:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn plotly xgboost jupyterlab sqlalchemy requests
```

2. Download the NASA Li-ion battery dataset using the data loader module.

3. Run the Jupyter notebooks in the `notebooks/` directory for analysis.

## Features

1. Data Collection & Processing
   - Automated data download from NASA's repository
   - Data preprocessing and cleaning
   - Feature engineering

2. Analysis & Modeling
   - Exploratory Data Analysis
   - Statistical Process Control
   - Machine Learning Models (Random Forest & XGBoost)
   - Performance evaluation

3. Visualization
   - Interactive dashboards with Plotly
   - Battery health monitoring
   - Failure prediction visualization
   - Quality metrics and KPIs

## Usage

1. Start with the notebooks in the following order:
   - 1_Data_Loading_and_Preprocessing.ipynb
   - 2_Exploratory_Data_Analysis.ipynb
   - 3_Feature_Engineering.ipynb
   - 4_Statistical_Process_Control.ipynb
   - 5_Model_Development.ipynb
   - 6_Performance_Evaluation.ipynb
   - 7_Visualization_Dashboard.ipynb

2. The source code in the `src/` directory contains reusable functions and classes for:
   - Data loading and preprocessing
   - Model training and prediction
   - Visualization and reporting

## Dependencies

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- plotly
- xgboost
- jupyterlab
- sqlalchemy
- requests

## Data Source

The project uses the NASA Li-ion Battery Aging Dataset available at:
https://data.nasa.gov/dataset/li-ion-battery-aging-datasets
