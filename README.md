# ModelLab: Predicting Pump Flow with Machine Learning

The goal is to predict the flow rate `Q` of a pump from its speed, power and inlet/outlet pressure, without a flow meter.

## Tasks
- **Task 0:** recover the polynomial relation between power, speed and flow
- **Task 1:** linear regression baselines for flow
- **Task 2:** nonlinear models for case 1: a decision tree (M1) and a neural network (M2), both from scratch, plus tree ensembles (M3)
- **Task 3:** predict flow for unseen pumps in case 2 (M4)

## Repository structure
```
data/raw/                 # Grundfos data (not included, see below)
notebooks/                # analysis and models, one notebook per task
  00_eda.ipynb            # exploratory data analysis
  00b_eda_case1.ipynb     # additional EDA, case 1
  00c_eda_case2.ipynb     # additional EDA, case 2
  01_task0_power_formula.ipynb
  02_task1_linear_baseline.ipynb
  03_task2_m1_decision_tree.ipynb
  04_task2_m2_neural_net.ipynb
  05_task3_case2.ipynb
src/                      # reusable code
  data.py                 # data loading
  feature_selection.py    # feature selection for Task 0
  models/
    decision_tree.py      # from-scratch decision tree (M1)
    nn/                   # from-scratch neural network (M2) + scikit-learn/PyTorch references
    pipeline_rf.py, pipeline_AdaBoost.py, task1_rf.py   # tree ensembles (M3, M4)
results/                  # saved figures and metrics
report/                   # project report
```

## Data
The datasets were provided by Grundfos and are **not included** in this repository.
To run the notebooks, place the files as follows:
```
data/raw/case1/train1.csv
data/raw/case1/test1.csv
data/raw/case2/train2.csv
data/raw/case2/test2.csv
```

## Setup
```bash
pip install -r requirements.txt
```
Run the notebooks from the `notebooks/` folder.

## Authors
Ivan Seleznov and Samrat Rijal