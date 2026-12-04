# Customer Segmentation using RFM

This project groups UK customers from the Online Retail II dataset.

## Dataset
Online Retail II CSV file from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/502/online+retail+ii

## How to run
1. Keep `online_retail_II.csv` in the same folder as the notebook.
2. Install libraries using `pip install -r requirements.txt`.
3. Open `CustomerSegmentation_UnsupervisedLearning.ipynb` in Jupyter Notebook.
4. Run all cells from top to bottom.

## Algorithms
- K-Means
- Agglomerative Hierarchical Clustering
- DBSCAN

## Files
- `CustomerSegmentation_UnsupervisedLearning.ipynb` – project notebook
- `rfm_scaler.pkl` – saved feature scaler
- `customer_segmentation_model.pkl` – saved K-Means model
- `summary_report.md` – short project report
- `requirements.txt` – required Python libraries
- `online_retail_II.csv` – dataset
