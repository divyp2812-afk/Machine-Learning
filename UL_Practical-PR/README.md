# Customer Segmentation Using Unsupervised Learning

**Subject:** Unsupervised Learning

## Project Overview

This project focuses on customer segmentation using unsupervised machine learning techniques. The main purpose is to divide customers into different groups based on their purchasing behaviour.

The project uses the Online Retail II dataset. RFM analysis is performed to understand customer behaviour using three important factors: Recency, Frequency, and Monetary value.

The results can help businesses understand their customers, identify valuable customers, improve customer retention, and create better marketing strategies.

## Dataset

The project uses the **Online Retail II** dataset.

- Dataset: Online Retail II
- Source: UCI Machine Learning Repository
- Dataset period: 2009–2011
- Data type: Online retail transactions
- Main columns include Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, and Country.

Dataset link: https://archive.ics.uci.edu/dataset/502/online+retail+ii

The United Kingdom records are selected for the analysis. Rows with missing Customer ID values are removed. Invalid transactions with non-positive Quantity or Unit Price are also removed.

A new column, TotalPrice, is created by multiplying Quantity by Unit Price.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Plotly
- Joblib
- Jupyter Notebook

## Project Tasks

1. **Data Loading and Exploration** – Load the Online Retail II dataset, understand its structure, check missing values, and explore the transaction data.

2. **Data Cleaning and Preprocessing** – Select UK customers, remove missing Customer IDs and invalid transactions, and prepare the data for analysis.

3. **RFM Feature Engineering** – Calculate Recency, Frequency, and Monetary values for each customer to understand their purchasing behaviour.

4. **Data Transformation and Scaling** – Handle outliers, apply suitable transformations, and standardize the RFM features using StandardScaler.

5. **K-Means Clustering** – Use the Elbow Method and Silhouette Score to select the number of clusters, train the model, and study customer groups.

6. **Agglomerative Hierarchical Clustering** – Use a dendrogram and different linkage methods to create customer groups and compare the results.

7. **DBSCAN Clustering** – Use a k-nearest-neighbour distance plot and parameter tuning to identify dense customer groups and noise points.

8. **Algorithm Comparison** – Compare the clustering algorithms using Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Score.

9. **Model Saving and Prediction** – Save the trained scaler and model using Joblib and create a `predict_segment()` function to predict segments for new customers.

10. **Business Insights and Final Report** – Understand the customer groups, suggest suitable business strategies, and prepare the project documentation.

## RFM Analysis

RFM stands for:

- **Recency:** How recently a customer made a purchase.
- **Frequency:** How often a customer made purchases.
- **Monetary:** How much money a customer spent.

These three values help identify different types of customers.

## Algorithms Used

- **K-Means Clustering:** Divides customers into a selected number of groups based on their similarity.
- **Agglomerative Hierarchical Clustering:** Creates groups by repeatedly joining similar customers or smaller groups.
- **DBSCAN:** Finds groups of customers in dense areas and identifies unusual customers as noise points.

## Model Evaluation

The algorithms are compared using three evaluation methods:

| Evaluation Metric | Purpose |
|---|---|
| Silhouette Score | Measures how well-separated the clusters are. A higher score is better. |
| Davies-Bouldin Index | Measures similarity between clusters. A lower score is better. |
| Calinski-Harabasz Score | Measures separation between clusters. A higher score is generally better. |

The actual evaluation scores and selected parameters are available in the executed Jupyter Notebook.

## Customer Segmentation and Business Insights

The purpose of clustering is to understand customer behaviour and create useful customer groups.

Possible business interpretations include:

- **High-value customers:** Customers who purchase frequently and spend more money. Businesses can provide loyalty rewards and special benefits.
- **Recent and active customers:** Customers who have purchased recently. Businesses can encourage repeat purchases through personalized offers.
- **Regular customers:** Customers who purchase repeatedly. Businesses can use membership programs and reward points.
- **Customers needing attention:** Customers who have not purchased recently. Businesses can send reminders, discounts, and special offers.
- **Low-spending customers:** Customers who spend less. Businesses can provide affordable products and suitable promotional offers.

Final segment descriptions should be interpreted using the actual cluster profiles generated by the notebook.

## How to Run the Project

1. Install Python and Jupyter Notebook.

2. Keep the project notebook and Online Retail II dataset in the project folder.

3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Open Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `CustomerSegmentation_UnsupervisedLearning.ipynb`.

6. Run all notebook cells from top to bottom.

7. Check the generated cluster visualizations, evaluation results, and customer segment predictions.

## Project Files

- `CustomerSegmentation_UnsupervisedLearning.ipynb` – Jupyter Notebook containing data preprocessing, RFM analysis, clustering, evaluation, and visualizations.
- `online_retail_II.csv` – Dataset used for customer segmentation.
- `rfm_scaler.pkl` – Saved feature scaler.
- `customer_segmentation_model.pkl` – Saved clustering model.
- `summary_report.md` – Project summary and business insights.
- `requirements.txt` – Required Python libraries.
- `README.md` – Project documentation.

## Conclusion

This project applies unsupervised learning techniques to understand customer purchasing behaviour. RFM analysis is used to prepare customer-level features, and K-Means, Agglomerative Hierarchical Clustering, and DBSCAN are applied to identify customer groups.

The clustering results are evaluated using different performance metrics. These results help understand customer patterns and support business decisions such as customer retention, loyalty programs, and targeted marketing.

The project also saves the trained model and scaler so that new customer data can be used for segment prediction.