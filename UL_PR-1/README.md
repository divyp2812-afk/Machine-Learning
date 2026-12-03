# Mall Customer Segmentation -- PR 1

**Subject:** Unsupervised Learning

## Project Overview

This project uses unsupervised learning techniques to group mall
customers based on their annual income and spending score. The purpose
is to understand different customer groups and help mall management plan
suitable marketing strategies.

## Dataset

The project uses `Mall_Customers.csv`.

-   Total records: 200 customers
-   Total columns: 5
-   Features: Customer ID, Gender, Age, Annual Income (k\$), and
    Spending Score (1--100)
-   Missing values: 0
-   Duplicate rows: 0

`CustomerID` is removed during preprocessing. Gender is encoded as
Female = 0 and Male = 1. The numeric features are standardized using
`StandardScaler`.

## Technologies and Libraries

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   SciPy
-   Jupyter Notebook

## Project Tasks

1.  **Data Loading and EDA** -- Load the dataset, inspect its structure,
    check missing and duplicate values, and study distributions,
    pairplots, and correlations.
2.  **Feature Scaling and Selection** -- Standardize numeric features
    and select Annual Income and Spending Score for the main clustering
    analysis.
3.  **K-Means Clustering** -- Use the elbow method and silhouette score
    to select the number of clusters, build the model, and examine
    customer profiles.
4.  **Agglomerative Hierarchical Clustering** -- Create a dendrogram,
    form five clusters, and compare the results with K-Means.
5.  **DBSCAN Clustering** -- Use a 4-nearest-neighbor distance plot and
    parameter grid search to identify dense groups and noise points.
6.  **Algorithm Comparison and Business Insights** -- Compare the
    clustering methods using silhouette scores and suggest marketing
    actions for each customer segment. Also test K-Means using all four
    features.
7.  **Notebook Quality and Submission** -- Check the final cluster
    columns and prepare the notebook, HTML output, requirements, and
    project files.

## Algorithms Used

-   **K-Means:** Groups customers around cluster centers.
-   **Agglomerative Hierarchical Clustering:** Builds customer groups by
    repeatedly joining nearby groups using Ward linkage.
-   **DBSCAN:** Finds dense customer groups and identifies points that
    do not belong to a cluster as noise.

## Results

  Algorithm        Number of clusters   Silhouette score
  -------------- -------------------- ------------------
  K-Means                           5             0.5547
  Hierarchical                      5             0.5538
  DBSCAN                            4             0.4781

For DBSCAN, the selected parameters are `eps = 0.4` and
`min_samples = 5`. It identifies 15 noise points.

K-Means using all four scaled features gives a silhouette score of
**0.3498**. Using Annual Income and Spending Score gives
better-separated groups in this dataset.

## K-Means Customer Segments

  ------------------------------------------------------------------------
  Segment                                  Customers Suggested marketing
                                                     action
  --------------------- ---------------------------- ---------------------
  Medium income, medium                           81 Reward points for
  spending                                           regular customers

  High income, high                               39 VIP membership and
  spending                                           special offers

  Low income, high                                22 Budget-friendly
  spending                                           combos

  High income, low                                35 Premium product
  spending                                           offers

  Low income, low                                 23 Discount coupons
  spending                                           
  ------------------------------------------------------------------------

## How to Run the Project

1.  Install Python and Jupyter Notebook.

2.  Keep `UL_PR1(2).ipynb` and `Mall_Customers.csv` in the same project
    folder.

3.  Install the required libraries:

    ``` bash
    pip install -r requirements.txt
    ```

4.  Open the notebook:

    ``` bash
    jupyter notebook
    ```

5.  Open `UL_PR1(2).ipynb` and run the cells from top to bottom.

## Project Files

-   `UL_PR1.ipynb` -- Executed Jupyter Notebook containing the
    analysis and clustering.
-   `UL_PR1.html` -- HTML version of the notebook.
-   `Mall_Customers.csv` -- Dataset used for analysis.
-   `requirements.txt` -- Required Python library versions.
-   `README.md` -- Project documentation.

## Conclusion

The project compares three clustering algorithms for mall customer
segmentation. K-Means is selected as the preferred method because it
produces five understandable customer groups and achieves the highest
silhouette score (0.5547) among the three methods tested. These groups
can help mall management plan more suitable marketing offers for
different types of customers.
