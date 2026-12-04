# Summary Report

The project uses the Online Retail II transaction dataset to group customers based on their buying behaviour. Only customers from the United Kingdom were used. Rows with missing CustomerID, non-positive Quantity and non-positive UnitPrice were removed. TotalPrice was calculated by multiplying Quantity and UnitPrice.

RFM features were created for every customer. Recency is the number of days since the latest purchase, using 31 December 2011 as the reference date. Frequency is the number of unique invoices, and Monetary is the total amount spent. Outliers were capped using the IQR method. Frequency and Monetary were transformed with log1p because they are usually right-skewed. StandardScaler was then applied so that all three features had a similar scale.

Three clustering algorithms were applied: K-Means, Agglomerative Hierarchical Clustering and DBSCAN. K-Means was tested with different values of k using the Elbow Method and Silhouette Score. Agglomerative clustering was compared using Ward, Complete and Average linkage. DBSCAN was tested with different epsilon and min_samples values. Silhouette Score, Davies-Bouldin Index and Calinski-Harabasz Index were used to compare the results.

The K-Means cluster profiles are used to describe customer groups. Customers with recent purchases, high order frequency and high spending are treated as Champions. Customers with a long time since their last purchase can be treated as At-Risk customers. Customers with low order frequency are treated as New or Occasional customers. The exact profile values and algorithm scores are shown in the executed notebook.

The marketing team can use these groups to send suitable campaigns. Champions can receive loyalty rewards, At-Risk customers can receive return discounts, and occasional customers can receive product recommendations. In a future version, product category, location, website activity, device type and previous campaign response can be added to improve the customer groups.
