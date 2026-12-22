# Power BI integration
Run training first. Import customers.csv, test_predictions.csv, model_comparison.csv, test_metrics.csv via Get Data > Text/CSV. Keep model metrics/comparison disconnected. Use customerID only if a relationship is needed and verify cardinality. Create cards for customer count, observed churn rate, ROC_AUC and F1; bar chart Contract vs average Churn; scatter Actual vs Probability (or probability by actual class); model comparison by CV_ROC_AUC. Use Refresh after regenerating exports. No PBIX or live inference connection is included.
DAX (assuming customers table):
Total Customers = DISTINCTCOUNT(customers[customerID])
Churn Rate = AVERAGE(customers[Churn])
