# Verification Log | Water Point Functionality Prediction

I selected two metrics displayed in the Streamlit application for verification: recall and total relative mistake cost. These metrics were selected because they are important to the business objective of identifying non-functional water points while efficiently allocating inspection resources.

I used my selected varying country thresholds as noted below: 

| Country | Threshold |
| :--- | ---: |
| Uganda | 0.25 |
| Kenya | 0.30 |
| Tanzania | 0.30 |

### Verification 1: Recall

Recall represents the percentage of actual non-functional water points correctly identified by the model. This was important to check considering the higher relative cost of missing a non-functional point compared to predicting functional points as non-functional.

The confusion matrix was calculated in the notebook without using the app.py's calculations.

| Classification | Count |
| :--- | ---: |
| True Positives | 8,365 |
| True Negatives | 10,260 |
| False Positives | 3,553 |
| False Negatives | 1,397 |

**Calculation:**

Recall = TP / (TP + FN)

Recall = 8,365 / (8,365 + 1,397)

Recall = 85.69%

| Source | Recall |
| :--- | ---: |
| Verified value | 85.7% |
| App.py value | 85.7% |

**Result:** The notebook reproduces the same recall value, 85.7%, as my independant check did. 

### Verification 2: Total Relative Mistake Cost

Total relative mistake cost uses my defined 3:1 FN:FP cost assumption. It was important because it shows us the consequences of unnecessary inspections and missed non-functional water points.

**Calculation:**

Total Mistake Cost = (FP × 1) + (FN × 3)

Total Mistake Cost = (3,553 × 1) + (1,397 × 3)

Total Mistake Cost = 7,744

| Source | Relative Mistake Cost |
| :--- | ---: |
| Verified value | 7,744 |
| App.py value | 7,744 |

**Result:** The app generates the same cost, 7,744, as my independant check.

---

## 2. Data Leakage Check

### Feature Selected: Management Structure

I examined the grouped feature importance of the Expanded Random Forest model to identify which predictors contributed the most to its predictions.

| Feature | Grouped Feature Importance |
| :--- | ---: |
| Water technology | 14.26% |
| Management structure | 10.35% |
| Longitude | 10.10% |
| Latitude | 7.80% |

I chose management structure because it was the second most influential predictor. I assumed management structure was known before inspection, but it is possible that the management structure may be affected by functionality.

### Testing

All 10 encoded columns associated with management structure were removed from the training and testing datasets. I then trained a separate Random Forest model using the same training and testing observations, hyperparameters, and random state. I also used the standard 0.50 threshold in my comparison.

### Results

| Metric | With Management | Without Management | Difference |
| :--- | ---: | ---: | ---: |
| Training Accuracy | 90.98% | 90.82% | -0.16 pp |
| Testing Accuracy | 83.51% | 83.29% | -0.22 pp |
| Recall | 70.91% | 70.85% | -0.06 pp |
| Precision | 86.86% | 86.35% | -0.51 pp |
| F1 Score | 0.7808 | 0.7783 | -0.0024 |
| ROC AUC | 0.8976 | 0.8960 | -0.0016 |

### Conclusion

Removing management structure resulted in only a small decrease across all evaluation metrics. Testing accuracy decreased by only 0.22 percentage points, and AUC decreased by 0.0016. These results suggest that the model is not overly dependent on the management structure attribute. Even though the decrease was small, technically there could still be leakage. However, I chose to keep managment structure because I think it is reasonable that it would be known before an inspection.


