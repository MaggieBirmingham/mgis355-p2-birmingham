
# Model Card | Water Point Functionality Prediction


## 1. Decision & Objective

**Decision and User:**  
Water Infrastructure Organizations, NGOs, and local governments have to decide which water points to prioritize for inspection. The model predicts which individual water points are likely non-functional, helping allocate limited resources across Kenya, Tanzania, and Uganda. The decision is made per water point whenever organizations are planning inspections.

**Grain:**  
One row per water point.

**Target:**  
`repair_candidate` — Binary classification derived from `#status_clean`.

- **1:** "Non-Functional"
- **0:** "Functional", "Functional, needs repair", 
  "Non-Functional, dry season"
- **Excluded:** "Functional, not in use", 
  "Abandoned/Decommissioned", "Others"

Some statuses were excluded because they were not relevant to the business decision. For example, providing more resources to unused/abandoned water points would be counter intuitive.
---

## 2. Data & Features

**Source**
Water Point Data Exchange Plus (WPDx+)
(https://data.waterpointdata.org/dataset/Water-Point-Data-Exchange-Plus-WPdx-/eqje-vguj/data)

**Data Overview**

| Dataset | Description |
| :--- | :--- |
| Original Dataset | 440,270 rows |
| Reduced Dataset | 138,238 rows |
| Cleaned Dataset | 78,583 rows |
| Modeling Dataset | 63,425 rows |

**Date Range:** October 27, 1978 – December 7, 2025

**Data Type:** Real

**Included Features**

| Feature | Description | Known at Prediction Time? |
| :--- | :--- | :---: |
| `water_point_age` | Years between installation and report| Yes |
| `local_population_1km` | Population within 1 km | Yes |
| `#distance_to_town` | Distance to nearest town | Yes |
| `#distance_to_city` | Distance to nearest city | Yes |
| `#distance_to_primary_road` | Distance to primary road | Yes |
| `#distance_to_secondary_road` | Distance to secondary road | Yes |
| `#distance_to_tertiary_road` | Distance to tertiary road | Yes |
| `is_urban` | Urban or rural designation | Yes |
| `#lat_deg` | Latitude | Yes |
| `#lon_deg` | Longitude | Yes |
| `#water_tech_clean` | Specific water point technology | Yes |
| `#management_clean` | Management structure | Yes |
| `#water_source_clean` | Specific water source | Yes |
| `#clean_country_name` | Country | Yes |
| `#clean_adm1` | Primary administrative division | Yes |
| `#clean_adm2` | Secondary administrative division | Yes |
| `#water_source_category` | General water source category | Yes |
| `#water_tech_category` | General technology category | Yes |

**Excluded Features**

| Feature | Reason for Exclusion |
| :--- | :--- |
| `#status_clean` | Directly defines the target; data leakage |
| `pressure_score` | Leakage; depends on current functionality and assigned users |
| `crucialness_score` | Leakage; calculation depends on water point functionality |
| `#rehab_year` | Excessive missing values (99.94%) |
| `#pay_clean` | Excessive missingness across countries (59.46%) |
| `#wpdx_id`, `location_id` | Unique identifiers|
| `#facility_type` | Excluded in favor of more detailed variables |
| `usage_capacity`, `recommended_capacity` | Capacity information is represented by water point technology|
| `latest_record` | Constant across all observations|
| `#install_year`, `#report_date` | Used to derive water point age rather than as independent predictors |
| `#clean_adm3` | Very specific attribute, not included due to overfitting concern|

Certain water point technologies were excluded including: "Rope and bucket" and "Missing/Unknown." The business question, "Should we prioritize sending resources to this water pump?," implies that it can benefit from an organization's resources. Rope and buckets systems are a basic, non mechanical system that may not benefit from specialized repair resources. Water points with unknown technologies were excluded because it could not be determined if they fell within the intended scope of the inspection program. 

---

## 3. Model Development & Evaluation

**Data Split:** Random, stratified 70/30 split (random state 42); 39,850 training observations after downsampling and 23,575 testing observations. A random split was selected because the model predicts water point functionality not future failure. Uganda's training observations were limited (20,000) to prevent the model from being overly influenced by one country.


**Baseline:**  
A majority-class classifier that always predicts class 0 (Low priority inspection). This achieved a 58.59% accuracy but failed to identify any non-functional water points.

**Final Model Performance**

| Metric | Baseline | Expanded Random Forest (0.50) | Expanded Random Forest (Adjusted) |
| :--- | ---: | ---: | ---: |
| Accuracy | 58.59% | **83.51%** | 79.00% |
| Recall | 0.00% | 70.91% | **85.69%** |
| Precision | N/A | **86.86%** | 70.19% |
| F1 Score | 0.0000 | **0.7808** | 0.7717 |
| ROC AUC | 0.5000 | **0.8976** | **0.8976** |
| Non-Functional Points Identified | 0 | 6,922 | **8,365** |
| Non-Functional Points Missed | 9,762 | 2,840 | **1,397** |
| Unnecessary Inspections | 0 | 1,047 | 3,553 |
| Total Recommended Inspections | 0 | 7,969 | 11,918 |
| Total Mistake Cost | 29,286 | 9,567 | **7,744** |


**Model Selection:**  
The Expanded Random Forest with 18 predictors was selected because it outperformed all other models across the evaluation metrics. It improved test accuracy by 24.92 percentage points compared to the baseline and achieved a AUC of 0.8976. It also had the highest recall, which is important given the consequences of missing non-functional water points.

---

## 4. Threshold & Cost

**Cost of Errors**

| Error | Business Impact | Relative Cost |
| :--- | :--- | ---: |
| False Positive (FP) | Prioritizing an inspection that does not identify a non-functional water point, consuming limited time, labor, and transportation resources. | 1/3 as costly as a FN |
| False Negative (FN) | Failing to prioritize a non-functional water point, potentially prolonging a community's lack of access to water. | 3x as costly as a FP |

**Cost Assumptions:**  
A false negative is assumed to be three times as costly as a false positive. This is because we would rather additional unnecessary inspections rather than overlooking non-functional water points. Even if the water point is functional an inspection still provides value while leaving a community without water can be detrimental. These are decided relative costs.

**Total Mistake Cost:**  
Cost = (1 × False Positives) + (3 × False Negatives)

**Selected Threshold:**  
| Country | Threshold | Recall | Precision | Total Mistake Cost |
| :--- | ---: | ---: | ---: | ---: |
| Uganda | 0.25 | 74.54% | 64.83% | 5,446 |
| Kenya | 0.30 | 96.62% | 93.26% | 456 |
| Tanzania | 0.30 | 95.07% | 60.98% | 1,842 |
| **Overall** | **Varies** | **85.69%** | **70.19%** | **7,744** |

---

## 5. Limitations & Appropriate Use

**Where the Model Is Weakest:**  
The model's performance varies across countries, even after adjusting thresholds. Arguably the weakest point, Uganda. It has the lowest recall, with 25.46% of non-functional water points not being flagged. Another weak point is Tanzania with the lowest precision, meaning about 39% of its flags would not identify a non-functional water point.

**Do Not Use It For:**
- Predicting when a functional water point will fail.
- Determining whether a water point can be repaired or estimating repair costs.
- Determining whether water is safe for consumption.
- Evaluating water points outside the geographic regions or technologies represented in the training data.
- Replacing physical inspections or making final repair decisions.

---

## 6. Final Recommendation

**Recommended Use:**  
The Water Point Functionality Prediction Model is meant to be used as a decision support tool when prioritizing water point inspections. This model should be used to supplement existing knowledge and resource allocation decisions, not replace them. 

**What Would Change the Recommendation:**  
- If the assumed 1:3 false positive to false negative cost ratio does not reflect operational costs.
- If organizations cannot accommodate the high number of inspections, 11,918, higher thresholds may be more manageable.
- If recall falls below 80% overall or 70% within an individual country on new data, the model should be reevaluated.
- If updated water point data reveals major changes in infrastructure, management, or functionality patterns, the model should be retrained.
