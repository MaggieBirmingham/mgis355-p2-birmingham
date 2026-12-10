# Data Card

## 1. Data Source

Source: [Water Point Data Exchange Plus (WPDx+)](https://data.waterpointdata.org/dataset/Water-Point-Data-Exchange-Plus-WPdx-/eqje-vguj/data)

WPDx is a global open-data platform that collects and standardizes water point information from various sources. I found it through Google while brainstorming ideas for my project.

License: Creative Commons Attribution 4.0 International (CC BY 4.0), as specified in the WPDx Data Submission Policy.

## 2. Dataset Overview

The original dataset was too large, so I reduced the dataset to three countries (Kenya, Uganda, & Tanzania) and 30 relevant attributes before using it. No additional filters or changes were applied during this reduction.

| Dataset Stage | Observations | Attributes |
| :--- | ---: | :--- |
| Original WPDx dataset | 440,270 | 73 |
| Reduced dataset | 138,238 | 30 |
| Cleaned dataset | 78,583 | 28 |
| Dashboard dataset | 78,583 | 34 |

The reduced dataset is stored as 'data/wpdx_reduced.csv' and the cleaned dashboard dataset is stored as 'data/water_points_clean.csv'. The dashboard dataset contains additional derived attributes and attributes that were excluded from modeling but retained for display in the Streamlit application.

## 3. Data Quality Issues

### Numerical values stored as strings
Eight numerical attributes, including installation year, rehabilitation year, local population, and distance measurements were stored as strings rather than numerical values. Many contained commas as seperators. I removed the commas and converted these attributes to their appropriate numerical data types. Report dates were converted to a datetime format so they were easier to work with. 

### Invalid Installation Years
I found 32 water points with installation years occuring after their report dates. There were also two observations recorded as 1900, which I deducted were placeholders. These values were all replaced with missing values instead of removing all of the observations.

I subtracted installation year from the report year to create a derived variable, 'water_point_age'. This variable was used in the model instead of report date.

### Missing values
Several attributes had a lot of missing information. The missing information also varied significantly across countries, which made some attributes less reliable.

| Attribute | Missing |
| :--- | ---: |
| Rehabilitation year | 99.94% |
| Payment structure | 59.46% |
| Water technology category | 39.32% |
| Water technology | 38.79% |
| Installation year | 18.32% |
| Management structure | 16.85% |
| Local population | 13.14% |

Rehabilitation and payment structure were excluded from the model because of the missingness. Missing values in water technology values were excluded because their eligibility for repair could not be determined. From the remaining predictors I replaced missing values with the median calculated from the training set and missing categorical values were replaced with "unknown."  

### Data Leakage Attributes
There were many attributed which were recorded after the target of functionality was known affecting their inputs. Specifically, Crucialness and pressure scores which are convey an importance of repair, implying infunctionality. I left them in the cleaned dataset only to include them on the web app.
