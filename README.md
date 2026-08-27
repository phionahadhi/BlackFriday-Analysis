# Black Friday Purchase Prediction

## Problem Statement

A retail company, "ABC Private Limited," wants to understand customer purchase behavior — specifically, purchase amount — across product categories. They've provided a purchase summary for high-volume products from the previous month, including customer demographics (age, gender, marital status, city type, years in current city), product details (product ID and category), and total purchase amount.

**Goal:** build a model that predicts a customer's purchase amount for a given product, so the company can design personalized offers.

## Dataset

- **Training set:** 550,068 rows × 12 columns
- **Test set:** 233,599 rows × 11 columns (no `Purchase` target)
- **Features:** `User_ID`, `Product_ID`, `Gender`, `Age`, `Occupation`, `City_Category`, `Stay_In_Current_City_Years`, `Marital_Status`, `Product_Category_1/2/3`
- **Target:** `Purchase` (amount spent)

Train and test sets were merged for consistent cleaning/encoding, then split back apart before modeling.

## Data Cleaning & Preprocessing

1. **Preserved `User_ID` and `Product_ID` from the raw test set** (`test_ids`) before any merging or dropping — needed later to attach final predictions back to the correct customer/product pairs for submission.
2. **Gender** encoded as binary (`F`→0, `M`→1).
3. **Age** bucketed and encoded as an ordinal scale (`0-17`→1 ... `55+`→7).
4. **City_Category** one-hot encoded (`A`/`B`/`C`), dropping the first category to avoid redundancy (the dummy variable trap — relevant since Linear Regression is one of the models compared).
5. **Missing values:**
   - `Product_Category_2` and `Product_Category_3` had missing entries (products with fewer than 3 categories) — filled with the column mode, since these are discrete categorical codes.
6. **Stay_In_Current_City_Years:** cleaned the `4+` label to `4` and converted the column to integer.
7. Split the merged data back into train (non-null `Purchase`) and test (null `Purchase`) sets.
8. Performed a further train/validation split (67/33) on the labeled data, then scaled features with `StandardScaler` for honest model comparison.

## Exploratory Data Analysis — Key Observations

- **Gender vs. purchase:** Men show consistently higher purchase amounts than women across all age groups — likely because men tend to spend more on electronics.
- **Occupation vs. purchase:** The male-spending pattern holds across most occupations, except occupation 18, where women spend more than men — possibly a higher-paying occupation with different category preferences.
- **Product categories:** `Product_Category_1` is purchased far more often than `Product_Category_2` or `Product_Category_3`, and also has more distinct product codes.
- Purchase amounts are fairly consistent across products within a category, and the gender spending gap holds steady across all three product categories.

## Modeling

| Model | R² Score | RMSE ($) |
|---|---|---|
| Baseline (predict mean) | 0.0% | 5,020.23 |
| Linear Regression | 12.9% | 4,683.93 |
| Decision Tree | 55.8% | 3,337.43 |
| Random Forest (100 trees) | 62.9% | 3,056.58 |
| Neural Network (Dense 256→128→64→1, dropout) | 60.3% | 3,164.37 |
| LightGBM (1000 trees, lr=0.01) | 66.0% | 2,928.99 |
| XGBoost (500 trees, lr=0.1) | 66.9% | 2,887.62 |
| **XGBoost (tuned: 1000 trees, max_depth=10, subsample/colsample=0.8, regularization)** | **67.1%** | **2,877.57** |

**Takeaway:** Predicting the mean alone gives an average error of about $5,020 
per purchase — that's our baseline to beat. Linear Regression barely improves 
on this ($4,684), confirming that purchase amount doesn't have a simple linear 
relationship with the available features. Tree-based models make a much bigger 
jump: even a single Decision Tree cuts the error to $3,337, and Random Forest 
brings it down further to $3,057. The Neural Network performs reasonably 
(R² 60.3%, RMSE $3,164) but doesn't beat the tree-based ensembles — likely 
because the dataset is small and mostly categorical, conditions where 
gradient-boosted trees tend to have the edge. The tuned XGBoost model performs 
best overall, with an average error of $2,878 — a **43% reduction in error 
compared to the naive baseline**, and a modest but real improvement over its 
untuned version (from $2,888 to $2,878) and over LightGBM ($2,929).

> **Note:** these numbers come from the 67/33 validation split used to *select*
> the best model, not from the final model below (which is retrained on 100%
> of the labeled data). They serve as an honest estimate of expected
> performance, since more training data should perform at least as well.

## Final Model & Submission

Once XGBoost (tuned) was selected as the best-performing model, it was:

1. **Refit on the full labeled training set** (100% of `train.csv`, not just the 67% training split) — using the same hyperparameters found during tuning, on the logic that the validation split's only purpose was model selection, and the final model should learn from every available labeled row.
2. The `StandardScaler` was likewise refit on the full training set, then applied (transform only) to the real test set.
3. Predictions were generated for all 233,599 rows in `test.csv`.
4. Predictions were reattached to their original `User_ID`/`Product_ID` pairs (preserved earlier in `test_ids`) and exported to `submission.csv`.

Sample output:

| User_ID | Product_ID | Purchase |
|---|---|---|
| 1000004 | P00128942 | 14,804.28 |
| 1000009 | P00113442 | 10,658.18 |
| 1000010 | P00288442 | 6,625.39 |
| 1000010 | P00145342 | 2,852.19 |
| 1000011 | P00053842 | 2,756.00 |

Each row is one (customer, product) prediction — the same `User_ID` can appear multiple times if that customer is associated with multiple products in the test set, each receiving an independent predicted purchase amount.

## Notebook Structure

The notebook (`black_friday.ipynb`) is organized as:

1. **Problem Statement** — business context and objective
2. **Data Cleaning & Preparation** — loading, merging, encoding, missing-value handling
3. **Exploratory Data Analysis** — visualizations and observations on gender/occupation/category spending patterns
4. **Train/Test Separation** — splitting merged data back into labeled/unlabeled sets
5. **Train-Test Split & Feature Scaling** — validation split and `StandardScaler`
6. **Model Training and Selection** — Linear Regression, Decision Tree, Random Forest, Neural Network, XGBoost, LightGBM, and tuned XGBoost
7. **Final Model & Submission** — refit on full data, predictions on the real test set, `submission.csv` export

## Possible Next Steps

- Run a proper hyperparameter search (grid/random/Bayesian) on LightGBM and XGBoost rather than manual tuning.
- Try feature engineering (e.g. average purchase per user, per product) to boost signal beyond the raw categorical features.
- Run a proper hyperparameter search (grid/random/Bayesian) on LightGBM and XGBoost rather than manual tuning.
- Investigate occupation 18's reversed gender-spending pattern in more depth.

  ## Tools
Python, Pandas, scikit-learn, XGBoost, LightGBM, TensorFlow/Keras, Matplotlib/Seaborn

## Running this project
1. Clone the repo
2. `pip install -r requirements.txt`
3. Open `black_friday.ipynb` in Jupyter
