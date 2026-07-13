<<<<<<< HEAD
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

1. Dropped `User_ID` (identifier, no predictive value).
2. **Gender** encoded as binary (`F`→0, `M`→1).
3. **Age** bucketed and encoded as an ordinal scale (`0-17`→1 ... `55+`→7).
4. **City_Category** one-hot encoded (`A`/`B`/`C`), dropping the first category to avoid redundancy.
5. **Missing values:**
   - `Product_Category_2` and `Product_Category_3` had missing entries (products with fewer than 3 categories) — filled with the column mode, since these are discrete categorical codes.
6. **Stay_In_Current_City_Years:** cleaned the `4+` label to `4` and converted the column to integer.
7. Dropped `Product_ID` before modeling (identifier only).
8. Split the merged data back into train (non-null `Purchase`) and test (null `Purchase`) sets.
9. Performed a further train/validation split (67/33) on the labeled data, then scaled features with `StandardScaler`.

## Exploratory Data Analysis — Key Observations

- **Gender vs. purchase:** Men show consistently higher purchase amounts than women across all age groups — likely because men's items in this dataset tend to be pricier.
- **Occupation vs. purchase:** The male-spending pattern holds across most occupations, except occupation 18, where women spend more than men — possibly a higher-paying occupation with different category preferences.
- **Product categories:** `Product_Category_1` is purchased far more often than `Product_Category_2` or `Product_Category_3`, and also has more distinct product codes.
- Purchase amounts are fairly consistent across products within a category, and the gender spending gap holds steady across all three product categories.

## Modeling

Six regression approaches were compared, all trained on the same scaled train/test split:

| Model | R² Score |
|---|---|
| Linear Regression | 12.9% |
| Decision Tree | 55.8% |
| Random Forest (100 trees) | 62.9% |
| Neural Network (Dense 256→128→64→1, dropout) | see notebook output |
| LightGBM (1000 trees, lr=0.01) | 66.0% |
| XGBoost (500 trees, lr=0.1) | 66.9% |
| **XGBoost (tuned: 1000 trees, max_depth=10, subsample/colsample=0.8, regularization)** | **67.1% — best** |

**Takeaway:** Purchase amount has a non-linear relationship with the available features (Linear Regression performs poorly), and gradient-boosted trees clearly outperform simpler models. Hyperparameter tuning (deeper trees, slower learning rate, added regularization) gave XGBoost a small additional edge over its default configuration and over LightGBM.

## Notebook Structure

The notebook (`black_friday.ipynb`) is organized as:

1. **Problem Statement** — business context and objective
2. **Data Cleaning & Preparation** — loading, merging, encoding, missing-value handling
3. **Exploratory Data Analysis** — visualizations and observations on gender/occupation/category spending patterns
4. **Train/Test Separation** — splitting merged data back into labeled/unlabeled sets
5. **Train-Test Split & Feature Scaling** — validation split and `StandardScaler`
6. **Model Training and Selection** — Linear Regression, Decision Tree, Random Forest, Neural Network, XGBoost, LightGBM, and tuned XGBoost

## Possible Next Steps

- Predict `Purchase` for the held-out test set using the tuned XGBoost model and export predictions.
- Try feature engineering (e.g. average purchase per user, per product) to boost signal beyond the raw categorical features.
- Run a proper hyperparameter search (grid/random/Bayesian) on LightGBM and XGBoost rather than manual tuning.
- Investigate occupation 18's reversed gender-spending pattern in more depth.
=======
# BlackFriday-Analysis
>>>>>>> 97fb67c1f3a6f8ba0540b7ea097f2427b0360c82
