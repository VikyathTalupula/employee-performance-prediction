# Employee Performance Prediction

Predicts each employee's **Performance Category** (High / Average / Low Performer) from HR data using
**XGBoost**.

## Steps
1. **Load** train and test data
2. **Explore** text columns and the target
3. **Missing values:** numeric → mean, text → mode (test data filled using *train* statistics to avoid leakage)
4. **Outliers:** checked with box plots (salary checked separately because of its scale)
5. **Encoding:** categorical columns encoded; `Employee_ID` dropped (kept aside for the submission file)
6. **Align columns** so the test data matches the training features exactly
7. **Class imbalance:** High Performers are rare, so classes were balanced with `RandomOverSampler`
8. **Train / test split**
9. **Model:** XGBoost classifier
10. **Cross-validation**
11. **Feature importance:** which factors matter most
12. **Final model** trained on all data → predictions for the test set

## Results
| Check | Score |
|---|---|
| Hold-out accuracy (oversampled data) | 0.965 |
| 10-fold CV (oversampled data) | 0.967 |
| **10-fold CV on original data (fair check)** | **0.886** |

**Why two scores?** Oversampling copies rows. If you oversample *before* splitting, a copy of the same employee can
land in both train and test, which inflates the score. The check on the original data gives the more realistic
estimate (~89%).

## Tools
Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · imbalanced-learn · XGBoost

## Author
**T S S V Vikyath**
