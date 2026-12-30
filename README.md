# Housing Price Prediction

A Jupyter Notebook project for estimating residential house prices using multiple linear regression. The project uses the `Housing.csv` dataset and covers exploratory data analysis, data preprocessing, feature selection, model diagnostics, evaluation, and a price-prediction utility.

## Project files

- `Housing.csv` — housing dataset used by the notebook.
- `Housing_Price_Prediction.ipynb` — notebook containing the complete analysis and model.

## Dataset

The dataset contains a `price` target variable and 12 predictors:

- **Numeric:** `area`, `bedrooms`, `bathrooms`, `stories`, `parking`
- **Yes/no indicators:** `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`
- **Categorical:** `furnishingstatus`

The notebook checks that the required columns are present and identifies missing values before modeling. It converts yes/no values to 1/0 and applies one-hot encoding to the furnishing-status variable, dropping the first category.

## Setup and run

Use Python 3 with Jupyter Notebook or JupyterLab. Install the required packages:

```bash
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn statsmodels
```

Place `Housing.csv` in the same folder as the notebook. Start Jupyter from the project folder, open `Housing_Price_Prediction.ipynb`, and run the cells in order.

## Modeling workflow

1. Explore the target and predictor distributions, correlations, and relationships with house prices.
2. Split the dataset into training and test sets.
3. Fit a MinMax scaler on the numeric and encoded predictors in the training set only. The target remains in its original price units.
4. Use Recursive Feature Elimination (RFE) to select an initial subset of features.
5. Apply OLS backward elimination to the RFE-selected subset, removing features with p-values above 0.05.
6. Inspect variance inflation factors (VIF) and training residual diagnostics.
7. Evaluate predictions on the held-out test set using R², MAE, MSE, and RMSE.

RFE and OLS backward elimination are sequential stages of a single feature-selection workflow, rather than two independent models. The final regression equation uses scaled predictors and predicts prices in the dataset's original units. Diagnostic checks can help assess model behavior, but they do not prove that all regression assumptions are satisfied.

## Analysis and results

The supplied dataset contains 545 records. In the documented 80/20 train-test split (random seed 42), RFE retained the following features:

- `area`
- `bathrooms`
- `stories`
- `basement`
- `hotwaterheating`
- `airconditioning`
- `parking`
- `prefarea`

All retained predictors had OLS p-values below 0.05, so backward elimination did not remove any additional features. The displayed VIF values were approximately 1.04–1.30, indicating low multicollinearity among the selected predictors for that training split.

Held-out test-set results from the documented notebook run:

| Model | R² | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Linear regression baseline (all encoded predictors) | 0.653 | — | — |
| RFE + OLS backward elimination | 0.627 | 1,017,722 | 1,372,562 |

The final model's errors are expressed in the dataset's price units. Its test R² is lower than that of the all-feature baseline on this split, meaning the reduced feature set did not improve predictive performance in this run. This demonstrates that selecting features based on training-set statistical significance does not necessarily maximize test-set accuracy. The residual diagnostics also indicate departures from normality in the training residuals, so statistical inference should be interpreted cautiously.

These results come from one fixed train-test split and are not a guarantee of future performance. Results may vary with changes to the dataset, split, or software-library versions. Repeated cross-validation and comparison with the baseline model can provide a more robust performance estimate.

## Price calculator

After running all notebook cells, use `predict_house_price` with values for all input features:

```python
estimate = predict_house_price(
    area=7420,
    bedrooms=4,
    bathrooms=2,
    stories=3,
    parking=2,
    mainroad="yes",
    guestroom="no",
    basement="no",
    hotwaterheating="no",
    airconditioning="yes",
    prefarea="yes",
    furnishingstatus="furnished",
)

print(f"Estimated price: {estimate:,.2f}")
```

Binary inputs must be `"yes"` or `"no"`. The furnishing-status value must match a category available in the dataset. The prediction function applies the same encoding and training-fitted scaling used by the model.

## Notes

- Keep the dataset and notebook in the same project folder unless the notebook's data-loading path is updated.
- Run the notebook cells in order so preprocessing and model-training objects are initialized before using the prediction function.
- The reported metrics describe the documented notebook run. Re-run the notebook to obtain results for your own environment and dataset.
