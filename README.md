# Ford Car Price Prediction

## Project Overview

**Ford Car Price Prediction** is a supervised machine learning project that estimates the selling price of a used Ford vehicle from its specifications and usage history.

The project explores the relationship between a car's characteristics—such as model, registration year, transmission, mileage, fuel type, road tax, fuel economy and engine size—and its market price. It then trains and compares two Linear Regression approaches using different ways of encoding categorical features.

The goal is to build a practical baseline model that can learn pricing patterns from historical vehicle data and produce an estimated price for a car with known attributes.

---

## Project Objectives

- Explore a real-world used-car dataset and understand its structure.
- Study how vehicle attributes relate to selling price.
- Inspect missing values, data types and numerical distributions.
- Convert categorical features into a format suitable for machine learning.
- Scale numerical features where appropriate.
- Train a Linear Regression model.
- Evaluate model performance using the R² score and Adjusted R².
- Compare One-Hot Encoding with Label Encoding.

## Dataset

The notebook loads `ford.csv` from the Kaggle dataset:

`adhurimquku/ford-car-price-prediction`

The dataset contains **17,966 records and 9 columns**. Each row represents a Ford vehicle listing.

| Column | Description |
|---|---|
| `model` | Ford vehicle model |
| `year` | Year of manufacture/registration recorded in the dataset |
| `price` | Vehicle price; this is the prediction target |
| `transmission` | Transmission type |
| `mileage` | Distance travelled by the vehicle |
| `fuelType` | Fuel type |
| `tax` | Vehicle tax value recorded in the dataset |
| `mpg` | Miles per gallon, a measure of fuel economy |
| `engineSize` | Engine size |

### Target and input features

- **Target (`y`):** `price`
- **Input features (`X`):** `model`, `year`, `transmission`, `mileage`, `fuelType`, `tax`, `mpg`, and `engineSize`

The target is separated from the input features so the model learns to predict price rather than using the answer as an input.

## Tools and Libraries

- **Python** — project programming language
- **Pandas** — loading and working with tabular data
- **NumPy** — numerical operations
- **Matplotlib** and **Seaborn** — exploratory data analysis and visualizations
- **Scikit-learn** — encoding, scaling, train/test splitting, Linear Regression and evaluation

## Project Workflow

### 1. Load the data

The notebook reads the CSV file into a Pandas DataFrame and inspects the first few records.

```python
df = pd.read_csv("ford.csv")
df.head()
```

### 2. Understand the dataset

The notebook checks the dataset dimensions, column data types, descriptive statistics and missing-value counts.

Key observations recorded in the notebook:

- Total records: **17,966**
- Total columns: **9**
- Categorical/object columns: `model`, `transmission`, `fuelType`
- Numerical columns: `year`, `price`, `mileage`, `tax`, `mpg`, `engineSize`
- Missing values reported: **0 in every column**

The descriptive statistics show that:

- Vehicle prices range from **495 to 54,995**.
- The average listed price is approximately **12,279.53**.
- Mileage ranges from **1 to 177,644**.
- The recorded year ranges from **1996 to 2060**.
- Engine size ranges from **0.0 to 5.0**.

These ranges are useful for understanding the data, but unusual values should be investigated before treating them as valid observations.

### 3. Exploratory Data Analysis (EDA)

The notebook uses several plots to explore the data:

| Visualization | Purpose |
|---|---|
| Price histogram with KDE | Understand the distribution of vehicle prices |
| Correlation heatmap | Inspect correlations among numerical columns |
| Year vs. price boxplot | Compare price distributions across vehicle years |
| Mileage vs. price scatterplot | Explore the relationship between mileage and price |
| Engine size vs. price boxplot | Compare prices across engine sizes |
| Transmission vs. price boxplot | Compare prices across transmission categories |
| Fuel type vs. price boxplot | Compare prices across fuel categories |
| Model vs. price boxplot | Compare prices across Ford models |
| Tax vs. MPG boxplot | Explore the distribution of MPG across tax values |
| MPG vs. price boxplot | Compare prices across MPG values |

These visualizations support initial understanding of the dataset and help identify patterns or values that may need further investigation. The notebook does not record written conclusions for each chart, so specific relationships should be confirmed by reviewing the plotted figures rather than assumed.

### 4. Separate features and target

The notebook separates the price column from the predictor columns:

```python
X = df.drop(columns=["price"])
y = df["price"]
```

This creates eight input features and one target variable while keeping their row alignment.

### 5. Encode categorical features

Machine learning algorithms such as Linear Regression require numerical input. The project tests two encoding methods.

#### Approach A: One-Hot Encoding

```python
X_one_encode = pd.get_dummies(
    X,
    columns=["model", "transmission", "fuelType"],
    drop_first=True
)
```

One-Hot Encoding creates separate indicator columns for the categories. The notebook uses `drop_first=True` to omit one category from each categorical feature and reduce redundant columns.

After encoding, the feature table contains **34 columns**.

#### Approach B: Label Encoding

```python
from sklearn.preprocessing import LabelEncoder

columns = ["model", "transmission", "fuelType"]

X_label_encode = X.copy()
label_encoders = {}

for col in columns:
    encoder = LabelEncoder()
    X_label_encode[col] = encoder.fit_transform(
        X_label_encode[col].astype(str)
    )
    label_encoders[col] = encoder
```

Label Encoding assigns an integer to each distinct category. In this dataset, the notebook identifies:

- `model`: 24 categories
- `transmission`: 3 categories
- `fuelType`: 5 categories

**Important modelling note:** Label Encoding gives categories numerical codes, but those codes do not represent a real ranking or distance between categories. A Linear Regression model may interpret the codes as ordered numerical values. This can make Label Encoding less suitable for nominal categories such as car model, transmission and fuel type. The comparison in this project illustrates why the encoding choice matters.

### 6. Scale numerical features

For the One-Hot Encoding approach, the notebook standardizes the numerical columns using `StandardScaler`:

```python
from sklearn.preprocessing import StandardScaler

numerical_cols = ["year", "mileage", "tax", "mpg", "engineSize"]

scaler = StandardScaler()
X_one_encode[numerical_cols] = scaler.fit_transform(
    X_one_encode[numerical_cols]
)
```

Standardization transforms numerical features to a common scale based on their mean and standard deviation.

The notebook also scales all columns in the Label-Encoded feature table, including the encoded categorical columns. This is worth revisiting: scaling integer category codes does not remove the artificial ordering introduced by Label Encoding.

### 7. Split the data

The notebook uses a 67% training / 33% testing split:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_one_encode,
    y,
    test_size=0.33,
    random_state=42
)
```

The resulting split contains:

- Training records: **12,037**
- Testing records: **5,929**

The same split settings are used for the Label-Encoded experiment. `random_state=42` makes the split reproducible.

### 8. Train the Linear Regression models

The project fits two Linear Regression models:

- **Model 1:** One-Hot Encoded features with standardized numerical columns.
- **Model 2:** Label-Encoded features with the feature columns standardized.

```python
from sklearn.linear_model import LinearRegression

regressor = LinearRegression()
regressor.fit(X_train, y_train)

y_pred = regressor.predict(X_test)
```

The model learns a linear relationship between the input vehicle features and the target price.

### 9. Evaluate model performance

The notebook calculates the R² score for both experiments and Adjusted R² for the One-Hot Encoding model.

**R² score** measures how much of the variation in the target price is explained by the model on the test data. A value closer to 1 indicates a stronger fit on that test set.

**Adjusted R²** adjusts the R² score based on the number of predictors, penalizing the addition of predictors that do not improve the model sufficiently.

---

## Results

The notebook reports the following test-set results:

| Encoding approach | Model | R² score | Adjusted R² |
|---|---|---:|---:|
| One-Hot Encoding | Linear Regression | **0.8397** | **0.8387** |
| Label Encoding | Linear Regression | **0.7310** | Not calculated in notebook |

### What do these results mean?

- The One-Hot Encoding experiment achieved an R² score of approximately **0.84**.
- The Label Encoding experiment achieved an R² score of approximately **0.73**.
- In these notebook experiments, One-Hot Encoding performed better by approximately **0.109 R² points**.
- The result is consistent with the concern that integer labels can introduce an artificial order among nominal categories when used with Linear Regression.

These are the scores recorded in the notebook, not a guarantee of performance on future listings or on a different dataset.

## Key Takeaways

1. The project demonstrates an end-to-end regression workflow, from loading and exploring data to training and evaluating a model.
2. The dataset has no missing values according to the notebook's null-value check.
3. Encoding strategy has a noticeable effect on the reported model performance.
4. One-Hot Encoding performed better than Label Encoding in the experiments recorded here.
5. Data validation is important: the maximum year of **2060** and minimum engine size of **0.0** should be investigated before finalizing the model.
6. The model is a useful baseline, but further validation and evaluation are needed before using it for real-world pricing.

## Limitations and Recommended Improvements

The following are recommendations for a stronger next version; they are **not steps already completed** in the notebook.

- **Clean category text:** Some model values contain leading spaces, and the dataset includes both `Focus` and ` Focus` as separate categories. Apply whitespace cleanup (for example, `.str.strip()`) and review category spelling/case before encoding.
- **Investigate unusual values:** Verify the year value `2060`, engine size `0.0`, and extreme MPG/tax values against the source data. Correct, remove or retain them only with a documented reason.
- **Prevent data leakage:** Fit the scaler on the training data only, then use that fitted scaler to transform the test data. Better still, use a Scikit-learn `Pipeline` and `ColumnTransformer`.
- **Use a pipeline:** Keep preprocessing and model training together so the same transformations are applied consistently to training data and new car records.
- **Add regression metrics:** Calculate MAE and RMSE as well as R². MAE and RMSE express prediction error in the same price units and make the model's typical error easier to interpret.
- **Calculate Adjusted R² for both models:** This will make the comparison more complete.
- **Try additional algorithms:** Compare Linear Regression with models such as Decision Tree Regressor, Random Forest Regressor and Gradient Boosting.
- **Use cross-validation:** Evaluate performance across multiple folds instead of relying on a single train/test split.
- **Inspect residuals:** Compare actual and predicted prices to identify systematic overpricing or underpricing.
- **Keep a final untouched test set:** Use training/validation data for model selection and evaluate the chosen model once on the final test set.

## How to Run the Project

1. Download the Ford car dataset and place `ford.csv` in the project folder.
2. Install the required libraries:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

3. Open the notebook in Jupyter Notebook, JupyterLab or VS Code.
4. Update the CSV path in the data-loading cell to match your local file location.
5. Run the notebook cells from top to bottom.
6. Review the EDA charts, encoding experiments and evaluation results.

## Conclusion

This project builds a baseline model for estimating used Ford car prices using vehicle details. It explores the dataset, prepares categorical and numerical features, trains Linear Regression models and compares two categorical encoding strategies.

The One-Hot Encoding experiment produced the stronger result in this notebook, with an R² score of **0.8397** and an Adjusted R² of **0.8387**, compared with an R² score of **0.7310** for the Label Encoding experiment.

Beyond the model score, the project highlights an important lesson in machine learning: preprocessing decisions—especially how categorical data is represented—can materially affect model performance. Further data validation, leakage-safe preprocessing, additional error metrics and cross-validation would make the project more robust and suitable for practical use.

---

*Project documentation prepared from the supplied Jupyter Notebook. Results and completed steps reflect the notebook; suggested improvements are identified separately.*
