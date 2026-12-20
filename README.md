# Machine Learning practice

This folder is my notebook log of learning machine learning from raw tables, not a finished app. Each notebook starts with the same question: what is in this dataset, which columns actually matter, and how do I turn them into numbers a model can use?

There are three datasets and three notebooks. The first two are mostly exploratory data analysis, cleaning, and feature work. The third is the first time I trained models and compared them.

| Notebook | Data | Rows | Question | Where it stops |
| --- | --- | --- | --- | --- |
| `index.ipynb` | `insurance.csv` | 1,338 | What drives medical insurance charges? | Linear regression |
| `index2.ipynb` | `heart.csv` | 819 | Which measurements line up with heart disease? | Feature tests, no classifier yet |
| `car_pred_model.ipynb` | `ford.csv` | 17,966 | Can listing details predict a used Ford's price? | Two linear models, encoding comparison |

Run the notebooks from this folder so `pd.read_csv(...)` finds the CSVs. The local environment is in `venv/`.

```bash
source venv/bin/activate
jupyter notebook
```

## What this repo is

I am practicing the path from a CSV to a first model:

1. Look at shape, dtypes, missing values, and basic stats.
2. Plot distributions and relationships.
3. Clean bad values and encode categories.
4. Build a few new features and scale the numeric ones.
5. Keep features that show a real association with the target.
6. Fit a simple model and score it.

Pandas, NumPy, Matplotlib, Seaborn, SciPy, and scikit-learn are the tools. Jupyter is the workspace.

## Insurance charges (`index.ipynb`)

`insurance.csv` has age, sex, BMI, children, smoker, region, and charges. There were no missing values. I plotted the numeric columns, counted the categories, checked outliers with boxplots, and looked at a correlation heatmap.

Cleaning and encoding:

- Dropped duplicate rows (1,338 → 1,337).
- Turned `sex` and `smoker` into binary columns (`is_female`, `is_smoker`).
- One-hot encoded `region` with `drop_first=True`.
- Cut BMI into Underweight, Normal, Overweight, and Obese, then one-hot encoded those bins.
- Scaled `age`, `bmi`, and `children` with `StandardScaler`.

I binned `charges` into quartiles and ran a chi-square test on each categorical column. Smoker status was the strongest association. Southeast region, sex, and the obese BMI flag also stayed under the 0.05 cutoff. The other region and BMI dummies did not, so I left them out of the final table.

The kept columns were age, sex, BMI, children, smoker, southeast, obese, and charges. An 80/20 split and `LinearRegression` gave about **R² 0.80** and **adjusted R² 0.80** on the test set.

What I took from this one: smoking dominates the bill, encoding and binning are part of feature design, and a chi-square test is a way to drop weak categories before fitting.

## Heart disease (`index2.ipynb`)

`heart.csv` is a classification table: age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise angina, oldpeak, ST slope, and a `HeartDisease` label. The split is uneven, 461 with disease and 358 without. There were no duplicate rows and no NaNs, but some cholesterol and resting blood pressure values were stored as 0. I treated those zeros as missing and replaced them with the mean of the non-zero values.

Then I one-hot encoded the text columns, cut age into Young / Adult / Middle-aged / Senior, and scaled Age, RestingBP, Cholesterol, MaxHR, and Oldpeak.

I have not trained a classifier here yet. The notebook stops at two association checks:

- Chi-square between each categorical column and `HeartDisease`. ST slope, exercise angina, atypical chest pain, sex, and age group were associated with the label. Typical angina (`ChestPainType_TA`) was not.
- An independent t-test comparing each numeric column between the disease and no-disease groups. The t-statistics point the expected way: higher age, resting BP, fasting blood sugar, and oldpeak in the disease group, and lower max heart rate.

What I took from this one: a 0 can be a missing value in disguise, class balance is something to check before modeling, and categorical vs numeric features need different tests. The next step for this notebook is an actual classifier on the features those tests kept.

## Used Ford prices (`car_pred_model.ipynb`)

`ford.csv` is the largest table: model, year, price, transmission, mileage, fuel type, tax, mpg, and engine size. No missing values. Most rows are Fiesta and Focus, manual gearboxes, and petrol. I plotted price against year, mileage, engine size, transmission, model, and fuel type. Newer cars and lower mileage sit at higher prices. A few model and fuel categories are tiny (Electric, Other, and some rare models).

The experiment was encoding, not a new algorithm. I built two feature matrices from the same columns:

- One-hot encoding for model, transmission, and fuel type.
- Label encoding for those same three columns.

Numeric columns were scaled with `StandardScaler` in both versions. Each matrix went into its own `LinearRegression`.

Printed scores on the held-out 20%:

- Label encoding: **R² about 0.74**
- One-hot encoding: **R² about 0.85**

One-hot won, which matches what I expected. Model names do not have a numeric order, so labeling Fiesta as 3 and Focus as 7 asks the linear model to treat that order as meaningful. Dummy columns do not.

One limit of this notebook: both models were fit on the full feature matrix, then scored on the test split. Those R² numbers mix training rows into the fit, so they are higher than a real holdout score. The split is created, but `.fit` is called on all of `X`, not on `X_train`. The comparison still favors one-hot; the absolute scores are not clean test scores.

What I took from this one: the same linear model can look very different depending on how categories are encoded, and the train/test split only counts if the model is fit on the training rows alone.

## What I have learned so far

- EDA is the first model. Shape, dtypes, value counts, histograms, boxplots, and a correlation heatmap tell me what is broken or skewed before I fit anything.
- Missing data is not only `NaN`. A zero cholesterol or a zero blood pressure can be a placeholder.
- Binary columns can be mapped by hand. Multi-class columns belong in `get_dummies`. Label encoding is a poor fit when the categories have no order.
- New columns can come from bins: BMI categories, age groups. They still have to earn a place in the model.
- Scaling puts numeric columns on a comparable range. I used `StandardScaler` on the columns I planned to treat as continuous.
- Chi-square is for category vs category. A t-test is for a number vs a two-group label. A small p-value is a reason to keep a feature, not proof that it causes the target.
- `train_test_split`, `LinearRegression`, R², and adjusted R² are enough to get a first regression number. Adjusted R² penalizes extra columns, which mattered on the insurance model.
- A score is only as honest as the split. Fitting on every row and then scoring the test slice inflates R².

I have not done cross-validation, regularization, tree models, or a heart-disease classifier yet. Those are the natural next notebooks, starting by refitting the Ford models on `X_train` only.
