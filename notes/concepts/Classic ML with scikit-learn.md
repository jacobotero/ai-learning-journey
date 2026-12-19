# Classic ML with scikit-learn

**Phase 0 side quest** · Related: [[Data Leakage]] · [[Overfitting and Validation Data]] · [[Train and Test Data]] · [[Neural Network (MLP)]] · Code: `phase0/09_titanic.ipynb`

## The one-sentence version
For **tables of data** (rows = examples, columns = features), classic models like logistic regression and random forests are fast, strong and interpretable, and they often beat neural networks.

## The workflow I followed (Titanic, 1,309 passengers)
1. **Explore** with pandas: `df.head()`, `df.shape`, `df.info()` (types and missing counts), `value_counts()`, `groupby(...).mean()`
2. **Fix types:** `survived` was a `category` → `df["survived"].astype(int)`
3. **Choose features**, and drop leakage (`boat`, `body`), IDs/free text (`name`, `ticket`) and mostly-missing columns (`cabin` 77%, `home.dest` 43%)
4. **Encode text as numbers:** `sex` → `(X["sex"] == "female").astype(int)`; `embarked` → **one-hot** with `pd.get_dummies(X, columns=["embarked"], dtype=int)`
5. **Split:** `train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)`
6. **Fill gaps with training-set medians only** (see [[Data Leakage]])
7. **Baseline** first, then models; compare **train vs. test**
8. **Interpret** what the model learned

## pandas basics
- **DataFrame** = table with named columns; one column = **Series**. `df` is the conventional name.
- `df["col"]` = one column; `df[["a", "b"]]` (a list) = a smaller DataFrame; `.copy()` to make it independent
- `.isna().sum()` = missing values per column (True = 1). `fillna(v)`, `astype(t)` and `get_dummies` **return new objects**, so store the result.
- **Read tracebacks from the bottom:** `TypeError: category dtype does not support aggregation 'mean'` was the only line that mattered.

## Why one-hot instead of C = 0, Q = 1, S = 2
Numbers imply an **order and distances** (Q "between" C and S), which is meaningless for ports. One-hot gives each category its own yes/no column. GPT tokens start out the same way.

## The scikit-learn interface (the same for every model)
```python
model = SomeModel(...)
model.fit(X_train, y_train)       # the whole training loop in one line
model.score(X_test, y_test)       # accuracy
```
`random_state` = scikit-learn's word for a **seed**. Names ending in `_` (like `coef_`) only exist **after** `.fit()`.

## The models
- **Baseline (always "died"):** 61.8%. Every model must beat this. 80% means nothing without it.
- **Logistic regression:** **one neuron** (`w · x + b` → sigmoid → probability of surviving). It's my `Neuron` with a different activation. **80.5%**
- **Decision tree:** a learned flowchart of yes/no questions. **Random forest:** about 100 trees on random samples, voting. 79.8% unlimited (overfit), **80.5%** with `max_depth=5`.

## Reading the weights (`log_model.coef_`)
```
sex (female=1)  +2.45   strongest: "women and children first"
pclass          -0.95   cheaper class → lower survival (1st class was nearer the lifeboats)
age             -0.035  per year: across 30 years ≈ -1.05, as strong as pclass
fare            ≈ 0     large scale, and pclass already carries the information
```
⚠️ A weight's size depends on the feature's **scale**. To compare fairly, **standardize** the features first (the same idea as scaling MNIST pixels to 0–1).

## Mistakes I made
- Asked for `coef_` **before** `.fit()` → `has no attribute 'coef_'` (it doesn't exist until training).
- Named both models `model`, so the second overwrote the first. Use distinct names (`model_L`, `model_F`).
- An expression in the middle of a cell shows nothing; only the **last line** displays automatically (or use `print`).

## In my own words
<!-- one sentence, written by me -->
