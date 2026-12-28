# formulars

This library is an implementation of Wilkinson formulas in Rust with a Python API.
It transforms input data according to formula strings representing regression models.
It is designed as the formula-backend for [`PyFixest`](https://github.com/py-econometrics/pyfixest) but intended to be generic.

## Installation

```bash
pip install formulars
```

## Quickstart

```python
import polars

import formulars

data = polars.DataFrame(
    {
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "category": ["a", "b", "a", "c", "a", "b"],
    }
)

# Parse formula string and fit it on the input data
model, = formulars.parse("y ~ x + C(category, omit='a')").fit(data)

# The "design matrix" represented by the formula string
model.design()
# Select a part of a design matrix by its role
model.select(formulars.Role.Independent).design()
# Select the data associated with a formula term 
model.select_terms("C(category, omit='a')", role=formulars.Role.Independent).design()
```

## Overview

The library is inspired by the Python tradition of Wilkinson formulas and users of [`patsy`](https://github.com/pydata/patsy) and [`formulaic`](https://github.com/matthewwardrop/formulaic) should find the formula syntax familiar.

> [!NOTE]
> While the formula syntax is relatively standard, `formulars` does not aim to be faithful to any existing API.

### Key features

- Stateful transforms for consistent design matrix construction across fitting and prediction, for example `poly`, `center`, or categorical encodings `C`
- Structural full-rankness guarantees, for example `y ~ 1 + C(category)`
- `formulaic`'s multistage syntax, for example `y ~ x1 + [x2 ~ z]`
- Several features inspired by the formidable R library [`fixest`](https://github.com/lrberge/fixest)
    - [Fixed effect encoding](https://lrberge.github.io/fixest/articles/fixest_walkthrough.html), for example `y ~ x | category`
    - [Multiple estimation](https://lrberge.github.io/fixest/articles/multiple_estimations.html), for example `y ~ sw(x, category)`
    - [Categorical interactions](https://lrberge.github.io/fixest/reference/i.html), for example `y ~ i(category, x, ref='a')`

### Optional XtX backend

With [XtX](https://github.com/vincentarelbundock/XtX) installed, use
`backend="xtx"` to compute products directly from factor codes and numeric
columns. The default `design()` still returns a Polars DataFrame.

```python
predictors = model.select(formulars.Role.Independent)
X = predictors.design(backend="xtx")
gram = X.crossprod()
X_new = predictors.transform(data.head(2)).design(backend="xtx")
```

The returned `XtX.Design` contains the selected columns in formulars order
on rows where `model.is_valid()` is true. Its `index` gives their zero-based
positions. Apply the same mask to outcomes and weights. Select predictors
before conversion to exclude responses and fixed-effect codes. Use formulars
for transformations on new data, since the design has no Formulaic model spec.

The adapter requires a build of XtX exposing `XtX.from_blocks`. Only
`backend="xtx"` imports XtX.
