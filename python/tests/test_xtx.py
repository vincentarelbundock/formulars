"""Compare the optional structured backend with formulars' own design."""

import polars as pl
import pytest

import formulars as f

XtX = pytest.importorskip("XtX")
if not hasattr(XtX, "from_blocks"):
    pytest.skip("XtX needs from_blocks", allow_module_level=True)
np = pytest.importorskip("numpy")


@pytest.fixture
def data():
    return pl.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "g": list("ababac"), "h": list("uvuvvu")}
    )


def check(model):
    design = model.design(backend="xtx")
    assert isinstance(design, XtX.Design)
    assert design.structured
    frame = model.design().filter(model.is_valid())
    assert design.columns == frame.columns
    np.testing.assert_array_equal(design.index, np.flatnonzero(model.is_valid()))
    x = frame.to_numpy().astype(float)
    np.testing.assert_array_equal(np.asarray(design), x)
    np.testing.assert_array_equal(design.to_sparse().toarray(), x)
    np.testing.assert_allclose(design.crossprod(), x.T @ x, atol=1e-12)
    b = np.arange(design.p, dtype=float)
    y = np.arange(design.n, dtype=float)
    np.testing.assert_allclose(design @ b, x @ b, atol=1e-12)
    np.testing.assert_allclose(design.T @ y, x.T @ y, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(design[::2]), x[::2])


@pytest.mark.parametrize(
    "source",
    [
        "1",
        "x*g",
        "0 + g:h",
        "g*h",
        "i(g,x,ref='a')",
        "poly(x,2)*g",
        "x ~ g | h",
        "C(g, omit='b')",
        "0 + g + h",
    ],
)
def test_design(source, data):
    check(f.parse(source).fit(data)[0])


def test_selection_and_transform(data):
    data = data.with_columns(y=pl.Series([1, None, 2, 3, 4, 5]))
    model = f.parse("y ~ center(x) * g | h").fit(data)[0]
    predictors = model.select(f.Role.Independent)
    check(predictors)
    check(predictors.select_terms("center(x)", role=f.Role.Independent))
    check(predictors.transform(data.head(3).drop("y")))


def test_wide_design():
    n = 10000
    data = pl.DataFrame({"g": [str(i) for i in range(n)]})
    model = f.parse("0 + g").fit(data)[0]
    design = model.design(backend="xtx")
    assert design.shape == (n, n)
    np.testing.assert_array_equal(design @ np.ones(n), np.ones(n))


def test_missing_values_across_terms(data):
    data = data.with_columns(
        x=pl.Series([1.0, None, 3.0, 4.0, 5.0, 6.0]),
        g=pl.Series(["a", "a", None, "b", "c", "b"]),
    )
    model = f.parse("x*g").fit(data)[0]
    check(model)
    # The adapter must not clear the nulls in the original frame.
    assert model.design()["x"].null_count() == 2


def test_unseen_levels_and_missing_values(data):
    predictors = f.parse("x*g").fit(data)[0]
    new = pl.DataFrame({"x": [1.0, None, 3.0, 4.0], "g": ["new", "a", "b", None]})
    transformed = predictors.transform(new)
    check(transformed)
    np.testing.assert_array_equal(transformed.design(backend="xtx").index, [2])
