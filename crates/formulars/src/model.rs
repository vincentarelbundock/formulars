use crate::fit::Mode;
use crate::formula::{
    BuiltFactors, FittedExpression, FittedTerm, Role, Term, ValidationError, evaluate_terms,
    input_names, parse_one, restore_factors, save_factors,
};
use crate::parse::{ParseResult, parse_term};
use crate::selection::ColumnSelection;
use crate::transform::TransformError;
use crate::{FittedFixedEffect, Formula, FormulaColumn};
use polars::error::{PolarsError, PolarsResult};
use polars::prelude::{BooleanChunked, Column, DataFrame, PlSmallStr, Scalar};
use rmp_serde::{decode, encode};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug)]
pub struct FittedFormula {
    pub(crate) formula: Formula,
    pub(crate) expressions: BTreeMap<Role, FittedExpression>,
    pub(crate) selection: ColumnSelection,
}

impl FittedFormula {
    pub fn formula(&self) -> &Formula {
        &self.formula
    }

    pub fn columns(
        &self,
        role: Role,
    ) -> Result<impl Iterator<Item = FormulaColumn<'_>>, SelectionError> {
        Ok(self.expression(role)?.columns())
    }

    pub fn terms(&self, role: Role) -> &[FittedTerm] {
        self.expressions
            .get(&role)
            .map_or(&[], FittedExpression::terms)
    }

    pub fn input_names(&self) -> BTreeSet<PlSmallStr> {
        input_names(&self.all_terms())
    }

    pub fn transform(&self, data: &DataFrame) -> Result<BuiltFormula, ModelError> {
        let factors = evaluate_terms(&self.all_terms(), data, Mode::Transform)?;

        Ok(BuiltFormula {
            fitted: self.clone(),
            factors: Arc::new(factors),
        })
    }

    fn expression(&self, role: Role) -> Result<&FittedExpression, SelectionError> {
        self.expressions
            .get(&role)
            .filter(|expression| !expression.is_empty())
            .ok_or(SelectionError::MissingRole(role))
    }

    fn design_terms(&self) -> impl Iterator<Item = &FittedTerm> {
        self.expressions.values().flat_map(FittedExpression::terms)
    }

    /// The formula's terms including child formulas
    fn all_terms(&self) -> Vec<&Term> {
        let terms = self.design_terms();
        let children = self
            .expressions
            .values()
            .flat_map(FittedExpression::children);
        let children = children.flat_map(FittedFormula::all_terms);
        terms.map(FittedTerm::term).chain(children).collect()
    }

    fn is_full(&self) -> bool {
        self.all_terms() == self.formula.all_terms()
    }

    pub fn select(&self, roles: &[Role]) -> Result<Self, SelectionError> {
        if roles.is_empty() {
            return Err(SelectionError::EmptySelection);
        }

        let expressions = roles
            .iter()
            .map(|&role| Ok((role, self.expression(role)?.clone())))
            .collect::<Result<_, _>>()?;

        Ok(self.with_expressions(expressions))
    }

    pub fn select_terms(&self, source: &str, role: Role) -> Result<Self, SelectionError> {
        let expression = self.expression(role)?;

        let query = parse_term(source, role)
            .map_err(|error| SelectionError::InvalidQuery(error.to_string()))?;

        let selected = expression.select_terms(&query)?;

        Ok(self.with_expressions(BTreeMap::from([(role, selected)])))
    }

    pub fn children(&self, role: Role) -> FittedFormulas {
        let expression = self.expressions.get(&role).into_iter();
        let children = expression.flat_map(FittedExpression::children);
        FittedFormulas {
            entries: children.cloned().collect(),
        }
    }

    fn with_expressions(&self, expressions: BTreeMap<Role, FittedExpression>) -> Self {
        Self {
            formula: self.formula.clone(),
            expressions,
            selection: self.selection,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FittedFormulas {
    entries: Vec<FittedFormula>,
}

impl FittedFormulas {
    pub fn iter(&self) -> std::slice::Iter<'_, FittedFormula> {
        self.entries.iter()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get_by_str<'a>(&self, source: &'a str) -> ParseResult<'a, Option<&FittedFormula>> {
        let formula = parse_one(source)?;
        Ok(self.iter().find(|fitted| fitted.formula == formula))
    }

    pub fn input_names(&self) -> BTreeSet<PlSmallStr> {
        self.iter().flat_map(FittedFormula::input_names).collect()
    }

    pub fn transform(&self, data: &DataFrame) -> Result<BuiltFormulas, ModelError> {
        let terms: Vec<&Term> = self.iter().flat_map(FittedFormula::all_terms).collect();
        let factors = evaluate_terms(&terms, data, Mode::Transform)?;

        Ok(BuiltFormulas::build(self.entries.clone(), factors))
    }

    pub fn select(&self, roles: &[Role]) -> Result<Self, SelectionError> {
        if roles.is_empty() {
            return Err(SelectionError::EmptySelection);
        }

        let entries = self
            .iter()
            .map(|fitted| fitted.select(roles))
            .collect::<Result<_, _>>()?;

        Ok(Self { entries })
    }

    pub fn save(&self) -> Result<Vec<u8>, ModelError> {
        if !self.iter().all(FittedFormula::is_full) {
            return Err(ModelError::Saved(
                "cannot pickle a selection; pickle the whole fitted formula and select after loading"
                    .into(),
            ));
        }
        let formulas = self
            .iter()
            .map(|fitted| (fitted.formula.to_string(), fitted.selection))
            .collect::<Vec<_>>();
        let terms: Vec<&Term> = self.iter().flat_map(FittedFormula::all_terms).collect();

        let mut output = Vec::new();
        encode::write(&mut output, VERSION)?;
        encode::write(&mut output, &formulas)?;
        save_factors(&terms, &mut output)?;
        Ok(output)
    }

    pub fn restore(mut input: &[u8]) -> Result<Self, ModelError> {
        let version: String = decode::from_read(&mut input)?;
        if version != VERSION {
            return Err(ModelError::Saved(format!(
                "saved with formulars {version}, but this is formulars {VERSION}; fit the formula again"
            )));
        }
        let formulas: Vec<(String, ColumnSelection)> = decode::from_read(&mut input)?;
        let formulas = formulas
            .iter()
            .map(|(source, selection)| {
                let formula =
                    parse_one(source).map_err(|error| ModelError::Saved(error.to_string()))?;
                Ok((formula, *selection))
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        let terms: Vec<&Term> = formulas
            .iter()
            .flat_map(|(formula, _)| formula.all_terms())
            .collect();
        let factors = restore_factors(&terms, &mut input)?;
        if !input.is_empty() {
            return Err(ModelError::Saved(
                "invalid saved formula: trailing bytes".into(),
            ));
        }

        let factors = factors.iter().collect::<Vec<_>>();
        let entries = formulas
            .iter()
            .map(|(formula, selection)| formula.fitted(&factors, selection))
            .collect();
        Ok(Self { entries })
    }
}

impl From<FittedFormula> for FittedFormulas {
    fn from(fitted: FittedFormula) -> Self {
        Self {
            entries: vec![fitted],
        }
    }
}

/// A term before expansion into design columns. With codes, position p
/// selects code p / k and value p % k, where k is the number of values
/// (one implicit constant if empty). Without codes, p indexes values.
/// Empty values without codes denote the intercept.
pub struct DesignBlock<'a> {
    pub names: Vec<&'a str>,
    pub positions: Vec<usize>,
    pub codes: Option<&'a Column>,
    pub values: &'a [Column],
}

#[derive(Clone, Debug)]
pub struct BuiltFormula {
    fitted: FittedFormula,
    pub(crate) factors: Arc<BuiltFactors>,
}

impl BuiltFormula {
    fn with_fitted(&self, fitted: FittedFormula) -> Self {
        Self {
            fitted,
            factors: Arc::clone(&self.factors),
        }
    }

    pub fn fitted(&self) -> &FittedFormula {
        &self.fitted
    }

    pub fn formula(&self) -> &Formula {
        &self.fitted.formula
    }

    /// Selected terms in design order, without constructing indicator columns.
    pub fn design_blocks(&self) -> impl Iterator<Item = DesignBlock<'_>> {
        self.fitted.design_terms().map(|term| {
            let factor = term.term().source().map(|source| self.factors.get(source));
            DesignBlock {
                names: term.columns().map(|c| c.name()).collect(),
                positions: term.selected.iter().copied().collect(),
                codes: factor.and_then(|f| f.codes()),
                values: factor.map_or(&[], |f| f.values()),
            }
        })
    }

    pub fn design(&self) -> Result<DataFrame, ModelError> {
        let columns = self
            .fitted
            .design_terms()
            .map(|term| self.data(term))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(DataFrame::new(self.height(), columns.concat()).map_err(TransformError::from)?)
    }

    fn height(&self) -> usize {
        self.factors.valid.len()
    }

    pub fn is_valid(&self) -> BooleanChunked {
        BooleanChunked::from_bitmap("is_valid".into(), self.factors.valid.clone())
    }

    pub fn fixed_effects(&self) -> impl Iterator<Item = FittedFixedEffect> {
        let terms = self.fitted.terms(Role::FixedEffect).iter();
        terms.filter_map(|term| {
            let factor = self.factors.get(term.term().source()?);
            FittedFixedEffect::new(term.term(), factor.values())
        })
    }

    fn data(&self, term: &FittedTerm) -> Result<Vec<Column>, ModelError> {
        match term.term().source() {
            Some(source) => self.factors.get(source).columns(&term.selected),
            None => {
                let ones = |name: &str| {
                    Column::new_scalar(name.into(), Scalar::from(1.0_f64), self.height())
                };
                Ok(term.columns().map(|column| ones(column.name())).collect())
            }
        }
    }

    pub fn input_names(&self) -> BTreeSet<PlSmallStr> {
        self.fitted.input_names()
    }

    pub fn transform(&self, data: &DataFrame) -> Result<Self, ModelError> {
        self.fitted.transform(data)
    }

    pub fn select(&self, roles: &[Role]) -> Result<Self, SelectionError> {
        Ok(self.with_fitted(self.fitted.select(roles)?))
    }

    pub fn select_terms(&self, source: &str, role: Role) -> Result<Self, SelectionError> {
        Ok(self.with_fitted(self.fitted.select_terms(source, role)?))
    }

    pub fn children(&self, role: Role) -> BuiltFormulas {
        let children = self.fitted.children(role).entries.into_iter();
        BuiltFormulas::new(children.map(|child| self.with_fitted(child)).collect())
    }
}

#[derive(Clone, Debug)]
pub struct BuiltFormulas {
    entries: Vec<BuiltFormula>,
}

impl BuiltFormulas {
    fn new(entries: Vec<BuiltFormula>) -> Self {
        Self { entries }
    }

    pub(crate) fn build(fitted: Vec<FittedFormula>, factors: BuiltFactors) -> Self {
        let factors = Arc::new(factors);
        let entries = fitted.into_iter().map(|fitted| BuiltFormula {
            fitted,
            factors: Arc::clone(&factors),
        });
        Self::new(entries.collect())
    }

    pub fn fitted(&self) -> FittedFormulas {
        let entries = self.iter().map(|model| model.fitted.clone()).collect();
        FittedFormulas { entries }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, BuiltFormula> {
        self.entries.iter()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn get(&self, formula: &Formula) -> Option<&BuiltFormula> {
        self.entries.iter().find(|model| model.formula() == formula)
    }

    pub fn get_by_str<'a>(&self, source: &'a str) -> ParseResult<'a, Option<&BuiltFormula>> {
        let formula = parse_one(source)?;
        Ok(self.get(&formula))
    }

    pub fn input_names(&self) -> BTreeSet<PlSmallStr> {
        self.iter().flat_map(BuiltFormula::input_names).collect()
    }

    pub fn transform(&self, data: &DataFrame) -> Result<Self, ModelError> {
        self.fitted().transform(data)
    }

    pub fn select(&self, roles: &[Role]) -> Result<Self, SelectionError> {
        let fitted = self.fitted().select(roles)?.entries;
        let entries = self.iter().zip(fitted);
        Ok(Self::new(
            entries
                .map(|(model, fitted)| model.with_fitted(fitted))
                .collect(),
        ))
    }

    pub fn is_valid(&self) -> PolarsResult<BooleanChunked> {
        self.iter()
            .next()
            .map(BuiltFormula::is_valid)
            .ok_or_else(|| PolarsError::NoData("no fitted formulas to check".into()))
    }
}

impl<'a> IntoIterator for &'a BuiltFormulas {
    type Item = &'a BuiltFormula;
    type IntoIter = std::slice::Iter<'a, BuiltFormula>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

#[derive(Debug)]
pub enum ModelError {
    Validation(ValidationError),
    Transform(TransformError),
    TransformCall(String),
    Saved(String),
}

impl From<ValidationError> for ModelError {
    fn from(error: ValidationError) -> Self {
        Self::Validation(error)
    }
}

impl From<TransformError> for ModelError {
    fn from(error: TransformError) -> Self {
        Self::Transform(error)
    }
}

impl From<encode::Error> for ModelError {
    fn from(error: encode::Error) -> Self {
        Self::Saved(error.to_string())
    }
}

impl From<decode::Error> for ModelError {
    fn from(error: decode::Error) -> Self {
        Self::Saved(format!("invalid saved formula: {error}"))
    }
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Validation(error) => error.fmt(f),
            Self::Transform(error) => error.fmt(f),
            Self::TransformCall(message) | Self::Saved(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ModelError {}

#[derive(Debug)]
pub enum SelectionError {
    EmptySelection,
    MissingRole(Role),
    InvalidQuery(String),
    MissingTerm(String),
}

impl std::fmt::Display for SelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptySelection => f.write_str("select at least one role"),
            Self::MissingRole(role) => {
                write!(f, "model does not contain role {role:?}")
            }
            Self::InvalidQuery(message) => f.write_str(message),
            Self::MissingTerm(term) => {
                write!(f, "model does not contain term {term}")
            }
        }
    }
}

impl std::error::Error for SelectionError {}

#[cfg(test)]
mod tests {
    use super::{BuiltFormula, BuiltFormulas, FittedFormulas, Role, SelectionError};
    use crate::ColumnSelection;
    use polars::prelude::{BooleanChunked, DataFrame, PlSmallStr, df};

    fn fit_many(sources: &[&str], data: &DataFrame) -> BuiltFormulas {
        let formulas = crate::parse_many(sources.iter().copied()).unwrap();
        formulas.fit(data, ColumnSelection::FullRank).unwrap()
    }

    fn fit(source: &str, data: &DataFrame) -> BuiltFormula {
        let models = fit_many(&[source], data);
        models.iter().next().unwrap().clone()
    }

    fn with_children(model: &BuiltFormula) -> Vec<BuiltFormula> {
        let roles = [Role::Dependent, Role::Independent, Role::FixedEffect];
        let children = roles.map(|role| model.children(role));
        let children = children.iter().flatten().flat_map(with_children);
        std::iter::once(model.clone()).chain(children).collect()
    }

    fn names(model: &BuiltFormula) -> Vec<PlSmallStr> {
        model.design().unwrap().get_column_names_owned()
    }

    fn mask(valid: &BooleanChunked) -> Vec<bool> {
        valid.iter().map(Option::unwrap).collect()
    }

    mod saved {
        use super::*;
        use crate::model::VERSION;
        use polars::prelude::SchemaRef;

        fn data() -> DataFrame {
            df!(
                "y" => [1.0, 2.0, 3.0, 5.0],
                "x" => [4.0, 5.0, 7.0, 6.0],
                "firm" => ["b", "a", "b", "c"],
                "year" => [2020_i32, 2021, 2021, 2020],
            )
            .unwrap()
        }

        // Equality of frames ignores the names and dtypes of their columns
        fn frames(models: &BuiltFormulas) -> Vec<(SchemaRef, DataFrame)> {
            models
                .iter()
                .flat_map(with_children)
                .map(|model| model.design().unwrap())
                .map(|frame| (frame.schema().clone(), frame))
                .collect()
        }

        #[test]
        fn restored_formulas_are_the_saved_ones() {
            for source in [
                "y ~ poly(x, degree=2) + scale(x) + log(x)",
                "y ~ C(firm, ref='a')*x + firm:C(year)",
                "y ~ x | firm:year + firm[x]",
                "y ~ x + [x ~ scale(y) | firm] | year",
                "y ~ sw(scale(x), scale(y))",
            ] {
                for selection in [ColumnSelection::FullRank, ColumnSelection::All] {
                    let models = crate::parse(source).unwrap();
                    let models = models.fit(&data(), selection).unwrap();
                    let fitted = models.fitted();
                    let restored = FittedFormulas::restore(&fitted.save().unwrap()).unwrap();
                    assert_eq!(format!("{restored:?}"), format!("{fitted:?}"));
                    let new = data().slice(1, 2);
                    assert_eq!(
                        frames(&restored.transform(&new).unwrap()),
                        frames(&models.transform(&new).unwrap()),
                        "{source}"
                    );
                }
            }
        }

        #[test]
        fn selections_cannot_be_saved() {
            let model = fit("y ~ x + firm", &data());
            for selection in [
                model.select(&[Role::Independent]).unwrap(),
                model.select_terms("x", Role::Independent).unwrap(),
            ] {
                let fitted = FittedFormulas::from(selection.fitted().clone());
                assert!(fitted.save().is_err());
            }
        }

        #[test]
        fn formulas_saved_by_another_version_are_rejected() {
            let saved = fit_many(&["y ~ x"], &data()).fitted().save().unwrap();
            let version = rmp_serde::to_vec(VERSION).unwrap();
            let mut other = rmp_serde::to_vec("0.0.0").unwrap();
            other.extend(saved.strip_prefix(version.as_slice()).unwrap());
            assert!(FittedFormulas::restore(&other).is_err());
        }

        #[test]
        fn damaged_bytes_are_rejected() {
            let saved = fit_many(&["y ~ poly(x, 2) + C(year) | firm"], &data())
                .fitted()
                .save()
                .unwrap();
            for length in 0..saved.len() {
                let truncated = &saved[..length];
                assert!(FittedFormulas::restore(truncated).is_err(), "{length}");
            }
            let extended = [saved.as_slice(), &[0]].concat();
            assert!(FittedFormulas::restore(&extended).is_err());

            let mut unparsable = saved;
            let tilde = unparsable.iter().position(|&byte| byte == b'~').unwrap();
            unparsable[tilde] = b'(';
            assert!(FittedFormulas::restore(&unparsable).is_err());
        }
    }

    mod fixed_effects {
        use super::*;
        use crate::FittedFixedEffect;

        fn fixed_effect(model: &BuiltFormula) -> FittedFixedEffect {
            model.fixed_effects().next().unwrap()
        }

        fn codes(effect: &FittedFixedEffect) -> Vec<Option<u32>> {
            effect.codes().u32().unwrap().iter().collect()
        }

        #[test]
        fn new_data_gets_the_fitted_codes_and_its_own_loadings() {
            let training = df!(
                "y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0], "z" => [1.0, 1.0, 2.0],
                "firm" => ["a", "a", "b"], "year" => [2020, 2021, 2020],
            )
            .unwrap();
            let model = fit("y ~ 1 | firm:year[x, z]", &training);
            assert_eq!(codes(&fixed_effect(&model)), [Some(0), Some(1), Some(2)]);

            let input = df!(
                "y" => [7.0, 8.0], "x" => [9.0, 10.0], "z" => [3.0, 4.0],
                "firm" => ["b", "unseen"], "year" => [2020, 2021],
            )
            .unwrap();
            let effect = fixed_effect(&model.transform(&input).unwrap());
            assert_eq!(codes(&effect), [Some(2), None]);
            let expected = df!("x" => [Some(9.0), None], "z" => [Some(3.0), None]).unwrap();
            assert_eq!(effect.loadings(), &expected);
        }

        #[test]
        fn a_missing_loading_nulls_the_group_code() {
            let data = df!(
                "y" => [1.0, 2.0], "g" => ["a", "a"], "x" => [Some(1.0), None],
            )
            .unwrap();
            let effect = fixed_effect(&fit("y ~ 1 | g[[x]]", &data));
            assert_eq!(codes(&effect), [Some(0), None]);
        }
    }

    mod provenance {
        use super::*;
        use crate::{ComponentKey, ParameterValue};
        use polars::prelude::Scalar;

        fn text(value: &str) -> ComponentKey {
            ComponentKey::Scalar(Scalar::from(PlSmallStr::from(value)))
        }

        fn keys(source: &str, role: Role) -> Vec<Vec<ComponentKey>> {
            let data = df!(
                "y" => [1.0, 2.0, 3.0, 4.0], "x" => [2.0, 3.0, 5.0, 7.0],
                "g" => ["a", "b", "c", "c"],
            )
            .unwrap();
            let model = fit(source, &data);
            let columns = model.fitted().columns(role).unwrap();
            columns
                .map(|column| {
                    column
                        .contributions()
                        .map(|part| part.key().clone())
                        .collect()
                })
                .collect()
        }

        #[test]
        fn keys_identify_the_level_basis_or_loading_of_a_column() {
            assert!(keys("y ~ 1", Role::Independent)[0].is_empty());
            let bins = "y ~ C(g, bin={'ab': ['a', 'b']}):x - 1";
            assert_eq!(
                keys(bins, Role::Independent),
                [
                    [text("ab"), ComponentKey::None],
                    [text("c"), ComponentKey::None]
                ]
            );
            let basis = [1_i64, 2].map(|index| [ComponentKey::Scalar(Scalar::from(index))]);
            assert_eq!(keys("y ~ poly(x, 2) - 1", Role::Independent), basis);

            let first = ComponentKey::Scalar(Scalar::from(1_u64));
            let loading = ComponentKey::Tuple(vec![text("loading"), first]);
            assert_eq!(
                keys("y ~ 1 | g[x]", Role::FixedEffect),
                [[text("group")], [loading]]
            );
        }

        #[test]
        fn contributions_follow_the_factors_of_the_term() {
            let data = df!("y" => [1.0, 2.0], "x" => [3.0, 4.0], "g" => ["a", "b"]).unwrap();
            let model = fit("y ~ C(g):x - 1", &data);
            let column = model
                .fitted()
                .columns(Role::Independent)
                .unwrap()
                .next()
                .unwrap();
            let factors = column
                .contributions()
                .map(|part| part.factor().render())
                .collect::<Vec<_>>();
            assert_eq!(factors, ["C(g)", "x"]);
        }

        #[test]
        fn calls_expose_their_inputs_and_parameters() {
            let data = df!("y" => [1.0, 2.0], "x" => [3.0, 4.0]).unwrap();
            let model = fit("y ~ poly(sub(x, 2), degree=1, raw=true) - 1", &data);
            let poly = model.fitted().terms(Role::Independent)[0].factors()[0]
                .call()
                .unwrap();
            assert_eq!(poly.name(), "poly");
            let parameters = poly.parameters();
            assert_eq!(
                parameters["degree"],
                ParameterValue::Scalar(Scalar::from(1_i64))
            );
            assert_eq!(
                parameters["raw"],
                ParameterValue::Scalar(Scalar::from(true))
            );

            let sub = poly.inputs().next().unwrap().call().unwrap();
            let inputs = sub.inputs().collect::<Vec<_>>();
            assert_eq!(inputs[0].column(), Some("x"));
            assert_eq!(inputs[1].literal(), Some(&Scalar::from(2_i64)));
        }
    }

    mod term_selection {
        use super::*;

        fn data() -> DataFrame {
            df!(
                "y" => [1.0, 2.0, 3.0, 4.0], "x" => [3.0, 4.0, 6.0, 5.0],
                "z" => [5.0, 6.0, 8.0, 1.0], "g" => ["a", "b", "c", "c"],
                "h" => ["u", "v", "u", "v"], "k" => ["c"; 4],
            )
            .unwrap()
        }

        #[test]
        fn selected_columns_are_those_of_the_terms_in_fitted_order() {
            let model = fit("y ~ z + z:x + x + C(g, omit='a') + C(k) | h:k", &data());
            for (query, role, expected) in [
                ("y", Role::Dependent, &["y"][..]),
                ("x", Role::Independent, &["x"]),
                ("x*z", Role::Independent, &["z", "x:z", "x"]),
                (
                    "C(g, omit='a')",
                    Role::Independent,
                    &["C(g, omit='a')[`b`]", "C(g, omit='a')[`c`]"],
                ),
                // A term without columns, and no terms at all
                ("C(k)", Role::Independent, &[]),
                ("x - x", Role::Independent, &[]),
                ("k:h", Role::FixedEffect, &["G(h:k, intercept=true)[group]"]),
            ] {
                let selected = model.select_terms(query, role).unwrap();
                assert_eq!(names(&selected), expected, "{query}");
            }
        }

        #[test]
        fn the_intercept_can_be_selected() {
            let model = fit("y ~ x", &data());
            let selected = model.select_terms("1", Role::Independent).unwrap();
            assert_eq!(names(&selected), ["1"]);
        }

        #[test]
        fn selected_terms_transform_without_the_other_columns() {
            let model = fit("y ~ x + C(g) + [x ~ z]", &data());
            let selected = model.select_terms("C(g)", Role::Independent).unwrap();
            let input = data().select(["g"]).unwrap();
            let transformed = selected.transform(&input).unwrap();
            assert!(
                transformed
                    .design()
                    .unwrap()
                    .equals(&selected.design().unwrap())
            );
        }

        #[test]
        fn a_selection_without_columns_keeps_its_rows() {
            let model = fit("y ~ x", &data());
            let selected = model.select_terms("x - x", Role::Independent).unwrap();
            assert_eq!(selected.design().unwrap().height(), 4);
            let transformed = selected.transform(&data().head(Some(2))).unwrap();
            assert_eq!(transformed.design().unwrap().height(), 2);
        }

        #[test]
        fn terms_that_were_not_fitted_cannot_be_selected() {
            let model = fit("y ~ x + C(g, omit='a') - 1 | k[[x]]", &data());
            for (query, role) in [
                ("missing", Role::Independent),
                ("x + z", Role::Independent),
                ("C(g, omit='b')", Role::Independent),
                ("1", Role::Independent),
                ("k", Role::FixedEffect),
                ("k[x]", Role::FixedEffect),
                ("k[[z]]", Role::FixedEffect),
            ] {
                let result = model.select_terms(query, role);
                assert!(
                    matches!(result, Err(SelectionError::MissingTerm(_))),
                    "{query}"
                );
            }
        }

        #[test]
        fn invalid_queries_are_rejected() {
            let model = fit("y ~ x | g", &data());
            for (query, role) in [
                ("x +", Role::Independent),
                ("sw(x)", Role::Independent),
                ("g*g", Role::FixedEffect),
                ("sw(g)", Role::FixedEffect),
            ] {
                let result = model.select_terms(query, role);
                assert!(
                    matches!(result, Err(SelectionError::InvalidQuery(_))),
                    "{query}"
                );
            }
        }
    }

    mod roles {
        use super::*;

        fn data() -> DataFrame {
            df!("y" => [1.0, 2.0], "x" => [3.0, 5.0], "g" => ["a", "a"]).unwrap()
        }

        #[test]
        fn selections_keep_the_given_roles_in_formula_order() {
            let models = fit_many(&["y ~ x - 1 | g", "x ~ y - 1 | g"], &data());
            let roles = [Role::FixedEffect, Role::Dependent];
            let group = "G(g, intercept=true)[group]";
            let selected = models.select(&roles).unwrap();
            for (model, expected) in selected.iter().zip([["y", group], ["x", group]]) {
                assert_eq!(names(model), expected);
            }
            let first = models.iter().next().unwrap();
            assert_eq!(names(&first.select(&roles).unwrap()), ["y", group]);
            assert_eq!(names(first), ["y", "x", group]);
        }

        #[test]
        fn selected_roles_transform_without_the_other_columns() {
            let models = fit_many(&["y ~ x - 1 | g"], &data());
            let selected = models.select(&[Role::Independent]).unwrap();
            let input = data().select(["x"]).unwrap();
            let transformed = selected.transform(&input).unwrap();
            let frame = transformed.iter().next().unwrap().design().unwrap();
            assert!(frame.equals(&input));
        }

        #[test]
        fn absent_roles_cannot_be_selected() {
            let models = fit_many(&["y ~ x | g", "y ~ x"], &data());
            let model = models.iter().nth(1).unwrap();
            let roles = [Role::Independent, Role::FixedEffect];
            for result in [
                models.select(&roles).map(|_| ()),
                model.select(&roles).map(|_| ()),
                model.select_terms("g", Role::FixedEffect).map(|_| ()),
                model.fitted().columns(Role::FixedEffect).map(|_| ()),
            ] {
                assert!(matches!(
                    result,
                    Err(SelectionError::MissingRole(Role::FixedEffect))
                ));
            }
        }

        #[test]
        fn at_least_one_role_must_be_selected() {
            let models = fit_many(&["y ~ x"], &data());
            assert!(models.select(&[]).is_err());
            assert!(models.iter().next().unwrap().select(&[]).is_err());
            assert!(fit_many(&[], &data()).select(&[]).is_err());
        }

        #[test]
        fn absent_roles_have_no_terms_or_children() {
            let model = fit("y ~ x", &data());
            for (model, role) in [
                (&model, Role::FixedEffect),
                (
                    &model.select(&[Role::Dependent]).unwrap(),
                    Role::Independent,
                ),
            ] {
                assert!(model.fitted().terms(role).is_empty());
                assert!(model.children(role).is_empty());
            }
        }

        #[test]
        fn a_role_whose_terms_have_no_columns_can_be_selected() {
            let model = fit("y ~ C(g, omit='a') - 1", &data());
            assert!(model.select(&[Role::Independent]).is_ok());
        }

        #[test]
        fn a_formula_without_columns_keeps_its_rows() {
            let model = fit("y - y ~ x - x - 1", &data());
            for (model, height) in [
                (&model, 2),
                (&model.transform(&data().head(Some(1))).unwrap(), 1),
            ] {
                assert_eq!(model.design().unwrap().shape(), (height, 0));
                assert_eq!(mask(&model.is_valid()), vec![true; height]);
            }
        }
    }

    mod lookup {
        use super::*;

        fn data() -> DataFrame {
            df!("y" => [1.0, 2.0, 3.0], "x" => [3.0, 4.0, 6.0], "z" => [5.0, 6.0, 1.0]).unwrap()
        }

        #[test]
        fn formulas_are_found_in_any_spelling() {
            let models = fit_many(
                &["y ~ x + [x ~ y]", "y ~ x + z", "y ~ x + [x ~ z]"],
                &data(),
            );
            for (position, query) in [(1, " y~z+x "), (2, "y ~ x + [x ~ 1 + z]")] {
                let found = models.get_by_str(query).unwrap().unwrap();
                let expected = models.iter().nth(position).unwrap();
                assert_eq!(found.formula(), expected.formula(), "{query}");
            }
            assert!(models.get_by_str("y ~ x").unwrap().is_none());
            assert!(models.get_by_str("y ~ sw(x, x + z)").is_err());
        }

        #[test]
        fn selections_are_found_by_their_formula() {
            let model = fit("y ~ x", &data());
            for selection in [
                model.select(&[Role::Independent]).unwrap(),
                model.select_terms("x", Role::Independent).unwrap(),
            ] {
                let models = FittedFormulas::from(selection.fitted().clone());
                assert!(models.get_by_str("y ~ x").unwrap().is_some());
            }
        }

        #[test]
        fn transformed_formulas_keep_their_order() {
            let models = fit_many(&["y ~ x", "y ~ z"], &data());
            let transformed = models.transform(&data()).unwrap();
            for (transformed, model) in transformed.iter().zip(models.iter()) {
                assert_eq!(transformed.formula(), model.formula());
            }
        }

        #[test]
        fn equal_formulas_are_fitted_once_in_the_first_ones_column_order() {
            let models = fit_many(&["y ~ z + x", "y ~ x + z"], &data());
            assert_eq!(models.len(), 1);
            assert_eq!(names(models.iter().next().unwrap()), ["y", "1", "z", "x"]);
        }
    }

    mod valid_rows {
        use super::*;

        #[test]
        fn rows_with_an_invalid_input_are_invalid() {
            let data = df!(
                "y" => [Some(1.0), None, Some(3.0), Some(4.0), Some(5.0), Some(6.0)],
                "x" => [1.0, 2.0, 3.0, 0.0, 5.0, 6.0],
                "z" => [1.0, 2.0, f64::NAN, 4.0, 5.0, 7.0],
                "g" => [Some("a"), Some("a"), Some("a"), Some("a"), None, Some("a")],
            )
            .unwrap();
            // The missing `y`, NaN `z`, `log(0)` and missing `g` each invalidate a row
            let model = fit("y ~ log(x) + [x ~ z] | g", &data);
            for model in [&model, &model.transform(&data).unwrap()] {
                let expected = [true, false, false, false, false, true];
                assert_eq!(mask(&model.is_valid()), expected);
                assert_eq!(model.design().unwrap().height(), 6);
            }
        }

        #[test]
        fn invalid_rows_are_null_in_every_variable_column() {
            let data = df!("y" => [1.0, 2.0], "x" => [Some(3.0), None], "g" => ["a", "a"]).unwrap();
            let model = fit("y ~ x | g", &data);
            let expected = df!(
                "y" => [Some(1.0), None],
                "x" => [Some(3.0), None],
                "G(g, intercept=true)[group]" => [Some(0_u32), None],
            )
            .unwrap();
            for model in [&model, &model.transform(&data).unwrap()] {
                assert!(model.design().unwrap().equals_missing(&expected));
            }
        }

        #[test]
        fn rows_with_an_infinite_value_in_any_formula_are_invalid() {
            let data = df!("y" => [1.0, 2.0], "x" => [1e200, 1.0], "z" => [1e200, 1.0]).unwrap();
            for sources in [&["y ~ x:z"][..], &["y ~ 1", "y ~ x:z"], &["y ~ [y ~ x:z]"]] {
                let valid = fit_many(sources, &data).is_valid().unwrap();
                assert_eq!(mask(&valid), [false, true], "{sources:?}");
            }
        }

        #[test]
        fn unused_columns_leave_rows_valid() {
            let data = df!("y" => [1.0, 2.0], "x" => [3.0, 4.0], "w" => [None, Some(1.0)]).unwrap();
            let valid = fit("y ~ x", &data).is_valid();
            assert_eq!(mask(&valid), [true; 2]);
        }

        #[test]
        fn formulas_fitted_together_share_their_invalid_rows() {
            let data = df!("y" => [1.0, 2.0, 3.0], "x" => [3.0, 4.0, 6.0], "z" => [None, Some(1.0), Some(2.0)])
                .unwrap();
            let models = fit_many(&["y ~ x", "y ~ z"], &data);
            let valid = models.iter().next().unwrap().is_valid();
            assert_eq!(mask(&valid), [false, true, true]);
        }

        #[test]
        fn formulas_fitted_together_share_rows_in_which_a_product_overflows() {
            let data = df!("y" => [1.0, 2.0], "x" => [1e200, 1.0], "z" => [1e200, 1.0]).unwrap();
            let models = fit_many(&["y ~ 1", "y ~ x:z"], &data);
            let model = models.iter().next().unwrap();
            assert_eq!(mask(&model.is_valid()), [false, true]);
            let design = model.design().unwrap();
            assert_eq!(design["y"].f64().unwrap().to_vec(), [None, Some(2.0)]);
        }

        #[test]
        fn formulas_transformed_together_share_their_invalid_rows() {
            let training = df!(
                "y" => [1.0, 2.0, 3.0], "g" => ["a", "a", "b"], "h" => ["u", "v", "u"],
            )
            .unwrap();
            // Neither the level `c` nor the combination of `b` and `v` was fitted
            let input = df!(
                "y" => [1.0, 2.0, 3.0], "g" => ["b", "c", "b"], "h" => ["u", "u", "v"],
            )
            .unwrap();
            for (other, expected) in [
                ("y ~ C(g)", [true, false, true]),
                ("y ~ 1 | g", [true, false, true]),
                ("y ~ C(g):C(h) - 1", [true, false, false]),
            ] {
                let models = fit_many(&["y ~ 1", other], &training);
                let models = models.transform(&input).unwrap();
                let valid = models.iter().next().unwrap().is_valid();
                assert_eq!(mask(&valid), expected, "{other}");
            }
        }

        #[test]
        fn rows_with_an_invalid_input_are_left_out_of_fitting() {
            let data = df!(
                "y" => [1.0, 2.0, 3.0, 4.0, 5.0],
                "g" => ["a", "b", "b", "c", "c"],
                "x" => [None, Some(1.0), Some(2.0), Some(3.0), Some(5.0)],
            )
            .unwrap();
            // `a` occurs only in the row with a missing `x`, so `C(g)` omits `b` instead
            let model = fit("y ~ C(g) + x", &data);
            assert_eq!(names(&model), ["y", "1", "C(g)[`c`]", "x"]);
        }

        #[test]
        fn rows_with_an_invalid_stateless_transform_are_left_out_of_fitting() {
            let data = df!(
                "y" => [1.0, 2.0, 3.0, 4.0, 5.0],
                "g" => ["a", "a", "b", "b", "c"],
                "x" => [1.0, 2.0, 3.0, 4.0, 0.0],
            )
            .unwrap();
            // `c` occurs only in the row with `log(0)`
            for source in ["y ~ C(g) + log(x)", "y ~ C(g) + scale(log(x))"] {
                let model = fit(source, &data);
                assert_eq!(names(&model)[..3], ["y", "1", "C(g)[`b`]"], "{source}");
                assert_eq!(names(&model).len(), 4, "{source}");
            }
            let model = fit("y ~ center(x) + log(x)", &data);
            let frame = model.design().unwrap();
            let centered = frame.column("center(x)").unwrap().f64().unwrap();
            let expected = [Some(-1.5), Some(-0.5), Some(0.5), Some(1.5), None];
            assert_eq!(centered.iter().collect::<Vec<_>>(), expected);
        }

        #[test]
        fn infinite_values_are_valid_as_levels_but_not_as_numbers() {
            let data = df!(
                "y" => [1.0, 2.0, 3.0, 4.0],
                "t" => [f64::NEG_INFINITY, 1.0, 2.0, f64::NAN],
            )
            .unwrap();
            for (source, expected) in [
                ("y ~ C(t)", [true, true, true, false]),
                ("y ~ 1 | t", [true, true, true, false]),
                ("y ~ 1 | t + y[t]", [false, true, true, false]),
                ("y ~ C(t) + t", [false, true, true, false]),
                // `exp(-inf)` is finite
                ("y ~ C(t) + exp(t)", [false, true, true, false]),
            ] {
                let model = fit(source, &data);
                for model in [&model, &model.transform(&data).unwrap()] {
                    assert_eq!(mask(&model.is_valid()), expected, "{source}");
                }
            }
        }

        #[test]
        fn terms_without_columns_invalidate_rows() {
            let data = df!(
                "y" => [1.0, 2.0, 3.0, 4.0],
                "z" => [-2.0, 1.0, 2.0, 1.0],
                "u" => [f64::MAX, 1.0, 2.0, 1.0],
                "g" => ["a", "a", "b", "b"],
                "k" => ["c"; 4],
            )
            .unwrap();
            // The last term keeps no column, and it is not finite in the first row
            for source in [
                "y ~ log(z) | z",
                "y ~ C(log(z)) | z",
                "y ~ log(z):g | z:g",
                "y ~ C(log(z)):u | z:u",
                "y ~ poly(u, 2, raw=true) | u",
                "y ~ C(k, omit='c'):log(z)",
            ] {
                let model = fit(source, &data);
                let term = model.fitted().terms(Role::Independent).last().unwrap();
                assert_eq!(term.columns().count(), 0, "{source}");
                for model in [&model, &model.transform(&data).unwrap()] {
                    let valid = mask(&model.is_valid());
                    assert_eq!(valid, [false, true, true, true], "{source}");
                }
            }
        }

        #[test]
        fn unobserved_levels_are_invalid_without_columns() {
            let training = df!("y" => [1.0, 2.0], "g" => ["a", "a"]).unwrap();
            let input = df!("y" => [1.0, 2.0], "g" => ["a", "b"]).unwrap();
            for source in ["y ~ g", "y ~ C(g, omit='a')"] {
                let transformed = fit(source, &training).transform(&input).unwrap();
                let valid = transformed.is_valid();
                assert_eq!(mask(&valid), [true, false], "{source}");
            }
        }
    }
}
