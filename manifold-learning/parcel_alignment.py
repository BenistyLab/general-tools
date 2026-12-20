"""Learn sparse parcel weights from pairwise connectivity distances.

Requires NumPy, SciPy and scikit-learn.
"""

import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import lasso_path
from sklearn.model_selection import KFold


def _pair_design(x, target, subjects, scale, groups):
    """Build one row per within-split pair, without a full n-by-n-by-p array."""
    i, j = np.triu_indices(len(subjects), k=1)
    left, right = subjects[i], subjects[j]
    design = np.empty((len(i), len(groups)), order="F")
    for g, columns in enumerate(groups):
        design[:, g] = 0
        for column in columns:
            if scale[column] > 0:
                differences = (x[left, column] - x[right, column]) / scale[column]
                design[:, g] += differences ** 2
        design[:, g] /= len(columns)
    return design, target[left, right]


def _feature_scale(x, subjects, standardize):
    values = x[subjects]
    scale = values.std(axis=0)
    scale[np.ptp(values, axis=0) == 0] = 0
    if not standardize:
        scale[scale > 0] = 1
    return scale


def _fit_path(design, target, fractions):
    """Fit (1 / (2 * n_pairs)) * squared loss + alpha * sum(u)."""
    # Center the pairwise regressors and target to fit an unpenalized intercept.
    centered_target = target - target.mean()
    design -= design.mean(axis=0)
    alpha_max = max(0.0, float(np.max(design.T @ centered_target) / len(target)))
    coefficients = np.zeros((design.shape[1], len(fractions)))
    if alpha_max == 0:
        return coefficients, alpha_max

    penalized = fractions > 0
    if np.any(penalized):
        _, coefficients[:, penalized], _ = lasso_path(
            design, centered_target, alphas=alpha_max * fractions[penalized],
            positive=True, max_iter=20_000, tol=1e-7,
        )
    if np.any(~penalized):
        coefficients[:, ~penalized] = nnls(design, centered_target)[0][:, None]
    return coefficients, alpha_max


def _pearson_scores(design, target, coefficients):
    """Score raw distances. A constant prediction has undefined Pearson."""
    target = target - target.mean()
    target_norm = np.linalg.norm(target)
    scores = np.full(coefficients.shape[1], np.nan)
    if target_norm == 0:
        return scores
    for index, weights in enumerate(coefficients.T):
        prediction = design @ weights
        prediction -= prediction.mean()
        prediction_norm = np.linalg.norm(prediction)
        if prediction_norm > 0:
            scores[index] = (target @ prediction) / (target_norm * prediction_norm)
    return np.clip(scores, -1, 1)


def _choose_fraction(x, target, subjects, groups, fractions, folds, seed,
                     standardize, tolerance):
    scores = np.full((folds, len(fractions)), np.nan)
    splitter = KFold(folds, shuffle=True, random_state=seed)
    for fold, (train, validation) in enumerate(splitter.split(subjects)):
        train, validation = subjects[train], subjects[validation]
        scale = _feature_scale(x, train, standardize)
        train_design, train_target = _pair_design(x, target, train, scale, groups)
        coefficients, _ = _fit_path(train_design, train_target, fractions)
        del train_design
        val_design, val_target = _pair_design(x, target, validation, scale, groups)
        scores[fold] = _pearson_scores(val_design, val_target, coefficients)

    # Compare candidates on the same folds. An undefined Pearson disqualifies
    # that candidate, instead of rewarding a fit for omitting difficult folds.
    valid = np.all(np.isfinite(scores), axis=0)
    if not np.any(valid):
        raise ValueError(
            "No penalty has defined Pearson scores in every tuning fold. "
            "Check for constant distances or predictions, or use fewer folds."
        )
    means = np.full(len(fractions), np.nan)
    means[valid] = scores[:, valid].mean(axis=0)
    eligible = valid & (means >= np.nanmax(means) - tolerance)
    selected = np.flatnonzero(eligible)[0]  # Largest eligible penalty.
    return selected, scores


def fit_parcel_alignment(
    y_distances,
    x,
    *,
    feature_groups=None,
    alpha_fractions=None,
    outer_folds=5,
    inner_folds=4,
    pearson_tolerance=0.01,
    standardize=True,
    random_state=0,
):
    """Fit sparse nonnegative weights for squared X distances.

    Parameters
    ----------
    y_distances : array-like, shape (n_subjects, n_subjects)
        Fixed dissimilarity matrix with symmetric, nonnegative entries and
        zero diagonal. Row and column order must match the rows of x.
    x : array-like, shape (n_subjects, n_features)
        Structural features. Each column gets its own weight by default.
    feature_groups : sequence of hashable labels, optional
        One parcel label per X column. The squared differences of columns
        sharing a label are averaged, so the fit learns one weight per parcel.
        Results follow the order in which the labels first appear.
    alpha_fractions : sequence of floats, optional
        Penalties expressed as fractions of the training split's alpha_max,
        the smallest penalty for which all coefficients are zero. Default:
        25 log-spaced fractions from 0.001 to 0.9, plus 0 for an unpenalized
        fit. Provide fractions in [0, 1).
    outer_folds, inner_folds : int
        Outer folds estimate held-out alignment. Inner folds choose the
        penalty inside each outer training split. Both split by subject.
    pearson_tolerance : float
        Choose the strongest penalty within this absolute Pearson difference
        of the best mean tuning score. Set to 0 to maximize the mean score.
    standardize : bool
        Divide each feature by its training-subject standard deviation before
        calculating differences. Centering X itself cancels in differences.
        Features constant in a training split contribute zero in that split.
    random_state : int
        Seed for the shuffled subject folds.

    Returns
    -------
    dict
        Normalized weights and raw coefficients from the all-subject refit,
        group labels, selected penalty, nested held-out Pearson scores for
        the selected model and equal weights, and the final tuning scores.
        penalty_alpha uses the loss convention squared_error / (2*n_pairs).
        Undefined outer Pearson scores are NaN. The mean uses defined outer
        scores, and the full fold scores are returned so missing scores are
        visible. An all-zero final fit raises an error.
    """
    x = np.asarray(x, dtype=float)
    target = np.asarray(y_distances, dtype=float)
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError("x must have shape (n_subjects, n_features).")
    n_subjects, n_features = x.shape
    if target.shape != (n_subjects, n_subjects):
        raise ValueError("y_distances must be square and match the rows of x.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(target)):
        raise ValueError("x and y_distances must contain finite values.")
    if (np.any(target < 0)
            or not np.allclose(target, target.T, rtol=1e-10, atol=1e-12)
            or not np.allclose(np.diag(target), 0, rtol=0, atol=1e-12)):
        raise ValueError("y_distances must be nonnegative and symmetric with zero diagonal.")

    if any(not isinstance(k, (int, np.integer)) or k < 2
           for k in (outer_folds, inner_folds)):
        raise ValueError("outer_folds and inner_folds must be integers of at least 2.")
    smallest_outer_train = n_subjects - (n_subjects + outer_folds - 1) // outer_folds
    if n_subjects // outer_folds < 3 or smallest_outer_train // inner_folds < 3:
        raise ValueError("Use fewer folds so each validation split has at least three subjects.")
    if not np.isfinite(pearson_tolerance) or pearson_tolerance < 0:
        raise ValueError("pearson_tolerance must be finite and nonnegative.")

    if alpha_fractions is None:
        alpha_fractions = np.r_[np.geomspace(0.9, 0.001, 25), 0]
    fractions = np.asarray(alpha_fractions, dtype=float)
    if (fractions.ndim != 1 or not fractions.size or not np.all(np.isfinite(fractions))
            or np.any(fractions < 0) or np.any(fractions >= 1)):
        raise ValueError("alpha_fractions must be a nonempty sequence in [0, 1).")
    fractions = np.unique(fractions)[::-1]

    labels = range(n_features) if feature_groups is None else list(feature_groups)
    if len(labels) != n_features:
        raise ValueError("feature_groups must supply one label per X column.")
    group_columns = {}
    for column, label in enumerate(labels):
        group_columns.setdefault(label, []).append(column)
    groups = list(group_columns.values())

    subjects = np.arange(n_subjects)
    split = KFold(outer_folds, shuffle=True, random_state=random_state)
    outer_scores = np.full(outer_folds, np.nan)
    baseline_scores = np.full(outer_folds, np.nan)
    outer_fractions = np.empty(outer_folds)
    equal_weights = np.ones(len(groups))

    for fold, (train, test) in enumerate(split.split(subjects)):
        chosen, _ = _choose_fraction(
            x, target, train, groups, fractions, inner_folds, random_state,
            standardize, pearson_tolerance,
        )
        outer_fractions[fold] = fractions[chosen]
        scale = _feature_scale(x, train, standardize)
        train_design, train_target = _pair_design(x, target, train, scale, groups)
        coefficients, _ = _fit_path(train_design, train_target, fractions[[chosen]])
        del train_design
        test_design, test_target = _pair_design(x, target, test, scale, groups)
        outer_scores[fold], baseline_scores[fold] = _pearson_scores(
            test_design, test_target, np.column_stack((coefficients[:, 0], equal_weights))
        )

    chosen, tuning_scores = _choose_fraction(
        x, target, subjects, groups, fractions, inner_folds, random_state,
        standardize, pearson_tolerance,
    )
    scale = _feature_scale(x, subjects, standardize)
    design, distances = _pair_design(x, target, subjects, scale, groups)
    design_mean = design.mean(axis=0)
    coefficients, alpha_max = _fit_path(design, distances, fractions[[chosen]])
    coefficients = coefficients[:, 0]
    weight_sum = coefficients.sum()
    if weight_sum == 0:
        raise ValueError("The final fit returned all-zero weights. Try smaller penalties.")

    return {
        "weights": coefficients / weight_sum,
        "coefficients": coefficients,
        "intercept": float(distances.mean() - design_mean @ coefficients),
        "feature_scale": scale,
        "group_labels": list(group_columns),
        "selected_groups": [
            label for label, coefficient in zip(group_columns, coefficients)
            if coefficient > 0
        ],
        "penalty_fraction": float(fractions[chosen]),
        "penalty_alpha": float(fractions[chosen] * alpha_max),
        "outer_pearson": outer_scores,
        "outer_equal_weight_pearson": baseline_scores,
        "outer_penalty_fractions": outer_fractions,
        "mean_outer_pearson": (
            float(np.nanmean(outer_scores)) if np.any(np.isfinite(outer_scores)) else np.nan
        ),
        "alpha_fractions": fractions,
        "tuning_pearson": tuning_scores,
    }
