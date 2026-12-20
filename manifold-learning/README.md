# Sparse parcel weights for distance alignment

This example uses simulated data to check whether `fit_parcel_alignment` can recover the parcels that contribute to a known target geometry. The function learns nonnegative weights on squared structural distances and evaluates their Pearson correlation with fixed target distances on held-out subjects.

## Run the example

Keep `parcel_alignment.py` next to this README. Install the dependencies with:

```sh
python -m pip install numpy scipy scikit-learn
```

Run the following in Python from the same directory.

```python
import numpy as np

from parcel_alignment import fit_parcel_alignment

rng = np.random.default_rng(17)
X = rng.normal(size=(100, 6))
parcel_labels = list("ABCDEF")
latent = rng.normal(size=100)


def squared_differences(values):
    return (values[:, None] - values[None, :]) ** 2


# Only parcels B and E contribute to the simulated target dissimilarities.
# The latent variable adds subject-level variation the model cannot observe.
y_distances = (
    0.75 * squared_differences(X[:, 1])
    + 0.25 * squared_differences(X[:, 4])
    + 0.05 * squared_differences(latent)
)

result = fit_parcel_alignment(
    y_distances,
    X,
    feature_groups=parcel_labels,
    standardize=False,
)

print("Selected parcels", result["selected_groups"])
print("Weights", dict(zip(result["group_labels"], result["weights"].round(3))))
print("Learned weights, held-out Pearson", result["outer_pearson"].round(3))
print("Equal weights, held-out Pearson", result["outer_equal_weight_pearson"].round(3))
print("Mean learned-weight Pearson", round(result["mean_outer_pearson"], 3))
print("Mean equal-weight Pearson", round(np.mean(result["outer_equal_weight_pearson"]), 3))
```

The simulated features have the same generating scale. Setting `standardize=False` keeps the learned weights in the units of the planted weights.

## Expected results

| Parcel | Planted weight | Learned weight |
|---|---:|---:|
| B | 0.750 | 0.813 |
| E | 0.250 | 0.187 |
| A, C, D, F | 0 each | 0 each |

The model recovers B and E and gives B the larger weight. A weight is the coefficient multiplying that parcel's squared difference when computing the fitted structural distance. The fitted weights come from the final model trained on all 100 subjects after cross-validation. The sparsity penalty can shift them away from the planted values.

| Model | Held-out Pearson across five folds | Mean |
|---|---|---:|
| Learned weights | 0.995, 0.996, 0.992, 0.994, 0.996 | 0.994 |
| Equal weights | 0.522, 0.573, 0.466, 0.305, 0.738 | 0.521 |

The function uses five outer folds by default. In each outer fold, it uses four inner folds to select the penalty, then fits the weights on the outer training subjects. It computes Pearson on pairs formed entirely from the outer held-out subjects. Both models use the same held-out pairs. The improvement shows that the weights learned from the training subjects recover the simulated target geometry on new subjects.

## Use your own data

- Pass an `n_subjects × n_subjects` matrix of Riemannian distances as `y_distances`. It should be symmetric, with a zero diagonal.
- Pass structural features as an `n_subjects × n_features` array `X`. Its rows must match the subject order of both axes of `y_distances`.
- For one weight per parcel with multiple structural features, pass one parcel label per column in `feature_groups`. The function averages the squared feature differences within each parcel. By default, it scales each feature using the training subjects.
- Use `result["weights"]` for the final normalized weights and compare `result["outer_pearson"]` with `result["outer_equal_weight_pearson"]` to assess held-out alignment.
