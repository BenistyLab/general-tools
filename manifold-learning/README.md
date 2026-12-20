# Sparse parcel weights for distance alignment

This example uses simulated data to check whether `fit_parcel_alignment` can recover the parcels that contribute to a known target geometry. The function learns nonnegative weights on squared structural distances and evaluates their Pearson correlation with fixed target distances on held-out subjects.

## Mathematical formulation

Let $x_{ia}$ be structural feature $a$ for subject $i$, and let $G_p$ contain the features assigned to parcel $p$. For each subject pair $i<j$, define the parcel-level squared structural dissimilarity

$$
D_{ij,p}=\frac{1}{|G_p|}\sum_{a\in G_p}
\left(\frac{x_{ia}-x_{ja}}{s_a}\right)^2.
$$

By default, $s_a$ is the feature's standard deviation among the training subjects. With `standardize=False`, nonconstant features use $s_a=1$. A feature that is constant in the training split contributes zero. The target $d_Y(i,j)$ is the supplied dissimilarity between subjects $i$ and $j$. For connectivity matrices $Y_i$ and $Y_j$, this can be their Riemannian distance $d_{\mathrm R}(Y_i,Y_j)$.

**Why use squared Euclidean distance in the structural view?** We use $d_X(i,j;u)^2=\sum_p u_pD_{ij,p}$, which is linear in the parcel coefficients $u$. The residual is therefore affine in $(\beta,u)$, so the squared-error loss is convex. The $\ell_1$ penalty and nonnegativity constraints preserve convexity. Ordinary Euclidean distance would introduce a square root, and the resulting fit has no general convexity guarantee.

**Use the Riemannian distance $d_Y(i,j)=d_{\mathrm R}(Y_i,Y_j)$ directly.** The target distances are fixed, so they do not affect convexity. Squaring $d_Y$ changes the target geometry and can change the Pearson scores and learned weights.

For a training set with $m$ subject pairs, the function solves the convex problem

$$
(\hat\beta,\hat u)
\in
\arg\min_{\beta\in\mathbb R,\;u\ge0}
\left[
\frac{1}{2m}\sum_{i<j}
\left(d_Y(i,j)-\beta-\sum_p u_pD_{ij,p}\right)^2
+\lambda\sum_p u_p
\right].
$$

The intercept $\beta$ accounts for a mean offset between the fitted structural dissimilarities and the target. Because $u\ge0$, $\|u\|_1=\sum_p u_p$. Increasing $\lambda$ makes coefficient weight more costly and can set some parcel coefficients exactly to zero. A zero coefficient removes that parcel from the fitted structural dissimilarity. The penalty acts before normalization, since the normalized weights always sum to one. For a nonzero fit, the reported weights are

$$
\hat w_p=\frac{\hat u_p}{\sum_q\hat u_q},
\qquad
D^X_{ij}(\hat w)=\sum_p\hat w_pD_{ij,p}.
$$

### Choosing the penalty

The loss uses pairwise squared errors for fitting. The code uses **Pearson correlation on raw pairwise dissimilarities** for validation and penalty selection. At $\lambda=0$, the normalized nonnegative least-squares solution maximizes Pearson alignment whenever positive alignment is achievable. For $\lambda>0$, the fit trades off squared error against sparsity. Cross-validation checks how that trade-off affects Pearson alignment on new subjects.

1. On each training split, center the columns of the pairwise design matrix $D$ and the target distance vector $d_Y$ to obtain $D_c$ and $d_{Y,c}$. The threshold for an all-zero coefficient fit is

   $
   \lambda_{\max}=\max\left(0,\;\max_p\frac{(D_c^\top d_{Y,c})_p}{m}\right).
   $

2. By default, try $\lambda=f\lambda_{\max}$ for 25 log-spaced fractions $f$ from $0.001$ to $0.9$, plus $f=0$ for the unpenalized fit. Compute Pearson on pairs formed entirely from the inner validation subjects. A candidate must have a defined Pearson score in every inner fold.
3. Choose the largest fraction whose mean inner-fold Pearson is within $0.01$ of the best mean score. Customize the grid with `alpha_fractions` or the tolerance with `pearson_tolerance`, and set the tolerance to zero to select a candidate with the best mean score.
4. By default, five outer folds estimate held-out performance, with four inner folds selecting the fraction inside each outer training set. The selected fraction is converted to an absolute penalty using that outer training set's $\lambda_{\max}$. After evaluation, the function repeats penalty selection and refits on all subjects to obtain the reported weights.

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

- Pass an `n_subjects × n_subjects` matrix of unsquared Riemannian distances as `y_distances`. It should be symmetric, with a zero diagonal.
- Pass structural features as an `n_subjects × n_features` array `X`. Its rows must match the subject order of both axes of `y_distances`.
- For one weight per parcel with multiple structural features, pass one parcel label per column in `feature_groups`. The function averages the squared feature differences within each parcel. By default, it scales each feature using the training subjects.
- Use `result["weights"]` for the final normalized weights and compare `result["outer_pearson"]` with `result["outer_equal_weight_pearson"]` to assess held-out alignment.
