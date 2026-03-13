# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import warnings

QUANTILE_LOWER = 0.1
QUANTILE_UPPER = 0.9
EPSILON = 0.3

from abc import ABC, abstractmethod


class AnomalyScorer(ABC):
    @abstractmethod
    def fit(self, X: np.ndarray) -> None:
        """Fits the anomaly scorer to the given data. Depending on the definition of the scorer, this can imply
        different things, such as fitting a (parametric) distribution to the data or estimating certain properties
        such as mean, variance, median etc. that are used for computing a score.

        :param X: Samples from the underlying data distribution.
        """
        raise NotImplementedError

    @abstractmethod
    def score(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class MeanDeviationScorer2D(AnomalyScorer):
    r"""Mean deviation scorer adapted from dowhy's MeanDeviationScorer with two changes:
    1. Supports both multi- and univariate data (as opposed to just univariate)
    2. Incorporates the prediction target into the baseline distribution:
        DoWhy:
        $score(x, X) = \frac{|x - \mathbb{E}[X]|}{\sigma[X]}$

        Our approach:
        $score(x, X) = \frac{|x - \mathbb{E}[X \cup \{x\}]|}{\sigma[X \cup \{x\}]}$

    where X is the baseline distribution and x is the prediction target. This way, our score
    can never become infinite (\sigma[X] might be 0) and is an e-value. Note that when scoring
    multiple target samples x = x^{(1)}, \dots, x^{(m)}, the scorer includes only one target sample
    at a time:
        $score(x^{(i)}, X) = \frac{|x^{(i)} - \mathbb{E}[X \cup \{x^{(i)}\}]|}{\sigma[X \cup \{x^{(i)}\}]}$
    and does **not** calculate
        $score(x^{(i)}, X) =  \frac{|x - \mathbb{E}[X \cup \{x\}]|}{\sigma[X \cup \{x\}]}$

    The higher the score, the higher the deviation of the observation from the mean of X.

    Attributes:
        _mean: numpy.ndarray
            Mean values computed from training data, shape (n_features,)
        _std: numpy.ndarray
            Standard deviations values computed from training data, shape (n_features,)
    """

    def __init__(self):
        self._baseline_samples = None

    def fit(self, X: np.ndarray) -> None:
        """Fit the scorer by computing mean and standard deviation of the input data.

        Args:
            X: baseline data matrix of shape (n_samples) or (n_samples, n_features).

        Returns:
            None
        """
        if X.ndim > 2:
            raise ValueError("MeanDeviationScorer2D only supports 1D or 2D data.")

        if np.isnan(X).all(axis=0).any():
            raise ValueError("Each feature must have at least one non-NaN sample.")

        self._baseline_samples = X

    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute anomaly scores of each sample in X.

        Args:
            X: data matrix of shape (n_samples) or (n_samples, n_features).
                The number of features has to coincide with the baseline data,
                the number of samples may differ.

        Returns:
            anomaly scores as a matrix of same shape as X.
        """
        if self._baseline_samples is None:
            raise ValueError("Scorer has not been fitted!")

        if np.isnan(X).any():
            raise ValueError("MeanDeviationScorer2D can't score NaNs")

        if self._baseline_samples.ndim == 2 and X.ndim == 1:
            raise ValueError(
                "If the scorer is fitted with 2D data, X must be 2D as well."
                "To score a single multi-feature sample, transpose it to shape (1, n_features)."
            )

        if self._baseline_samples.ndim == 2 and X.shape[1] != self._baseline_samples.shape[1]:
            raise ValueError("The number of features in X does not match the number of features in the fitted data.")

        if self._baseline_samples.ndim == 1:
            self._baseline_samples = self._baseline_samples[:, np.newaxis]

        ndim_input = X.ndim
        if ndim_input == 1:
            X = X[:, np.newaxis]

        # Reshape arrays to allow comparison of each target sample against all baseline samples:
        # baseline_repeated: (n_baseline, n_targets, n_features)
        # X_b: (1, n_targets, n_features)
        target_samples = X.shape[0]
        baseline_repeated = np.tile(self._baseline_samples[:, np.newaxis, :], (1, target_samples, 1))
        X_b = X[np.newaxis, :, :]

        all_data_points = np.concatenate([baseline_repeated, X_b], axis=0)
        means = np.nanmean(all_data_points, axis=0)
        stds = np.nanstd(all_data_points, axis=0)

        # Edge case zero stds: Only possible with constant baseline where std = |X - μ|/√(n+1), which
        # becomes 0 if X == μ. In this case, the overall score is 0 / 0, which we set to 0. (X matches baseline → not anomalous)
        scores = np.divide(abs(X - means), stds, out=np.zeros(X.shape, dtype=float), where=stds > 0)

        if ndim_input == 1:
            scores = scores.reshape(-1)
        return scores


class EpsilonAsymmetricRankScorer(AnomalyScorer):
    """Computes anomaly scores based on the ranks of absolute distances to the mean. More
    precisely, the score represents the probability that a random sample would have an absolute
    distance from the mean greater than or equal to the observed distance.

    Unlike RankBasedAnomalyScorer which counts how many baseline values lie on the same side of the
    mean as x and are more extreme, this scorer counts all baseline values which are further away from
    the mean than x, regardless of the side. In formulas, the score return -log(p(|X-E(X)| >= |x-E(X)|)).

    This difference becomes important for
    asymmetric distributions: For example, in an exponential distribution (which has support on [0, inf]
    with a long tail on the right side), the EpsilonAsymmetricRankScorer would
    only assign high scores to high values, whereas the RankBasedAnomalyScorer assigns
    high scores to both very high values and values close to 0.

    Example:
        X = [-6, 0, 1, 2, 3]
        x = 3.5
    Then, E(X) = 0, so
        p(|X-E(X)| >= |x-E(X)|) = 2/6 (-6 and x itself count)
        min(p(X >= x), P(X <= x)) = min(1/6, 5/6) = 1/6 (only x itself counts)

    Therefore, this scorer yields score -log(2/6), whereas RankBasedAnomalyScorer yields
    the higher score -log(1/6).

    By specifying epsilon > 0, values which are close to x are counted as equal. This prevents high
    scores for a x that is larger than most baseline values, but only marginally differs from them.

    Args:
        epsilon: float
            Introduces tolerance in value comparison. Specifically, distance_x[i, j] and
            _baseline_distances[k, j] are considered equal when their distance is below
            epsilon * 0.8 percentile of _baseline_distances[:, j].

    Attributes:
        _means: numpy.ndarray
            Mean values computed from training data, shape (n_features,)
        _baseline_distances: numpy.ndarray
            Absolute distances from mean for training samples, shape (n_samples, n_features)
    """

    def __init__(self, epsilon=EPSILON):
        self.epsilon = epsilon
        self._means = None
        self._baseline_distances = None

    def fit(self, X: np.ndarray):
        """Fit the scorer.

        Args:
            X: baseline data matrix of shape (n_samples) or (n_samples, n_features).

        Returns:
            None
        """
        # If 1D, reshape to 2D to avoid case distinctions in scoring later.
        if X.ndim == 1:
            X = X[:, np.newaxis]

        with warnings.catch_warnings():  # It's fine for self._means to be NaN
            warnings.simplefilter("ignore", category=RuntimeWarning)
            self._means = np.nanmean(X, axis=0)
        self._baseline_distances = np.abs(X - self._means)

        # For computing the tolerance use only upper quantiles (instead of upper and lower as in
        # EpsilonRobustRescaledMedianCDFQuantileScorerNan) since _baseline_distances are nonnegative and
        # values close to 0 are not anormal.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            upper_quantiles = np.nanquantile(self._baseline_distances, QUANTILE_UPPER / 2, axis=0)
        self._tolerance = upper_quantiles * self.epsilon

    def score(self, X):
        if self._means is None or self._baseline_distances is None:
            raise ValueError("Scorer has not been fitted!")

        if X.ndim == 1 and self._means.size != 1:
            raise ValueError(
                "If the scorer is fitted with 2D data, X must be 2D as well."
                "To score a single multi-feature sample, reshape it to (1, n_features)."
            )

        if X.ndim == 2 and X.shape[1] != self._means.size:
            raise ValueError("The number of features in X does not match the number of features in the fitted data.")

        # If 1D, reshape to 2D to avoid case distinctions.
        ndim_input = X.ndim
        if ndim_input == 1:
            X = X[:, np.newaxis]

        distance_x = np.abs(X - self._means)

        # The scorer compares how the value distance_x[i, j] compares to all _baseline_distances[:, j]. So, the
        # comparison happens on the features aligned, whereas on the samples each sample of distance_x
        # is compared to all samples of the baseline. Broadcast correspondingly:
        # - Reshape _baseline to (n_samples_X, 1, n_features)
        # - Reshape x to (1, n_samples_baseline, n_features)
        self._baseline_distances = self._baseline_distances[:, np.newaxis, :]
        X = X[np.newaxis, :, :]
        distance_x = distance_x[np.newaxis, :, :]
        self._tolerance = self._tolerance[np.newaxis, np.newaxis, :]

        # Count samples that are either:
        # 1. NaN in both baseline and new data
        #   (Use X and not distance_x in nan_match because: if all baseline[:,j] samples are NaN,
        #   so is means[j] and distance_x[:,j] while X[:,j] might not be NaN)
        # 2. Further from mean than current sample (with tolerance)
        nan_match = np.isnan(self._baseline_distances) & np.isnan(X)
        distance_match = self._baseline_distances >= distance_x - self._tolerance
        total_matches = np.sum(nan_match | distance_match, axis=0) + 1  # +1 to count X itself

        p_values = total_matches / (self._baseline_distances.shape[0] + 1)
        scores = -np.log(p_values)

        if ndim_input == 1:
            scores = scores.reshape(-1)
        return scores


class RankBasedAnomalyScorer2D(AnomalyScorer):
    """Same as RankBasedAnomalyScorer from dowhy but can handle multivariate data.
    Similar to the RescaledMedianCDFQuantileScorer, but this scorer is more directly based on ranks and the
    assumption of exchangeability.

    This scorer computes anomaly scores for test samples by evaluating their ranks within the training samples (and a
    given sample).  For each test sample, the scorer computes its rank from above (number of samples greater than or
    equal to it) and rank from below (number of samples less than or equal to it). It then calculates a p-value based
    on these ranks, under the assumption of exchangeability. The p-value then represents the probability of observing
    a rank as extreme as the observed rank or more extreme.

    Specifically, the p-value is computed as the minimum of:
    1. Twice the rank from above divided by the total number of samples.
    2. Twice the rank from below divided by the total number of samples.
    3. 1 (to ensure the p-value is at most 1).

    This method is non-parametric and makes no assumptions about the underlying distribution of the data.

    The anomaly score is then calculated as the negative log of this p-value (i.e. it is an information-theoretic
    (IT) score). Higher anomaly scores indicate a lower probability, consequently, a higher likelihood of being an
    anomaly.

    For example:
        X = [-3, -2, -1, 0, 1, 2, 3]
        x = 2.5
    Then,
        p(X >= x) = 2 / 8 (2.5 and 3 count)
        P(X <= x) = 7 / 8 (all except 3 count)
    Note that we count the sample x itself as equal here in both cases.
    Which gives the p-value:
       -log(min[1, 2 * 7 / 8, 2 * 2 / 8]) = -log(4 / 8) = 0.69314718
    """

    def __init__(self):
        self._baseline_samples = None

    def fit(self, X: np.ndarray) -> None:
        if X.ndim != 2:
            raise ValueError("X must be 2D")

        self._baseline_samples = X

    def score(self, X: np.ndarray) -> np.ndarray:
        if self._baseline_samples is None:
            raise ValueError("Scorer has not been fitted!")

        # The scorer compares how the value X[i, j] compares to all X_obs[:, j]. So, the
        # comparison happens on the features aligned, whereas on the samples each sample of X
        # is compared to all samples of the baseline. Correspondingly, the two arrays are broadcasted:
        # - Reshape X to (n_samples_X, 1, n_features)
        # - Reshape X_obs to (1, n_samples_baseline, n_features)
        X_b = X[:, None, :]
        baseline_b = self._baseline_samples[None, :, :]

        # Compute rank of every test feature in the union of the respective training features distribution and the test point itself.
        # + 1 here to count the test sample itself.
        equal_mask = np.isclose(X_b, baseline_b, rtol=0, atol=0, equal_nan=True)
        equal_samples = np.sum(equal_mask, axis=1) + 1
        ranks_from_above = np.sum(X_b > baseline_b, axis=1) + equal_samples
        ranks_from_below = np.sum(X_b < baseline_b, axis=1) + equal_samples

        p_values = np.min(
            np.stack(
                [
                    2 * ranks_from_above / (self._baseline_samples.shape[0] + 1),
                    2 * ranks_from_below / (self._baseline_samples.shape[0] + 1),
                    np.ones(X.shape),
                ],
                axis=0,
            ),
            axis=0,
        )

        return -np.log(p_values)
