import pytest
import numpy as np
from numpy.typing import NDArray
import numpy.testing as npt
from typing import Union, Sequence
from cyclic_root_cause_analysis.anomaly import (
    MeanDeviationScorer2D,
    EpsilonAsymmetricRankScorer,
)

n = 1000


def data_factory(size_baseline, size_x, outlier_positions):
    baseline = np.random.normal(size=size_baseline)
    x = np.random.normal(size=size_x)
    for pos in outlier_positions:
        x[pos] = 15
    return baseline, x, np.array(outlier_positions)


@pytest.fixture(
    params=[
        ("Univariate_one_sample", *data_factory((n), (1), [0])),
        ("Univariate_multiple_samples", *data_factory((n), (3), [1])),
        ("Univariate_multiple_samples_as_2D", *data_factory((n, 1), (3, 1), [(1, 0)])),
        ("Multivariate_one_sample", *data_factory((n, 10), (1, 10), [(0, 2)])),
        (
            "Multivariate_multiple_samples",
            *data_factory((n, 10), (3, 10), [(0, 1), (2, 3), (2, 4)]),
        ),
    ],
    ids=lambda x: x[0],
)
def valid_input_data(request):
    _, baseline, x, outlier_positions = request.param
    return baseline, x, outlier_positions


def assert_that_outliers_have_higher_scores_than_all_other_nodes(
    scores: NDArray[np.float64], outlier_positions: Sequence[Union[int, tuple[int, int]]]
):
    scores = np.asarray(scores)
    flat_scores = scores.flatten()

    # Convert all outlier_positions to flat indices
    if scores.ndim == 1:
        flat_indices = outlier_positions
    else:
        flat_indices = [np.ravel_multi_index(pos, scores.shape) for pos in outlier_positions]

    pos_values = flat_scores[flat_indices]
    other_values = np.delete(flat_scores, flat_indices)

    assert np.all(pos_values > other_values.max())


class TestMeanDeviationScorer2D:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.scorer = MeanDeviationScorer2D()

    def test_given_not_fitted_model_when_scoring_then_raises_value_error(self, valid_input_data):
        baseline, x, outlier_positions = valid_input_data
        with pytest.raises(ValueError):
            self.scorer.score(x)

    @pytest.mark.parametrize(
        "baseline,x",
        [
            (np.array([[np.nan, 0, 0], [np.nan, 0, 0]]), np.zeros((3, 2))),
            (np.zeros((n, 3)), np.array([[0, 0, 0], [np.nan, 0, 0]])),
            (np.zeros(n), np.zeros((2, 10))),
            (np.zeros((n, 10)), np.zeros(10)),
            (np.zeros((n, 10)), np.zeros((3, 9))),
        ],
        ids=[
            "NaN_input_feature",
            "One_NaN_in_predict",
            "Fit_1D_predict_2D",
            "Fit_2D_predict_1D",
            "n_features_not_matching",
        ],
    )
    def test_given_invalid_input_then_raises_error(self, baseline, x):
        with pytest.raises(ValueError):
            self.scorer.fit(baseline)
            self.scorer.score(x)

    def test_given_valid_input_then_returns_correct_score(self, valid_input_data):
        baseline, x, outlier_positions = valid_input_data
        self.scorer.fit(baseline)
        scores = self.scorer.score(x)
        assert scores.shape == x.shape
        if scores.size > len(outlier_positions):
            assert_that_outliers_have_higher_scores_than_all_other_nodes(scores, outlier_positions)
        if scores.ndim == 1:
            assert np.all(scores[outlier_positions] >= 1)
        else:
            rows, cols = zip(*outlier_positions)
            assert np.all(scores[rows, cols] >= 1)

    def test_nan_handling(self):
        baseline = np.array([[np.nan, 1, 1], [1, np.nan, -1], [-1, -1, np.nan]])
        self.scorer.fit(baseline)
        npt.assert_array_equal(self.scorer._baseline_samples, baseline)

        x = np.array([[0, 1, 2]])
        expected = np.array([[(i - i / 3) / np.std([1, -1, i]) for i in x.flatten()]])
        scores = self.scorer.score(x)
        npt.assert_array_equal(scores, expected)

    def test_std_zero_case(self):
        n = 100
        baseline = np.zeros((n, 3))
        x = np.array([[0, np.finfo(float).eps, 1]])
        self.scorer.fit(baseline)
        scores = self.scorer.score(x)
        expected = np.array([[0, np.sqrt(n + 1), np.sqrt(n + 1)]])
        npt.assert_allclose(scores, expected, rtol=0.01)


class TestEpsilonAsymmetricRankScorer:
    def test_given_not_fitted_model_when_scoring_then_raises_value_error(self, valid_input_data):
        scorer = EpsilonAsymmetricRankScorer(epsilon=0)
        baseline, x, outlier_positions = valid_input_data
        with pytest.raises(ValueError):
            scorer.score(x)

    def test_given_valid_input_then_returns_correct_score(self, valid_input_data):
        scorer = EpsilonAsymmetricRankScorer(epsilon=0)
        baseline, x, outlier_positions = valid_input_data
        scorer.fit(baseline)
        scores = scorer.score(x)
        assert scores.shape == x.shape
        if scores.size > len(outlier_positions):
            assert_that_outliers_have_higher_scores_than_all_other_nodes(scores, outlier_positions)
        if scores.ndim == 1:
            assert np.all(scores[outlier_positions] >= 1)
        else:
            rows, cols = zip(*outlier_positions)
            assert np.all(scores[rows, cols] >= 1)

    @pytest.mark.parametrize(
        "baseline,x",
        [
            (np.zeros(n), np.zeros((2, 10))),
            (np.zeros((n, 10)), np.zeros(10)),
            (np.zeros((n, 10)), np.zeros((3, 9))),
        ],
        ids=[
            "Fit_1D_predict_2D",
            "Fit_2D_predict_1D",
            "n_features_not_matching",
        ],
    )
    def test_given_invalid_input_then_raises_error(self, baseline, x):
        scorer = EpsilonAsymmetricRankScorer(epsilon=0)
        with pytest.raises(ValueError):
            scorer.fit(baseline)
            scorer.score(x)

    def test_means_are_estimated_corretly(self, valid_input_data):
        scorer = EpsilonAsymmetricRankScorer(epsilon=0)
        baseline, _, _ = valid_input_data
        scorer.fit(baseline)

        assert scorer._means is not None

        expected_shape = 1 if baseline.ndim == 1 else baseline.shape[1]
        npt.assert_allclose(scorer._means, np.zeros(expected_shape), atol=0.1)

    def test_that_in_asymmetric_ditributions_scores_only_extreme_tail(self):
        """
        Test that in asymmetric distributions with a one-sided tail, only values
        in the tail get high scores. E.g. in an exponential distribution, values
        close to 0 should have lower scores than values in the tail.
        """
        scorer = EpsilonAsymmetricRankScorer(epsilon=0)
        baseline = np.random.exponential(scale=1.0, size=100000)
        x = np.random.exponential(scale=1.0, size=1000)
        scorer.fit(baseline)
        scores = scorer.score(x)
        low_values = np.where(x < 0.5)[0]
        tail_values = np.where(x > 3)[0]
        assert np.max(scores[low_values]) < np.min(scores[tail_values])

    @pytest.mark.parametrize(
        "epsilon,expected_scores",
        [(0, np.array([-np.log(2 / 6)])), (0.11, [-np.log(3 / 6)]), (0.31, [-np.log(5 / 6)])],
    )
    def test_epsilon_robustness(self, epsilon, expected_scores, monkeypatch):
        """
        Test that all baseline values within the tolarance determined by epsilon * upper_quantiles
        are counted as equal to the target.
        """
        scorer = EpsilonAsymmetricRankScorer(epsilon=epsilon)
        baseline = np.array([-0.6, 0, 0.1, 0.2, 0.3])
        x = np.array([-0.4])
        # Mock quantile function such that self._tolerance = epsilon
        monkeypatch.setattr(np, "nanquantile", lambda *args, **kwargs: np.ones(1))
        scorer.fit(baseline)
        scores = scorer.score(x)
        npt.assert_array_equal(scores, expected_scores)

    @pytest.mark.parametrize(
        "baseline,x,expected_mean, expected_score",
        [
            (
                np.array([-0.6, 0, 0.1, 0.2, 0.3, np.nan, np.nan]),
                np.array([1]),
                np.zeros(1),
                -np.log(1 / 8),
            ),
            (
                np.array([-0.6, 0, 0.1, 0.2, 0.3, np.nan, np.nan]),
                np.array([np.nan]),
                np.zeros(1),
                -np.log(3 / 8),
            ),
            (
                np.full((n, 3), np.nan),
                np.array([[np.nan, 0, 1]]),
                np.full(3, np.nan),
                -np.log(np.array([[1, 1 / (n + 1), 1 / (n + 1)]])),
            ),
        ],
    )
    def test_nan_handling(self, baseline, x, expected_mean, expected_score):
        scorer = EpsilonAsymmetricRankScorer(epsilon=0)
        scorer.fit(baseline)
        npt.assert_equal(scorer._means, expected_mean)

        score = scorer.score(x)
        npt.assert_allclose(score, expected_score, rtol=0.01)
