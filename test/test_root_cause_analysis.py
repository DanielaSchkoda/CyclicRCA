# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from cyclic_root_cause_analysis.anomaly import AnomalyScorer
from cyclic_root_cause_analysis.root_cause_scorers import CyclicRCAScorer
from cyclic_root_cause_analysis.preprocessing import (
    PreprocessingStep,
    ServiceJoinTracker,
)


def create_invalid_input_cases():
    """Factory function for invalid test cases for CyclicRCAScorer."""
    standard_cols = ["DDB", "EKS", "Lambda", "SNS"]
    different_cols = ["Lambda_function", "PetSite", "DynamoDB", "S3"]
    return [
        (
            "Different columns",
            pd.DataFrame(np.random.randn(100, 4), columns=standard_cols),
            pd.DataFrame(np.random.randn(1, 4), columns=different_cols),
        ),
        (
            "No interventional samples",
            pd.DataFrame(np.random.randn(100, 4), columns=standard_cols),
            pd.DataFrame(np.random.randn(0, 4), columns=standard_cols),
        ),
        (
            "Too few observational samples",
            pd.DataFrame(np.random.randn(49, 4), columns=standard_cols),
            pd.DataFrame(np.random.randn(1, 4), columns=standard_cols),
        ),
    ]


class TestCyclicRCAScorer:
    @pytest.fixture
    def default_columns(self):
        return ["ServiceA", "ServiceB", "ServiceC", "ServiceD"]

    @pytest.fixture
    def default_data(self, default_columns):
        np.random.seed(42)
        X_normal = pd.DataFrame(np.random.randn(100, len(default_columns)), columns=default_columns)
        X_incident = pd.DataFrame(np.random.randn(1, len(default_columns)), columns=default_columns)
        return X_normal, X_incident

    @pytest.fixture
    def anomaly_scores(self, default_columns):
        anomaly_scores = pd.Series(0.5, index=default_columns)
        anomaly_scores.iloc[0] = 6
        return anomaly_scores

    @pytest.mark.parametrize("case_name,X_normal,X_incident", create_invalid_input_cases())
    def test_invalid_input_raises_error(self, case_name, X_normal, X_incident):
        scorer = CyclicRCAScorer()
        with pytest.raises(Exception):
            scorer.score(X_normal, X_incident)

    class MockAnomalyScorer(AnomalyScorer):
        def __init__(self, return_value=None):
            self.return_value = return_value

        def fit(self, X):
            pass

        def score(self, X):
            """Returns self.return_value if provided, X otherwise"""
            if self.return_value is not None:
                return self.return_value
            else:
                return X

    class MockPrecisionEstimator:
        def __init__(self, mocked_precision):
            self.precision_ = mocked_precision

        def fit(self, X, y=None):
            return self

    class MockEquationSolver:
        def __init__(self, return_value):
            self.return_value = return_value

        def fit(self, X, y):
            self.coef_ = self.return_value
            return self

    class FailingEquationSolver:
        def fit(self, X, y):
            self.coef_ = np.full_like(y, fill_value=np.nan)
            raise ValueError("Equation solving failed on purpose.")

    class MockDimensionalityReductionAcrossServices(PreprocessingStep):
        def __init__(self, joined_services):
            super().__init__()
            self.joined_services = joined_services

        def _apply(self, X_normal: pd.DataFrame, X_incident: pd.DataFrame, tracker: ServiceJoinTracker):
            dropped_services = self.joined_services.keys()
            X_normal = X_normal.drop(columns=dropped_services, level=0)
            X_incident = X_incident.drop(columns=dropped_services, level=0)
            tracker.track_joins(self.joined_services)
            return X_normal, X_incident

    def test_validate_inputs_accepts_valid_data(self, default_data):
        default_X_normal, default_X_incident = default_data
        # Test that valid inputs don't raise exceptions
        try:
            CyclicRCAScorer()._validate_inputs(default_X_normal, default_X_incident)
        except Exception as e:
            pytest.fail(f"_validate_inputs raised {e} with valid inputs")

    def test_scores_are_returned_in_correct_format(self, default_data):
        """Test that score returns a pandas Series with service names as index."""
        default_X_normal, default_X_incident = default_data
        scores = CyclicRCAScorer().score(default_X_normal, default_X_incident)

        # Check return type and structure
        assert isinstance(scores, pd.DataFrame)
        assert scores.columns.equals(default_X_incident.columns)
        assert scores.index.equals(default_X_incident.index)

    def test_scorer_filters_by_anomaly_threshold(self, default_data):
        """Test that scores below the anomaly threshold are set to zero."""
        # Mock the anomaly scores and root cause scores. Percentile score is above anomaly_threshold only for one service
        default_X_normal, default_X_incident = default_data
        mocked_anomaly_scores = np.zeros(default_X_incident.shape)
        mocked_anomaly_scores[0, 0] = 5
        mocked_root_cause_scores = np.ones(default_X_incident.shape)
        scorer = CyclicRCAScorer(
            outlier_scorer_original_data=self.MockAnomalyScorer(return_value=mocked_anomaly_scores),
            outlier_scorer_transformed_data=self.MockAnomalyScorer(return_value=mocked_root_cause_scores),
            anomaly_threshold=1,
        )

        scores = scorer.score(default_X_normal, default_X_incident)

        # First service should have root_cause_scores as overall score, remaining ones 0
        assert scores.iloc[0, 0] == mocked_root_cause_scores[0, 0]
        assert (scores.iloc[0, 1:] == 0).all()

    def test_scores_are_calculated_based_on_covariance_and_X_incident(self):
        """
        The scores are calculated as Z-score(K @ X_incident; K @ X_normal), where K is the precision matrix. In the below test
        case, K @ X_incident should be covariance_diagonal ** (-1) and therefore the scores should be covariance_diagonal ** (-1/2)
        (since K @ X_normal has stds of covariance_diagonal ** (-1/2) as described in the paper).
        """
        covariance_diagonal = np.array([0.5, 1.0, 2.0, 3.0])
        mocked_precision = np.diag(1 / covariance_diagonal)
        scorer = CyclicRCAScorer(
            outlier_scorer_original_data=self.MockAnomalyScorer(return_value=np.ones((1, 4))),
            precision_learner=self.MockPrecisionEstimator(mocked_precision=mocked_precision),
            anomaly_threshold=0,
        )
        X_normal = pd.DataFrame(np.random.multivariate_normal(np.zeros(4), np.diag(covariance_diagonal), 1000000))
        X_incident = pd.DataFrame(np.ones((1, 4)))
        scores = scorer.score(X_normal, X_incident)
        npt.assert_allclose(scores.values.reshape(-1), covariance_diagonal ** (-1 / 2), rtol=1e-1)

    def test_equation_solving_handles_fit_failure(self, default_data):
        # Test that the method raises ValueError when fit fails
        scorer = CyclicRCAScorer(mode="equation_unscaled", equation_solver=self.FailingEquationSolver())
        X_normal, X_incident = default_data
        with pytest.raises(ValueError):
            scorer.score(X_normal, X_incident)

    def test_score_precision_is_estimated_correctly(self, default_columns):
        np.random.seed(1)
        p = len(default_columns)
        A = np.random.randn(p, p)
        cov = A @ A.T
        X_normal = np.random.multivariate_normal(np.zeros(p), cov, 1000000)
        X_normal = pd.DataFrame(X_normal, columns=default_columns)
        dummy_X_incident = pd.DataFrame(np.zeros((1, p)), columns=default_columns)
        scorer = CyclicRCAScorer()

        _ = scorer.score(X_normal, dummy_X_incident)

        expected_precision = np.linalg.inv(cov)
        npt.assert_allclose(scorer.precision_, expected_precision, atol=0.1)

    def test_score_end_to_end_with_uncorrelated_X_normal(self):
        """Test complete scoring pipeline with uncorrelated standard normal data."""
        np.random.seed(42)
        X_normal = pd.DataFrame(np.random.normal(0, 1, (1000, 4)))
        X_incident = pd.DataFrame(np.random.normal(0, 1, (1, 4)))
        X_incident[[1]] = 10.0
        scorer = CyclicRCAScorer()
        scores = scorer.score(X_normal, X_incident)
        other_scores = scores.drop(columns=1)
        assert scores.iloc[0, 1] >= other_scores.max().iloc[0]

    def test_score_reproducible_with_same_seed(self):
        """Test that scoring is reproducible with same random seed."""
        np.random.seed(123)
        columns = pd.MultiIndex.from_product([["A"], ["M1", "M2"]], names=["Service", "Metric"])
        X_normal = pd.DataFrame(np.random.normal(0, 1, (100, 2)), columns=columns)
        X_incident = pd.DataFrame([[3, 4]], columns=columns)

        scorer1 = CyclicRCAScorer()
        np.random.seed(123)  # Reset seed
        scores1 = scorer1.score(X_normal, X_incident)

        scorer2 = CyclicRCAScorer()
        np.random.seed(123)  # Reset seed again
        scores2 = scorer2.score(X_normal, X_incident)

        pd.testing.assert_frame_equal(scores1, scores2)

    def simulate_from_linear_SEM(self, seed, nr_nodes=10, sample_size=1000, edge_density=0.3):
        np.random.seed(seed)
        edges_present = np.random.choice([0, 1], size=(nr_nodes, nr_nodes), p=[1 - edge_density, edge_density])
        edges_present = np.tril(edges_present, -1)

        np.fill_diagonal(edges_present, 0)

        edge_strengths = np.random.uniform(0.5, 2, (nr_nodes, nr_nodes)) * np.random.choice(
            [-1, 1], (nr_nodes, nr_nodes)
        )
        A = edges_present * edge_strengths
        mixing_matrix = np.linalg.inv(np.eye(nr_nodes) - A)

        sigmas = np.random.uniform(0.5, 3.0, size=nr_nodes)
        noise = np.random.normal(loc=np.zeros(nr_nodes), scale=sigmas, size=(sample_size + 1, nr_nodes))

        X_normal = noise[:-1] @ mixing_matrix.T
        intervention_strength = 20
        b = np.zeros((1, nr_nodes))
        root_cause = np.random.choice(nr_nodes)
        b[0, root_cause] = intervention_strength
        X_incident = (noise[[-1]] + b) @ mixing_matrix.T

        X_normal = pd.DataFrame(X_normal)
        X_incident = pd.DataFrame(X_incident)

        return X_normal, X_incident, root_cause

    def test_success_rate_on_simulated_data(self):
        """Test that root cause identification succeeds at least 70% of the time."""
        successes = 0
        total_runs = 100

        for seed in range(total_runs):
            X_normal, X_incident, root_cause = self.simulate_from_linear_SEM(seed)
            scores = CyclicRCAScorer().score(X_normal, X_incident)

            if (
                root_cause in scores.columns
                and scores.iloc[0, root_cause] > scores.drop(columns=root_cause).max().iloc[0]
            ):
                successes += 1

        success_rate = successes / total_runs
        assert success_rate >= 0.7, f"Success rate {success_rate:.2%} is below 70%"
