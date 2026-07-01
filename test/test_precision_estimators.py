# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings
from unittest.mock import MagicMock

import numpy as np
import numpy.testing as npt
import pytest
from sklearn.covariance import GraphicalLasso, EmpiricalCovariance
from sklearn.datasets import load_iris, make_sparse_spd_matrix, make_spd_matrix
from sklearn.exceptions import ConvergenceWarning

from cyclic_root_cause_analysis.precision_estimators import GraphicalLassoWithFallback


class TestGraphicalLassoWithFallback:
    @pytest.fixture(params=[0.01, 0.1, 0.5, 1.0])
    def alpha_values(self, request):
        return request.param

    @pytest.fixture(
        params=[
            lambda: (np.random.randn(1000, 10), np.eye(10)),
            lambda cov=make_spd_matrix(5, random_state=42): (
                np.random.multivariate_normal(mean=np.zeros(5), cov=cov, size=1000),
                np.linalg.inv(cov),
            ),
            lambda: (
                lambda precision=make_sparse_spd_matrix(6, alpha=0.8, random_state=42): (
                    np.random.multivariate_normal(mean=np.zeros(6), cov=np.linalg.inv(precision), size=1000),
                    precision,
                )
            )(),
            lambda: (
                np.random.randn(1000, 4)
                @ np.array([[1, 0.7, 0.3, 0.1], [0, 0.8, 0.2, 0.4], [0, 0, 0.9, 0.6], [0, 0, 0, 1.0]]),
                None,
            ),
            lambda: (load_iris().data, None),
        ],
        ids=[
            "standard_normal",
            "mvn_nondiag",
            "sparse_precision",
            "linear_SEM",
            "iris",
        ],
    )
    def test_data(self, request):
        return request.param()

    def test_that_normally_behaves_like_graphical_lasso(self, alpha_values, test_data):
        """Test that GraphicalLasso succeeds as first strategy with various data and alphas."""
        fallback_estimator = GraphicalLassoWithFallback(
            strategies=[GraphicalLasso(alpha=alpha_values), EmpiricalCovariance()]
        )
        graphical_lasso_estimator = GraphicalLasso(alpha=alpha_values, max_iter=1000)
        data, expected_cov = test_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fallback_estimator.fit(data)
            graphical_lasso_estimator.fit(data)

        npt.assert_allclose(fallback_estimator.precision_, graphical_lasso_estimator.precision_, rtol=1e-10)

    def test_lasso_fails_empirical_covariance_succeeds(self):
        """Test fallback to InversionPrecisionEstimator when both Lasso methods fail."""
        X = np.random.randn(20, 5)
        estimator = GraphicalLassoWithFallback()
        # patches = [
        #     patch.object(strategy, "fit", side_effect=ValueError("GraphicalLasso failed"))
        #     for strategy in estimator.strategies[:-1]
        # ]

        # Mock all Lasso estimators to fail
        for strategy in estimator.strategies[:-1]:
            strategy.fit = MagicMock(side_effect=ValueError("GraphicalLasso failure"))

        with warnings.catch_warnings(record=True) as catched_warnings:
            warnings.simplefilter("always")
            estimator.fit(X)

            # Should warn about both failures
            assert len(catched_warnings) >= len(estimator.strategies) - 1
            assert all(["GraphicalLasso failed" in str(w.message) for w in catched_warnings])
            assert hasattr(estimator, "precision_")

    def test_all_strategies_fail_raises_error(self):
        """Test that ValueError is raised when all strategies fail."""
        X = np.random.randn(10, 3)
        estimator = GraphicalLassoWithFallback()

        # Mock all strategies to fail
        for strategy in estimator.strategies:
            strategy.fit = MagicMock(side_effect=ValueError("Mock failure"))

        # Expect that first failures result in warning, and last one in Exception.
        with warnings.catch_warnings(record=True) as catched_warnings:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="All precision estimation strategies failed"):
                estimator.fit(X)

            assert len(catched_warnings) >= len(estimator.strategies) - 1
            assert all(["GraphicalLasso failed" in str(w.message) for w in catched_warnings])
