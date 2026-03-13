# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Protocol, runtime_checkable
import numpy as np
import cvxpy as cp
from numpy.linalg import svd
from sklearn.base import BaseEstimator
from sklearn.covariance import GraphicalLasso, EmpiricalCovariance
import warnings


@runtime_checkable
class PrecisionEstimator(Protocol):
    def fit(self, X, y=None) -> "PrecisionEstimator": ...  # pragma: no cover
    @property
    def precision_(self) -> np.ndarray: ...  # pragma: no cover


class GraphicalLassoWithFallback(BaseEstimator):
    """GraphicalLasso with multiple fallback strategies for precision matrix estimation."""

    """GraphicalLasso with multiple fallback strategies for precision matrix estimation."""

    def __init__(self, strategies=None) -> None:
        """Initialize GraphicalLassoWithFallback estimator.

        :param strategies: Iterable of precision estimators that are tried sequentially.
                  Each estimator is applied until one succeeds without errors.
                  If an estimator fails, the next one in the sequence is attempted.
                  When None, default strategies GraphicalLasso(0.5), GraphicalLasso(1), ...,
                  GraphicalLasso(3.5), EmpiricalCovariance() are used.
        """
        if strategies is None:
            self.strategies = [
                GraphicalLasso(alpha=alpha) for alpha in np.hstack(([0.1], np.arange(0.5, 3.5, 0.5)))
            ] + [EmpiricalCovariance()]
        else:
            self.strategies = strategies

    def fit(self, X, y=None) -> "Self":
        """Fit precision matrix using fallback strategies.

        :param X: Input data matrix of shape (n_samples, n_features)
        :param y: Ignored, present for sklearn compatibility
        :return: Self for sklearn compatibility
        """
        for i, strategy in enumerate(self.strategies):
            try:
                strategy.fit(X)
                self.precision_ = strategy.precision_
                return self
            except Exception as e:
                if i < len(self.strategies) - 1:  # Don't warn on last attempt
                    warnings.warn(
                        f"{strategy.__class__.__name__} failed to estimate precision due to: {str(e)}. Try fallback strategy.",
                        UserWarning,
                    )
                continue

        raise ValueError("All precision estimation strategies failed")


class MLEPrecisionEstimator(BaseEstimator):
    """Maximum Likelihood Estimation with L1 regularization."""

    def __init__(self, lambda_param=0.1):
        self.lambda_param = lambda_param

    def fit(self, X, y=None):
        p = X.shape[1]
        S = np.cov(X, rowvar=False)
        Theta = cp.Variable((p, p), PSD=True)

        log_likelihood = cp.log_det(Theta) - cp.trace(S @ Theta)
        l1_penalty = self.lambda_param * cp.norm1(Theta)
        objective = cp.Maximize(log_likelihood - l1_penalty)

        problem = cp.Problem(objective)
        problem.solve()

        self.precision_ = Theta.value
        return self


class GMLEPrecisionEstimator(BaseEstimator):
    """Generalized Maximum Likelihood Estimation."""

    def fit(self, X, y=None):
        n, d = X.shape
        X_centered = X - X.mean(axis=0)
        S = (X_centered.T @ X_centered) / n

        U, s, Vt = svd(S)
        rank = np.sum(s > 1e-8)
        U_r = U[:, :rank]

        Theta_sub = cp.Variable((rank, rank), PSD=True)
        S_sub = U_r.T @ S @ U_r

        obj = cp.trace(S_sub @ Theta_sub) - cp.log_det(Theta_sub)
        prob = cp.Problem(cp.Minimize(obj))
        prob.solve()

        self.precision_ = U_r @ Theta_sub.value @ U_r.T
        return self
