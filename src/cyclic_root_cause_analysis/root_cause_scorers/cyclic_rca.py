# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from cyclic_root_cause_analysis.anomaly import AnomalyScorer, MeanDeviationScorer2D
from cyclic_root_cause_analysis.precision_estimators import GraphicalLassoWithFallback, PrecisionEstimator
from sklearn.covariance import EmpiricalCovariance, GraphicalLasso, GraphicalLassoCV
from sklearn.linear_model import Lasso, LassoCV
import numpy as np
import pandas as pd
from typing import Any, Dict, Literal, Optional, Protocol, runtime_checkable
from .base import Scorer

MIN_NORMAL_SAMPLES = 50


@runtime_checkable
class EquationSolver(Protocol):
    def fit(self, X, y) -> "EquationSolver": ...  # pragma: no cover
    @property
    def coef_(self) -> np.ndarray: ...  # pragma: no cover


class CyclicRCAScorer(Scorer):
    """
    RCA scorer for cyclic causal graphs. The scores are made up of two parts:
    1) How outlying is K @ X_incident_i compared to K @ X_normal_i? (where K is the precision matrix of X_normal)
    2) How outlying is X_incident_i compared to X_normal_i?
    In theory <add link to paper>, the first analysis identifies the root cause and its parents,
    while the second identifies the root cause and its descendants.

    The final RCA score for variable i is:
    - The outlier score from 1) if 2) exceeds a threshold
    - Zero otherwise

    In more detail, the algorithm proceeds as follows:
    Given:
        Normal samples X_normal of size n x p
        Anomalous sample X_incident of size p
        Anomaly threshold t
    Steps:
    1. Apply basic preprocessing such as NaN handling and standardization.
    2. Compute anomaly scores: anomaly_score_i = outlier_score_1(X[:,i], x_i)
    3. Preprocess data to reduce dimensionality, which helps in next the step.
    4. Estimate the covariance matrix Σ from X_normal.
    5. Compute ξ = Σ⁻¹ × X_incident, and Ξ = Σ⁻¹ × X_normal
    6. Define the RCA score for variable i as the outlier score of ξ_i compared to Ξ[:,i].
    7. For each variable i from 1 to p:
        If anomaly_score_i < t: set ξ_i = 0
    8. Return RCA scores ξ = (ξ_1, ..., ξ_p)

    The algorithm performs anomaly detection (Step 2) on the original data before dimensionality reduction
    because outlier detection is more accurate and reliable on the original features. In contrast, for computing
    ξ (Step 4), dimensionality reduction is helpful to address multicollinearity issues that
    would otherwise make the equation solving unstable.

    As an alternative to steps 4-6, one can also obtain ξ via solving the linear equation Σ @ ξ = X_incident, which is more stable
    but has the disadvantage that no baseline Ξ is obtained. In this case we simply either define s = |ξ| (mode='equation_unscaled')
    or s = |ξ| / sqrt(diag(Σ⁻¹)) (mode='equation_scaled'), which again requires estimating the precision matrix Σ⁻¹ but ensures a comparable scale.

    X_incident may also feature multiple samples (size m x p), in this case the above steps are applied to each sample separately,
    and scores are returned as an DataFrame of shape m x p.
    """

    def __init__(
        self,
        outlier_scorer_original_data: AnomalyScorer = MeanDeviationScorer2D(),
        anomaly_threshold: float = 0.1,
        mode: Literal["precision", "equation_unscaled", "equation_scaled"] = "precision",
        precision_learner: PrecisionEstimator = EmpiricalCovariance(),
        equation_solver: EquationSolver = Lasso(alpha=1e-4, fit_intercept=False, max_iter=10000),
        outlier_scorer_transformed_data: AnomalyScorer = MeanDeviationScorer2D(),
    ) -> None:
        """
        Initialize the CyclicRCAScorer.

        :param outlier_scorer_original_data: Scorer used to detect anomalies in the original data.
        :param anomaly_threshold: Threshold for considering a point anomalous. Nodes whose outlier score
                                on the original data is below this threshold receive RCA score 0.
        :param precision_learner: Method for estimating precision matrix, only needed if mode is "precision" or "equation_scaled".
        :param equation_solver: Method for solving the linear equation, only needed if mode is "equation_unscaled" or "equation_scaled".
        :param outlier_scorer_transformed_data: Scorer for computing extremeness of transformed data.

        :ivar precision_ (np.ndarray): Estimated precision matrix (= inverse covariance matrix)
        :ivar anomaly_scores_ (pd.DataFrame): Anomaly scores for each feature in the incident data.
        """
        self.outlier_scorer_original_data: AnomalyScorer = outlier_scorer_original_data
        self.anomaly_threshold: float = anomaly_threshold
        self.mode = mode
        self.equation_solver = equation_solver
        self.precision_learner: PrecisionEstimator = precision_learner
        self.outlier_scorer_transformed_data: AnomalyScorer = outlier_scorer_transformed_data

    def score(self, X_normal: pd.DataFrame, X_incident: pd.DataFrame) -> pd.DataFrame:
        """
        Compute RCA scores for data following a potentially cyclic, linear SEM.

        Args:
            X_normal: Normal data of shape n_features x n_normal_samples
            X_incident: Incident data of shape n_features x n_incident_samples

        Returns:
            RCA scores for each feature
        """
        self._validate_inputs(X_normal, X_incident)

        self.outlier_scorer_original_data.fit(X_normal.to_numpy())
        anomaly_scores = self.outlier_scorer_original_data.score(X_incident.to_numpy())
        anomaly_scores = pd.DataFrame(anomaly_scores, columns=X_incident.columns, index=X_incident.index)
        self.anomaly_scores_ = anomaly_scores

        if self.mode == "precision":
            self.precision_learner.fit(X_normal)
            self.precision_ = self.precision_learner.precision_
            transformed_intervention = X_incident.values @ self.precision_.T
            baseline = X_normal.values @ self.precision_.T

            self.outlier_scorer_transformed_data.fit(baseline)
            rca_scores = self.outlier_scorer_transformed_data.score(transformed_intervention)

        else:
            covariance = np.cov(X_normal.values, rowvar=False)
            rca_scores = []
            for incident_sample in X_incident.values:
                self.equation_solver.fit(covariance, incident_sample)
                rca_scores.append(self.equation_solver.coef_)
            rca_scores = np.abs(np.array(rca_scores))

            if self.mode == "equation_scaled":
                self.precision_learner.fit(X_normal)
                self.precision_ = self.precision_learner.precision_
                rca_scores = rca_scores / np.sqrt(np.diag(self.precision_))

        rca_scores = pd.DataFrame(rca_scores, columns=X_incident.columns, index=X_incident.index)
        mask = self.anomaly_scores_.reindex_like(rca_scores) > self.anomaly_threshold
        rca_scores = rca_scores.where(mask, 0)
        return rca_scores

    def _validate_inputs(self, X_normal: pd.DataFrame, X_incident: pd.DataFrame) -> None:
        """
        Validate input data for RCA scoring.

        Args:
            X_normal: Data from normal regime with MultiIndex columns
            X_incident: Data from anomalous/incident periods with matching MultiIndex columns

        Raises:
            ValueError: If data contains NaN entries, almost constant columns or too few samples.
        """
        if not X_incident.columns.equals(X_normal.columns):
            raise ValueError("Columns of X_normal and X_incident have to coincide.")

        if len(X_normal) < MIN_NORMAL_SAMPLES:
            raise ValueError(
                f"X_normal is required to have at least {MIN_NORMAL_SAMPLES} samples to reliably estimate rca_scores."
            )

        if X_incident.empty:
            raise ValueError("X_incident is required to have at least one sample.")

        if X_normal.isna().any().any() or X_incident.isna().any().any():
            raise ValueError("Input data may not contain NaN entries.")

    def get_hyperparameters(self) -> Dict[str, Any]:
        """Return all hyperparameters as a dictionary for experiment tracking."""
        params = {}

        pretty_names = {
            "GraphicalLassoWithFallback": "Graphical Lasso",
            "EmpiricalCovariance": "Inverse Covariance",
            "ShrunkCovariance": "Shrunk Covariance",
        }

        precision_learner = self.precision_learner.__class__.__name__
        params["method"] = f"Cyclic ({pretty_names.get(precision_learner, precision_learner)})"

        params.update(
            {
                "outlier_scorer_original_data": self.outlier_scorer_original_data.__class__.__name__,
                "anomaly_threshold": self.anomaly_threshold,
                "precision_estimation": self.precision_learner.__class__.__name__,
                "outlier_scorer_transformed_data": self.outlier_scorer_transformed_data.__class__.__name__,
            }
        )

        # Extract hyperparameters from precision_estimator
        precision_learner = self.precision_learner
        params["precision_learner"] = precision_learner.__class__.__name__ if precision_learner is not None else "None"
        if isinstance(precision_learner, GraphicalLasso):
            params["precision_learner_lambda"] = precision_learner.alpha  # pyright: ignore
        elif isinstance(precision_learner, GraphicalLassoWithFallback):
            params["precision_learner_lambda"] = precision_learner.strategies[0].alpha  # pyright: ignore
        elif isinstance(precision_learner, GraphicalLassoCV):
            params["precision_learner_lambda"] = str(precision_learner.alphas)  # pyright: ignore
        else:
            params["precision_learner_lambda"] = np.nan

        return params
