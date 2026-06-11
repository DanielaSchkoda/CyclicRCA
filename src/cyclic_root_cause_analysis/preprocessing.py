# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
import itertools as it
from typing import Dict, Hashable, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

Column = Union[str, Tuple[str, ...]]


@dataclass
class ServiceJoinTracker:
    """Tracks service joins during preprocessing to maintain mapping of original to final service names.
    For example, the step DimensionalityReductionAcrossServices joins services that are highly correlated.

    When preprocessing steps merge services (e.g., ServiceB merged into ServiceA), this tracker stores the
    mapping {"ServiceB": "ServiceA"}. Handles transitive relationships automatically: if ServiceA → ServiceB,
    and later ServiceB → ServiceC, the final mapping becomes ServiceA → ServiceC,  ServiceB → ServiceC.

    :ivar mappings: = dictionary mapping original service names to their final merged service names.
    """

    mappings: Dict[str, str] = field(default_factory=dict)

    def track_joins(self, new_joins: Dict[str, str]) -> None:
        """Update mappings with new service joins."""
        self.mappings = {k: new_joins.get(v, v) for k, v in self.mappings.items()}
        self.mappings |= new_joins

    def get_number_of_joined_services(self) -> pd.Series:
        """Return Series showing number of original services represented by each remaining service.

        Returns:
            pd.Series with remaining service names as index and counts as values.
        """
        joined_services_inverted = _invert_dict(self.mappings)
        number_joined_services = {k: len(v) + 1 for k, v in joined_services_inverted.items()}

        return pd.Series(
            data=list(number_joined_services.values()),
            index=list(number_joined_services.keys()),
            name="nr_joined_services",
        )

    def get_dropped_columns(self) -> List[str]:
        """Return list of services that were dropped during preprocessing."""
        dropped_columns = [k for k, v in self.mappings.items() if v == "dropped"]
        return dropped_columns


def _invert_dict(d) -> Dict[str, List]:
    inverted_dict = {v: [k for k in d if d[k] == v and k != v] for v in set(d.values())}
    inverted_dict = {k: v for k, v in inverted_dict.items() if v != []}
    return inverted_dict


class PreprocessingStep(ABC):
    """Abstract base class for preprocessing steps in the RCA pipeline."""

    def __init__(self, allow_na=True) -> None:
        """Initialize preprocessing step.

        :param allow_na: Whether this step allows NaN values in input data.
        """
        self.allow_na = allow_na

    def validate_input(self, X_normal: pd.DataFrame, X_incident: Optional[pd.DataFrame] = None) -> None:
        """Check that input data is not empty; that columns of X_normal and X_incident align;
        and, if self.allow_na is False, that no NaNs are present."""
        if X_normal.empty:
            raise ValueError("X_normal must not be empty")

        if X_incident is not None:
            if X_incident.empty:
                raise ValueError("X_incident must not be empty")
            if not X_normal.columns.equals(X_incident.columns):
                raise ValueError("X_normal and X_incident must have identical columns")

        if not self.allow_na:
            if X_normal.isna().any().any():
                raise ValueError(f"{self.__class__.__name__} does not allow NaNs in X_normal.")
            if X_incident is not None and X_incident.isna().any().any():
                raise ValueError(f"{self.__class__.__name__} does not allow NaNs in X_incident.")

    def fit(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker = ServiceJoinTracker()) -> "PreprocessingStep":
        """Fit the preprocessing step to the data (if applicable)."""
        self.validate_input(X_normal, None)
        self._fit(X_normal, tracker)
        return self

    def transform(self, X: pd.DataFrame, tracker: ServiceJoinTracker = ServiceJoinTracker()) -> pd.DataFrame:
        """Apply preprocessing step.

        :param X: Data to transform
        :param tracker: Service join tracker

        :return: Processed X
        """
        self.validate_input(X)

        result = self._transform(X)
        if result.empty:
            raise ValueError(f"Data is empty after step {self.__class__.__name__}")
        return result

    def fit_transform(self, X: pd.DataFrame, tracker: ServiceJoinTracker = ServiceJoinTracker()) -> pd.DataFrame:
        """Fit the preprocessing step and apply it to the data."""
        self.fit(X, tracker)
        return self.transform(X)

    @abstractmethod
    def _fit(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker) -> None:
        pass  # pragma: no cover

    @abstractmethod
    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data X."""
        pass  # pragma: no cover


class DropDuplicateColumns(PreprocessingStep):
    """Remove columns that are duplicates in X_normal from X."""

    def __init__(self) -> None:
        super().__init__()
        self._columns_to_drop: List[Hashable] = []

    def _fit(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker) -> None:
        columns_are_multiindex = isinstance(X_normal.columns, pd.MultiIndex)
        # Replace NaNs with a placeholder for duplicate detection
        arr = X_normal.values
        arr = np.where(np.isnan(arr), np.nan, arr)
        # Find duplicate columns using numpy
        col_list = list(X_normal.columns)
        n_cols = arr.shape[1]
        duplicated_mask = np.zeros(n_cols, dtype=bool)
        joined_services = {}
        for i in range(n_cols):
            if duplicated_mask[i]:
                continue
            for j in range(i + 1, n_cols):
                if np.array_equal(arr[:, i], arr[:, j], equal_nan=True):
                    duplicated_mask[j] = True
                    if columns_are_multiindex:
                        if col_list[j][0] != col_list[i][0]:
                            joined_services[col_list[j]] = col_list[i]
                    else:
                        if col_list[j] != col_list[i]:
                            joined_services[col_list[j]] = col_list[i]
        self._columns_to_drop = [col_list[i] for i, is_dup in enumerate(duplicated_mask) if is_dup]
        joined_services = {k: v for k, v in joined_services.items() if k in self._columns_to_drop}
        tracker.track_joins(
            {k[0]: v[0] for k, v in joined_services.items()} if columns_are_multiindex else joined_services
        )

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self._columns_to_drop, errors="ignore")


class DropConstantColumns(PreprocessingStep):
    """Remove columns with almost zero variance in X_normal from both X_normal and X_incident."""

    def __init__(self, atol: float = 1e-5) -> None:
        super().__init__()
        self.atol = atol
        self._columns_to_keep: Optional[pd.Series] = None

    def _fit(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker) -> None:
        arr = X_normal.values
        variances = np.nanvar(arr, axis=0)
        col_list = list(X_normal.columns)
        self._columns_to_keep = pd.Series(variances >= self.atol, index=col_list)
        dropped = self._columns_to_keep[~self._columns_to_keep].index
        # Track dropped columns in tracker
        if isinstance(X_normal.columns, pd.MultiIndex):
            dropped_services = {col[0]: "dropped" for col in dropped}
        else:
            dropped_services = {col: "dropped" for col in dropped}
        if dropped_services:
            tracker.track_joins(dropped_services)
        del dropped, arr, variances

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._columns_to_keep is None:
            raise ValueError("Preprocessing step not fitted yet.")
        mask = self._columns_to_keep.reindex(X.columns, fill_value=False)
        return X.loc[:, mask]


class DropNaNs(PreprocessingStep):
    """Remove NaN values by dropping columns with NaNs in X_incident, then iteratively dropping
    rows/columns with highest NaN proportion in X_normal. Preserves minimum row count by switching
    to column-only drops when threshold is reached."""

    def __init__(self, min_nrow: int = 200) -> None:
        super().__init__()
        self.min_nrow = min_nrow
        self._rows_to_drop: List = []

    def _fit(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker) -> None:
        arr = X_normal.values
        row_indices = list(X_normal.index)
        col_indices = list(X_normal.columns)
        columns_to_drop = set()
        rows_to_drop = []
        # Step 1: Drop rows with >50% NaNs, respecting min_nrow
        row_na_frac = np.mean(np.isnan(arr), axis=1)
        rows_gt_50 = [(i, frac) for i, frac in enumerate(row_na_frac) if frac > 0.5]
        if rows_gt_50:
            max_droppable = max(0, arr.shape[0] - self.min_nrow)
            rows_gt_50_sorted = sorted(rows_gt_50, key=lambda x: x[1], reverse=True)
            drop_indices = {i for i, _ in rows_gt_50_sorted[:max_droppable]}
            print("drop_indices", drop_indices)
            if drop_indices:
                mask = [i for i in range(len(row_indices)) if i not in drop_indices]
                dropped_rows = [row_indices[i] for i in sorted(drop_indices)]
                arr = arr[mask, :]
                row_indices = [row_indices[i] for i in mask]
                rows_to_drop.extend(dropped_rows)
        # Step 2: Drop all columns with >50% NaNs
        col_na_frac = np.mean(np.isnan(arr), axis=0)
        cols_gt_50 = [col_indices[i] for i, frac in enumerate(col_na_frac) if frac > 0.5]
        if cols_gt_50:
            mask = [i for i, idx in enumerate(col_indices) if idx not in cols_gt_50]
            arr = arr[:, mask]
            col_indices = [col_indices[i] for i in mask]
            columns_to_drop.update(cols_gt_50)
        # Step 3: Iteratively drop rows/columns with highest NaN proportion
        while np.isnan(arr).sum() > 0:
            row_na = np.mean(np.isnan(arr), axis=1)
            col_na = np.mean(np.isnan(arr), axis=0)
            if arr.shape[0] <= self.min_nrow or np.max(col_na) >= np.max(row_na):
                col = np.argmax(col_na)
                columns_to_drop.add(col_indices[col])
                arr = np.delete(arr, col, axis=1)
                del col_indices[col]
            else:
                row = np.argmax(row_na)
                rows_to_drop.append(row_indices[row])
                arr = np.delete(arr, row, axis=0)
                del row_indices[row]
        self._columns_to_drop = list(columns_to_drop)
        self._rows_to_drop = rows_to_drop
        # Track dropped columns in tracker
        if self._columns_to_drop:
            if isinstance(X_normal.columns, pd.MultiIndex):
                dropped_services = {col[0]: "dropped" for col in self._columns_to_drop}
            else:
                dropped_services = {col: "dropped" for col in self._columns_to_drop}
            if dropped_services:
                tracker.track_joins(dropped_services)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=self._columns_to_drop, errors="ignore")
        rows = [r for r in self._rows_to_drop if r in X.index]
        X = X.drop(index=rows)
        X = X.dropna()
        return X


class Standardize(PreprocessingStep):
    """Standardize both datasets using X_normal mean and std."""

    def __init__(self) -> None:
        super().__init__()
        self._means: Optional[pd.Series] = None
        self._stds: Optional[pd.Series] = None

    def _fit(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker) -> None:
        self._means = X_normal.mean().fillna(0)
        self._stds = X_normal.std()
        del X_normal

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._means is None or self._stds is None:
            raise ValueError("Preprocessing step not fitted yet.")
        X = X - self._means
        positive_std = self._stds > 0
        X.loc[:, positive_std] = X.loc[:, positive_std] / self._stds[positive_std]
        del positive_std
        return X


class DropStronglyConfoundedMetrics(PreprocessingStep):
    """Drop metrics that are highly correlated with other metrics across multiple services."""

    def __init__(self, min_nr_services=10, correlation_threshold=0.99, leave_one_metric=False) -> None:
        super().__init__(allow_na=False)
        self.min_nr_services = min_nr_services
        self.correlation_threshold = correlation_threshold
        self.leave_one_metric = leave_one_metric
        self._metrics_to_drop: set = set()
        self._dropped_mapping: dict = {}

    def _fit(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker) -> None:
        columns_are_multiindex = isinstance(X_normal.columns, pd.MultiIndex)
        arr = X_normal.values
        corr = np.corrcoef(arr, rowvar=False)
        abs_corr = np.abs(corr)
        correlation_exceeds_threshold = abs_corr > self.correlation_threshold
        metrics_to_drop = set()
        dropped_mapping = {}
        col_list = list(X_normal.columns)
        for idx, metric in enumerate(col_list):
            if metric in metrics_to_drop:
                continue
            if columns_are_multiindex:
                service, _ = metric
                # Find indices of columns not in the same service
                other_indices = [i for i, m in enumerate(col_list) if m[0] != service]
            else:
                other_indices = [i for i, m in enumerate(col_list) if m != metric]
            correlated_mask = correlation_exceeds_threshold[idx, other_indices]
            correlated_metrics = [col_list[i] for i, flag in zip(other_indices, correlated_mask) if flag]
            if columns_are_multiindex:
                nr_correlated_services = len(set(m[0] for m in correlated_metrics)) + 1
            else:
                nr_correlated_services = len(correlated_metrics) + 1
            if nr_correlated_services >= self.min_nr_services:
                metrics_to_drop.update(correlated_metrics)
                if not self.leave_one_metric:
                    metrics_to_drop.update({metric})
                # Track dropped metrics in tracker
                if columns_are_multiindex:
                    if not self.leave_one_metric:
                        dropped_mapping[metric[0]] = "dropped"
                        for m in correlated_metrics:
                            dropped_mapping[m[0]] = "dropped"
                    else:
                        for m in correlated_metrics:
                            dropped_mapping[m[0]] = metric[0]
                else:
                    if not self.leave_one_metric:
                        dropped_mapping[metric] = "dropped"
                        for m in correlated_metrics:
                            dropped_mapping[m] = "dropped"
                    else:
                        for m in correlated_metrics:
                            dropped_mapping[m] = metric

        self._metrics_to_drop = metrics_to_drop
        self._dropped_mapping = dropped_mapping
        if dropped_mapping:
            dropped_mapping = {k: v for k, v in dropped_mapping.items() if k in self._metrics_to_drop}
            tracker.track_joins(dropped_mapping)
        del arr, corr, abs_corr, correlation_exceeds_threshold, metrics_to_drop, dropped_mapping

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=list(self._metrics_to_drop), errors="ignore")


class DimensionalityReductionWithinServices(PreprocessingStep):
    """Apply PCA within each service to reduce dimensionality."""

    def __init__(self, pca_variance_threshold: float = 0.7) -> None:
        super().__init__(allow_na=False)
        self.pca_variance_threshold = pca_variance_threshold
        self._pca_models: Dict[str, Optional[PCA]] = {}
        self._n_components: Dict[str, int] = {}
        self._service_columns: Dict[str, List] = {}

    def _fit(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker) -> None:
        self._pca_models = {}
        self._n_components = {}
        self._service_columns = {}
        services = X_normal.columns.get_level_values(0).unique()
        for service in services:
            self._service_columns[service] = list(X_normal[service].columns)
            if X_normal[service].shape[1] == 1:
                self._pca_models[service] = None
                self._n_components[service] = 1
                continue
            pca = PCA()
            pca.fit(X_normal[service])
            cumsum = np.cumsum(pca.explained_variance_ratio_)
            n_components = max(1, np.argmax(cumsum >= self.pca_variance_threshold) + 1)
            if n_components < X_normal[service].shape[1]:
                self._pca_models[service] = pca
                self._n_components[service] = n_components
            else:
                self._pca_models[service] = None
                self._n_components[service] = X_normal[service].shape[1]

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_transformed = {}
        for service, columns in self._service_columns.items():
            if service not in X.columns.get_level_values(0):
                raise ValueError(f"Service {service} missing in transform data.")
            data = X[service][columns].values
            model = self._pca_models[service]
            n_components = self._n_components[service]
            if model is None:
                service_transformed = data[:, :n_components]
            else:
                service_transformed = model.transform(X[service])[:, :n_components]
            X_transformed.update({(service, i): service_transformed[:, i] for i in range(n_components)})
        X_transformed = pd.DataFrame(X_transformed, index=X.index)
        X_transformed.columns = pd.MultiIndex.from_tuples(X_transformed.columns, names=["Service", "PCA_component"])
        return X_transformed


class DimensionalityReductionAcrossServices(PreprocessingStep):
    """Join highly correlated services by applying PCA to these groups of services."""

    def __init__(
        self,
        service_correlation_threshold=0.99,
        min_correlated_metric_fraction=0.1,
        pca_explained_variance_threshold=0.85,
    ) -> None:
        super().__init__(allow_na=False)
        self.service_correlation_threshold = service_correlation_threshold
        self.min_correlated_metric_fraction = min_correlated_metric_fraction
        self.pca_explained_variance_threshold = pca_explained_variance_threshold
        self._service_mapping: Dict[str, str] = {}
        self._within_step: Optional[DimensionalityReductionWithinServices] = None

    def _fit(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker) -> None:
        high_correlation = X_normal.corr().abs() > self.service_correlation_threshold
        services = X_normal.columns.get_level_values(0).unique()
        groups = {service: {service} for service in services}
        for i, j in it.combinations(services, 2):
            if (
                high_correlation.loc[
                    high_correlation.index.get_level_values(0) == i,
                    high_correlation.columns.get_level_values(0) == j,
                ]
                .mean()
                .mean()
                > self.min_correlated_metric_fraction
            ):
                group_i, group_j = groups[i], groups[j]
                merged_group = group_i | group_j
                for service in merged_group:
                    groups[service] = merged_group
        self._service_mapping = {service: sorted(list(group))[0] for service, group in groups.items()}
        if tracker is not None:
            tracker.track_joins({k: v for k, v in self._service_mapping.items() if k != v})
        self._within_step = DimensionalityReductionWithinServices(self.pca_explained_variance_threshold)
        X_normal_grouped = X_normal.copy()
        X_normal_grouped.columns = pd.MultiIndex.from_tuples(
            [(self._service_mapping[col[0]], *col[1:]) for col in X_normal.columns]
        )
        self._within_step.fit(X_normal_grouped, tracker)
        del high_correlation, services, groups, X_normal_grouped

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._within_step is None:
            raise ValueError("Preprocessing step not fitted yet.")
        X.columns = pd.MultiIndex.from_tuples(
            [(self._service_mapping.get(col[0], col[0]), *col[1:]) for col in X.columns]
        )
        result = self._within_step.transform(X)
        return result


class PreprocessingPipeline:
    """
    Pipeline for applying a sequence of preprocessing steps.
    """

    def __init__(self, steps: List[PreprocessingStep]) -> None:
        self.steps = steps
        self._fitted = False

    def fit(
        self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker = ServiceJoinTracker()
    ) -> "PreprocessingPipeline":
        """Fit the pipeline steps to the data."""
        for step in self.steps:
            step.fit(X_normal, tracker)
            X_normal = step.transform(X_normal, tracker)
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform the data using the fitted pipeline steps."""
        for step in self.steps:
            X = step.transform(X)
        return X

    def fit_transform(self, X_normal: pd.DataFrame, tracker: ServiceJoinTracker = ServiceJoinTracker()) -> pd.DataFrame:
        """Fit the pipeline steps to the data and transform it."""
        self.fit(X_normal, tracker)
        return self.transform(X_normal)
