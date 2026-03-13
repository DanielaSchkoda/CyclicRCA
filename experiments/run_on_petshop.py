# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import time

import numpy as np
import pandas as pd

from sklearn.covariance import EmpiricalCovariance

from cyclic_root_cause_analysis.root_cause_scorers import (
    ZScorer,
    BaroScorer,
    CholeskyScorer,
    CyclicRCAScorer,
)
from external.petshop.code.rca_task import load_scenario
from sklearn.covariance import ShrunkCovariance

from cyclic_root_cause_analysis.precision_estimators import GraphicalLassoWithFallback
from cyclic_root_cause_analysis.preprocessing import *

join_tracker = ServiceJoinTracker()
preprocessing_pipeline = PreprocessingPipeline(
    [
        DropConstantColumns(atol=1e-5),
        DropDuplicateColumns(),
        DropNaNs(),
        DropDuplicateColumns(),
        Standardize(),
        DimensionalityReductionAcrossServices(pca_explained_variance_threshold=0.9),
    ]
)
methods = [
    CyclicRCAScorer(precision_learner=GraphicalLassoWithFallback()),
    CyclicRCAScorer(precision_learner=EmpiricalCovariance()),
    CyclicRCAScorer(precision_learner=ShrunkCovariance()),
    BaroScorer(),
    CholeskyScorer(),
    ZScorer(),
]

DATASET_DIR = "src/external/petshop/dataset"
SCENARIOS = ["low_traffic", "high_traffic", "temporal_traffic1", "temporal_traffic2"]


def filter_for_target_metric_and_statistic(X_obs, X_int, target_metric, target_statistic="Average"):
    X_obs_filtered = X_obs.loc[
        :,
        (X_obs.columns.get_level_values(1) == target_metric) & (X_obs.columns.get_level_values(2) == target_statistic),
    ].copy(deep=True)
    X_obs_filtered.columns = X_obs_filtered.columns.droplevel([2])

    X_int = X_int.loc[
        :,
        (X_int.columns.get_level_values(1) == target_metric) & (X_int.columns.get_level_values(2) == target_statistic),
    ]
    X_int.columns = X_int.columns.droplevel([2])

    X_obs_filtered, X_int = align_dataframe_columns(X_obs_filtered, X_int)
    return X_obs_filtered, X_int


def align_dataframe_columns(df1: pd.DataFrame, df2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align two DataFrames by keeping only common columns in the same order."""
    common_cols = df1.columns.intersection(df2.columns)
    return df1[common_cols], df2[common_cols]


def run_rca_on_incident(X_obs, X_int, actual_root_cause, scenario, incident_id):
    results = []

    # Due to many nans run on each timestamp separately, then concatenate in the end. Otherwise, too many features get dropped.
    for timestamp in X_int.index:
        nan_in_int = X_int.loc[[timestamp]].isna().any(axis=0)
        if nan_in_int[actual_root_cause].all():
            continue

        X_obs_t = X_obs.loc[:, ~nan_in_int].copy(deep=True)
        X_int_t = X_int.loc[[timestamp]].loc[:, ~nan_in_int].copy(deep=True)

        join_tracker = ServiceJoinTracker()
        X_obs_t = preprocessing_pipeline.fit_transform(X_obs_t, tracker=join_tracker)
        try:
            X_int_t = preprocessing_pipeline.transform(X_int_t)
        except ValueError:
            print(f"Preprocessing failed for incident {incident_id} at timestamp {timestamp}.")
            continue
        mapped_root_cause = join_tracker.mappings.get(actual_root_cause, actual_root_cause)

        if X_obs_t.shape[0] == 0 or X_obs_t.shape[1] < 10:
            continue

        if mapped_root_cause == "dropped" and actual_root_cause not in X_obs_t.columns.get_level_values(0):
            continue

        for method in methods:
            start_time = time.time()
            scores = method.score(X_obs_t, X_int_t)
            runtime = time.time() - start_time
            scores = scores.T.groupby(level=0).max().T

            scores = scores.iloc[0]
            scores = scores.reset_index()
            scores.columns = ["Service", "rca_score"]
            scores["nr_nodes"] = len(scores)
            scores["actual_root_cause"] = mapped_root_cause
            scores["scenario"] = scenario
            scores["incident"] = f"{scenario}_{incident_id}"
            scores["timestamp"] = timestamp
            scores["runtime"] = runtime

            hyperparameters = method.get_hyperparameters()
            scores = scores.assign(**hyperparameters)

            results.append(scores)

    if len(results) == 0:
        return pd.DataFrame()

    results = pd.concat(results, ignore_index=True)
    return results


for scenario in SCENARIOS:
    results = []
    full_path = os.path.join(DATASET_DIR, scenario)
    _, X_obs, issues = load_scenario(full_path)

    for incident_id, (X_int, target) in enumerate(issues["train"] + issues["test"]):
        actual_root_cause = target["root_cause"]["node"]
        target_metric = target["target"]["metric"]
        X_int.index = pd.to_datetime(X_int.index, unit="s")
        X_obs_filtered, X_int = filter_for_target_metric_and_statistic(X_obs, X_int, target_metric)

        results.append(run_rca_on_incident(X_obs_filtered, X_int, actual_root_cause, scenario, incident_id))

    results_df = pd.concat(results, ignore_index=True)

    # Aggregate all timepoints of each incident and rank the scores
    results_df = (
        results_df.groupby(["method", "scenario", "incident", "Service", "actual_root_cause"])
        .aggregate({"rca_score": "max", "timestamp": "first", "nr_nodes": "max"})
        .reset_index()
    )
    results_df_grouped = results_df.groupby(
        ["method", "scenario", "incident", "nr_nodes", "actual_root_cause", "timestamp"]
    )
    results_df["Rank true RC"] = results_df_grouped["rca_score"].rank(ascending=False, method="min")
    results_df = results_df.reset_index(drop=True)
    results_df = results_df[results_df.apply(lambda x: x["Service"] == str(x["actual_root_cause"]), axis=1)]
    results_df["dataset"] = "petshop"

    results_df.to_csv(
        f"results/petshop_{scenario}.csv",
        index=False,
    )
