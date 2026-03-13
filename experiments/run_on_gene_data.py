# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd

from cyclic_root_cause_analysis.simulate_data import simulate_from_linear_SEM
from cyclic_root_cause_analysis import (
    CyclicRCAScorer,
    ZScorer,
    BaroScorer,
    CholeskyScorer,
)
from sklearn.covariance import EmpiricalCovariance, GraphicalLasso, ShrunkCovariance


datadir = "data/gene_data/"

gc_int, gc_obs, truth = (
    pd.read_csv(f"{datadir}/gc_int.csv", index_col=0),
    pd.read_csv(f"{datadir}/gc_obs.csv", index_col=0),
    pd.read_csv(f"{datadir}/truth.csv"),
)

mean = gc_obs.mean()
std = gc_obs.std()
gc_obs = (gc_obs - mean) / std
gc_int = (gc_int - mean) / std

methods = [
    ZScorer(),
    CyclicRCAScorer(
        precision_learner=ShrunkCovariance(),
    ),
    BaroScorer(),
    CholeskyScorer(),
]

results = []
for method in methods:
    print(f"Running method: {method.__class__.__name__}")
    scores = method.score(gc_obs, gc_int)
    scores = scores.assign(method.get_hyperparameters())
    scores = scores.reset_index()
    scores = scores.rename(columns={"index": "Patient ID"})
    results.append(scores)

results_df = pd.concat(results, ignore_index=True)

score_cols = results_df.select_dtypes(include="number").columns
results_df[score_cols] = results_df[score_cols].rank(axis=1, ascending=False)

merged = results_df.merge(truth, left_on="Patient ID", right_on="Patient ID", how="left")
merged["Rank true RC"] = merged.apply(lambda row: row[row["gene_id"]], axis=1)
merged[["Rank true RC", "Patient ID", "method"]].to_csv("results/gene_experiment_results.csv", index=False)
