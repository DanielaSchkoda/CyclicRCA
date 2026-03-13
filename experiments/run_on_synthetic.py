# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0


import sys
import time
import itertools as it
from collections.abc import Iterable

from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance
from tqdm import tqdm

from cyclic_root_cause_analysis.preprocessing import PreprocessingPipeline, Standardize
from cyclic_root_cause_analysis.simulate_data import simulate_from_linear_SEM
from cyclic_root_cause_analysis.root_cause_scorers import CyclicRCAScorer, ZScorer, BaroScorer, CholeskyScorer

from cyclic_root_cause_analysis.precision_estimators import GraphicalLassoWithFallback

NR_SIMS = 25
RESULTS_DIR = "results"


STANDARD_DATA_SAMPLING_CONFIG = {
    "nr_latents": [0, 5],
    "acyclic": [True, False],
    "intervention_strength": [5, 10, 20],
    "expected_degree": [3],
    "nr_intervention_targets": [1, 2, 3, 4],
    "max_std": [2],
    "max_edge_weight": [2],
    "edge_weights_away_from_zero": [False],
    "noise_distribution": ["uniform", "exponential", "lognormal", "gaussian"],
    "sample_size_factor": [10],
    "anomalous_sample_size": [1],
}

EXPERIMENTS = {
    "50_nodes": {"nr_nodes": [50]},
    "100_nodes": {"nr_nodes": [100]},
    "vary_edge_degree": {"nr_nodes": [50], "expected_degree": [2, 4]},
    "vary_anomalous_sample_size": {
        "nr_nodes": [50],
        "anomalous_sample_size": [10, 100, 500],
    },
}


def run_simulation_studies():
    for experiment_name, experiment_settings in EXPERIMENTS.items():
        data_sampling_args = {**STANDARD_DATA_SAMPLING_CONFIG, **experiment_settings}
        sampling_param_grid = [
            dict(zip(data_sampling_args.keys(), v)) for v in it.product(*data_sampling_args.values())
        ]
        results = apply_algorithms_parallel(sampling_param_grid)
        results = results.explode("Rank true RC").reset_index(drop=True)
        results["experiment"] = experiment_name
        results.to_csv(
            f"{RESULTS_DIR}/rca_simulated_data_{experiment_name}.csv",
            index=False,
        )


def apply_algorithms_parallel(sampling_param_grid):
    results = []
    with ProcessPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(single_simulation, data_sampling_args)
            for data_sampling_args in sampling_param_grid
            for _ in range(NR_SIMS)
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Running simulations"):
            results.extend(future.result())
    return pd.DataFrame(results)


def single_simulation(data_sampling_args):
    methods = [
        ZScorer(),
        CyclicRCAScorer(
            precision_learner=EmpiricalCovariance(),
        ),
        CyclicRCAScorer(
            precision_learner=GraphicalLassoWithFallback(),
        ),
        BaroScorer(),
        CholeskyScorer(mode="lowdim" if data_sampling_args["nr_nodes"] < 100 else "highdim"),
    ]
    X_obs, X_int, true_rcs = simulate_from_linear_SEM(**data_sampling_args)

    preprocessing = PreprocessingPipeline([Standardize()])
    X_obs = preprocessing.fit_transform(X_obs)
    X_int = preprocessing.transform(X_int)

    sim_results = []

    for rca_method in methods:
        try:
            start_time = time.time()
            scores = rca_method.score(X_obs, X_int)
            # Aggregate for the case of multiple anomalous samples
            scores = scores.max(axis=0)
            ranks = scores.rank(ascending=False)
            ranks_true_rcs = ranks[true_rcs].values.tolist()
            compute_time = time.time() - start_time

            hyperparameters = rca_method.get_hyperparameters()

            sim_results.append(
                {
                    "compute_time": compute_time,
                    "Rank true RC": ranks_true_rcs,
                    **hyperparameters,
                    **data_sampling_args,
                }
            )
        except Exception as e:
            print(e)
            hyperparameters = rca_method.get_hyperparameters()
            sim_results.append(
                {
                    "Rank true RC": [np.nan],
                    **hyperparameters,
                    **data_sampling_args,
                }
            )

    return sim_results


if __name__ == "__main__":
    run_simulation_studies()
