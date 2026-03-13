# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import glob
import json
import os
import shutil
import warnings
from datetime import datetime, timedelta
from os.path import abspath, basename, dirname, exists, join

from sklearn.covariance import EmpiricalCovariance, GraphicalLasso, ShrunkCovariance

from cyclic_root_cause_analysis.anomaly import MeanDeviationScorer2D
from cyclic_root_cause_analysis.precision_estimators import GraphicalLassoWithFallback
from cyclic_root_cause_analysis.root_cause_scorers.baro import BaroScorer
from cyclic_root_cause_analysis.root_cause_scorers.z_scorer import ZScorer


import numpy as np
import pandas as pd
from tqdm import tqdm


from cyclic_root_cause_analysis.root_cause_scorers import CyclicRCAScorer, Scorer, CholeskyScorer
from cyclic_root_cause_analysis.preprocessing import (
    DropConstantColumns,
    DropDuplicateColumns,
    PreprocessingPipeline,
    Standardize,
)


import pandas as pd
from os.path import dirname, basename, join

tdelta = 0
print(os.getcwd())


def process_folder(data_path, tdelta=0):
    folder = dirname(data_path)

    # read inject_time
    with open(join(folder, "inject_time.txt")) as f:
        inject_time = int(f.readlines()[0].strip()) + tdelta

    if "rca_" in folder:
        case = basename(dirname(folder))
        fault = "SIM"
        with open(join(folder, "root_cause.txt")) as f:
            root_cause = f.read().splitlines()[0]
    else:
        root_cause, fault = basename(dirname(folder)).split("_")
        case = basename(dirname(folder))

    # == Load and Preprocess data ==
    data = pd.read_csv(data_path)
    if "time" in data:
        data = data.set_index("time")
        # There might be multiple time columns, drop all of them
        data = data.drop(columns=[col for col in data.columns if col.lower().startswith("time")], errors="ignore")

    if "Time" in data or "time.1" in data or "time" in data:
        raise ValueError(f"Unexpected time column in {data_path=}")

    if "rca_" in data_path:
        data.columns = [c + "_SIM" for c in data.columns]
    elif "sock-shop" in data_path:
        data = data.loc[:, ~data.columns.str.endswith("_lat_50")]
        data = data.loc[:, ~data.columns.str.endswith("_lat_99")]
    elif "train-ticket" in data_path:
        data = data.loc[:, data.columns.str.startswith("ts-")]

    # handle inf
    data = data.replace([np.inf, -np.inf], np.nan)

    # handle na
    data = data.ffill()
    data = data.fillna(0)

    normal_df = data[data.index < inject_time]
    anomal_df = data[data.index >= inject_time]

    results = []
    methods = [
        CyclicRCAScorer(precision_learner=ShrunkCovariance()),
        BaroScorer(),
        CholeskyScorer(),
        ZScorer(),
    ]
    if not "train-ticket" in folder:
        methods.append(CyclicRCAScorer(precision_learner=EmpiricalCovariance()))
        methods.append(CyclicRCAScorer(precision_learner=GraphicalLassoWithFallback()))
    elif not "sock-shop-2" in folder:
        methods.append(CholeskyScorer())

    preprocessing = PreprocessingPipeline([DropConstantColumns(1e-10), DropDuplicateColumns(), Standardize()])
    normal_df = preprocessing.fit_transform(normal_df)
    anomal_df = preprocessing.transform(anomal_df)

    for method in methods:
        try:
            scores = method.score(normal_df.copy(), anomal_df.copy())

            new_columns = [tuple(col.replace("-db", "").split("_", 1)) for col in scores.columns]
            scores.columns = pd.MultiIndex.from_tuples(new_columns)

            scores = scores.max(axis=0).to_frame().T
            ranks_services = scores.groupby(level=0, axis=1).max().rank(axis=1, ascending=False)
            rank_root_cause = ranks_services[root_cause].iloc[0]

            results.append(
                {
                    "Rank true RC": rank_root_cause,
                    "nr_features": normal_df.shape[1],
                    "dataset": data_path,
                    "service": root_cause,
                    "fault": fault,
                    "case": case,
                    "tdelta": tdelta,
                    **method.get_hyperparameters(),
                }
            )
        except Exception as e:
            print(f"Error processing {folder} with {method}: {e}")

    return results


datasets = [f.name for f in os.scandir("data") if f.is_dir()]
for dataset in datasets:
    print("Dataset:", dataset)
    data_paths = list(glob.glob(f"data/{dataset}/**/data.csv", recursive=True))
    all_results = []

    for tdelta in [0, 60]:
        for data_path in tqdm(data_paths):
            results = process_folder(data_path, tdelta=tdelta)
            all_results.extend(results)

    df_results = pd.DataFrame(all_results)
    df_results.to_csv(f"results/rcaeval_{dataset}.csv", index=False)
