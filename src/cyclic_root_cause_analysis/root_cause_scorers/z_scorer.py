# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from cyclic_root_cause_analysis.anomaly import MeanDeviationScorer2D
import pandas as pd
import numpy as np

from .base import Scorer


class ZScorer(Scorer):
    def score(self, X_normal: pd.DataFrame, X_incident: pd.DataFrame) -> pd.DataFrame:
        scorer = MeanDeviationScorer2D()
        scorer.fit(X_normal.to_numpy())
        scores = scorer.score(X_incident.to_numpy())

        return pd.DataFrame(scores, index=X_incident.index, columns=X_incident.columns)

    def get_hyperparameters(self):
        return {"method": "Z-Score"}
