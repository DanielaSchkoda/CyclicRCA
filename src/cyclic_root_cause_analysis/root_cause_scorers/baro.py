# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Code adapted from https://github.com/phamquiluan/RCAEval

from sklearn.preprocessing import RobustScaler
import pandas as pd
import numpy as np

from .base import Scorer


class BaroScorer(Scorer):
    def score(self, X_normal: pd.DataFrame, X_incident: pd.DataFrame) -> pd.DataFrame:
        scaler = RobustScaler().fit(X_normal.to_numpy())
        scores = scaler.transform(X_incident.to_numpy())
        scores = np.abs(scores)

        return pd.DataFrame(scores, index=X_incident.index, columns=X_incident.columns)

    def get_hyperparameters(self):
        return {"method": "BARO"}
