# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
import pandas as pd


class Scorer(ABC):
    @abstractmethod
    def score(self, X_normal: pd.DataFrame, X_incident: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with shape (n_anomal, n_features) containing scores."""
        pass
