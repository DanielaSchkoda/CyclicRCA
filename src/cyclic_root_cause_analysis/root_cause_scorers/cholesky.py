# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Code adapted from https://github.com/Jinzhou-Li/RootCauseDiscovery

from sklearn.covariance import ShrunkCovariance
from sklearn.linear_model import LassoCV, lasso_path
import numpy as np
import pandas as pd
import random
import warnings
from numpy import linalg as LA
from joblib import Parallel, delayed

from cyclic_root_cause_analysis.root_cause_scorers.base import Scorer


class CholeskyScorer(Scorer):
    """
    RCA scorer using Cholesky decomposition for acyclic causal graphs.
    """

    def __init__(self, mode="lowdim", n_jobs=1, verbose=False, **kwargs):
        """
        Initialize the CholeskyScorer.

        Args:
            mode: Analysis mode ('lowdim' or 'highdim')
            n_jobs: Number of parallel jobs for high-dimensional analysis
            verbose: Whether to print progress information
            **kwargs: Additional parameters for specific modes
        """
        self.mode = mode
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.kwargs = kwargs

    def score(self, X_normal, X_incident):
        """
        Compute RCA scores using Cholesky decomposition.

        Args:
            X_normal: Observational data matrix
            X_incident: Interventional data matrix or vector

        Returns:
            np.ndarray: RCA scores for each feature
        """
        if self.mode == "lowdim":
            scores = [
                self._compute_scores_lowdim(X_normal.to_numpy(), incident_sample)
                for incident_sample in X_incident.to_numpy()
            ]
        elif self.mode == "highdim":
            scores = [
                self._compute_scores_highdim(X_normal.to_numpy(), incident_sample)
                for incident_sample in X_incident.to_numpy()
            ]
        else:
            raise ValueError(f"Unknown mode '{self.mode}'. Choose 'lowdim' or 'highdim'.")
        return pd.DataFrame(scores, columns=X_incident.columns, index=X_incident.index)

    def _compute_scores_lowdim(self, X_normal, X_incident):
        """
        Compute root cause scores using the low-dimensional method.

        Args:
            X_normal: Observational data matrix
            X_incident: Interventional data vector

        Returns:
            np.ndarray: Root cause scores for each feature
        """
        nshuffles = self.kwargs.get("nshuffles", 1)
        thresholds = self.kwargs.get("thresholds", None)

        p = X_normal.shape[1]
        assert p == len(X_incident), "Number of variables mismatch"
        z = self._zscore(X_normal, X_incident)

        if thresholds is None:
            thresholds = self._get_aberrant_thresholds(z, thre_min=0.1, thre_max=5, thre_seq=0.2)

        root_cause_score = np.zeros(p)
        for threshold in thresholds:
            permutations = self._compute_permutations(z, threshold=threshold, nshuffles=nshuffles)
            if self.verbose:
                print("Trying", len(permutations), "permutations for threshold", threshold)

            for perm in permutations:
                Xtilde = self._root_cause_discovery(X_normal, X_incident, perm)
                sorted_X = sorted(Xtilde)
                OneNonZero_quantification = (sorted_X[-1] - sorted_X[-2]) / sorted_X[-2]
                max_index = np.argmax(Xtilde)
                if root_cause_score[max_index] < OneNonZero_quantification:
                    root_cause_score[max_index] = OneNonZero_quantification

        idx2 = np.where(root_cause_score == 0)[0]
        if len(idx2) != 0:
            idx1 = np.where(root_cause_score != 0)[0]
            max_RC_score_idx2 = np.min(root_cause_score[idx1]) / 2
            root_cause_score[idx2] = z[idx2] / (np.max(z[idx2]) / max_RC_score_idx2)
        return root_cause_score

    def _get_aberrant_thresholds(self, z_vec, thre_min=0.1, thre_max=5, thre_seq=0.2):
        """
        Generate thresholds to determine aberrant set.

        Args:
            z_vec: Vector of Z-scores
            thre_min: Minimum threshold value
            thre_max: Maximum threshold value
            thre_seq: Threshold step size

        Returns:
            np.ndarray: Array of thresholds
        """
        if thre_min > np.max(z_vec):
            thre_min = np.max(z_vec) / 2
        thresholds_raw = np.arange(thre_min, thre_max, thre_seq)
        thre_new = list()
        count_temp = -1
        for threshold in thresholds_raw:
            if np.sum(z_vec >= threshold) > 0:
                if np.sum(z_vec <= threshold) != count_temp:
                    count_temp = np.sum(z_vec <= threshold)
                    thre_new.append(threshold)
        thre_new = np.array(thre_new)
        return thre_new

    def _zscore(self, X_normal, X_incident):
        """
        Compute Z-scores for interventional data.

        Args:
            X_normal: Observational data matrix
            X_incident: Interventional data matrix or vector

        Returns:
            np.ndarray: Z-scores for interventional data
        """
        if X_incident.ndim == 1:
            return self._zscore_vec(X_normal, X_incident)
        n, p = X_incident.shape
        assert p == p, "Both inputs should have same number of variables"
        mu = np.mean(X_normal, axis=0)
        sigma = np.std(X_normal, axis=0, ddof=1)
        zscore_intv = np.zeros((n, p))
        for i in range(n):
            zs = [(abs((X_incident[i, j] - mu[j]) / sigma[j])) ** 2 for j in range(p)]
            zscore_intv[i, :] = zs
        return zscore_intv

    def _zscore_vec(self, X_normal, X_incident):
        """
        Compute Z-scores for a single interventional vector.

        Args:
            X_normal: Observational data matrix
            X_incident: Interventional data vector

        Returns:
            np.ndarray: Z-scores for interventional vector
        """
        ngenes = len(X_incident)
        assert X_normal.shape[1] == ngenes, "Number of genes mismatch"
        mu = np.mean(X_normal, axis=0)
        sigma = np.std(X_normal, axis=0, ddof=1)
        zs = np.array([(abs((X_incident[i] - mu[i]) / sigma[i])) ** 2 for i in range(ngenes)])
        return zs

    def _compute_permutations(self, z, threshold=1.5, nshuffles=5):
        """
        Generate feasible permutations according to theoretical results.

        Args:
            z: Z-scores vector
            threshold: Threshold for determining aberrant variables
            nshuffles: Number of random shuffles to perform

        Returns:
            list: List of permutation vectors
        """
        idx_abberent = [i for i, x in enumerate(z) if x > threshold]
        idx_abberent_copy = idx_abberent.copy()
        idx_normal = list(set(range(len(z))) - set(idx_abberent))
        perms = []
        for i in range(len(idx_abberent)):
            for _ in range(nshuffles):
                random.shuffle(idx_normal)
                random.shuffle(idx_abberent)
                target = idx_abberent_copy[i]
                index = idx_abberent.index(target)
                idx_abberent[0], idx_abberent[index] = (
                    idx_abberent[index],
                    idx_abberent[0],
                )
                perms.append(idx_normal + idx_abberent)
        return perms

    def _root_cause_discovery(self, X_normal, X_incident, perm):
        """
        Basic root cause discovery function using Cholesky decomposition.

        Args:
            X_normal: Observational data matrix
            X_incident: Interventional data vector
            perm: Permutation vector

        Returns:
            np.ndarray: Absolute values of transformed interventional data
        """
        if not isinstance(perm, np.ndarray):
            perm = np.array(perm)
        n, p = X_normal.shape
        assert p == len(X_incident), "dimensions mismatch!"
        assert sorted(perm) == list(range(0, p)), "perm is not a permutation vector"

        X_normal_perm = X_normal[:, perm]
        X_incident_perm = X_incident[perm]
        mu = np.mean(X_normal_perm, axis=0)

        if n > p:
            sigma = np.cov(X_normal_perm.transpose())
        else:
            cov = ShrunkCovariance().fit(X_normal_perm)
            sigma = cov.covariance_

        min_eigenvalue = min(LA.eigvals(sigma))
        if min_eigenvalue < 1e-6:
            sigma = sigma + (abs(min_eigenvalue) + 1e-6) * np.eye(p)

        L = LA.cholesky(sigma)
        X_tilde = np.linalg.solve(L, X_incident_perm - mu)
        X_tilde = X_tilde[perm.argsort()]
        return abs(X_tilde)

    def _compute_scores_highdim(self, X_normal, X_incident):
        """
        Compute root cause scores using the high-dimensional method.

        Args:
            X_normal: Observational data matrix
            X_incident: Interventional data matrix

        Returns:
            np.ndarray: Root cause scores for each feature
        """
        nshuffles = self.kwargs.get("nshuffles", 1)
        y_idx_z_threshold = self.kwargs.get("y_idx_z_threshold", 1.5)
        Precision_mat = self.kwargs.get("Precision_mat", None)

        n, p = X_normal.shape
        z = self._zscore(X_normal, X_incident)
        y_indices = np.where(z > y_idx_z_threshold)[0]

        results = Parallel(n_jobs=self.n_jobs)(
            delayed(self._process_y_idx_rcd)(y_idx, X_normal, X_incident, nshuffles, self.verbose, Precision_mat)
            for y_idx in y_indices
        )

        root_cause_score = np.zeros(p)
        select_len = np.zeros(p)
        markov_boundaries = [None] * p

        for y_idx, score, length, markov_boundary in results:
            root_cause_score[y_idx] = score
            select_len[y_idx] = length
            markov_boundaries[y_idx] = markov_boundary[:-1]

        idx2 = np.where(root_cause_score == 0)[0]
        idx1 = np.where(root_cause_score != 0)[0]
        if len(idx2) != 0:
            if len(idx1) != 0:
                max_RC_score_idx2 = np.min(root_cause_score[idx1]) / 2
                root_cause_score[idx2] = z[idx2] / (np.max(z[idx2]) / max_RC_score_idx2)
            else:
                root_cause_score = z

        return root_cause_score

    def _reduce_dimension(self, y_idx, X_normal, X_incident, verbose=True):
        # response and design matrix for Lasso
        y = X_normal[:, y_idx]
        X = np.delete(X_normal, y_idx, axis=1)
        n = len(y)

        # fit CV-lasso
        with warnings.catch_warnings():  # ignore the convergence warnings from 'enet_path'
            warnings.simplefilter("ignore")
            lasso_cv = LassoCV().fit(X, y)
            beta_final = lasso_cv.coef_
            if np.sum(beta_final != 0) <= 1:  # in this case return n/2 variables
                _, coef_path, _ = lasso_path(X, y)
                num_nonzeros = np.sum((coef_path != 0), axis=0)
                alpha_idx = np.argmin(np.abs(num_nonzeros - n / 2))
                beta_final = coef_path[:, alpha_idx]

        nz = np.count_nonzero(beta_final)
        if verbose:
            print("Treat", y_idx, "as response, found ", nz, " non-zero entries")
        # for non-zero idx, find the original indices in X_normal, and don't forget to include y_idx
        selected_idx = np.nonzero(beta_final)[0]
        selected_idx = np.array([idx + 1 if idx >= y_idx else idx for idx in selected_idx])
        selected_idx = np.append(selected_idx, y_idx)
        selected_idx = selected_idx.astype(int)
        # return the subset of variables of X_normal that were selected
        X_normal_new = X_normal[:, selected_idx]

        if len(X_incident.shape) == 2:
            X_incident_sample_new = X_incident[:, selected_idx]
        elif len(X_incident.shape) == 1:
            X_incident_sample_new = X_incident[selected_idx]
        # return
        return X_normal_new, X_incident_sample_new, selected_idx

    # Function to parallel
    def _process_y_idx_rcd(self, y_idx, X_normal, X_incident, nshuffles=1, verbose=True, Precision_mat=None):
        if Precision_mat is None:
            X_normal_new, X_incident_sample_new, selected_idx = self._reduce_dimension(
                y_idx, X_normal, X_incident, verbose
            )
            select_len_y = len(selected_idx)
        else:
            MB = np.where(Precision_mat[:, y_idx] != 0)[0]
            MB = np.delete(MB, np.where(MB == y_idx)[0][0]) if y_idx in MB else MB
            MB = np.append(MB, y_idx)  # put y_idx in the end
            if len(MB) == 1:
                return y_idx, 0, 1, [y_idx]
            X_normal_new = X_normal[:, MB]
            X_incident_sample_new = X_incident[MB]
            select_len_y = len(MB)

        z_new = self._zscore(X_normal_new, X_incident_sample_new)

        thresholds = self._get_aberrant_thresholds(z_new, thre_min=0.1, thre_max=5, thre_seq=0.2)
        for threshold in thresholds:
            permutations = self._compute_permutations(z_new, threshold=threshold, nshuffles=nshuffles)
            if verbose:
                print("Trying", len(permutations), "permutations for threshold", threshold)

            # try all permutations to calculate 'Xtilde' and update 'best_OneNonZero_quantification'
            root_cause_score_y = 0
            for perm in permutations:
                Xtilde = self._root_cause_discovery(X_normal_new, X_incident_sample_new, perm)
                sorted_X = sorted(Xtilde)
                OneNonZero_quantification = (sorted_X[-1] - sorted_X[-2]) / sorted_X[-2]

                max_index = np.argmax(Xtilde)
                if max_index == (len(Xtilde) - 1):  # recall that the last variable is the one treated as response
                    if root_cause_score_y < OneNonZero_quantification:
                        root_cause_score_y = OneNonZero_quantification

        return (
            y_idx,
            root_cause_score_y,
            select_len_y,
            selected_idx if Precision_mat is None else MB,
        )

    def get_hyperparameters(self):
        return {"method": "Cholesky", "lowdim": self.mode == "lowdim"}
