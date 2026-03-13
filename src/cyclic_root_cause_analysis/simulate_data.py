# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import random
import time


def simulate_from_linear_SEM(
    nr_nodes,
    sample_size_factor=10,
    anomalous_sample_size=1,
    max_std=1,
    noise_distribution="gaussian",
    edge_weights_away_from_zero=False,
    max_edge_weight=1,
    nr_latents=0,
    expected_degree=3,
    acyclic=False,
    nr_intervention_targets=1,
    intervention_strength=None,
):
    """
    Simulates data Markkov to a graph G for a given number of nodes and sample size with specified edge densities.
    Parameters:
    nr_nodes (int): Number of nodes in the graph.
    sample_size (int): Number of samples to generate.
    expected_degree (float, optional): Expected degree at each node.

    Returns:
        pd.DataFrame: Observational data.
        pd.Series: Interventional data point.
        list: Intervention targets.
    """
    random.seed(time.time())

    nr_overall_nodes = nr_nodes + nr_latents
    potential_neighbors = (nr_overall_nodes - 1) * (1 if acyclic else 2)
    edge_density = expected_degree / potential_neighbors
    edges_present = np.random.choice(
        [0, 1], size=(nr_overall_nodes, nr_overall_nodes), p=[1 - edge_density, edge_density]
    )

    if acyclic:
        edges_present = np.tril(edges_present, -1)
        # random permutation
        perm = np.random.permutation(nr_overall_nodes)
        edges_present = edges_present[perm, :][:, perm]

    np.fill_diagonal(edges_present, 0)

    mixing_matrix = None
    while mixing_matrix is None:
        if edge_weights_away_from_zero:
            edge_strengths = np.random.choice([-1, 1], size=(nr_overall_nodes, nr_overall_nodes)) * np.random.uniform(
                0.1, max_edge_weight, (nr_overall_nodes, nr_overall_nodes)
            )
        else:
            edge_strengths = np.random.uniform(-max_edge_weight, max_edge_weight, (nr_overall_nodes, nr_overall_nodes))
        A = edges_present * edge_strengths
        try:
            mixing_matrix = np.linalg.inv(np.eye(nr_overall_nodes) - A)
        except np.linalg.LinAlgError:
            continue

    sample_size = sample_size_factor * nr_nodes
    noise = _sample_noise(
        (sample_size + anomalous_sample_size, nr_overall_nodes),
        noise_distribution=noise_distribution,
        max_std=max_std,
    )

    X_obs = noise[:sample_size] @ mixing_matrix.T
    if not intervention_strength:
        intervention_strength = random.uniform(5, 50)
    b = np.zeros(nr_overall_nodes)
    intervention_targets = random.sample(range(nr_nodes), nr_intervention_targets)
    b[intervention_targets] = intervention_strength
    X_int = (noise[sample_size:] + b) @ mixing_matrix.T
    X_obs = pd.DataFrame(X_obs[:, :nr_nodes], columns=range(nr_nodes))
    X_int = pd.DataFrame(X_int[:, :nr_nodes], columns=range(nr_nodes))
    return X_obs, X_int, intervention_targets


def _sample_noise(shape, noise_distribution, max_std) -> np.ndarray:
    if noise_distribution == "gaussian":
        sigmas = np.random.uniform(0.5, max_std, size=shape[1])
        return np.random.normal(
            loc=np.zeros(shape[1]),
            scale=sigmas,
            size=shape,
        )
    elif noise_distribution == "exponential":
        sigmas = np.random.uniform(0.5, 2, size=shape[1])
        noise = np.random.exponential(
            scale=sigmas,
            size=shape,
        )
        noise = noise - sigmas
        return noise
    elif noise_distribution == "uniform":
        sigmas = np.random.uniform(0.5, max_std, size=shape[1])
        return np.random.uniform(
            low=-sigmas * np.sqrt(3),
            high=sigmas * np.sqrt(3),
            size=shape,
        )
    elif noise_distribution == "lognormal":
        sigmas = np.random.uniform(0.5, 1, size=shape[1])
        noise = np.random.lognormal(
            mean=0,
            sigma=sigmas,
            size=shape,
        )
        # center lognormal noise to have mean 0
        noise = noise - np.exp(0 + sigmas**2 / 2)
        return noise
    else:
        raise ValueError(f"Unknown noise distribution: {noise_distribution}")
