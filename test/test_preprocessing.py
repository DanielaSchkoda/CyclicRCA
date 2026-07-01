# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import numpy as np
import numpy.testing as npt
import pandas as pd

from cyclic_root_cause_analysis.preprocessing import (
    DropDuplicateColumns,
    DropConstantColumns,
    DropNaNs,
    DropStronglyConfoundedMetrics,
    _invert_dict,
    Standardize,
    PreprocessingPipeline,
    PreprocessingStep,
    ServiceJoinTracker,
)


@pytest.fixture
def default_columns():
    return pd.MultiIndex.from_product(
        [["ServiceA", "ServiceB", "ServiceC", "ServiceD"], ["Metric1", "Metric2"]],
        names=["Service", "Metric"],
    )


@pytest.fixture
def default_data(default_columns):
    """Create sample DataFrames for testing."""
    np.random.seed(42)
    X_normal = pd.DataFrame(np.random.randn(50, len(default_columns)), columns=default_columns)
    X_incident = pd.DataFrame(np.random.randn(3, len(default_columns)), columns=default_columns)
    return X_normal, X_incident


@pytest.fixture
def nan_data():
    """Create nan DataFrame for testing."""
    np.random.seed(42)
    columns = pd.MultiIndex.from_tuples(
        [
            ("ServiceA", "Metric1"),
            ("ServiceB", "Metric1"),
            ("ServiceC", "Metric1"),
            ("ServiceC", "Metric2"),
        ],
        names=["Service", "Metric"],
    )
    X_normal = pd.DataFrame(
        np.array([[np.nan, 0, 1, 1], [np.nan, 0, 2, 2], [np.nan, np.nan, np.nan, np.nan]]),
        columns=columns,
    )
    X_incident = pd.DataFrame(np.array([[-1, 0, 1, 3], [2, np.nan, np.nan, np.nan]]), columns=columns)
    return X_normal, X_incident


class TestServiceJoinTracker:
    def test_tracks_joins_resolves_transitivites(self):
        tracker = ServiceJoinTracker()
        initial_joins = {"ServiceB": "ServiceA", "ServiceC": "ServiceE"}
        tracker.track_joins(initial_joins)

        assert tracker.mappings == initial_joins

        additional_joins = {"ServiceA": "ServiceD"}
        tracker.track_joins(additional_joins)

        # Also ServiceB should now map to D
        expected = {"ServiceB": "ServiceD", "ServiceC": "ServiceE", "ServiceA": "ServiceD"}
        assert tracker.mappings == expected

    def test_get_number_of_joined_services(self):
        """Test ServiceJoinTracker.get_number_of_joined_services method."""
        tracker = ServiceJoinTracker()

        result = tracker.get_number_of_joined_services()
        assert len(result) == 0

        tracker.track_joins(
            {
                "ServiceB": "ServiceA",
                "ServiceC": "ServiceA",
                "ServiceD": "ServiceE",
                "ServiceE": "ServiceE",
            }
        )
        result = tracker.get_number_of_joined_services()

        # For both A and E the Service itself should count once, even though "ServiceE": "ServiceE"
        # is explicitly listed in the dict, and  "ServiceA": "ServiceA" isn't.
        expected = pd.Series([3, 2], index=["ServiceA", "ServiceE"], name="nr_joined_services")
        pd.testing.assert_series_equal(result.sort_index(), expected.sort_index())


def test_invert_dict():
    """Test _invert_dict function including the continue behavior for identity mappings."""
    # Test basic inversion
    input_dict = {"A": "X", "B": "X", "C": "Y"}
    result = _invert_dict(input_dict)
    expected = {"X": ["A", "B"], "Y": ["C"]}
    assert result == expected

    # Test that identity mappings are skipped (continue behavior)
    input_with_identity = {"A": "X", "B": "B", "C": "X"}  # B maps to itself
    result = _invert_dict(input_with_identity)
    expected = {"X": ["A", "C"]}  # B -> B is skipped
    assert result == expected

    # Test empty dict
    assert _invert_dict({}) == {}

    # Test all identity mappings
    all_identity = {"A": "A", "B": "B"}
    assert _invert_dict(all_identity) == {}


class TestDropDuplicateColumns:
    def test_preserves_data_when_no_duplicates(self, default_data):
        X_normal, X_incident = default_data
        step = DropDuplicateColumns().fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        expected_columns = X_normal.columns
        pd.testing.assert_index_equal(X_normal_out.columns, expected_columns)
        pd.testing.assert_index_equal(X_incident_out.columns, expected_columns)

    def test_removes_observational_duplicates_within_services(self):
        """Test that duplicate columns are removed."""
        columns = pd.MultiIndex.from_tuples(
            [("ServiceA", "Metric1"), ("ServiceA", "Metric2"), ("ServiceB", "Metric1")],
            names=["Service", "Metric"],
        )

        # Create data where first two columns in X_normal are identical.
        # Differences in X_incident shouldn't matter.
        data = np.array([[1, 1, 4], [2, 2, 5], [3, 3, 6]])
        X_normal = pd.DataFrame(data, columns=columns)
        X_incident = pd.DataFrame([[1, 2, 3]], columns=columns)

        step = DropDuplicateColumns().fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        expected_columns = pd.MultiIndex.from_tuples(
            [("ServiceA", "Metric1"), ("ServiceB", "Metric1")],
            names=["Service", "Metric"],
        )
        pd.testing.assert_index_equal(X_normal_out.columns, expected_columns)
        pd.testing.assert_index_equal(X_incident_out.columns, expected_columns)

    def test_removes_duplicates_across_services(self):
        """Test that duplicate columns are removed."""
        columns = pd.MultiIndex.from_tuples(
            [("ServiceA", "Metric1"), ("ServiceB", "Metric1"), ("ServiceC", "Metric1")],
            names=["Service", "Metric"],
        )

        # Create data whit identical columns
        X_normal = pd.DataFrame(np.ones((100, len(columns))), columns=columns)
        X_incident = pd.DataFrame(np.ones((10, len(columns))), columns=columns)

        step = DropDuplicateColumns()
        step.fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        expected_columns = pd.MultiIndex.from_tuples([("ServiceA", "Metric1")], names=["Service", "Metric"])
        pd.testing.assert_index_equal(X_normal_out.columns, expected_columns)
        pd.testing.assert_index_equal(X_incident_out.columns, expected_columns)

    def test_remove_duplicate_does_count_NaNs_as_equal(self, nan_data):
        X_normal, X_incident = nan_data
        step = DropDuplicateColumns()
        step.fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)
        # ServiceC, Metric2 should be dropped
        expected_columns = {
            ("ServiceA", "Metric1"),
            ("ServiceB", "Metric1"),
            ("ServiceC", "Metric1"),
        }

        assert set(X_normal_out.columns) == expected_columns
        assert set(X_incident_out.columns) == expected_columns


class TestDropConstantColumns:
    def test_preserves_data_when_no_constant_columns(self, default_data):
        X_normal, X_incident = default_data
        step = DropConstantColumns().fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        expected_columns = X_normal.columns
        pd.testing.assert_index_equal(X_normal_out.columns, expected_columns)
        pd.testing.assert_index_equal(X_incident_out.columns, expected_columns)

    def test_preserves_data_when_only_interventional_part_constant(self):
        columns = pd.MultiIndex.from_tuples(
            [("ServiceA", "Metric1"), ("ServiceA", "Metric2"), ("ServiceB", "Metric1")],
            names=["Service", "Metric"],
        )

        np.random.seed(0)
        X_normal = pd.DataFrame(np.random.randn(100, len(columns)), columns=columns)
        X_incident = pd.DataFrame(np.ones((3, len(columns))), columns=columns)
        step = DropDuplicateColumns().fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        expected_columns = X_normal.columns
        pd.testing.assert_index_equal(X_normal_out.columns, expected_columns)
        pd.testing.assert_index_equal(X_incident_out.columns, expected_columns)

    def test_removes_constant_columns(self):
        X_normal = pd.DataFrame(
            {
                ("ServiceA", "Metric1"): [1, 1, 1],
                ("ServiceA", "Metric2"): [4, 5, 6],
                ("ServiceB", "Metric1"): [2, 2, 2],
            }
        )
        X_incident = pd.DataFrame(
            {
                ("ServiceA", "Metric1"): [1],
                ("ServiceA", "Metric2"): [10],
                ("ServiceB", "Metric1"): [20],
            }
        )

        step = DropConstantColumns().fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        for constant_column in [("ServiceA", "Metric1"), ("ServiceB", "Metric1")]:
            assert constant_column not in X_normal_out.columns
            assert constant_column not in X_incident_out.columns

        assert len(X_normal_out.columns) == 1

    def test_removes_almost_constant_columns(self):
        X_normal = pd.DataFrame(
            {
                ("ServiceA", "Metric1"): [1, 1, 1.01],
                ("ServiceA", "Metric2"): [4, 5, 6],
                ("ServiceB", "Metric1"): [2, 2, 2],
            }
        )
        X_incident = pd.DataFrame(
            {
                ("ServiceA", "Metric1"): [1],
                ("ServiceA", "Metric2"): [10],
                ("ServiceB", "Metric1"): [20],
            }
        )

        step = DropConstantColumns(atol=0.1).fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        for almost_constant_column in [("ServiceA", "Metric1"), ("ServiceB", "Metric1")]:
            assert almost_constant_column not in X_normal_out.columns
            assert almost_constant_column not in X_incident_out.columns

        assert len(X_normal_out.columns) == 1

    def test_NaNs_are_skipped(self, nan_data):
        """Test that columns who are constant except for some NaN values are dropped, or
        just consist of NaNs are dropped."""
        X_normal, X_incident = nan_data
        step = DropConstantColumns().fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)
        expected_columns = {
            ("ServiceC", "Metric1"),
            ("ServiceC", "Metric2"),
        }

        assert set(X_normal_out.columns) == expected_columns
        assert set(X_incident_out.columns) == expected_columns


class TestDropNaNs:
    def test_when_no_NaNs_then_preserves_all_data(self, default_columns):
        """Test that data without NaNs is preserved unchanged."""
        X_normal = pd.DataFrame(np.ones((100, len(default_columns))), columns=default_columns)
        X_incident = pd.DataFrame(np.ones((1, len(default_columns))), columns=default_columns)

        step = DropNaNs(min_nrow=0).fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        assert X_normal_out.shape == X_normal.shape
        assert X_incident_out.shape == X_incident.shape

    @pytest.mark.parametrize(
        "X_normal, expected_shape",
        [
            (
                pd.DataFrame(
                    {
                        "A": [1.0, np.nan, 3.0, 4.0],
                        "B": [2.0, np.nan, 4.0, 5.0],
                        "C": [3.0, 4.0, 5.0, 6.0],
                    }
                ),
                (3, 3),
            ),
            (
                pd.DataFrame(
                    {
                        "A": [1.0, 2.0, 3.0, 4.0],
                        "B": [np.nan, np.nan, 4.0, np.nan],
                        "C": [5.0, 6.0, 7.0, 8.0],
                    }
                ),
                (4, 2),
            ),
            (
                pd.DataFrame(
                    {
                        "A": [np.nan, 2.0, 3.0, 4.0],
                        "B": [np.nan, np.nan, 4.0, np.nan],
                    }
                ),
                (3, 1),
            ),
        ],
        ids=["dropping_row_is_optimal", "dropping_column_is_optimal", "dropping_mix_is_optimal"],
    )
    def test_chooses_optimal_row_vs_column_dropping(self, X_normal, expected_shape):
        step = DropNaNs(min_nrow=0).fit(X_normal)
        X_normal_out = step.transform(X_normal)
        assert X_normal_out.shape == expected_shape

    def test_drops_columns_when_row_limit_hit(self, default_columns):
        n_row = 100
        X_normal = pd.DataFrame(np.random.randn(n_row, len(default_columns)), columns=default_columns)
        X_normal.iloc[0:2, :7] = np.nan  # Almost entire first row NaN
        X_incident = pd.DataFrame(np.ones((1, len(default_columns))), columns=default_columns)

        step = DropNaNs(min_nrow=n_row)
        step.fit(X_normal)
        X_normal_out = step.transform(X_normal)

        assert X_normal_out.shape[0] == n_row
        assert X_normal_out.shape[1] < X_normal.shape[1]

    def test_columns_match_between_outputs(self, default_columns):
        """Test that X_normal and X_incident have matching columns after processing."""
        X_normal_data = np.ones((100, len(default_columns)))
        X_normal_data[:, 0] = np.nan
        X_normal = pd.DataFrame(X_normal_data, columns=default_columns)
        X_incident = pd.DataFrame(np.ones((1, len(default_columns))), columns=default_columns)

        step = DropNaNs().fit(X_normal)
        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        pd.testing.assert_index_equal(X_normal_out.columns, X_incident_out.columns)

    def test_no_NaNs_remain_in_output(self, default_columns):
        """Test that all NaNs are removed from X_normal."""
        X_normal = pd.DataFrame(np.random.randn(100, len(default_columns)), columns=default_columns)
        random_positions = np.random.rand(*X_normal.shape) < 0.2
        X_normal[random_positions] = np.nan

        step = DropNaNs(min_nrow=10).fit(X_normal)
        X_normal_out = step.transform(X_normal)

        assert not X_normal_out.isna().any().any()


class TestRobustStandardize:
    @pytest.mark.parametrize(
        "X_normal_generator,X_incident_generator,expected_obs_std",
        [
            (
                lambda: np.random.normal(loc=[5, -2, 10], scale=[2, 0.5, 3], size=(100, 3)),
                lambda: np.random.normal(loc=[1, 3, -1], scale=[1, 1, 1], size=(1, 3)),
                [1, 1, 1],  # X_normal should have std ~1 after standardization
            ),
            (
                lambda: np.column_stack(
                    [
                        np.random.normal(5, 2, 100),
                        np.full(100, 3),
                        np.random.normal(-1, 1.5, 100),
                    ]
                ),
                lambda: np.array([[2, 3, 0]]),
                [1, 0, 1],  # Only non-constant columns standardized
            ),
            (
                lambda: np.random.standard_normal((100, 3)),
                lambda: np.random.normal(loc=[1, 2, -3], scale=[0.5, 2, 1], size=(100, 3)),
                [1, 1, 1],
            ),
        ],
        ids=[
            "test_that_data_is_standardized",
            "test_that_constant_columns_remain",
            "test_that_when_X_normal_standard_normal_X_incident_does_not_change",
        ],
    )
    def test_robust_standardize_scenarios(
        self,
        X_normal_generator,
        X_incident_generator,
        expected_obs_std,
    ):
        """Test RobustStandardize with various data scenarios."""
        np.random.seed(42)

        columns = pd.MultiIndex.from_tuples(
            [("ServiceA", "Metric1"), ("ServiceB", "Metric1"), ("ServiceC", "Metric1")],
            names=["Service", "Metric"],
        )

        X_normal_data = X_normal_generator()
        X_incident_data = X_incident_generator()

        X_normal = pd.DataFrame(X_normal_data, columns=columns)
        X_incident = pd.DataFrame(X_incident_data, columns=columns)
        original_obs_means = X_normal.mean()
        original_obs_stds = X_normal.std()

        step = Standardize().fit(X_normal)

        X_normal_out = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        # Test X_normal standardization
        obs_means = X_normal_out.mean()
        expected_obs_mean = np.zeros(X_normal.shape[1])
        obs_stds = X_normal_out.std()
        npt.assert_allclose(obs_means.to_numpy(), expected_obs_mean, atol=1e-3)
        npt.assert_allclose(obs_stds.to_numpy(), expected_obs_std, atol=1e-3)

        # Test that X_incident is transformed using X_normal statistics
        # X_incident should be: (X_incident - X_normal_mean) / X_normal_std (if std > 0, otherwise unchanged)
        expected_int_values = X_incident - original_obs_means
        original_obs_stds[original_obs_stds == 0] = 1
        expected_int_values = expected_int_values / original_obs_stds

        npt.assert_allclose(X_incident_out, expected_int_values, atol=1e-3)

    def test_that_NaNs_in_X_normal_do_not_infect_X_incident(self, nan_data):
        X_normal, X_incident = nan_data
        step = Standardize().fit(X_normal)
        _ = step.transform(X_normal)
        X_incident_out = step.transform(X_incident)

        # First row of X_incident wasn't NaN before, so should still be not NaN,
        # even though X_normal.mean().iloc[0] is NaN
        assert not X_incident_out.iloc[0].isna().any()


class TestDropStronglyConfoundedMetrics:
    def test_drops_based_on_correlated_services_count(self):
        step = DropStronglyConfoundedMetrics(min_nr_services=3, correlation_threshold=0.8)

        services = ["ServiceA", "ServiceB", "ServiceC", "ServiceD"]
        columns = pd.MultiIndex.from_product([services, ["M1", "M2", "M3"]], names=["Service", "Metric"])

        X_normal = pd.DataFrame(np.random.randn(1000, len(columns)), columns=columns)
        # Make three services correlated with ("ServiceA", "M1") such that they get dropped
        for other_service in ["ServiceB", "ServiceC", "ServiceD"]:
            X_normal[(other_service, "M1")] = X_normal[("ServiceA", "M1")] + 1e-5 * np.random.randn(1000)

        # Make M2 and M3 of ServiceC, ServiceD correlated. So, four columns are correlated, but they
        # should not be dropped since they belong only to two services which is below min_nr_services.
        for other_metric in [("ServiceC", "M3"), ("ServiceD", "M2"), ("ServiceD", "M3")]:
            X_normal[other_metric] = X_normal[("ServiceC", "M2")] + 1e-5 * np.random.randn(1000)

        X_incident = pd.DataFrame(np.random.randn(1, len(columns)), columns=columns)

        tracker = ServiceJoinTracker()
        step.fit(X_normal, tracker)
        X_normal_out = step.transform(X_normal, tracker)
        X_incident_out = step.transform(X_incident, tracker)

        assert X_incident_out.columns.equals(X_normal_out.columns)

        actual_remaining_columns = set(X_normal_out.columns)
        # All M1 columns should be dropped
        expected_remaining_columns = {col for col in X_normal.columns if col[1] != "M1"}
        print(actual_remaining_columns)
        print(expected_remaining_columns)
        assert actual_remaining_columns == expected_remaining_columns

    def test_respects_correlation_threshold(self):
        services = ["ServiceA", "ServiceB", "ServiceC", "ServiceD"]
        columns = pd.MultiIndex.from_product([services, ["M1"]], names=["Service", "Metric"])
        cov = np.eye(len(columns))
        cov[0, 1] = cov[1, 0] = 0.9
        cov[2, 3] = cov[3, 2] = 0.7

        X_normal = pd.DataFrame(np.random.multivariate_normal(np.zeros(len(columns)), cov, size=10000), columns=columns)
        X_incident = pd.DataFrame(np.random.randn(1, len(columns)), columns=columns)

        step = DropStronglyConfoundedMetrics(min_nr_services=2, correlation_threshold=0.8)
        tracker = ServiceJoinTracker()
        step.fit(X_normal, tracker)
        X_normal_out = step.transform(X_normal, tracker)
        X_incident_out = step.transform(X_incident, tracker)

        assert X_incident_out.columns.equals(X_normal_out.columns)

        actual_remaining_columns = set(X_normal_out.columns)
        # "ServiceA", "ServiceB" should be dropped, the rest not
        expected_remaining_columns = {("ServiceC", "M1"), ("ServiceD", "M1")}
        print(actual_remaining_columns)
        print(expected_remaining_columns)
        assert actual_remaining_columns == expected_remaining_columns


# class TestDimensionalityReductionWithinServices:
#     def test_preserves_structure(self, default_data):
#         step = DimensionalityReductionWithinServices()
#         default_X_normal, default_X_incident = default_data
#         step.fit(default_X_normal, default_X_incident)
#         X_normal_transformed = step.transform(default_X_normal)
#         X_incident_transformed = step.transform(default_X_incident)

#         assert isinstance(X_normal_transformed.columns, pd.MultiIndex)
#         assert isinstance(X_incident_transformed.columns, pd.MultiIndex)
#         assert X_normal_transformed.columns.names == ["Service", "PCA_component"]
#         assert set(X_normal_transformed.columns.get_level_values(0)) == set(
#             default_X_normal.columns.get_level_values(0)
#         )
#         assert len(X_normal_transformed) == len(default_X_normal)
#         assert len(X_incident_transformed) == len(default_X_incident)

#     def test_that_higher_thresholds_leave_fewer_components(self, default_columns):
#         np.random.seed(0)
#         cov = np.random.randn(8, 8)
#         cov = cov @ cov.T
#         correlated_X_normal = pd.DataFrame(
#             np.random.multivariate_normal(np.zeros(8), cov, size=10000), columns=default_columns
#         )
#         X_incident = pd.DataFrame(np.ones((1, 8)), columns=default_columns)
#         count_remaining_components = []
#         for threshold in np.linspace(0, 1, 11):
#             step = DimensionalityReductionWithinServices(pca_variance_threshold=threshold)
#             step.fit(correlated_X_normal, X_incident)
#             result = step.transform(correlated_X_normal)
#             _ = step.transform(X_incident)
#             count_remaining_components.append(result.shape[1])

#         assert all(x <= y for x, y in zip(count_remaining_components, count_remaining_components[1:]))

#     @patch("cyclic_root_cause_analysis.preprocessing.PCA")
#     def test_selects_components_until_variance_threshold_reached(self, mock_pca_class):
#         columns = pd.MultiIndex.from_product(
#             [["ServiceA", "ServiceB"], ["Metric1", "Metric2", "Metric3"]],
#             names=["Service", "Metric"],
#         )
#         X_normal = pd.DataFrame(np.random.randn(100, len(columns)), columns=columns)
#         X_incident = pd.DataFrame(np.random.randn(1, len(columns)), columns=columns)
#         mock_instance = MagicMock()
#         mock_instance.explained_variance_ratio_ = np.array([0.6, 0.3, 0.1])

#         def transform_side_effect(X):
#             return np.zeros_like(X)

#         mock_instance.transform.side_effect = transform_side_effect
#         mock_pca_class.return_value = mock_instance

#         step = DimensionalityReductionWithinServices(pca_variance_threshold=0.7)
#         step.fit(X_normal)
#         X_normal_transformed = step.transform(X_normal)
#         X_incident_transformed = step.transform(X_incident)

#         serviceA_components = [col[1] for col in X_normal_transformed.columns if col[0] == "ServiceA"]
#         assert set(serviceA_components) == {0, 1}
#         npt.assert_array_equal(X_normal_transformed.values, np.zeros_like(X_normal_transformed.values))
#         npt.assert_array_equal(X_incident_transformed.values, np.zeros_like(X_incident_transformed.values))

#     def test_that_single_metric_remains_unchanged(self):
#         single_metric_idx = pd.MultiIndex.from_tuples(
#             [("SingleMetricService", 0)],
#             names=["Service", "Metric"],
#         )
#         X_normal = pd.DataFrame(np.random.randn(100, 1), columns=single_metric_idx)
#         X_incident = pd.DataFrame(np.random.randn(1, 1), columns=single_metric_idx)

#         step = DimensionalityReductionWithinServices()

#         with patch("cyclic_root_cause_analysis.preprocessing.PCA") as mock_pca:
#             step.fit(X_normal)
#             X_normal_transformed = step.transform(X_normal)
#             X_incident_transformed = step.transform(X_incident)

#             assert mock_pca.call_count == 0
#             assert ("SingleMetricService", 0) in X_normal_transformed.columns
#             assert ("SingleMetricService", 0) in X_incident_transformed.columns

#     def test_that_fails_on_NaNs(self, nan_data):
#         X_normal, X_incident = nan_data
#         with pytest.raises(
#             ValueError,
#             match="DimensionalityReductionWithinServices does not allow NaNs; neither in X_normal nor in X_incident.",
#         ):
#             DimensionalityReductionWithinServices()(X_normal, X_incident)


# class TestDimensionalityReductionAcrossServices:
#     def test_that_fails_on_NaNs(self, nan_data):
#         X_normal, X_incident = nan_data
#         with pytest.raises(
#             ValueError,
#             match="DimensionalityReductionAcrossServices does not allow NaNs; neither in X_normal nor in X_incident.",
#         ):
#             DimensionalityReductionAcrossServices()(X_normal, X_incident)

#     def test_that_joins_correlated_services(self, default_columns):
#         cov = np.eye(len(default_columns))
#         # Make ServiceA (indices 0,1) and ServiceB (indices 2,3) correlated via cov[0,3]=0.9,
#         # see the definition of default_columns above.
#         cov[0, 3] = cov[3, 0] = 0.9
#         X_normal = np.random.multivariate_normal(np.zeros(len(default_columns)), cov, size=10000)
#         X_normal = pd.DataFrame(X_normal, columns=default_columns)
#         X_incident = pd.DataFrame(np.random.randn(1, len(default_columns)), columns=default_columns)

#         step = DimensionalityReductionAcrossServices(service_correlation_threshold=0.89)

#         tracker = ServiceJoinTracker()
#         step.fit(X_normal, X_incident, tracker)
#         X_normal_transformed = step.transform(X_normal, tracker)
#         X_incident_transformed = step.transform(X_incident, tracker)

#         remaining_services = X_normal_transformed.columns.get_level_values(0).unique()
#         services = default_columns.get_level_values("Service").unique()
#         assert set(remaining_services) == {s for s in services if s != "ServiceB"}
#         assert tracker.mappings["ServiceB"] == "ServiceA"

#     def test_that_preserves_weakly_correlated_services(self, default_columns):
#         cov = np.eye(len(default_columns))
#         cov[0, 3] = cov[3, 0] = 0.7
#         X_normal = np.random.multivariate_normal(np.zeros(len(default_columns)), cov, size=10000)
#         X_normal = pd.DataFrame(X_normal, columns=default_columns)
#         X_incident = pd.DataFrame(np.random.randn(1, len(default_columns)), columns=default_columns)

#         step = DimensionalityReductionAcrossServices(service_correlation_threshold=0.8)  # threshold above correlation

#         tracker = ServiceJoinTracker()
#         step.fit(X_normal, X_incident, tracker)
#         X_normal_transformed = step.transform(X_normal, tracker)
#         X_incident_transformed = step.transform(X_incident, tracker)

#         remaining_services = X_normal_transformed.columns.get_level_values(0).unique()
#         assert set(remaining_services) == set(X_normal.columns.get_level_values(0).unique())
#         assert len(tracker.mappings) == 0

#     def test_that_preserves_uncorrelated_services(self, default_data):
#         default_X_normal, default_X_incident = default_data
#         step = DimensionalityReductionAcrossServices(service_correlation_threshold=0.8)

#         tracker = ServiceJoinTracker()
#         step.fit(default_X_normal, default_X_incident, tracker)
#         X_normal_transformed = step.transform(default_X_normal, tracker)
#         _ = step.transform(default_X_incident, tracker)

#         remaining_services = X_normal_transformed.columns.get_level_values(0).unique()
#         assert set(remaining_services) == set(default_X_normal.columns.get_level_values(0).unique())
#         assert len(tracker.mappings) == 0

#     def test_with_chain_of_correlated_services(self, default_columns):
#         cov = np.eye(8)
#         # Make the pairs ServiceA - ServiceB, ServiceB - ServiceD, and ServiceC - ServiceD correlated.
#         # For ServiceB use a different metric to correlate with A and D, respectively.
#         correlated_pairs = [(0, 2), (3, 7), (7, 4)]
#         rows, cols = zip(*correlated_pairs)
#         cov[rows, cols] = cov[cols, rows] = 0.5

#         X_normal = np.random.multivariate_normal(np.zeros(8), cov, size=10000)
#         X_normal = pd.DataFrame(X_normal, columns=default_columns)
#         X_incident = pd.DataFrame(np.zeros((3, len(default_columns))), columns=default_columns)

#         step = DimensionalityReductionAcrossServices(service_correlation_threshold=0.3)
#         tracker = ServiceJoinTracker()

#         step.fit(X_normal, X_incident, tracker)
#         X_normal_transformed = step.transform(X_normal, tracker)
#         _ = step.transform(X_incident, tracker)

#         remaining_services = X_normal_transformed.columns.get_level_values(0).unique()
#         assert len(remaining_services) == 1
#         assert "ServiceA" in remaining_services
#         for service in ["ServiceB", "ServiceC", "ServiceD"]:
#             assert tracker.mappings[service] == "ServiceA"

#     def test_respects_min_correlated_metric_fraction_threshold(self):
#         services = ["ServiceA", "ServiceB", "ServiceC"]
#         metrics = [f"Metric{i}" for i in range(4)]
#         columns = pd.MultiIndex.from_product([services, metrics], names=["Service", "Metric"])

#         signal_shared_across_AB = np.random.randn(1000)
#         signal_shared_across_BC = np.random.randn(1000)
#         X_data = []

#         # Sample data such that ServiceA-Metric0 and ServiceB-Metric0, as well as ServiceB-Metric0,1
#         # and ServiceC-Metric0,1 are correlated.
#         for service in services:
#             for i, metric in enumerate(metrics):
#                 if service == "ServiceA" and i == 0:
#                     X_data.append(signal_shared_across_AB + 0.01 * np.random.randn(1000))
#                 elif service == "ServiceB" and i == 0:
#                     X_data.append(signal_shared_across_AB + 0.01 * np.random.randn(1000))
#                 elif service == "ServiceB" and i in [1, 2]:
#                     X_data.append(signal_shared_across_BC + 0.01 * np.random.randn(1000))
#                 elif service == "ServiceC" and i in [1, 2]:
#                     X_data.append(signal_shared_across_BC + 0.01 * np.random.randn(1000))
#                 else:
#                     X_data.append(np.random.randn(1000))

#         X_normal = pd.DataFrame(np.column_stack(X_data), columns=columns)
#         X_incident = pd.DataFrame(np.random.randn(1, len(columns)), columns=columns)

#         step = DimensionalityReductionAcrossServices(
#             service_correlation_threshold=0.7,
#             min_correlated_metric_fraction=1 / 16,
#         )
#         tracker = ServiceJoinTracker()
#         step.fit(X_normal, X_incident, tracker)
#         X_normal_out = step.transform(X_normal, tracker)
#         X_incident_out = step.transform(X_incident, tracker)

#         # ServiceA-ServiceB: 1/16 <= 1/16 of their metric combinations are correlated -> not joined
#         # ServiceB-ServiceC: 2/16 > 1/16 of their metric combinations are correlated -> joined
#         remaining_services = set(X_normal_out.columns.get_level_values(0))
#         print(tracker.mappings)
#         assert "ServiceA" in remaining_services
#         assert "ServiceC" not in remaining_services  # Joined to ServiceB
#         assert tracker.mappings.get("ServiceC") == "ServiceB"


class TestPreprocessingStep:
    def test_fails_when_output_is_empty(self):
        class MockStepReturningEmptyX(PreprocessingStep):
            def _fit(self, X_normal, tracker):
                return None

            def _transform(self, X):
                return pd.DataFrame()

        step = MockStepReturningEmptyX()
        df = pd.DataFrame({"A": [1, 2]})

        with pytest.raises(ValueError):
            step.fit(df)
            step.transform(df)

    def test_allows_NaNs_by_default(self):
        class MockStep(PreprocessingStep):
            def _fit(self, X_normal, tracker):
                return None

            def _transform(self, X):
                return X

        step = MockStep()
        df_with_nan = pd.DataFrame({"A": [1, np.nan]})

        result = step.fit_transform(df_with_nan)
        result_incident = step.transform(df_with_nan)
        assert len((result, result_incident)) == 2


class TestPreprocessingPipeline:
    def test_empty_pipeline(self):
        pipeline = PreprocessingPipeline([])
        df = pd.DataFrame({"A": [1, 2]})

        join_tracker = ServiceJoinTracker()
        X_normal_out = pipeline.fit_transform(df, join_tracker)
        X_incident_out = pipeline.transform(df)
        pd.testing.assert_frame_equal(X_normal_out, df)
        pd.testing.assert_frame_equal(X_incident_out, df)
        assert join_tracker.mappings == {}

    def test_single_step_pipeline(self):
        pipeline = PreprocessingPipeline([DropConstantColumns()])

        X_normal = pd.DataFrame({("A", "M1"): [1, 1, 1], ("B", "M1"): [1, 2, 3]})

        join_tracker = ServiceJoinTracker()
        X_normal_out = pipeline.fit_transform(X_normal, join_tracker)

        assert len(X_normal_out.columns) == 1
        assert ("B", "M1") in X_normal_out.columns

    def test_tracker_accumulates_across_multiple_steps(self):
        class MockStep1(PreprocessingStep):
            def _fit(self, X_normal, tracker):
                tracker.track_joins({"ServiceB": "ServiceA"})

            def _transform(self, X):
                return X

        class MockStep2(PreprocessingStep):
            def _fit(self, X_normal, tracker):
                tracker.track_joins({"ServiceC": "ServiceA"})

            def _transform(self, X):
                return X

        class MockStep3(PreprocessingStep):
            def _fit(self, X_normal, tracker):
                tracker.track_joins({"ServiceA": "ServiceD"})

            def _transform(self, X):
                return X

        pipeline = PreprocessingPipeline([MockStep1(), MockStep2(), MockStep3()])
        df = pd.DataFrame({"A": [1, 2]})

        join_tracker = ServiceJoinTracker()
        _ = pipeline.fit_transform(df, join_tracker)

        expected = {"ServiceB": "ServiceD", "ServiceC": "ServiceD", "ServiceA": "ServiceD"}
        assert join_tracker.mappings == expected

    def test_data_flows_through_steps(self):
        X_normal = pd.DataFrame(
            {
                ("ServiceA", "ConstantMetric"): [1, 1, 1],
                ("ServiceB", "NormalMetric"): [1, 2, 3],
                ("ServiceB", "DuplicateMetric"): [1, 2, 3],
            }
        )

        pipeline = PreprocessingPipeline([DropConstantColumns(), DropDuplicateColumns()])

        join_tracker = ServiceJoinTracker()
        X_normal_out = pipeline.fit_transform(X_normal, join_tracker)

        assert len(X_normal_out.columns) == 1
        assert ("ServiceB", "NormalMetric") in X_normal_out.columns
