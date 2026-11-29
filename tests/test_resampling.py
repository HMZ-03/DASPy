"""Numerical and metadata contracts for rational sampling-rate changes."""
import numpy as np
import pytest
from scipy.signal import resample_poly

from daspy import DASDateTime, Section
from daspy.basic_tools import resampling
from daspy.basic_tools.preprocessing import downsampling


@pytest.mark.parametrize('fs, target, up, down', [
    (2500, 200, 2, 25), (2400, 200, 1, 12),
    (200, 2500, 25, 2), (1000, 333.3, 3333, 10000),
    (208.33333333333334, 200, 24, 25),
])
@pytest.mark.parametrize('ndim', [1, 2])
def test_matches_scipy_and_preserves_input(fs, target, up, down, ndim):
    x = np.random.default_rng(5).normal(size=(3, 251)).astype(np.float32)
    if ndim == 1:
        x = x[0]
    original = x.copy()
    actual = resampling(x, fs, target)
    expected = resample_poly(x, up, down, axis=-1)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(x, original)
    assert actual.shape[-1] == (251 * up + down - 1) // down
    assert actual.ndim == ndim
    assert actual.dtype == np.float32


def test_integer_data_is_filtered_as_float_not_integer_coefficients():
    x = np.full((2, 2500), 1000, dtype=np.int32)
    y = resampling(x, 2500, 200)
    assert y.dtype == np.float64
    np.testing.assert_allclose(y[:, 30:-30], 1000, atol=1)
    np.testing.assert_array_equal(y, resample_poly(x.astype(float), 2, 25,
                                                axis=-1))


def test_low_frequency_retention_and_high_frequency_alias_rejection():
    t = np.arange(10000) / 2500
    low = np.sin(2 * np.pi * 20 * t)
    high = np.sin(2 * np.pi * 430 * t)
    y_low = resampling(low, 2500, 200)
    y_high = resampling(high, 2500, 200)
    ideal = np.sin(2 * np.pi * 20 * np.arange(800) / 200)
    np.testing.assert_allclose(y_low[30:-30], ideal[30:-30], atol=0.005)
    assert np.sqrt(np.mean(y_high[30:-30] ** 2)) < 0.001


def test_complex_data_and_padding_options():
    x = np.exp(1j * np.arange(501) / 10)
    y = resampling(x, 2500, 200, window=('kaiser', 8), padtype='line')
    np.testing.assert_array_equal(y, resample_poly(
        x, 2, 25, axis=-1, window=('kaiser', 8), padtype='line'))
    assert np.iscomplexobj(y)


def test_equal_rates_return_an_independent_unchanged_copy():
    x = np.arange(10, dtype=np.int32)
    y = resampling(x, 200, 200)
    np.testing.assert_array_equal(x, y)
    assert y.dtype == x.dtype
    assert not np.shares_memory(x, y)


@pytest.mark.parametrize('bad', [0, -1, np.nan, np.inf, True, None, [200]])
def test_bad_sampling_rates(bad):
    for rates in [(bad, 200), (2500, bad)]:
        with pytest.raises(ValueError):
            resampling(np.ones(100), *rates)


@pytest.mark.parametrize('data', [[], np.empty((0, 3)), np.ones((2, 3, 4)),
                                 np.array(['a', 'b']), np.array([True])])
def test_bad_data(data):
    with pytest.raises(ValueError):
        resampling(data, 2500, 200)


@pytest.mark.parametrize('maximum', [0, -1, 1.5, True])
def test_bad_denominator_limit(maximum):
    with pytest.raises(ValueError):
        resampling(np.ones(100), 2500, 200, max_denominator=maximum)


def test_insufficient_ratio_accuracy_is_not_silently_accepted():
    with pytest.raises(ValueError, match='increase max_denominator'):
        resampling(np.ones(100), 2500, 200, max_denominator=10)


def test_section_in_place_rate_coordinates_and_dtype():
    start = DASDateTime.fromisoformat('2026-01-24T15:00:00+08:00')
    sec = Section(np.ones((2, 150000), dtype=np.int32), 9.6, 2500,
                  start_time=start, start_channel=719, start_distance=6902.4,
                  gauge_length=19.2, scale=2, headers={'source': 'test'})
    returned = sec.resampling(fs=200)
    assert returned is sec
    assert sec.shape == (2, 12000)
    assert sec.fs == 200
    assert sec.duration == 60
    assert sec.start_time == start
    assert sec.start_channel == 719
    assert sec.start_distance == 6902.4
    assert sec.dx == 9.6 and sec.gauge_length == 19.2
    assert sec.scale == 2 and sec.headers == {'source': 'test'}
    assert sec.data.dtype == np.float64


def test_section_failure_does_not_mutate_data_or_metadata():
    sec = Section(np.arange(100.).reshape(2, 50), 10, 2500)
    data = sec.data.copy()
    with pytest.raises(ValueError):
        sec.resampling(200, max_denominator=10)
    np.testing.assert_array_equal(sec.data, data)
    assert sec.fs == 2500


def test_integer_downsampling_remains_distinct_and_unchanged():
    sec = Section(np.zeros((2, 150000)), 9.6, 2500)
    sec.downsampling(fs=200)
    assert sec.fs == 2500 / 12
    assert sec.shape == (2, 12500)
    np.testing.assert_array_equal(
        downsampling(np.arange(10), tint=3, lowpass_filter=False),
        [0, 3, 6, 9])
