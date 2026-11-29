"""Some preprocess methods.
Author: Minzhe Hu
Date: 2025.10.30
Email: hmz2018@mail.ustc.edu.cn"""

import warnings
from fractions import Fraction
from numbers import Integral
import numpy as np
from numpy.fft import rfft, irfft, rfftfreq
from scipy.signal import detrend, firwin, resample_poly
from scipy.signal.windows import tukey
from daspy.basic_tools.filter import lowpass_cheby_2


def phase2strain(data, lam, e, n, gl):
    """
    Convert the optical phase shift in radians to strain.

    :param data: numpy.ndarray. Data to convert.
    :param lam: float. Operational optical wavelength in vacuum.
    :param e: float. photo-slastic scaling factor for logitudinal strain in
        isotropic material.
    :param n: float. Refractive index of the sensing fiber.
    :param gl: float. Gauge length.
    :return: Strain data.
    """
    return data * lam / (e * 4 * np.pi * n * gl)


def normalization(data, method='z-score'):
    """
    Normalize for each individual channel using Z-score method.

    :param data: numpy.ndarray. Data to normalize.
    :param method: str. Method for normalization, should be one of 'max',
        'z-score', 'MAD' or 'one-bit'.
    :return: Normalized data.
    """
    if data.ndim == 1:
        data = data.reshape(1, len(data))
    elif data.ndim != 2:
        raise ValueError("Data should be 1-D or 2-D array")

    if method.lower() == 'max':
        amp = np.max(abs(data), 1, keepdims=True)
        amp[amp == 0] = amp[amp > 0].min()
        return data / amp
    elif method.lower() == 'z-score':
        mean = np.mean(data, axis=1, keepdims=True)
        std = np.std(data, axis=1, keepdims=True)
        std[std == 0] = std[std > 0].min()
        return (data - mean) / std
    elif method.lower() == 'mad':
        median = np.median(data, axis=1, keepdims=True)
        mad = np.median(abs(data - median), axis=1, keepdims=True)
        mad[mad == 0] = mad[mad > 0].min()
        return (data - median) / mad
    elif method.lower() == 'one-bit':
        return np.sign(data)


def demeaning(data):
    """
    Demean signal by subtracted mean of each channel.

    :param data: numpy.ndarray. Data to demean.
    :return: Detrended data.
    """
    return detrend(data, type='constant')


def detrending(data):
    """
    Detrend signal by subtracted a linear least-squares fit to data.

    :param data: numpy.ndarray. Data to detrend.
    :return: Detrended data.
    """
    return detrend(data, type='linear')


def stacking(data: np.ndarray, N: int, step: int = None, average: bool = True):
    """
    Stack several channels to increase the signal-noise ratio(SNR).

    :param data: numpy.ndarray. Data to stack.
    :param N: int. N adjacent channels stacked into 1.
    :param step: int. Interval of data stacking.
    :param average: bool. True for calculating the average.
    :return: Stacked data.
    """
    if N == 1:
        return data
    if step is None:
        step = N
    nch, nsp = data.shape
    begin = np.arange(0, nch - N + 1, step)
    end = begin + N
    nx1 = len(begin)
    data_stacked = np.zeros((nx1, nsp))
    for i in range(nx1):
        data_stacked[i, :] = np.sum(data[begin[i]:end[i], :], axis=0)
    if average:
        data_stacked /= N
    return data_stacked


def cosine_taper(data, p=0.1, side='both'):
    """
    Taper using Tukey window.

    :param data: numpy.ndarray. Data to taper.
    :param p: float or sequence of floats. Each float means decimal percentage
        of Tukey taper for corresponding dimension (ranging from 0 to 1).
        Default is 0.1 which tapers 5% from the beginning and 5% from the end.
        If only one float is given, it only do for time dimension.
    :param side: str. 'both', 'left', or 'right'.
    :return: Tapered data.
    """
    if data.ndim == 1:
        data = data.reshape(1, -1)
    nch, nsp = data.shape
    if not isinstance(p, (tuple, list, np.ndarray)):
        win = tukey(nsp, p)
        if side == 'left':
            win[round(nsp/2):] = 1
        elif side == 'right':
            win[:round(nsp/2)] = 1
        return data * np.tile(win, (nch, 1))
    else:
        if p[0] > 0:
            data = data * np.tile(tukey(nch, p[0]), (nsp, 1)).T
        return cosine_taper(data, p[1], side=side)


def downsampling(data, xint=None, tint=None, stack=True, lowpass_filter=True):
    """
    Reduce spatial and/or temporal sampling by integer factors.

    :param data: One-dimensional time series or two-dimensional array with
        shape ``(channels, samples)``. Spatial processing requires 2-D data.
    :type data: numpy.ndarray
    :param xint: Positive integer spatial factor. ``None`` or 1 leaves
        spatial sampling unchanged.
    :type xint: int or None
    :param tint: Positive integer temporal factor. After filtering, retain
        every ``tint``-th sample along the last axis. ``None`` or 1 leaves
        temporal sampling unchanged.
    :type tint: int or None
    :param stack: Average groups of ``xint`` adjacent channels if True;
        otherwise retain every ``xint``-th channel. Incomplete groups are
        discarded when averaging. This option does not affect time sampling.
    :type stack: bool
    :param lowpass_filter: Apply a single-pass Chebyshev II IIR anti-aliasing
        lowpass before temporal decimation. Its stopband edge is the new
        Nyquist frequency. Set False only if suitable filtering has already
        been applied. Single-pass filtering introduces phase delay.
    :type lowpass_filter: bool
    :return: A new downsampled array. The input is not modified. Output dtype
        follows the applied averaging/filtering operations.
    :rtype: numpy.ndarray

    .. note::
       This function has no sampling-rate metadata. With ``tint=12``,
       2500 Hz becomes 208.33333333333334 Hz, not 200 Hz. Use
       :func:`resampling` for a non-integer rate conversion. Independent
       filtering of adjacent files can create boundary transients.

    .. rubric:: Example

    >>> import numpy as np
    >>> from daspy.basic_tools import downsampling
    >>> downsampling(np.arange(12.), tint=3, lowpass_filter=False)
    array([0., 3., 6., 9.])
    """
    data_ds = data.copy()
    if xint and xint > 1:
        if stack:
            data_ds = stacking(data, xint)
        else:
            data_ds = data_ds[::xint].copy()
    if tint and tint > 1:
        if lowpass_filter:
            data_ds = lowpass_cheby_2(data_ds, 1, 1 / 2 / tint)
        if len(data_ds.shape) == 1:
            data_ds = data_ds[::tint].copy()
        else:
            data_ds = data_ds[:, ::tint].copy()
    return data_ds


def _resampling_ratio(fs, fs_new, max_denominator):
    """Validate rates and obtain a sufficiently accurate rational ratio."""
    if (isinstance(max_denominator, (bool, np.bool_)) or
            not isinstance(max_denominator, Integral) or max_denominator < 1):
        raise ValueError('max_denominator must be a positive integer')
    rates = []
    for name, value in [('fs', fs), ('fs_new', fs_new)]:
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
            raise ValueError(f'{name} must be a positive finite sampling rate')
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'{name} must be a positive finite sampling rate') from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be a positive finite sampling rate')
        rates.append(value)
    ratio = (Fraction(str(rates[1])) / Fraction(str(rates[0]))).limit_denominator(
        int(max_denominator))
    achieved = rates[0] * ratio.numerator / ratio.denominator
    if ratio.numerator < 1 or not np.isclose(
            achieved, rates[1], rtol=1e-12, atol=0):
        raise ValueError('Target rate cannot be represented accurately; '
                         'increase max_denominator')
    return ratio.numerator, ratio.denominator


def _resampling_window(window, up, down, dtype):
    """Resolve the same FIR coefficients as SciPy's resample_poly."""
    if up == down:
        h = np.ones(1, dtype=dtype)
    elif isinstance(window, (list, np.ndarray)):
        h = np.asarray(window).copy()
        if h.ndim != 1 or h.size == 0:
            raise ValueError('window coefficients must be a nonempty 1-D array')
    else:
        rate = max(up, down)
        h = firwin(20 * rate + 1, 1. / rate, window=window).astype(dtype)
    return h


def _resampling_stream(data, fs, fs_new, up, down, window, cval, zi, final):
    """Resample bounded overlapping buffers on one global output grid."""
    h = _resampling_window(window, up, down, data.dtype)
    half = (len(h) - 1) // 2 if up != down else 0
    initializing = np.isscalar(zi) and zi == 0
    if initializing:
        state = dict(up=up, down=down, fs=float(fs), fs_new=float(fs_new),
                     coefficients=h, cval=cval, shape=data.shape[:-1],
                     dtype=data.dtype, n_input=0, n_output=0, buffer_start=0,
                     buffer=data[..., :0].copy(), finished=False)
    elif isinstance(zi, dict) and zi.get('_daspy_resampling') == 1:
        state = zi.copy()
        if state['finished']:
            raise ValueError('Resampling state has already been finalized')
        if (state['up'] != up or state['down'] != down or
                state['fs'] != float(fs) or state['fs_new'] != float(fs_new) or
                state['shape'] != data.shape[:-1] or
                state['dtype'] != data.dtype or state['cval'] != cval or
                not np.array_equal(state['coefficients'], h)):
            raise ValueError('Rates, channels, dtype and FIR settings must '
                             'remain unchanged within a resampling stream')
    else:
        raise ValueError('zi must be None, 0, or a resampling state dictionary')

    # Keep time samples contiguous for upfirdn. Time-by-channel H5 reads
    # commonly arrive transposed; a Fortran-ordered buffer makes long FIRs
    # repeatedly traverse widely strided memory on large DAS sections.
    previous = state['buffer'].shape[-1]
    buffer = np.empty((*data.shape[:-1], previous + data.shape[-1]),
                      dtype=data.dtype, order='C')
    buffer[..., :previous] = state['buffer']
    buffer[..., previous:] = data
    total = state['n_input'] + data.shape[-1]
    first = state['n_output']
    # Output j depends on input through floor((j * down + half) / up).
    # Wait for those samples, instead of padding every block boundary.
    stop = ((total * up + down - 1) // down if final else
            max(0, (total * up - half + down - 1) // down))
    if stop > first:
        result = resample_poly(buffer, up, down, axis=-1, window=h,
                               padtype='constant', cval=cval)
        offset = state['buffer_start'] * up // down
        output = result[..., first - offset:stop - offset].copy()
    else:
        # Even an empty output must have SciPy's filtering dtype.
        output = np.empty((*data.shape[:-1], 0),
                          dtype=np.result_type(data.dtype, h.dtype))
    # Keep enough left context for the next output. A buffer origin that is
    # a multiple of down preserves the rational phase when calling SciPy.
    keep = max(0, (stop * down + half - (len(h) - 1)) // up)
    keep = min(total, keep // down * down)
    state.update(_daspy_resampling=1, n_input=total, n_output=stop,
                 buffer_start=keep,
                 buffer=buffer[..., keep - state['buffer_start']:].copy(),
                 finished=bool(final))
    if final:
        state['buffer'] = data[..., :0].copy()
    return output, state


def resampling(data, fs, fs_new, window=('kaiser', 5.0), padtype='constant',
               cval=None, max_denominator=1000000, zi=None, final=False):
    """
    Resample a time series to a target rate with polyphase FIR filtering.

    :param data: Nonempty 1-D time series or 2-D array with shape
        ``(channels, samples)``. Only the last (time) axis is resampled.
    :type data: numpy.ndarray
    :param fs: Original sampling rate in Hz; must be positive and finite.
    :type fs: float
    :param fs_new: Target sampling rate in Hz; may be higher or lower than
        ``fs`` and need not be an integer divisor of it.
    :type fs_new: float
    :param window: FIR design window, or explicit FIR coefficients, passed to
        :func:`scipy.signal.resample_poly`. The default is a Kaiser window
        with beta 5.0. Custom coefficients operate at the upsampled rate;
        use symmetric, odd-length coefficients for zero-phase alignment.
    :type window: str, tuple or array_like
    :param padtype: Boundary extension passed to SciPy. Default ``'constant'``
        extends with zeros when ``cval`` is None; ``'line'`` extends trends.
    :type padtype: str
    :param cval: Constant boundary value; only supported for constant padding.
    :type cval: float or None
    :param max_denominator: Largest denominator used to approximate
        ``fs_new / fs`` as a rational number. A relative rate error greater
        than 1e-12 is rejected rather than silently assigning a wrong rate.
    :type max_denominator: int
    :param zi: None for independent, whole-array processing. Use 0 to start
        a continuous stream, then pass the returned state to the next call.
        The state retains bounded FIR context and the rational sampling phase.
        Streaming requires ``padtype='constant'`` and unchanged rates,
        channels, input dtype and FIR settings.
    :type zi: None, 0 or dict
    :param final: End a stream and emit the delayed tail using constant
        boundary padding. Set on the last block, or on an empty final block.
        Requires ``zi``. A finalized state cannot be reused.
    :type final: bool
    :return: A new array with ``ceil(n_samples * up / down)`` time samples.
        Channel count is unchanged. Integer input is converted to float64
        before filtering; floating/complex input follows SciPy's dtype rules.
        Equal rates return an independent copy without filtering or casting.
        With ``zi``, return ``(output, zf)`` instead; individual output blocks
        can be empty or have different lengths from independent resampling.
        Concatenating all blocks including the final tail matches whole-array
        resampling, with a total of ``ceil(total_samples * up / down)`` samples.
    :rtype: numpy.ndarray or (numpy.ndarray, dict)
    :raises ValueError: If rates, ratio accuracy, shape or dtype are invalid.

    The reduced ratio ``up / down`` determines the effective output rate
    ``fs * up / down``. For 2500 to 200 Hz, ``up=2`` and ``down=25``. Unlike
    :func:`downsampling`, this is not limited to integer decimation.

    .. note::
       The default symmetric FIR keeps the original time grid. Streaming
       waits for the required future context (about 50 ms for 2400 or 2500
       to 200 Hz with the default window), so it has nonzero latency.
       Anti-aliasing has a finite transition band.
       The start-time grid is retained, but rounding the sample count can
       change the end boundary by less than one output sampling interval.
       Only the beginning and finalized end of a stream are padded; internal
       block boundaries use real samples. Pass ``zf`` between calls, and
       restart with ``zi=0`` after an acquisition gap. Non-constant padding
       remains available for independent calls with ``zi=None``.

    .. rubric:: Example

    >>> import numpy as np
    >>> from daspy.basic_tools import resampling
    >>> x = np.ones((2, 150000), dtype=np.float32)  # 60 s at 2500 Hz
    >>> y = resampling(x, fs=2500, fs_new=200)
    >>> y.shape
    (2, 12000)
    >>> a, state = resampling(x[:, :701], 2500, 200, zi=0)
    >>> b, state = resampling(x[:, 701:], 2500, 200, zi=state, final=True)
    >>> np.allclose(np.concatenate((a, b), axis=-1), y)
    True

    .. seealso:: :meth:`daspy.Section.resampling`,
       :func:`scipy.signal.resample_poly`
    """
    data = np.asarray(data)
    if data.ndim not in (1, 2) or (data.size == 0 and
            (zi is None or (data.ndim == 2 and data.shape[0] == 0))):
        raise ValueError('data must be a nonempty 1-D or 2-D array')
    if not np.issubdtype(data.dtype, np.number):
        raise ValueError('data must have a numeric dtype')
    up, down = _resampling_ratio(fs, fs_new, max_denominator)
    if zi is not None:
        if padtype != 'constant':
            raise ValueError("Streaming resampling requires padtype='constant'")
        if np.issubdtype(data.dtype, np.integer) and up != down:
            data = data.astype(np.float64, order='C')
        return _resampling_stream(data, fs, fs_new, up, down, window,
                                   cval, zi, final)
    if final:
        raise ValueError('final requires a streaming state (zi)')
    if up == down:
        return data.copy()
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64)
    return resample_poly(data, up, down, axis=-1, window=window,
                         padtype=padtype, cval=cval)


def _trimming_index(nch, nsp, dx=None, fs=None, start_channel=0,
                    start_distance=0, start_time=0, xmin=None, xmax=None,
                    chmin=None, chmax=None, tmin=None, tmax=None, spmin=None,
                    spmax=None):
    assert None in [tmin, spmin], \
        "Please do not set tmin and spmin at the same time."
    assert None in [tmax, spmax], \
        "Please do not set tmax and spmax at the same time."
    assert None in [xmin, chmin], \
        "Please do not set xmin and chmin at the same time."
    assert None in [xmax, chmax], \
        "Please do not set xmax and chmax at the same time."
    if dx is None:
        assert xmin is None and xmax is None, "Please set dx"
    if fs is None:
        assert tmin is None and tmax is None, "Please set fs"

    if xmin is None:
        if chmin is None:
            i0 = 0
        else:
            i0 = int(chmin - start_channel)
            if i0 < 0:
                warnings.warn("chmin < start_channel . Set chmin to "
                              "start_channel.")
                i0 = 0
            elif i0 > nch:
                raise ValueError("chmin >= end_channel.")
    else:
        i0 = round((xmin - start_distance) / dx)
        if i0 < 0:
            warnings.warn("xmin is smaller than start_distance. Set xmin to 0."
                          )
            i0 = 0
        elif i0 > nch:
            raise ValueError("xmin is later than end_distance.")

    if xmax is None:
        if chmax is None:
            i1 = nch
        else:
            i1 = int(chmax - start_channel)
            if i1 < 0:
                raise ValueError("chmax < start_channel.")
            elif i1 > nch:
                warnings.warn("chmax > end_channel. Set chmax to end_channel.")
                i1 = nch
    else:
        i1 = round((xmax - start_distance) / dx)
        if i1 < 0:
            raise ValueError("xmax is smaller than start_distance.")
        if i1 > nch:
            warnings.warn("xmax is later than end_distance. Set xmax to the "
                          "array length.")
            i1 = nch

    if tmin is None:
        if spmin is None:
            j0 = 0
        else:
            j0 = int(spmin)
            if j0 < 0:
                warnings.warn("spmin < 0. Set spmin to 0.")
                j0 = 0
            elif j0 > nsp:
                raise ValueError("spmin > nsp.")
    else:
        try:
            j0 = round((tmin - start_time) * fs)
        except TypeError:
            j0 = round(tmin * fs)
        if j0 < 0:
            warnings.warn("tmin is earlier than start_time. Set tmin to "
                          "start_time.")
            j0 = 0
        elif j0 > nsp:
            raise ValueError("tmin is later than end_time.")

    if tmax is None:
        if spmax is None:
            j1 = nsp
        else:
            j1 = int(spmax)
            if j1 < 0:
                raise ValueError("spmax < 0.")
            elif j1 > nsp:
                warnings.warn("spmax > nsp. Set spmax to nsp.")
                j1 = nsp
    else:
        try:
            j1 = round((tmax - start_time) * fs)
        except TypeError:
            j1 = round(tmax * fs)
        if j1 < 0:
            raise ValueError("tmax is earlier than start_time.")
        if j1 > nsp:
            warnings.warn("tmax is later than end_time. Set tmax to the"
                          " end_time.")
            j1 = nsp
    return i0, i1, j0, j1


def trimming(data, dx=None, fs=None, xmin=None, xmax=None, chmin=None,
             chmax=None, tmin=None, tmax=None, spmin=None, spmax=None,
             **kwargs):
    """
    Cut data to given start and end distance/channel or time/sampling points.

    :param data: numpy.ndarray. Data to trim can be 1-D or 2-D.
    :param dx: Channel interval in m.
    :param fs: Sampling rate in Hz.
    :param xmin, xmax: float. Range of distance.
    :param chmin, chmax: int. Channel number range.
    :param tmin, tmax: float or DASDateTime. Range of time.
    :param spmin, spmax: int. Sampling point range.
    :return: Trimmed data.
    """
    # Compatible with old interfaces and remind users
    if 'mode' in kwargs:
        warnings.warn('In future versions, the mode parameter will be '
                        'deprecated. xmin/xmax will only control the distance'
                        ' range, tmin/tmax will only control the time range; '
                        'please use chmin/chmax to control the channel number'
                        ' range, and spmin/spmax to control the sampling '
                        'point range', FutureWarning)
        if kwargs['mode'] == 0:
            chmin, chmax = xmin, xmax
            xmin, xmax = None, None
            spmin, spmax = tmin, tmax
            tmin, tmax = None, None
    nch, nsp = data.shape
    i0, i1, j0, j1 = _trimming_index(nch, nsp, dx=dx, fs=fs, xmin=xmin,
                                     xmax=xmax, chmin=chmin, chmax=chmax,
                                     tmin=tmin, tmax=tmax, spmin=spmin,
                                     spmax=spmax)

    return data[i0:i1, j0:j1].copy()


def padding(data, dn, reverse=False):
    """
    Pad DAS data with 0.

    :param data: numpy.ndarray. 2D DAS data to pad.
    :param dn: int or sequence of ints. Number of points to pad for both
        dimensions.
    :param reverse: bool. Set True to reverse the operation.
    :return: Padded data.
    """
    nch, nsp = data.shape
    if isinstance(dn, int):
        dn = (dn, dn)

    pad = (dn[0] // 2, dn[0] - dn[0] // 2, dn[1] // 2, dn[1] - dn[1] // 2)
    if reverse:
        return data[pad[0]:nch - pad[1], pad[2]:nsp - pad[3]]
    else:
        data_pd = np.zeros((nch + dn[0], nsp + dn[1]))
        data_pd[pad[0]:nch + pad[0], pad[2]:nsp + pad[2]] = data
        return data_pd


def time_integration(data, fs, domain='time', c=0):
    """
    Integrate DAS data in time.

    :param data: numpy.ndarray. 2D DAS data.
    :param fs: Sampling rate in Hz.
    :param c: float. A constant added to the result.
    :return: Integrated data.
    """
    if domain == 'time':
        return np.cumsum(data, axis=1) / fs + c
    elif domain in ['frequency', 'freq']:
        nsp = data.shape[1]
        freqs = rfftfreq(nsp, d=1/fs)
        spectrum = rfft(data, axis=1)
        H = np.zeros_like(freqs, dtype=complex)
        nonzero = freqs != 0
        H[nonzero] = 1 / (1j * 2 * np.pi * freqs[nonzero])
        return np.real(irfft(spectrum * H))


def time_differential(data, fs, domain='time', prepend=0):
    """
    Differentiate DAS data in time.

    :param data: numpy.ndarray. 2D DAS data.
    :param fs: Sampling rate in Hz.
    :param prepend: 'mean' or values to prepend to `data` along axis prior to
        performing the difference. 
    :return: Differentiated data.
    """
    if domain == 'time':
        if isinstance(prepend, str) and prepend == 'mean':
            prepend = np.mean(data, axis=1).reshape((-1, 1))
        return np.diff(data, axis=1, prepend=prepend) * fs
    elif domain in ['frequency', 'freq']:
        nsp = data.shape[1]
        freqs = rfftfreq(nsp, d=1./fs)
        spectrum = rfft(data, axis=1)
        H = 1j * 2 * np.pi * freqs
        return np.real(irfft(spectrum * H))


def distance_integration(data, dx, c=0):
    """
    Integrate DAS data in distance.

    :param data: numpy.ndarray. 2D DAS data.
    :param dx: Channel interval in m.
    :param c: float. A constant added to the result.
    :return: Integrated data.
    """
    return np.cumsum(data, axis=0) * dx + c
