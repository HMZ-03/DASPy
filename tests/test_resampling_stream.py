"""Streaming FIR continuity, timing and file-pipeline regressions."""
import pickle

import numpy as np
import pytest
from scipy.signal import firwin

from daspy import Collection, DASDateTime, Section, read
from daspy.basic_tools import resampling


@pytest.mark.parametrize('fs,target', [(2400, 200), (2500, 200),
                                     (200, 2500), (200, 200)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.complex64,
                                  np.int32])
def test_arbitrary_blocks_equal_whole_array(fs, target, dtype):
    rng = np.random.default_rng(7)
    x = (rng.normal(size=(3, 7013)) * 100).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        x += 1j * rng.normal(size=x.shape).astype(dtype)
    bounds = np.unique(np.r_[0, 1, 2, 3, 7, 10, 13,
                             rng.integers(0, x.shape[-1], 67), x.shape[-1]])
    state, outputs = 0, []
    for a, b in zip(bounds[:-1], bounds[1:]):
        y, state = resampling(x[:, a:b], fs, target, zi=state)
        outputs.append(y)
        # Serializing the state must not change continuation behavior.
        state = pickle.loads(pickle.dumps(state))
        assert state['buffer_start'] % state['down'] == 0
        assert state['buffer'].shape[-1] < 50 * max(
            state['up'], state['down'])
    y, state = resampling(x[:, :0], fs, target, zi=state, final=True)
    outputs.append(y)
    actual = np.concatenate(outputs, axis=-1)
    np.testing.assert_array_equal(actual, resampling(x, fs, target))
    assert state['finished'] and state['buffer'].size == 0


@pytest.mark.parametrize('window', [('kaiser', 8), 'hann',
                                   firwin(63, 0.05), np.arange(10.) / 45])
@pytest.mark.parametrize('cval', [None, 2.0])
def test_custom_fir_and_padding_one_dimensional(window, cval):
    x = np.random.default_rng(8).normal(size=311)
    state, outputs = 0, []
    for i, block in enumerate(np.array_split(x, 39)):
        y, state = resampling(block, 2500, 200, window=window, cval=cval,
                              zi=state, final=i == 38)
        outputs.append(y)
    np.testing.assert_array_equal(
        np.concatenate(outputs), resampling(x, 2500, 200,
                                            window=window, cval=cval))


def test_state_is_not_mutated_and_settings_are_checked():
    x = np.ones((2, 137))
    _, state = resampling(x, 2500, 200, zi=0)
    snapshot = pickle.dumps(state)
    resampling(x, 2500, 200, zi=state)
    assert pickle.dumps(state) == snapshot
    for block, fs, target, kwargs in [
        (x, 2400, 200, {}), (x, 2500, 100, {}),
        (x[:1], 2500, 200, {}), (x.astype('float32'), 2500, 200, {}),
        (x, 2500, 200, {'window': 'hann'}),
        (x, 2500, 200, {'cval': 1}),
    ]:
        with pytest.raises(ValueError, match='unchanged'):
            resampling(block, fs, target, zi=state, **kwargs)
    assert pickle.dumps(state) == snapshot
    _, final = resampling(x, 2500, 200, zi=state, final=True)
    with pytest.raises(ValueError, match='finalized'):
        resampling(x, 2500, 200, zi=final)
    with pytest.raises(ValueError, match='constant'):
        resampling(x, 2500, 200, zi=0, padtype='line')
    with pytest.raises(ValueError, match='final requires'):
        resampling(x, 2500, 200, final=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.complex64, np.int32])
def test_transposed_h5_layout_matches_scipy(dtype):
    x = np.asfortranarray(np.random.default_rng(8).normal(size=(9, 7013)).astype(dtype))
    a, state = resampling(x[:, :3199], 2500, 200, zi=0)
    assert state['buffer'].flags.c_contiguous
    b, state = resampling(x[:, 3199:], 2500, 200, zi=state, final=True)
    np.testing.assert_array_equal(np.concatenate((a, b), axis=-1),
                                  resampling(x, 2500, 200))


def test_section_timestamps_and_empty_final_tail():
    x = np.random.default_rng(3).normal(size=(2, 1331))
    origin = DASDateTime(2026, 1, 24, 10, 37, 0)
    state, outputs, next_time = 0, [], origin
    for a, b in [(0, 1), (1, 101), (101, 713), (713, 1331), (1331, 1331)]:
        sec = Section(x[:, a:b], 9.6, 2500, start_time=origin + a / 2500,
                      start_channel=719, start_distance=6902.4,
                      gauge_length=19.2)
        state = sec.resampling(200, zi=state, final=a == b)
        assert abs(sec.start_time - next_time) < 1e-6
        assert sec.fs == 200 and sec.start_channel == 719 and sec.dx == 9.6
        next_time = sec.end_time
        outputs.append(sec.data)
    np.testing.assert_array_equal(np.concatenate(outputs, axis=-1),
                                  resampling(x, 2500, 200))


def test_section_rejects_gap_before_mutating():
    first = Section(np.ones((2, 1000)), 10, 2500, start_time=0)
    state = first.resampling(200, zi=0)
    sec = Section(np.ones((2, 1000)), 10, 2500, start_time=1)
    with pytest.raises(ValueError, match='consecutive'):
        sec.resampling(200, zi=state)
    assert sec.fs == 2500 and sec.nsp == 1000 and sec.start_time == 1


def make_files(tmp_path, chunks, fs=2500, gap_at=None, empty_at=None,
               corrupt_at=None, change_fs_at=None):
    folder = tmp_path / 'raw'
    folder.mkdir()
    start = DASDateTime(2026, 1, 24, 10, 37, 0)
    paths = []
    for i, x in enumerate(chunks):
        if i == gap_at:
            start += 2
        if i == change_fs_at:
            fs = 2400
        path = folder / f'{i:03d}.h5'
        sec = Section(x.copy(), 9.6, fs, start_time=start,
                      gauge_length=19.2)
        sec.save(str(path))
        if i == empty_at:
            path.write_bytes(b'')
        if i == corrupt_at:
            path.write_bytes(b'not an HDF5 file')
        paths.append(str(path))
        start += x.shape[-1] / fs
    return paths


def load_outputs(folder):
    return sorted((read(str(p)) for p in folder.glob('*.h5')),
                  key=lambda s: s.start_time)


@pytest.mark.parametrize('merge', [1, 2, 'all'])
def test_collection_real_h5_files_and_uneven_blocks(tmp_path, merge):
    x = np.random.default_rng(6).normal(size=(3, 13133))
    chunks = np.split(x, [1, 13, 101, 712, 8999], axis=-1)
    paths = make_files(tmp_path, chunks)
    coll = Collection(paths, meta_from_file='all')
    operations = [['resampling', {'fs': 200}]]
    folder = tmp_path / 'out'
    coll.process(operations, savepath=folder, merge=merge, ftype='h5')
    assert operations == [['resampling', {'fs': 200}]]
    outputs = load_outputs(folder)
    assert outputs
    np.testing.assert_array_equal(np.concatenate([s.data for s in outputs],
                                                 axis=-1),
                                  resampling(x, 2500, 200))
    for a, b in zip(outputs[:-1], outputs[1:]):
        assert abs(a.end_time - b.start_time) < 1e-6
    assert outputs[0].start_time == read(paths[0]).start_time
    assert all(s.nsp > 0 and s.fs == 200 for s in outputs)


@pytest.mark.parametrize('kind', ['gap', 'empty', 'corrupt', 'rate'])
def test_collection_flushes_and_restarts_at_interruptions(tmp_path, kind):
    chunks = list(np.random.default_rng(9).normal(size=(5, 2, 1031)))
    options = {'gap': {'gap_at': 2}, 'empty': {'empty_at': 2},
               'corrupt': {'corrupt_at': 2}, 'rate': {'change_fs_at': 2}}
    paths = make_files(tmp_path, chunks, **options[kind])
    # Constructor inference is deliberately independent of the damaged file.
    coll = Collection(paths)
    folder = tmp_path / 'out'
    with pytest.warns(UserWarning, match='interrupt|gap|metadata'):
        coll.resampling(fs=200, savepath=folder, merge='all')
    outputs = load_outputs(folder)
    assert len(outputs) == 2
    left = np.concatenate(chunks[:2], axis=-1)
    right = np.concatenate(chunks[3:] if kind in ('empty', 'corrupt') else
                           chunks[2:], axis=-1)
    np.testing.assert_array_equal(outputs[0].data, resampling(left, 2500, 200))
    np.testing.assert_array_equal(outputs[1].data,
                                  resampling(right, 2400 if kind == 'rate'
                                             else 2500, 200))


@pytest.mark.parametrize('chain', ['filters', 'two_resamplers', 'integrate',
                                  'differentiate'])
def test_pipeline_states_before_and_after_resampling(tmp_path, chain):
    x = np.random.default_rng(11).normal(size=(2, 8113))
    paths = make_files(tmp_path, np.split(x, [1, 731, 3987], axis=-1))
    coll = Collection(paths, meta_from_file='all')
    expected = read(paths[0])
    expected.data = x
    if chain == 'filters':
        operations = [['lowpass', {'freq': 80}], ['resampling', {'fs': 200}],
                      ['highpass', {'freq': 3}]]
        expected.lowpass(80, zi=0)
        expected.resampling(200)
        expected.highpass(3, zi=0)
    elif chain == 'two_resamplers':
        operations = [['resampling', {'fs': 333}],
                      ['resampling', {'fs': 200}]]
        expected.resampling(333).resampling(200)
    elif chain == 'integrate':
        operations = [['resampling', {'fs': 200}], ['time_integration', {}]]
        expected.resampling(200).time_integration()
    else:
        operations = [['resampling', {'fs': 200}], ['time_differential', {}]]
        expected.resampling(200).time_differential()
    folder = tmp_path / 'out'
    coll.process(operations, savepath=folder, merge='all')
    [actual] = load_outputs(folder)
    np.testing.assert_allclose(actual.data, expected.data, atol=1e-12,
                               rtol=1e-12)
    assert actual.start_time == expected.start_time and actual.fs == 200


def test_collection_convenience_reader_options(tmp_path):
    x = np.random.default_rng(12).normal(size=(4, 2311))
    paths = make_files(tmp_path, np.split(x, [733, 1001], axis=-1))
    coll = Collection(paths, meta_from_file='all')
    folder = tmp_path / 'out'
    coll.resampling(200, savepath=folder, merge='all', chmin=1, chmax=3)
    [actual] = load_outputs(folder)
    np.testing.assert_array_equal(actual.data, resampling(x[1:3], 2500, 200))


def test_downsampling_fs_optimizer_uses_current_rate_and_does_not_mutate():
    coll = Collection.__new__(Collection)
    coll.fs = 2500
    operations = [['resampling', {'fs': 1000}],
                  ['downsampling', {'fs': 200}]]
    methods, kwargs = coll._optimize_for_continuity(operations)
    assert methods == ['resampling', 'lowpass_cheby_2', 'downsampling']
    assert kwargs[1]['freq'] == 100
    assert operations == [['resampling', {'fs': 1000}],
                          ['downsampling', {'fs': 200}]]
