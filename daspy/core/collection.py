"""Module for handling Collection objects.
Author: Minzhe Hu
Date: 2025.11.26
Email: hmz2018@mail.ustc.edu.cn"""

import os
import warnings
import pickle
import inspect
import numpy as np
from copy import copy, deepcopy
from tqdm import tqdm
from glob import glob
from datetime import datetime
from daspy.core.read import read
from daspy.core.section import Section
from daspy.core.dasdatetime import DASDateTime


class Collection(object):
    def __init__(self, fpath, ftype=None, file_format='auto', flength=None,
                 meta_from_file=True, timeinfo_slice=slice(None),
                 timeinfo_format=None, timeinfo_tz=None,
                 timeinfo_from_basename=True, **kwargs):
        """
        :param fpath: str or Sequence of str. File path(s) containing data.
        :param ftype: None or str. None for automatic detection, or 'pkl',
            'pickle', 'tdms', 'h5', 'hdf5', 'segy', 'sgy', 'npy'.
        :param file_format: Format in which the file is saved. Function is
            allowed to extract dataset and metadata.
        :type file_format: str or function
        :param flength: float. The duration of a single file in senconds.
        :param meta_from_file: bool or 'all'. False for manually set dt, dx, fs
            and gauge_length. True for extracting dt, dx, fs and gauge_length
            from first 2 file. 'all' for exracting and checking these metadata
            from all file.
        :param timeinfo_slice: slice. Slice for extracting start time from file
            name.
        :param timeinfo_format: str. Format for extracting start time from file
            name.
        :param timeinfo_tz: datetime.timezone. Time zone for extracting start
            time from file name.
        :param timeinfo_from_basename: bool. If True, timeinfo_format will use
            DASDateTime.strptime to basename of fpath.
        :param nch: int. Channel number.
        :param nsp: int. Sampling points of each file.
        :param dx: number. Channel interval in m.
        :param fs: number. Sampling rate in Hz.
        :param gauge_length: number. Gauge length in m.
        """
        if isinstance(fpath, (list, tuple)):
            self.flist = []
            for fp in fpath:
                self.flist.extend(glob(fp))
        else:
            self.flist = glob(fpath)
        if not len(self.flist):
            raise ValueError('No file input.')
        self.flist.sort()
        self.ftype = ftype
        self.file_format = file_format
        for key in ['nch', 'nsp', 'dx', 'fs', 'gauge_length']:
            if key in kwargs.keys():
                setattr(self, key, kwargs[key])
        if timeinfo_format is None and not meta_from_file:
            meta_from_file = True

        if meta_from_file == 'all':
            ftime = []
            metadata_list = []
            for f in self.flist:
                sec = read(f, ftype=ftype, file_format=file_format,
                           headonly=True)
                if not hasattr(sec, 'gauge_length'):
                    sec.gauge_length = None
                ftime.append(sec.start_time)
                metadata_list.append((sec.nch, sec.nsp, sec.dx, sec.fs,
                                      sec.gauge_length, sec.duration))

            if len(set(metadata_list)) > 1:
                warnings.warn('More than one kind of setting detected.')
            metadata = max(metadata_list, key=metadata_list.count)
            for i, key in enumerate(['nch', 'nsp', 'dx', 'fs', 'gauge_length']):
                if not hasattr(self, key):
                    setattr(self, key, metadata[i])
                if flength is None:
                    flength = metadata[-1]
            self.ftime = ftime
        elif meta_from_file:
            i = int(len(self.flist) > 1)
            sec = read(self.flist[i], ftype=ftype, file_format=file_format,
                       headonly=True)
            if timeinfo_format is None:
                if flength is None:
                    flength = sec.duration
                self.ftime = [sec.start_time + (j - i) * flength for j in
                            range(len(self))]
            if not hasattr(sec, 'gauge_length'):
                sec.gauge_length = None
            metadata = (sec.nch, sec.nsp, sec.dx, sec.fs, sec.gauge_length)
            for i, key in enumerate(['nch', 'nsp', 'dx', 'fs', 'gauge_length']):
                if not hasattr(self, key):
                    setattr(self, key, metadata[i])

        if not hasattr(self, 'ftime'):
            if timeinfo_from_basename:
                flist_use = [os.path.basename(f) for f in self.flist]
            else:
                flist_use = self.flist
            if timeinfo_tz is None:
                self.ftime = [DASDateTime.strptime(f[timeinfo_slice],
                    timeinfo_format) for f in flist_use]
            else:
                if '%z' in timeinfo_format.lower():
                    self.ftime = [DASDateTime.strptime(f[timeinfo_slice],
                        timeinfo_format).astimezone(timeinfo_tz) for f in
                        flist_use]
                else:
                    self.ftime = [DASDateTime.strptime(f[timeinfo_slice],
                        timeinfo_format).replace(tzinfo=timeinfo_tz) for f in
                        flist_use]

        self._sort()
        if flength is None:
            if len(self.flist) > 2:
                time_diff = np.round(np.diff(self.ftime[1:]).astype(float))
                flength_set, counts = np.unique(time_diff, return_counts=True)
                if len(flength_set) > 1:
                    warnings.warn('File start times are unevenly spaced. Data '
                                  'may not be continuous and self.flength may '
                                  'be incorrectly detected.')
                flength = flength_set[counts.argmax()]
            elif len(self.flist) == 2:
                flength = self.ftime[1] - self.ftime[0]
            else:
                flength = read(self.flist[0], ftype=ftype,
                               headonly=True).duration
        elif flength <= 0:
           raise ValueError('dt must > 0')
        
        self.flength = flength

    def __str__(self):
        if len(self) == 1:
            describe = f'       flist: {self.flist}\n'
        elif len(self) <= 5:
            describe = f'       flist: {len(self)} files\n' + \
                       f'              {self.flist}\n'
        else:
            describe = f'       flist: {len(self)} files\n' + \
                       f'              [{self[0]},\n' + \
                       f'               {self[1]},\n' + \
                       f'               ...,\n' + \
                       f'               {self[-1]}]\n'
            
        describe += f'       ftime: {self.start_time} to {self.end_time}\n' + \
                    f'     flength: {self.flength}\n'
        for key in ['nch', 'nsp', 'dx', 'fs', 'gauge_length']:
            if hasattr(self, key):
                long_key = key.rjust(12)
                value = getattr(self, key)
                describe += f'{long_key}: {value}\n'

        return describe

    __repr__ = __str__

    def __getitem__(self, i):
        return self.flist[i]

    def __len__(self):
        return len(self.flist)

    def _sort(self):
        sort = np.argsort(self.ftime)
        self.ftime = [self.ftime[i] for i in sort]
        self.flist = [self.flist[i] for i in sort]
        return self

    @property
    def start_time(self):
        return self.ftime[0]

    @property
    def end_time(self):
        return self.ftime[-1] + self.flength

    @property
    def duration(self):
        return self.end_time - self.start_time

    @property
    def file_size(self):
        return os.path.getsize(self[1])

    def copy(self):
        return deepcopy(self)

    def file_interruption(self, tolerance=0.5):
        time_diff = np.diff(self.ftime)
        return np.where(abs(time_diff - self.flength) > tolerance)[0]

    def select(self, start=None, end=None, readsec=False, tolerance=1,
               **kwargs):
        """
        Select a period of data.

        :param start, end: DASDateTime or int. Start and end time or index of
            required data.
        :param readsec: bool. If True, read as a instance of daspy.Section and
            return. If False, update self.flist.
        :param tolerance: float. The maximum error allowed between ftime and
            the actual file start time.
        :param ftype: None, str or function. None for automatic detection, or
            str to specify a type of 'pkl', 'pickle', 'tdms', 'h5', 'hdf5',
            'segy', 'sgy', or 'npy', or a function for read data and metadata.
            Only used when readsec=True.
        :param file_format: str. The format in which the file is saved. It
            could be name of the device manufacturer (e.g. 'Silixa'), device
            model (e.g. 'OptaSense QuantX'), file format standard (s.g.
            'AI4EPS'), organization (e.g. 'INGV') or dataset (e.g. 'FORESEE').
            Only used when readsec=True.
        :param dtype: str. The data type of the returned data. Only used when
            readsec=True.
        :param chmin, chmax, dch: int. Channel number range and step. Only used
            when readsec=True.
        :param xmin, xmax: float. Range of distance. Only used when
            readsec=True.
        :param tmin, tmax: float or DASDateTime. Range of time. Only used when
            readsec=True.
        :param spmin, spmax: int. Sampling point range. Only used when
            readsec=True.
        """
        if start is None:
            start = 0
        if end is None:
            end = len(self.flist)
        if 'stime' in kwargs.keys():
            start = kwargs.pop('stime')
            warnings.warn('In future versions, the parameter \'stime\' will be '
                          'replaced by \'start\'.')
        if 'etime' in kwargs.keys():
            end = kwargs.pop('etime')
            warnings.warn('In future versions, the parameter \'etime\' will be '
                          'replaced by \'end\'.')

        if start is None:
            if 'tmin' in kwargs.keys():
                start = kwargs['tmin']
            else:
                start = 0
        if end is None:
            if 'tmax' in kwargs.keys():
                end = kwargs['tmax']
            else:
                end = len(self)

        if isinstance(start, datetime):
            for i, ftime in enumerate(self.ftime):
                if ftime > start - tolerance:
                    i -= 1
                    break
                elif ftime == start - tolerance:
                    break
            s = max(i, 0)
        else:
            s = int(start)

        if isinstance(end, datetime):
            for i, ftime in enumerate(self.ftime[s:]):
                if ftime >= end + tolerance:
                    i -= 1
                    break
            e = s + i + 1
        else:
            e = int(end)

        flist = self.flist[s:e]
        if len(flist) == 0:
            warnings.warn('No valid data was selected.')
            return None

        if readsec:
            kwargs.setdefault('ftype', self.ftype)
            kwargs.setdefault('file_format', self.file_format)
            tmin = start if isinstance(start, datetime) else None
            tmax = end if isinstance(end, datetime) else None
            if len(flist) == 1:
                sec = read(flist[0], tmin=tmin, tmax=tmax, **kwargs)
            else:
                sec = read(flist[0], tmin=tmin-tolerance, **kwargs)
                for f in flist[1:-1]:
                    sec += read(f, **kwargs)
                sec += read(flist[-1], tmax=tmax+tolerance, **kwargs)
                sec.trimming(tmin=tmin, tmax=tmax)
            return sec
        else:
            self.flist = flist
            self.ftime = self.ftime[s:e]
            return self

    def read(self, **kwargs):
        return self.select(readsec=True, **kwargs)

    def continuous_acquisition(self):
        index = self.file_interruption()
        index = [-1] + index.tolist() + [len(self)-1]
        coll_list = []
        for i in range(len(index) - 1):
            coll = self.copy().select(start=index[i]+1, end=index[i+1]+1)
            coll_list.append(coll)
        return coll_list

    def _optimize_for_continuity(self, operations):
        method_list = []
        kwargs_list = []
        operations = deepcopy(operations)
        fs = self.fs
        if not isinstance(operations[0], (list, tuple)):
            operations = [operations]
        for opera in operations:
            method, kwargs = opera
            if method == 'downsampling':
                tint = kwargs.get('tint')
                if tint is None and kwargs.get('fs') is not None:
                    tint = round(fs / kwargs['fs'])
                if_filter = (not tint or tint <= 1 or
                             not kwargs.get('lowpass_filter', True))
                if if_filter:
                    method_list.append('downsampling')
                    kwargs_list.append(kwargs)
                else:
                    method_list.extend(['lowpass_cheby_2', 'downsampling'])
                    kwargs['lowpass_filter'] = False
                    kwargs0 = dict(freq=fs/2/tint, zi=0)
                    kwargs_list.extend([kwargs0, kwargs])
                if tint and tint > 1:
                    fs /= tint
            else:
                if method in ['taper', 'cosine_taper']:
                    kwargs.setdefault('side', 'both')
                elif method in ['bandpass', 'bandstop', 'lowpass', 'highpass',
                                'lowpass_cheby_2']:
                    kwargs.setdefault('zi', 0)
                elif method == 'resampling':
                    if kwargs.get('final', False):
                        raise ValueError('Collection manages resampling finalization')
                    if kwargs.get('zi') is None:
                        kwargs['zi'] = 0
                    fs = kwargs['fs']

                method_list.append(method)
                kwargs_list.append(kwargs)
        return method_list, kwargs_list

    def _kwargs_initialization(self, method_list, kwargs_list):
        for j, method in enumerate(method_list):
            if method == 'time_integration':
                kwargs_list[j]['c'] = 0
            elif method == 'time_differential':
                kwargs_list[j]['prepend'] = 0
            elif method in ['bandpass', 'bandstop', 'lowpass',
                            'highpass', 'lowpass_cheby_2', 'resampling']:
                kwargs_list[j]['zi'] = 0

    def _resampling_sections(self, method_list, kwargs_list, tolerance,
                             read_kwargs):
        """Yield nonempty processed blocks, finalizing FIR tails at gaps."""
        filters = ('bandpass', 'bandstop', 'lowpass', 'highpass',
                   'lowpass_cheby_2')
        templates = {}
        pending = None
        previous = None

        def apply(sec, start=0, index=0):
            for j in range(start, len(method_list)):
                if sec.nsp == 0:
                    break
                method, kwargs = method_list[j], kwargs_list[j]
                if method in ('taper', 'cosine_taper'):
                    if not ((index == 0 and kwargs['side'] != 'right') or
                            (index == len(self) - 1 and
                             kwargs['side'] != 'left')):
                        continue
                if method == 'resampling':
                    template = copy(sec)
                    template.data = sec.data[:, :0].copy()
                    templates[j] = template
                if method == 'time_differential':
                    last = sec.data[:, -1:].copy()
                out = getattr(sec, method)(**kwargs)
                if method == 'time_integration':
                    kwargs['c'] = sec.data[:, -1:].copy()
                elif method == 'time_differential':
                    kwargs['prepend'] = last
                elif method in filters or method == 'resampling':
                    kwargs['zi'] = out
            return sec

        def finish():
            nonlocal pending
            # A tail from an upstream resampler first passes through the
            # remaining pipeline, before downstream resamplers are finalized.
            for j, method in enumerate(method_list):
                state = kwargs_list[j].get('zi')
                if method != 'resampling' or not isinstance(state, dict):
                    continue
                if j not in templates or state['finished']:
                    continue
                sec = copy(templates[j])
                sec.start_time = state['section_next_time']
                kwargs = dict(kwargs_list[j], final=True)
                kwargs_list[j]['zi'] = sec.resampling(**kwargs)
                sec = apply(sec, start=j + 1, index=len(self) - 1)
                if sec.nsp:
                    pending = ((pending[0] + sec, pending[1]) if pending else
                               (sec, self[-1]))
            result = pending
            pending = None
            templates.clear()
            self._kwargs_initialization(method_list, kwargs_list)
            return result

        options = dict(file_format=self.file_format)
        options.update(read_kwargs)
        for i in tqdm(range(len(self))):
            f = self[i]
            try:
                if os.path.getsize(f) == 0:
                    raise ValueError('empty file')
                sec = read(f, ftype=self.ftype, **options)
                if sec.size == 0:
                    raise ValueError('empty data')
            except Exception as exc:
                warnings.warn(f'Error reading {f}: {exc}. Continuous data is '
                              'interrupted here.')
                result = finish()
                if result is not None:
                    yield result
                yield None, None
                previous = None
                continue
            signature = (sec.fs, sec.dx, sec.nch, sec.start_channel,
                         sec.start_distance, getattr(sec, 'gauge_length', None),
                         sec.data.dtype, sec.scale,
                         getattr(sec, 'data_type', None))
            if previous is not None and (
                    signature != previous[1] or
                    abs(sec.start_time - previous[0]) >
                    min(tolerance, 0.5 / sec.fs)):
                warnings.warn(f'Acquisition gap or metadata change before {f}; '
                              'finalizing and restarting the resampling stream.')
                result = finish()
                if result is not None:
                    yield result
                yield None, None
            previous = sec.end_time, signature
            sec = apply(sec, index=i)
            if sec.nsp:
                if pending is not None:
                    yield pending
                pending = sec, f
        result = finish()
        if result is not None:
            yield result

    def _process_resampling(self, method_list, kwargs_list, savepath, merge,
                            suffix, ftype, dtype, file_format, tolerance,
                            read_kwargs):
        """Save streamed blocks, attaching the final tail to the last block."""
        count = 0
        for sec, source in self._resampling_sections(
                method_list, kwargs_list, tolerance, read_kwargs):
            if sec is None:
                if count:
                    merged.save(filepath, ftype=ftype, file_format=file_format,
                                dtype=dtype)
                    count = 0
                continue
            if count and (sec.fs != merged.fs or sec.dx != merged.dx or
                          sec.nch != merged.nch or
                          abs(sec.start_time - merged.end_time) >
                          min(tolerance, 0.5 / sec.fs)):
                merged.save(filepath, ftype=ftype, file_format=file_format,
                            dtype=dtype)
                count = 0
            if not count:
                merged = sec
                stem, ext = os.path.splitext(os.path.basename(source))
                if ftype is not None:
                    ext = '.' + ftype.lstrip('.')
                filepath = os.path.join(savepath, stem + suffix + ext)
            else:
                merged += sec
            count += 1
            if count == merge:
                merged.save(filepath, ftype=ftype, file_format=file_format,
                            dtype=dtype)
                count = 0
        if count:
            merged.save(filepath, ftype=ftype, file_format=file_format,
                        dtype=dtype)

    def _section_method_parameters(self, method):
        func = getattr(Section, method)
        sig = inspect.signature(func)
        parameters = {
            name for name, param in sig.parameters.items()
            if name != 'self' and param.kind in [
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY]
        }

        for line in (func.__doc__ or '').splitlines():
            line = line.strip()
            if line.startswith(':param '):
                names = line[7:].split(':', 1)[0].replace(' ', '')
                parameters.update(name for name in names.split(',') if name)
        return parameters

    def _split_process_kwargs(self, method, kwargs):
        operation_parameters = self._section_method_parameters(method)
        operation_kwargs = {
            key: value for key, value in kwargs.items()
            if key in operation_parameters
        }
        read_kwargs = {
            key: value for key, value in kwargs.items()
            if key not in operation_parameters
        }
        return operation_kwargs, read_kwargs

    def process(self, operations, savepath='./processed', merge=1,
                suffix='_pro', ftype=None, dtype=None, file_format='auto',
                save_operations=False, tolerance=0.5, **read_kwargs):
        """
        :param operations: list or None. Each element of operations list
            should be [str of method name, dict of kwargs]. None for read
            files related to operations in savepath.
        :param savepath: str. Path to save processed files.
        :param merge: int or str. int for merge several processed files into 1.
            'all' for merge all files.
        :param suffix: str. Suffix for processed files.
        :param ftype: None or str. File format for saving. None for automatic
            detection, or 'pkl', 'pickle', 'tdms', 'h5', 'hdf5', 'segy', 'sgy',
            'npy'.
        :param file_format: Format in which the file is saved.
        :type file_format: str or function
        :param dtype: str. The data type of the saved data.
        :param save_operations: bool. If True, save the operations to
            method_list.pkl and kwargs_list.pkl in savepath.
        :param tolerance: float. Tolerance for checking continuity of data.
        :param read_kwargs: dict. Paramters for read function.

        An operation ``['resampling', {'fs': 200}]`` automatically carries
        FIR context and rational sampling phase between consecutive files.
        The delayed tail is flushed at the collection end, acquisition gaps,
        unreadable/empty files and changes in input sampling/spatial metadata.
        Streams restart after interruptions. Timing continuity for resampling
        is limited to half an input sample or ``tolerance``, whichever is
        smaller. Only constant boundary padding is supported in this mode.
        Output block lengths and start times can move across input-file
        boundaries; the last block includes the final tail. No empty files
        are written. ``merge`` counts nonempty output blocks in this mode.
        """
        os.makedirs(savepath, exist_ok=True)
        method_file = os.path.join(savepath, 'method_list.pkl')
        kwargs_file = os.path.join(savepath, 'kwargs_list.pkl')
        if operations is None:
            if (not os.path.exists(method_file)) or \
                (not os.path.exists(kwargs_file)):
                raise ValueError('No operations input and no method_list.pkl '
                                 'and kwargs_list.pkl found in savepath.')
            with open(os.path.join(savepath, 'method_list.pkl'), 'rb') as f:
                method_list = pickle.load(f)
            with open(os.path.join(savepath, 'kwargs_list.pkl'), 'rb') as f:
                kwargs_list = pickle.load(f)
        else:
            method_list, kwargs_list = self._optimize_for_continuity(operations)
        if merge == 'all' or merge > len(self):
            merge = len(self)
        m = 0
        try:
            if 'resampling' in method_list:
                self._process_resampling(
                    method_list, kwargs_list, savepath, merge, suffix, ftype,
                    dtype, file_format, tolerance, read_kwargs)
            iterator = [] if 'resampling' in method_list else tqdm(range(len(self)))
            for i in iterator:
                f = self[i]
                if os.path.getsize(f) == 0:
                    warnings.warn(f'{f} is an empty file. Continuous data is '
                                  'interrupted here.')
                    if m > 0:
                        sec_merge.save(filepath, file_format=file_format,
                                       dtype=dtype)
                        m = 0
                    self._kwargs_initialization(method_list, kwargs_list)
                    continue
                try:
                    sec = read(f, ftype=self.ftype, **read_kwargs)
                    if sec.data.size == 0:
                        if m > 0:
                            sec_merge.save(filepath, ftype=ftype,
                                           file_format=file_format, dtype=dtype)
                            m = 0
                        self._kwargs_initialization(method_list, kwargs_list)
                        continue
                except Exception as e:
                    warnings.warn(f'Error reading {f}: {e}. Continuous data is '
                                  'interrupted here.')
                    if m > 0:
                        sec_merge.save(filepath, ftype=ftype,
                                       file_format=file_format, dtype=dtype)
                        m = 0
                    self._kwargs_initialization(method_list, kwargs_list)
                    continue
                for j, method in enumerate(method_list):
                    if method in ['taper', 'cosine_taper']:
                        if not ((i==0 and kwargs_list[j]['side'] != 'right') or
                                (i == len(self) - 1 and kwargs_list[j]['side']
                                 != 'left')):
                            continue
                    out = getattr(sec, method)(**kwargs_list[j])
                    if method == 'time_integration':
                        kwargs_list[j]['c'] = sec.data[:, -1].copy()
                    elif method == 'time_differential':
                        kwargs_list[j]['prepend'] = sec.data[:, -1].copy()
                    elif method in ['bandpass', 'bandstop', 'lowpass',
                                    'highpass', 'lowpass_cheby_2']:
                        kwargs_list[j]['zi'] = out
                
                if m == 0:
                    sec_merge = sec
                    f0, f1 = os.path.splitext(os.path.basename(f))
                    f1 = f1 if ftype is None else ftype
                    filepath = os.path.join(savepath, f0+suffix+f1)
                elif abs(sec_merge.end_time - sec.start_time) <= tolerance:
                    sec_merge += sec
                else:
                    warnings.warn(f'The start time of {f} does not correspond '
                                  'to the end time of the previous file. '
                                  'Continuous data is interrupted here.')
                    sec_merge.save(filepath, ftype=ftype,
                                   file_format=file_format, dtype=dtype)
                    sec_merge = sec
                    f0, f1 = os.path.splitext(os.path.basename(f))
                    f1 = f1 if ftype is None else ftype
                    filepath = os.path.join(savepath, f0+suffix+f1)
                    m = 0
                m += 1
                if m == merge:
                    sec_merge.save(filepath, ftype=ftype,
                                   file_format=file_format, dtype=dtype)
                    m = 0
            if m > 0:
                sec_merge.save(filepath, ftype=ftype, file_format=file_format,
                               dtype=dtype)
        except KeyboardInterrupt as e:
            with open(method_file, 'wb') as f:
                pickle.dump(method_list, f)
            with open(kwargs_file, 'wb') as f:
                pickle.dump(kwargs_list, f)
            print(f'Process interrupted. Saving method_list and kwargs_list.')
            raise e
        else:
            if save_operations:
                with open(method_file, 'wb') as f:
                    pickle.dump(method_list, f)
                with open(kwargs_file, 'wb') as f:
                    pickle.dump(kwargs_list, f)
                print(f'Operations saved to {method_file} and {kwargs_file}.')
            else:
                if os.path.exists(method_file):
                    os.remove(method_file)
                if os.path.exists(kwargs_file):
                    os.remove(kwargs_file)

    def time_integration(self, savepath='./processed', merge=1,
                         suffix=f'_time_integration', ftype=None, dtype=None,
                         file_format='auto', save_operations=False,
                         tolerance=0.5, **kwargs):
        """
        Time integration of data.
        """
        operation_kwargs, read_kwargs = self._split_process_kwargs(
            'time_integration', kwargs)
        self.process([['time_integration', operation_kwargs]], savepath=savepath,
                     merge=merge, suffix=suffix, ftype=ftype, dtype=dtype,
                     file_format=file_format, save_operations=save_operations,
                     tolerance=tolerance, **read_kwargs)

    def time_differential(self, savepath='./processed', merge=1,
                          suffix=f'_time_differential', ftype=None, dtype=None,
                          file_format='auto', save_operations=False,
                          tolerance=0.5, **kwargs):
        """
        Time differential of data.
        """
        operation_kwargs, read_kwargs = self._split_process_kwargs(
            'time_differential', kwargs)
        self.process([['time_differential', operation_kwargs]], savepath=savepath,
                     merge=merge, suffix=suffix, ftype=ftype, dtype=dtype,
                     file_format=file_format, save_operations=save_operations,
                     tolerance=tolerance, **read_kwargs)

    def downsampling(self, savepath='./processed', merge=1,
                     suffix=f'_downsampling', ftype=None, dtype=None,
                     file_format='auto', save_operations=False, tolerance=0.5,
                     **kwargs):
        """
        Process and save collection files using integer-factor downsampling.

        :param savepath: Output directory.
        :type savepath: str
        :param merge: Number of processed files to merge, or ``'all'``.
        :type merge: int or str
        :param suffix: Suffix appended to output filenames.
        :type suffix: str
        :param ftype: Output type; None infers the input type.
        :type ftype: str or None
        :param dtype: Optional output dtype passed to the writer.
        :param file_format: Output layout passed to the writer.
        :param save_operations: Save the processing-operation description.
        :type save_operations: bool
        :param tolerance: Allowed timing error in seconds when deciding
            whether input files are continuous.
        :type tolerance: float
        :param kwargs: Processing and reader keyword arguments. Use integer
            ``tint`` for temporal decimation, ``xint`` for spatial reduction,
            ``stack`` for spatial averaging, and ``lowpass_filter`` to control
            the anti-aliasing filter. Other reader options are forwarded to
            :func:`daspy.read`.
        :return: None. Results are written to ``savepath``.

        This uses :meth:`process`, retaining IIR state across continuous
        files when filtering is enabled. A factor of 12 changes 2500 Hz to
        208.33333333333334 Hz, not 200 Hz. For exact rational resampling use
        :meth:`resampling`, which preserves FIR context and sampling phase.

        .. code-block:: python

           coll.downsampling(tint=12, savepath="processed", suffix="_ds12")
        """
        operation_kwargs, read_kwargs = self._split_process_kwargs(
            'downsampling', kwargs)
        self.process([['downsampling', operation_kwargs]], savepath=savepath,
                     merge=merge, suffix=suffix, ftype=ftype, dtype=dtype,
                     file_format=file_format, save_operations=save_operations,
                     tolerance=tolerance, **read_kwargs)

    def resampling(self, fs, savepath='./processed', merge=1,
                   suffix='_resampling', ftype=None, dtype=None,
                   file_format='auto', save_operations=False, tolerance=0.5,
                   **kwargs):
        """
        Continuously resample and save files with polyphase FIR filtering.

        :param fs: Target sampling rate in Hz, for example 200.
        :param savepath: Output directory.
        :param merge: Number of nonempty output blocks to merge, or ``'all'``.
        :param suffix: Suffix appended to output filenames.
        :param ftype: Output file type, or None to retain the input extension.
        :param dtype: Optional output dtype passed to the writer.
        :param file_format: Output file layout passed to the writer.
        :param save_operations: Save the operation description after processing.
        :param tolerance: Maximum timing tolerance in seconds. Resampling also
            requires agreement within half an input sample.
        :param kwargs: Options for :meth:`daspy.Section.resampling`, including
            ``window`` and constant ``cval``, and reader options such as
            ``chmin``/``chmax``. ``zi`` and ``final`` are managed by the pipeline.
        :return: None. Results are written to ``savepath``.

        FIR history and rational sampling phase are retained across files.
        The default filter needs about 50 ms future context for 2400/2500
        to 200 Hz. The final tail is included, and gaps start a new stream.
        See :meth:`process` for block boundaries and interruption handling.

        .. code-block:: python

           coll.resampling(fs=200, savepath="processed", suffix="_200Hz")
        """
        operation_kwargs, read_kwargs = self._split_process_kwargs(
            'resampling', kwargs)
        operation_kwargs['fs'] = fs
        self.process([['resampling', operation_kwargs]], savepath=savepath,
                     merge=merge, suffix=suffix, ftype=ftype, dtype=dtype,
                     file_format=file_format, save_operations=save_operations,
                     tolerance=tolerance, **read_kwargs)

    def bandpass(self, savepath='./processed', merge=1,
                 suffix=f'_bandpass', ftype=None, dtype=None,
                 file_format='auto', save_operations=False, tolerance=0.5,
                 **kwargs):
        """
        Bandpass filtering of data.
        """
        operation_kwargs, read_kwargs = self._split_process_kwargs(
            'bandpass', kwargs)
        self.process([['bandpass', operation_kwargs]], savepath=savepath,
                     merge=merge, suffix=suffix, ftype=ftype, dtype=dtype,
                     file_format=file_format, save_operations=save_operations,
                     tolerance=tolerance, **read_kwargs)

    def bandstop(self, savepath='./processed', merge=1,
                 suffix=f'_bandstop', ftype=None, dtype=None,
                 file_format='auto', save_operations=False, tolerance=0.5,
                 **kwargs):
        """
        Bandstop filtering of data.
        """
        operation_kwargs, read_kwargs = self._split_process_kwargs(
            'bandstop', kwargs)
        self.process([['bandstop', operation_kwargs]], savepath=savepath,
                     merge=merge, suffix=suffix, ftype=ftype, dtype=dtype,
                     file_format=file_format, save_operations=save_operations,
                     tolerance=tolerance, **read_kwargs)

    def lowpass(self, savepath='./processed', merge=1,
                suffix=f'_lowpass', ftype=None, dtype=None,
                file_format='auto', save_operations=False, tolerance=0.5,
                **kwargs):
        """
        Lowpass filtering of data.
        """
        operation_kwargs, read_kwargs = self._split_process_kwargs(
            'lowpass', kwargs)
        self.process([['lowpass', operation_kwargs]], savepath=savepath,
                     merge=merge, suffix=suffix, ftype=ftype, dtype=dtype,
                     file_format=file_format, save_operations=save_operations,
                     tolerance=tolerance, **read_kwargs)

    def highpass(self, savepath='./processed', merge=1,
                 suffix=f'_highpass', ftype=None, dtype=None,
                 file_format='auto', save_operations=False, tolerance=0.5,
                 **kwargs):
        """
        Highpass filtering of data.
        """
        operation_kwargs, read_kwargs = self._split_process_kwargs(
            'highpass', kwargs)
        self.process([['highpass', operation_kwargs]], savepath=savepath,
                     merge=merge, suffix=suffix, ftype=ftype, dtype=dtype,
                     file_format=file_format, save_operations=save_operations,
                     tolerance=tolerance, **read_kwargs)

    def lowpass_cheby_2(self, savepath='./processed', merge=1,
                        suffix=f'_lowpass_cheby_2', ftype=None, dtype=None,
                        file_format='auto', save_operations=False,
                        tolerance=0.5, **kwargs):
        """
        Lowpass Chebyshev type II filtering of data.
        """
        operation_kwargs, read_kwargs = self._split_process_kwargs(
            'lowpass_cheby_2', kwargs)
        self.process([['lowpass_cheby_2', operation_kwargs]], savepath=savepath,
                     merge=merge, suffix=suffix, ftype=ftype, dtype=dtype,
                     file_format=file_format, save_operations=save_operations,
                     tolerance=tolerance, **read_kwargs)
