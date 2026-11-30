"""
Covers SAMScan core behaviour: integrity across loads, time index, images,
zero-copy views and indexing, downsample, align_zgate, spatial/temporal
selection, handler_from_data and io, labels, copy semantics, spectral
methods, header round trips, lazy loading and volt calibration.

Input validation that lives in C++ is tested in the C++ suite; tests here
only check errors raised by the Python layer or the bindings themselves.
"""

import numpy as np
import pytest

import samcore
from samcore import SAMHeader, SAMLabels, SAMScan

from conftest import H5_PATH, needs_data


# ── integrity / time / images ────────────────────────────────────────────────

@needs_data
def test_integrity(h5):
    h5_again = SAMScan(H5_PATH)
    assert h5.nlines == h5_again.nlines
    assert h5.cols == h5_again.cols
    assert h5.data.shape == h5_again.data.shape
    for f_ in ("nlines", "scanspline", "samplerate", "scanlen", "tzero",
               "quality", "resolution"):
        assert getattr(h5.header, f_) == getattr(h5_again.header, f_)
    assert h5.samplespacing == h5_again.samplespacing
    np.testing.assert_array_equal(h5.data, h5_again.data)


@needs_data
def test_time_index(h5):
    time_index = h5.timescale
    assert len(time_index) == h5.scanlen
    # end-exclusive: t[i] = tzero + i * samplespacing
    assert np.isclose(time_index[0], h5.header.tzero)
    assert np.isclose(time_index[-1],
                      h5.header.tzero + (h5.scanlen - 1) * h5.samplespacing)
    assert np.allclose(np.diff(time_index), h5.samplespacing)
    assert np.all(np.diff(time_index) > 0)


def test_sample_time_conversions():
    data = np.zeros((2, 16), dtype=np.int8)
    header = SAMHeader(scanspline=1, nlines=2, scanlen=16, samplerate=1000.0,
                       tzero=0, resolution=1.0)
    h = SAMScan.handler_from_data(data, header)
    assert h.sample_time(0) == 0.0
    assert h.sample_time(3) == 3.0
    assert h.sample_index(3.0) == 3
    # ties round to nearest even (nearbyint semantics)
    assert h.sample_index(0.5) == 0
    assert h.sample_index(1.5) == 2
    assert h.sample_index(2.5) == 2
    assert h.sample_index(h.sample_time(7)) == 7


def test_relative_and_absolute_time():
    data = np.zeros((2, 16), dtype=np.int8)
    header = SAMHeader(scanspline=1, nlines=2, scanlen=16, samplerate=1000.0,
                       tzero=100, resolution=1.0)
    starts = np.array([0, 4], dtype=np.int32)
    h = SAMScan.handler_from_data(data, header, starts)

    np.testing.assert_array_equal(h.relative_time(), h.time())
    assert h.relative_time()[0] == 100.0
    np.testing.assert_allclose(h.absolute_time(1), h.time(1))
    assert h.absolute_time(1)[0] == 104.0


def test_full_scale_constant():
    assert samcore.FULL_SCALE == 127


def test_no_tof_constant():
    # "no echo" is a finite sentinel (not NaN) because Release builds use
    # -ffast-math, where NaN values are unreliable across compilers.
    assert samcore.NO_TOF == -1.0
    assert isinstance(samcore.NO_TOF, float)


@needs_data
def test_image(h5):
    img_max = h5.image("max")
    assert img_max.shape == (h5.nlines, h5.cols)
    assert img_max.dtype == np.int8
    np.testing.assert_array_equal(img_max.ravel(), h5.data.max(axis=-1))

    img_absmax = h5.image("absmax")
    assert img_absmax.shape == (h5.nlines, h5.cols)
    assert img_absmax.dtype == np.int8
    # C++ saturates abs(-128) to 127 to stay in int8
    np.testing.assert_array_equal(
        img_absmax.ravel(),
        np.minimum(np.abs(h5.data.astype(np.int64)).max(axis=-1), 127))

    img_power = h5.image("power")
    assert img_power.shape == (h5.nlines, h5.cols)
    assert img_power.dtype == np.float32
    assert np.all(img_power >= 0)
    np.testing.assert_array_equal(
        img_power.ravel(),
        np.sum(np.square(h5.data.astype(np.float32)), axis=-1))


@needs_data
def test_image_unsupported_kind(h5):
    with pytest.raises(ValueError, match="Unsupported image type"):
        h5.image("kurtosis")


# ── zero-copy views, header access & indexing ───────────────────────────────

@needs_data
def test_zero_copy_data_view():
    h = SAMScan(H5_PATH)
    data = h.data
    assert data.flags["OWNDATA"] is False
    before = int(data[0, 0])
    h.data[0, 0] = 0
    assert int(data[0, 0]) == 0  # write through numpy reaches the C++ buffer
    data[0, 0] = before  # and vice versa
    assert int(h.data[0, 0]) == before


@needs_data
def test_zero_copy_survives_parent_deletion():
    h = SAMScan(H5_PATH)
    data = h.data
    del h
    assert data.shape[0] > 0
    assert np.all(np.abs(data.ravel()[:100]) <= 128)


@needs_data
def test_header_mutation_visible():
    h = SAMScan(H5_PATH)
    h.header.scanlen = 1234
    assert h.scanlen == 1234


@needs_data
def test_indexing_and_iteration():
    h = SAMScan(H5_PATH)
    n = h.num_scans()
    # integer indexing (incl. negative) matches numpy semantics
    assert np.array_equal(h[0], h.data[0])
    assert np.array_equal(h[-1], h.data[n - 1])
    assert np.array_equal(h[-3], h.data[n - 3])
    with pytest.raises(IndexError):
        h[n]
    with pytest.raises(IndexError):
        h[-(n + 1)]
    # tuple (line, col) indexing
    assert np.array_equal(h[3, 4], h.data[3 * h.cols + 4])
    with pytest.raises(IndexError):
        h[h.nlines, 0]
    with pytest.raises(IndexError):
        h[0, h.cols]
    # slice indexing
    sl = h[1:5]
    assert sl.shape == (4, h.scanlen)
    assert np.array_equal(sl, h.data[1:5])
    sl2 = h[10:2:-1]
    assert np.array_equal(sl2, h.data[10:2:-1])
    sl3 = h[::2]
    assert np.array_equal(sl3, h.data[::2])
    sl4 = h[-5:]
    assert np.array_equal(sl4, h.data[-5:])
    empty = h[5:2]
    assert empty.shape == (0, h.scanlen)
    # iteration yields the same rows as data
    rows = list(h)
    assert len(rows) == n
    assert np.array_equal(np.stack(rows), h.data)
    # sliced rows are zero-copy views of the same buffer
    sl5 = h[0:3]
    before = int(h.data[0, 0])
    sl5[0, 0] = 99
    assert int(h.data[0, 0]) == 99
    h.data[0, 0] = before


# ── downsample ──────────────────────────────────────────────────────────────

@needs_data
def test_downsample(h5):
    for mode in ("sample", "mean", "median", "decimate"):
        d = h5.downsampled(2, mode)
        assert d.data.shape == (h5.data.shape[0], h5.scanlen // 2), mode
        assert d.scanlen == h5.scanlen // 2, mode
        assert d.samplerate == h5.samplerate / 2, mode
        assert d.downsample_factor == 2, mode
    np.testing.assert_array_equal(h5.downsampled(2, "sample").data,
                                  h5.data[:, ::2])


def test_downsample_median_matches_numpy():
    # Regression: odd factors >= 5 used to select a non-median order
    # statistic (nth_element at half-1, then seg[half]).
    rng = np.random.default_rng(7)
    data = rng.integers(-128, 127, size=(6, 60)).astype(np.int8)
    header = SAMHeader(scanspline=1, nlines=6, scanlen=60, samplerate=1.0,
                       tzero=0, resolution=1.0)
    h = SAMScan.handler_from_data(data, header)
    for factor in (3, 5, 7, 8):
        got = np.asarray(h.downsampled(factor, "median").data)
        n = got.shape[1]
        ref = np.median(data[:, :n * factor].reshape(6, n, factor), axis=-1)
        ref = np.trunc(ref).astype(np.int8)  # C++ truncates toward zero
        np.testing.assert_array_equal(got, ref)


# ── align_zgate ─────────────────────────────────────────────────────────────

@needs_data
def test_align_zgate(h5):
    # The sample testdata carries per-scan starts, which align_zgate offsets
    # against.  Clear them so this test isolates the raw crossing detection.
    h = h5.copy()
    h.starts = None
    zg = h.align_zgate(threshold=0.2, length=500)
    assert zg.data.shape[0] == h.data.shape[0]
    assert zg.data.shape[1] == 500
    assert zg.scanlen == 500
    assert zg.header.scanlen == 500
    assert zg.nlines == h.nlines
    assert zg.cols == h.cols

    assert zg.starts is not None
    assert len(zg.starts) == h.data.shape[0]

    max_start = h.scanlen - 500
    for i in [0, 5, 10]:
        scan = h.data[i].astype(int)
        crossings = np.where(np.abs(scan) >= 0.2 * 127)[0]
        expected_start = int(crossings[0]) if len(crossings) > 0 else -1
        if expected_start > max_start:
            expected_start = max_start

        assert zg.starts[i] == expected_start
        if expected_start >= 0:
            np.testing.assert_array_equal(
                zg.data[i], scan[expected_start:expected_start + 500])
            assert abs(int(zg.data[i, 0])) >= 0.2 * 127
        else:
            np.testing.assert_array_equal(zg.data[i], np.zeros(500, dtype=np.int8))


def test_align_zgate_synthetic():
    data = np.zeros((5, 1000), dtype=np.int8)
    data[:, 100] = 100
    hdr = SAMHeader(1, 5, 1000, 1000.0, 0, 1.0)
    h = SAMScan.handler_from_data(data, hdr)

    zg = h.align_zgate(threshold=0.2, length=300)
    assert zg.scanlen == 300
    assert zg.starts is None  # all equal, tzero adjusted
    np.testing.assert_array_equal(zg.data[:, 0], [100] * 5)


def test_align_zgate_no_crossing():
    data = np.zeros((3, 500), dtype=np.int8)
    hdr = SAMHeader(1, 3, 500, 1000.0, 0, 1.0)
    h = SAMScan.handler_from_data(data, hdr)

    zg = h.align_zgate(threshold=0.9, length=200)
    assert zg.scanlen == 200
    assert zg.starts is not None
    np.testing.assert_array_equal(zg.starts, [-1, -1, -1])
    np.testing.assert_array_equal(zg.data, np.zeros((3, 200), dtype=np.int8))


@needs_data
def test_align_zgate_already_gated(h5):
    zg = h5.align_zgate(threshold=0.2, length=500)
    zg2 = zg.align_zgate(threshold=0.2, length=200, in_place=True)
    assert zg2 is zg
    assert zg.scanlen == 200
    assert zg.starts is not None
    assert np.all(zg.starts >= -1)


# ── selection ───────────────────────────────────────────────────────────────

@needs_data
def test_rectangle_select(h5):
    sel = h5.rectangle_select(0, 5, 0, 5)
    assert sel.nlines == 5
    assert sel.cols == 5
    assert sel.data.shape[0] == 25
    assert sel.data.shape[1] == h5.scanlen

    lines = np.arange(0, 5)
    cols = np.arange(0, 5)
    idx = (lines[:, None] * h5.cols + cols[None, :]).ravel()
    np.testing.assert_array_equal(sel.data, h5.data[idx])


@needs_data
def test_rectangle_select_full(h5):
    sel = h5.rectangle_select(0, h5.nlines, 0, h5.cols)
    np.testing.assert_array_equal(sel.data, h5.data)
    assert sel.nlines == h5.nlines
    assert sel.cols == h5.cols


@needs_data
def test_time_range_select(h5):
    tz = h5.header.tzero
    sp = h5.samplespacing
    sel = h5.time_range_select(tz, tz + sp * 200)
    assert sel.scanlen == 200
    assert sel.data.shape[1] == 200
    np.testing.assert_array_equal(sel.data, h5.data[:, :200])


@needs_data
def test_time_range_select_mid(h5):
    tz = h5.header.tzero
    sp = h5.samplespacing
    sel = h5.time_range_select(tz + sp * 100, tz + sp * 300)
    assert sel.scanlen == 200
    assert sel.data.shape[1] == 200
    np.testing.assert_array_equal(sel.data, h5.data[:, 100:300])


def test_index_range_select_preserves_alignment():
    rng = np.random.default_rng(0)
    data = rng.integers(-100, 100, size=(3, 64)).astype(np.int8)
    header = SAMHeader(scanspline=1, nlines=3, scanlen=64, samplerate=100.0,
                       tzero=1000, resolution=1.0)
    starts = np.array([10, 20, -1], dtype=np.int32)
    h = SAMScan.handler_from_data(data, header, starts)

    sel = h.index_range_select(5, 15)
    assert sel.scanlen == 10
    assert list(sel.starts) == [15, 25, -1]
    np.testing.assert_array_equal(sel.data, data[:, 5:15])
    for i in (0, 1):
        np.testing.assert_allclose(sel.time(i), h.time(i)[5:15])

    # in-place path
    ip = SAMScan.handler_from_data(data, header, starts)
    ip.index_range_select(5, 15, in_place=True)
    np.testing.assert_array_equal(ip.data, sel.data)

    # out-of-range indices are clamped
    clamped = h.index_range_select(-5, 200)
    np.testing.assert_array_equal(clamped.data, data)

    # a uniform valid starts vector collapses into tzero
    uniform = SAMScan.handler_from_data(
        data, header, np.full(3, 10, dtype=np.int32))
    collapsed = uniform.index_range_select(3, 8)
    assert collapsed.starts is None
    assert collapsed.header.tzero == 1000 + 13 * 10


# ── handler_from_data ───────────────────────────────────────────────────────

@needs_data
def test_handler_from_data_valid(h5):
    new = SAMScan.handler_from_data(h5.data.copy(), h5.header.copy(),
                                    starts=None, samlabels=h5.samlabels.copy())
    assert new.data.shape == h5.data.shape
    assert new.header == h5.header
    assert new.nlines == h5.nlines
    assert new.cols == h5.cols
    np.testing.assert_array_equal(new.samlabels.labels, h5.samlabels.labels)


@needs_data
def test_handler_from_data_default_labels(h5):
    new = SAMScan.handler_from_data(h5.data.copy(), h5.header.copy())
    assert np.all(new.samlabels.labels == -1)


@needs_data
def test_io_functions():
    data, header, labels, starts = samcore.io.read_h5sam(H5_PATH)
    assert isinstance(labels, SAMLabels)
    assert data.shape[1] == header.scanlen
    assert data.shape[0] == header.nlines * header.scanspline


# ── labels ──────────────────────────────────────────────────────────────────

@needs_data
def test_set_labels_valid(h5):
    h = h5.copy()
    n = h.data.shape[0]
    new_labels = np.zeros(n, dtype=np.int8)
    new_labels[0] = 1
    h.set_labels(new_labels, ["healthy", "Defect"])
    assert h.samlabels.labels[0] == 1
    assert h.samlabels.label_names == ["healthy", "Defect"]


@needs_data
def test_copy_is_deep(h5):
    c = h5.copy()
    assert c.data.shape == h5.data.shape
    assert c.header == h5.header
    assert c.path == h5.path
    c.data[0, 0] = 127
    assert h5.data[0, 0] != c.data[0, 0]
    c.samlabels.labels[0] = 0
    assert h5.samlabels.labels[0] != c.samlabels.labels[0]


@needs_data
def test_normalized_data(h5):
    nd = h5.normalized_data()
    assert nd.dtype == np.float32
    assert nd.shape == h5.data.shape
    assert np.all(nd >= -1.0)
    assert np.all(nd <= 127.0 / 128.0)


@needs_data
def test_header_hash(h5):
    assert h5.header_hash() == h5.copy().header_hash()


# ── spectral ──────────────────────────────────────────────────────────────────

@needs_data
def test_stft_psd_spectrogram():
    h = SAMScan(H5_PATH)
    nframes = (h.scanlen - 256) // 128 + 1
    f, t, zxx = h.compute_stft(256, 128)
    assert zxx.shape == (h.num_scans(), 129, nframes)
    assert zxx.dtype == np.complex64
    assert f.shape == (129,)
    assert t.shape == (nframes,)
    assert np.all(np.isfinite(zxx))
    f, psd = h.psd(256, 128)
    assert psd.shape == (h.num_scans(), 129)
    f2, t2, sxx = h.power_spectrogram(256, 128)
    assert sxx.shape == (h.num_scans(), 129, nframes)
    with pytest.raises(ValueError):
        h.compute_stft(h.scanlen + 1, 64)


def test_stft_time_origin_absolute_and_relative():
    """The whole STFT family shares one documented time-origin rule.

    Regression for power_spectrogram() ignoring tzero: with a non-zero tzero
    all absolute frame times must agree with compute_stft() and start at
    tzero + nperseg / 2 / fs.  absolute=False exposes the window-relative
    frame centres instead.
    """
    fs = 208.0e6
    n = 800
    tzero = 28943  # ns; non-zero is the whole point of the regression
    header = SAMHeader(scanspline=1, nlines=2, scanlen=n,
                       samplerate=fs / 1e6, tzero=tzero, resolution=1.0)
    data = np.random.default_rng(7).integers(
        -128, 127, size=(2, n)).astype(np.int8)
    h = SAMScan.handler_from_data(data, header)

    nperseg, noverlap = 256, 128
    frame_centre = nperseg / 2 / fs
    origin = h.time()[0] * 1e-9

    _, t_stft, _ = h.compute_stft(nperseg, noverlap)
    _, t_spec, _ = h.power_spectrogram(nperseg, noverlap)
    peak = h.stft_peak_time(nperseg, noverlap)

    # Absolute: tzero + frame centre, identical across the STFT family.
    np.testing.assert_allclose(t_stft, t_spec)
    np.testing.assert_allclose(t_stft[0], origin + frame_centre,
                               rtol=1e-6, atol=1e-12)
    assert peak.min() >= origin

    # Relative: window-relative frame centres.
    _, t_rel, _ = h.compute_stft(nperseg, noverlap, absolute=False)
    _, t_rel_spec, _ = h.power_spectrogram(nperseg, noverlap, absolute=False)
    peak_rel = h.stft_peak_time(nperseg, noverlap, absolute=False)
    np.testing.assert_allclose(t_rel, t_rel_spec)
    np.testing.assert_allclose(t_rel, t_stft - origin, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(t_rel[0], frame_centre, rtol=1e-6, atol=1e-12)
    assert peak_rel.min() >= 0.0
    assert peak_rel.min() < peak.min()


@needs_data
def test_spectrum_matches_numpy():
    h = SAMScan(H5_PATH)
    freqs, mag = h.spectrum()
    fs = h.samplerate * 1e6
    ref = np.abs(np.fft.rfft(h.data.astype(np.float64), axis=1))
    ref_f = np.fft.rfftfreq(h.scanlen, d=1.0 / fs)
    np.testing.assert_allclose(freqs, ref_f, rtol=1e-6)
    np.testing.assert_allclose(mag, ref, rtol=1e-4, atol=1e-2)


def test_spectral_band_and_peaks():
    fs = 1.0e6
    n = 2048
    t = np.arange(n) / fs
    data = np.stack([
        90 * np.sin(2 * np.pi * 125000 * t) +
        30 * np.sin(2 * np.pi * 250000 * t),
        90 * np.sin(2 * np.pi * 250000 * t),
    ]).astype(np.int8)
    header = SAMHeader(scanspline=1, nlines=2, scanlen=n,
                       samplerate=fs / 1e6, tzero=0, resolution=1.0)
    h = SAMScan.handler_from_data(data, header)

    # band-limited PSD equals a slice of the full-band result
    f_full, psd_full = h.psd(nperseg=256, noverlap=128)
    f_band, psd_band = h.psd(nperseg=256, noverlap=128,
                             f_min=2.0e5, f_max=3.0e5)
    keep = (f_full >= 2.0e5) & (f_full <= 3.0e5)
    np.testing.assert_allclose(f_band, f_full[keep])
    np.testing.assert_allclose(psd_band, psd_full[:, keep])

    # band-limited STFT equals a slice of the full-band result
    f_all, t_all, z_all = h.compute_stft(nperseg=256, noverlap=128)
    f_lim, t_lim, z_lim = h.compute_stft(nperseg=256, noverlap=128,
                                         f_min=2.0e5, f_max=3.0e5)
    np.testing.assert_allclose(f_lim, f_all[keep])
    np.testing.assert_allclose(t_lim, t_all)
    np.testing.assert_allclose(z_lim, z_all[:, keep, :])

    # STFT peaks: bin-exact tones at 125 kHz and 250 kHz
    pf = h.stft_peak_frequency(nperseg=256, noverlap=128)
    np.testing.assert_allclose(pf, [[125000.0], [250000.0]], atol=4e3)
    pf_band = h.stft_peak_frequency(nperseg=256, noverlap=128,
                                    f_min=2.0e5, f_max=3.0e5)
    np.testing.assert_allclose(pf_band, [[250000.0], [250000.0]], atol=4e3)
    pt = h.stft_peak_time(nperseg=256, noverlap=128)
    assert pt.shape == (2, 1)
    assert np.all(np.isfinite(pt))


# ── SAMHeader ───────────────────────────────────────────────────────────────


class TestSAMHeader:
    def test_constructor_and_to_json(self):
        hdr = SAMHeader(4, 10, 500, 2500.0, 100, 1.0)
        js = hdr.to_json()
        assert js["scanspline"] == 4
        assert js["samplerate"] == 2500
        assert js["downsample_factor"] == 1

    def test_constructor_with_optionals(self):
        hdr = SAMHeader(2, 5, 200, 1000.0, 0, 0.5, True, False,
                        "echo", "TX1", "RX1", "C001", 2)
        assert hdr.transducer_in == "TX1"
        assert hdr.transducer_through == "RX1"
        assert hdr.cellid == "C001"
        assert hdr.downsample_factor == 2

    def test_eq(self):
        h1 = SAMHeader(4, 10, 500, 2500.0, 100, 1.0)
        h2 = SAMHeader(4, 10, 500, 2500.0, 100, 1.0)
        assert h1 == h2

    def test_neq(self):
        h1 = SAMHeader(4, 10, 500, 2500.0, 100, 1.0)
        h2 = SAMHeader(5, 10, 500, 2500.0, 100, 1.0)
        assert h1 != h2

    def test_eq_different_type(self):
        h = SAMHeader(4, 10, 500, 2500.0, 100, 1.0)
        assert h != "not a header"

    def test_copy(self):
        h = SAMHeader(4, 10, 500, 2500.0, 100, 1.0, transducer_in="T1",
                      downsample_factor=3)
        c = h.copy()
        assert h == c
        assert h is not c
        c.samplerate = 9999
        assert h.samplerate != c.samplerate

    def test_time_default(self):
        h = SAMHeader(4, 10, 500, 2500.0, 0, 1.0)
        t = h.time()
        assert len(t) == 500
        assert t[0] == 0.0

    def test_time_with_bounds(self):
        h = SAMHeader(4, 10, 500, 2500.0, 100, 1.0)
        t = h.time(start=10, end=20)
        assert len(t) == 10
        assert abs(t[0] - (100 + 10 / 2500 * 1e3)) < 1e-9
        assert abs(t[-1] - (100 + 19 / 2500 * 1e3)) < 1e-9  # end exclusive

    def test_hash(self):
        h1 = SAMHeader(4, 10, 500, 2500.0, 0, 1.0)
        h2 = h1.copy()
        assert hash(h1) == hash(h2)

    def test_str(self):
        h = SAMHeader(4, 10, 500, 2500.0, 0, 1.0)
        s = str(h)
        assert "samplerate" in s

    @pytest.mark.parametrize("extra_in", [
        {},
        {"operator": "Alice", "temperature_c": 23.5},
        {"tags": ["batch_A", "calibrated"]},
        {"operator": "Bob", "water_temp_c": 6.0, "notes": ["check"]},
    ], ids=["empty", "scalars", "list", "mixed"])
    def test_extra_roundtrip(self, tmp_path, extra_in):
        hdr = SAMHeader(4, 10, 500, 2500.0, 0, 1.0, extra=extra_in)
        out = str(tmp_path / "extra.h5sam")
        samcore.io.write_h5sam(out, np.zeros((40, 500), dtype=np.int8), hdr,
                               SAMLabels.create_unlabeled(40))
        _, hdr2, _, _ = samcore.io.read_h5sam(out)
        assert hdr2.extra == extra_in

    def test_optional_fields_default_none(self):
        h = SAMHeader(4, 10, 500, 2500.0, 0, 1.0)
        for name in ("input_range_v", "gain_db", "polarity_positive"):
            assert getattr(h, name) is None
            assert name not in h.to_json()
        assert h.volts_per_lsb is None

    def test_optional_fields_roundtrip(self, tmp_path):
        hdr = SAMHeader(4, 10, 500, 625.0, 0, 400.0, mode="through",
                        input_range_v=0.5, gain_db=15.0,
                        polarity_positive=False)
        js = hdr.to_json()
        assert js["input_range_v"] == 0.5
        assert js["gain_db"] == 15.0
        assert js["polarity_positive"] is False
        assert "volts_per_lsb" not in js  # derived, not stored
        data = np.zeros((40, 500), dtype=np.int8)
        out = str(tmp_path / "calib.h5sam")
        samcore.io.write_h5sam(out, data, hdr,
                               SAMLabels.create_unlabeled(40))
        _, hdr2, _, _ = samcore.io.read_h5sam(out)
        assert hdr2 == hdr
        assert hdr2.volts_per_lsb == pytest.approx(0.5 / 127)
        assert hdr2.polarity_positive is False
        assert hdr2.extra == {}

    def test_optional_fields_settable_and_clearable(self):
        h = SAMHeader(4, 10, 500, 2500.0, 0, 1.0)
        h.gain_db = 20.0
        assert h.gain_db == 20.0
        assert h != SAMHeader(4, 10, 500, 2500.0, 0, 1.0)
        h.gain_db = None
        assert h.gain_db is None
        assert h == SAMHeader(4, 10, 500, 2500.0, 0, 1.0)

    def test_volts_per_lsb_derived(self):
        h = SAMHeader(4, 10, 500, 2500.0, 0, 1.0)
        assert not h.has_volts_calibration()
        h.input_range_v = 0.5
        assert h.has_volts_calibration()
        assert h.volts_per_lsb == pytest.approx(0.5 / 127)
        with pytest.raises(AttributeError):
            h.volts_per_lsb = 0.01  # read-only

    def test_invalid_range_is_stored_as_given(self, tmp_path):
        hdr = SAMHeader(4, 10, 500, 625.0, 0, 1.0, input_range_v=-0.5)
        assert not hdr.has_volts_calibration()
        # Writing does not validate; the value round-trips unchanged.
        data = np.zeros((40, 500), dtype=np.int8)
        out = str(tmp_path / "neg_range.h5sam")
        samcore.io.write_h5sam(out, data, hdr, SAMLabels.create_unlabeled(40))
        _, hdr2, _, _ = samcore.io.read_h5sam(out)
        assert hdr2.input_range_v == -0.5

    def test_gain_polarity_conversions(self):
        h = SAMHeader(4, 10, 500, 2500.0, 0, 1.0)
        assert h.gain_linear() == 1.0
        assert h.polarity_sign() == 1
        h.gain_db = 20.0
        h.polarity_positive = False
        h.input_range_v = 1.27
        assert h.gain_linear() == pytest.approx(10.0)
        assert h.polarity_sign() == -1
        assert h.counts_to_volts(127) == pytest.approx(1.27)
        assert h.volts_to_counts(0.635) == pytest.approx(63.5)

    def test_set_extra_types(self):
        h = SAMHeader(4, 10, 500, 2500.0, 0, 1.0)
        h.set_extra("count", 3)
        h.set_extra("gain", 1.5)
        h.set_extra("ok", True)
        h.set_extra("note", "cal")
        h.set_extra("tags", ["a", "b"])
        h.set_extra("meta", {"k": 1})
        assert h.extra["count"] == 3 and isinstance(h.extra["count"], int)
        assert h.extra["gain"] == 1.5
        assert h.extra["ok"] is True
        assert h.extra["note"] == "cal"
        assert h.extra["tags"] == ["a", "b"]
        assert h.extra["meta"] == {"k": 1}
        with pytest.raises(ValueError):
            h.set_extra("bad", object())


# ── lazy (paged) loading ────────────────────────────────────────────────────


class TestLazyLoading:
    @needs_data
    def test_lazy_metadata_without_data(self):
        handler = SAMScan(H5_PATH, lazy=True)
        assert handler.loaded is False
        assert handler.materialized is False
        assert handler.backing == "lazy"
        assert handler.num_scans() > 0
        assert handler.scanlen > 0
        assert handler.blocks_read == 0
        assert handler.data.shape[0] > 0  # accessing data materializes it
        assert handler.loaded is True
        assert handler.materialized is True
        assert handler.backing == "eager"
        handler.load()  # explicit load() is a no-op once materialized
        assert handler.loaded is True

    @needs_data
    def test_lazy_row_access_does_not_materialize(self):
        handler = SAMScan(H5_PATH, lazy=True)
        eager = SAMScan(H5_PATH)
        np.testing.assert_array_equal(handler[3], eager[3])
        assert handler.loaded is False
        assert handler.backing == "lazy"
        assert handler.blocks_read >= 1
        # Repeated access reuses the decoded block.
        blocks = handler.blocks_read
        np.testing.assert_array_equal(handler[3], eager[3])
        assert handler.blocks_read == blocks

    @needs_data
    def test_lazy_slicing_works(self):
        handler = SAMScan(H5_PATH, lazy=True)
        eager = SAMScan(H5_PATH)
        np.testing.assert_array_equal(handler[0], eager[0])
        np.testing.assert_array_equal(handler[:10], eager[:10])
        np.testing.assert_array_equal(handler[0:10:2], eager[0:10:2])
        np.testing.assert_array_equal(handler[5:2], eager[5:2])  # empty
        assert handler.loaded is False
        assert handler.backing == "lazy"

    @needs_data
    def test_lazy_read_rows_matches_eager(self):
        handler = SAMScan(H5_PATH, lazy=True)
        eager = SAMScan(H5_PATH)
        rows = handler.read_rows(1, 5)
        np.testing.assert_array_equal(rows, eager.data[1:6])
        assert handler.loaded is False
        rows[0, 0] = 123  # owned copy, no aliasing
        assert eager.data[1, 0] != 123

    @needs_data
    def test_lazy_image_reductions_stream(self):
        handler = SAMScan(H5_PATH, lazy=True)
        eager = SAMScan(H5_PATH)
        np.testing.assert_array_equal(handler.image("max"), eager.image("max"))
        np.testing.assert_array_equal(handler.image("absmax"),
                                      eager.image("absmax"))
        np.testing.assert_allclose(handler.image("power"),
                                   eager.image("power"))
        assert handler.loaded is False

    @needs_data
    def test_mmap_is_not_supported(self):
        # mmap= was removed outright: the data is chunked + compressed, so
        # there is no memory mapping to opt into.
        with pytest.raises(TypeError):
            SAMScan(H5_PATH, mmap=True)
        with pytest.raises(TypeError):
            SAMScan.from_file(H5_PATH, mmap=True)

    @needs_data
    def test_lazy_copy_is_deep(self):
        handler = SAMScan(H5_PATH, lazy=True)
        c = handler.copy()
        assert c.loaded is True  # copy materializes the data
        assert handler.loaded is True
        np.testing.assert_array_equal(c.data, handler.data)

    @needs_data
    def test_lazy_timescale(self):
        handler = SAMScan(H5_PATH, lazy=True)
        assert isinstance(handler.timescale, np.ndarray)
        assert len(handler.timescale) == handler.scanlen
        assert handler.samplespacing > 0

class TestCalibratedScan:
    @staticmethod
    def _scan(**kw):
        rng = np.random.default_rng(0)
        data = rng.integers(-128, 128, size=(6, 32), dtype=np.int8)
        data[0, 0] = -128
        hdr = SAMHeader(3, 2, 32, 100.0, 0, 1.0, **kw)
        return SAMScan.from_data(data, hdr), data

    def test_volts(self):
        scan, data = self._scan(gain_db=20.0, polarity_positive=False)
        scan.header.input_range_v = 1.27
        v = scan.volts()
        assert v.dtype == np.float32
        assert v.shape == data.shape
        np.testing.assert_allclose(v, -data.astype(np.float32) * 0.01,
                                   rtol=1e-6)
        np.testing.assert_allclose(scan.volts(fix_polarity=False),
                                   data.astype(np.float32) * 0.01, rtol=1e-6)
        np.testing.assert_allclose(scan.volts(input_referred=True),
                                   -data.astype(np.float32) * 0.001,
                                   rtol=1e-5)

    def test_normalize_polarity(self):
        scan, data = self._scan(polarity_positive=False)
        flipped = scan.normalized_polarity()
        assert scan.header.polarity_positive is False
        np.testing.assert_array_equal(scan.data, data)
        expected = np.where(data == -128, 127, -data.astype(np.int16))
        np.testing.assert_array_equal(flipped.data, expected.astype(np.int8))
        assert flipped.header.polarity_positive is True

        copy = scan.normalize_polarity(in_place=False)
        np.testing.assert_array_equal(copy.data, flipped.data)
        assert scan.normalize_polarity() is scan
        np.testing.assert_array_equal(scan.data, flipped.data)
        assert scan.header.polarity_positive is True

    def test_normalize_polarity_unknown_is_noop(self):
        scan, data = self._scan()
        scan.normalize_polarity()
        np.testing.assert_array_equal(scan.data, data)
        assert scan.header.polarity_positive is None
