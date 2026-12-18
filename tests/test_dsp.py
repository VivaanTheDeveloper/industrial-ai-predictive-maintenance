import numpy as np
import pytest

from pdm import synthetic
from pdm.config import load_config
from pdm.dsp.bearing_freqs import defect_frequencies, ratios_from_geometry
from pdm.dsp.envelope import envelope, envelope_spectrum
from pdm.dsp.filters import bandpass
from pdm.dsp.spectrum import amplitude_spectrum, peak_in_band, welch_psd

FS = synthetic.FS_HZ
BAND = load_config().envelope.band_hz


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.mark.parametrize(
    ("generate", "expected"), [(synthetic.healthy, 0.2), (synthetic.unbalance, 0.6)]
)
def test_fft_peak_is_at_shaft_speed_with_the_true_amplitude(rng, generate, expected):
    freqs, amplitude = amplitude_spectrum(generate(rng), FS)
    assert freqs[1] == 0.5
    assert freqs[np.argmax(amplitude)] == 30
    assert amplitude.max() == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize("n", [1000, 1001])
def test_amplitude_spectrum_does_not_double_dc(n):
    assert amplitude_spectrum(np.full(n, 3.0), FS)[1][0] == pytest.approx(3.0)


def test_amplitude_spectrum_does_not_double_nyquist():
    alternating = np.tile([1.0, -1.0], 500)
    assert amplitude_spectrum(alternating, FS)[1][-1] == pytest.approx(1.0)


def test_welch_psd_integrates_to_the_variance(rng):
    noise = rng.normal(0, 2, 200_000)
    freqs, psd = welch_psd(noise, FS, 1024)
    assert psd.sum() * freqs[1] == pytest.approx(4.0, rel=0.02)


def test_envelope_spectrum_recovers_bpfo_and_harmonics(rng):
    freqs, psd = envelope_spectrum(synthetic.bearing_fault(rng), FS, BAND)
    low = (freqs > 20) & (freqs < 500)
    assert freqs[low][np.argmax(psd[low])] == pytest.approx(120, abs=0.5)
    floor = np.median(psd[low])
    for harmonic in (120, 240, 360, 480):
        _, height = peak_in_band(freqs, psd, harmonic, 1)
        assert 10 * np.log10(height / floor) > 20


def test_healthy_envelope_has_no_bpfo_peak(rng):
    freqs, psd = envelope_spectrum(synthetic.healthy(rng), FS, BAND)
    low = (freqs > 20) & (freqs < 500)
    _, height = peak_in_band(freqs, psd, 120, 1)
    assert 10 * np.log10(height / np.median(psd[low])) < 15


def test_envelope_follows_a_known_modulation():
    t = np.arange(FS) / FS
    outline = 1 + 0.5 * np.sin(2 * np.pi * 50 * t)
    recovered = envelope(outline * np.sin(2 * np.pi * 3000 * t), FS, BAND)
    assert np.abs(recovered - outline)[1000:-1000].max() < 0.01


def test_bandpass_keeps_the_band_and_rejects_outside():
    t = np.arange(FS) / FS
    middle = slice(2000, -2000)

    def gain(freq: float) -> float:
        tone = np.sin(2 * np.pi * freq * t)
        return bandpass(tone, FS, BAND)[middle].std() / tone[middle].std()

    assert gain(3000) == pytest.approx(1, abs=0.01)
    assert gain(30) < 1e-3
    assert gain(9000) < 0.01


def test_functions_accept_a_batch_of_windows(rng):
    batch = rng.normal(size=(3, 2048))
    _, together = envelope_spectrum(batch, 12_000, BAND)
    _, alone = envelope_spectrum(batch[1], 12_000, BAND)
    np.testing.assert_allclose(together[1], alone)


def test_defect_frequencies_match_hand_calculation():
    # 1800 RPM is 30 Hz, so each frequency is 30 times its ratio.
    found = defect_frequencies(1800, load_config().bearing)
    assert found.shaft == 30
    assert found.bpfi == pytest.approx(162.456)
    assert found.bpfo == pytest.approx(107.544)
    assert found.bsf == pytest.approx(70.7025)
    assert found.ftf == pytest.approx(11.9484)


def test_published_ratios_follow_from_bearing_geometry():
    # Ball and pitch diameter in inches, from the CWRU bearing page.
    computed = ratios_from_geometry(n_balls=9, ball_diameter=0.3126, pitch_diameter=1.537)
    published = load_config().bearing
    for name in ("bpfi", "bpfo", "bsf", "ftf"):
        assert getattr(computed, name) == pytest.approx(getattr(published, name), rel=1e-3)


def test_impulse_train_has_the_right_rate_and_rounded_gaps():
    positions = np.flatnonzero(synthetic.impulse_train(120, FS, 2 * FS))
    assert positions.size == 240
    assert set(np.diff(positions)) == {166, 167}


def test_synthetic_signals_are_reproducible():
    for generate in synthetic.CONDITIONS.values():
        first, second = (generate(np.random.default_rng(7)) for _ in range(2))
        np.testing.assert_array_equal(first, second)


def test_peak_in_band_rejects_an_empty_band():
    with pytest.raises(ValueError, match="no frequency bin"):
        peak_in_band(np.array([0.0, 10.0]), np.array([1.0, 1.0]), 5, 1)
