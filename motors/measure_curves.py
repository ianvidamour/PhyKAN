"""Measures the vibration curves of two real motors: data/motor_curves.tsv. Press Run, or:
python motors/measure_curves.py

The recordings are "Decoupled motors with shared bedplate" (Gutierrez and Simon, Tecnalia, Mendeley Data 9t753z5373,
CC BY 4.0): each motor running alone, for 10 seconds, 20,480 samples per second. Put M1.txt and M2.txt in
data/recordings/. The vibration is that of the sensor on the base the motors share, below 1,000 Hz.

The angle of motor 1 comes from its tachometer, one pulse a turn. Motor 2 has none: its angle is the phase of its own
tone, at about 35.7 turns per second, in the sensor on motor 1, where the tone is clearest. A curve is the sum of 20
waves of the shaft angle that fits the recording best (least squares).
"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SAMPLES = 20_480                                # per second
HARMONICS = 20
HIGHEST = 1000                                  # Hz
TACHOMETER, ON_MOTOR_1, ON_BASE = 0, 1, 8       # columns of the recordings


def recording(name):
    """[sample, sensor] in physical units. The files hold volts; a line of the header, "Volts/Unit", gives the
    sensitivity of every sensor. The rows of numbers start with the time, which is dropped."""
    lines = (DATA / "recordings" / f"{name}.txt").read_text(errors="replace").splitlines()
    sensitivity = next(line for line in lines if line.startswith("Volts/Unit"))
    sensitivity = np.array([float(value) for value in sensitivity.split("\t")[1:]])
    header = next(i for i, line in enumerate(lines) if line.startswith("Time (seconds)"))
    rows = np.array([line.split("\t") for line in lines[header + 1:] if line.strip()], dtype=float)
    volts = rows[:, 1:]
    return volts / sensitivity[:volts.shape[1]]


def low_frequencies(x):
    waves = np.fft.rfft(x - x.mean())
    waves[np.fft.rfftfreq(len(x), 1 / SAMPLES) > HIGHEST] = 0
    return np.fft.irfft(waves, len(x))


def turns_from_pulses(pulses):
    """Turns made since the first pulse, at every sample. Before the first pulse and after the last one, the speed is
    that of the nearest 50 pulses."""
    high = pulses > 2.5
    before = np.flatnonzero(high[1:] & ~high[:-1])
    crossing = before + (2.5 - pulses[before]) / (pulses[before + 1] - pulses[before])
    sample = np.arange(len(pulses))
    turns = np.interp(sample, crossing, np.arange(len(crossing)))
    first_speed = 1 / np.diff(crossing[:50]).mean()
    last_speed = 1 / np.diff(crossing[-50:]).mean()
    turns = np.where(sample < crossing[0], (sample - crossing[0]) * first_speed, turns)
    return np.where(sample > crossing[-1], len(crossing) - 1 + (sample - crossing[-1]) * last_speed, turns)


def turns_from_tone(x, near=35.7):
    """Turns at every sample, from the phase of the motor's tone, followed in windows of one second."""
    x = x - x.mean()
    sample = np.arange(len(x))
    size = np.abs(np.fft.rfft(x * np.hanning(len(x)), 8 * len(x)))
    frequency = np.fft.rfftfreq(8 * len(x), 1 / SAMPLES)
    close = (frequency > near - 0.6) & (frequency < near + 0.6)
    speed = frequency[close][np.argmax(size[close])]
    slowed = x * np.exp(-2j * np.pi * speed * sample / SAMPLES)     # what is left turns only as the speed drifts
    half = SAMPLES // 2
    window = np.hanning(SAMPLES)
    centres = np.arange(half, len(x) - half + 1, SAMPLES // 4)
    phases = []
    for centre in centres:
        phases.append(np.angle(np.sum(slowed[centre - half:centre + half] * window)))
    return speed * sample / SAMPLES + np.interp(sample, centres, np.unwrap(phases)) / (2 * np.pi)


def curve(turns, x):
    """The size of the cosine and of the sine of every harmonic."""
    angle = 2 * np.pi * np.arange(1, HARMONICS + 1) * turns[:, None]
    waves = np.concatenate([np.cos(angle), np.sin(angle)], axis=1)
    sizes = np.linalg.lstsq(waves, low_frequencies(x), rcond=None)[0]
    return sizes[:HARMONICS], sizes[HARMONICS:]


def main():
    lines = ["motor\tharmonic\tcosine\tsine"]
    for motor, name in ((1, "M1"), (2, "M2")):
        sensors = recording(name)
        if motor == 1:
            turns = turns_from_pulses(sensors[:, TACHOMETER])
        else:
            turns = turns_from_tone(sensors[:, ON_MOTOR_1])
        cosine, sine = curve(turns, sensors[:, ON_BASE])
        for h in range(HARMONICS):
            lines.append(f"{motor}\t{h + 1}\t{float(cosine[h])!r}\t{float(sine[h])!r}")
    (DATA / "motor_curves.tsv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
