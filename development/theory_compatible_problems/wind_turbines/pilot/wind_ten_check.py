"""Ten turbines with published values: the shape and size of the curves, no training (DESIGN_ten_turbines.md).

Turbine: 2 MW, radius 40 m, hub 80 m, tower radius 2 m, blades 4 m in front, shear 0.3, 15.5 turns a minute at most
(Tan, Hu, Wang, Chen, Energies 2013, 6, 6352, Table A2). Formula: Dolan and Lehn 2006 (wind_form.py).
Variable speed: the inertia of the rotor smooths the power. 3 a turn is left at 14.6% at rated speed (Do, Kim, Song,
Energies 2025, 18, 3763); a first-order lag with that value is used, so the wave h is left at about 1 / h of it."""
import numpy as np
import wind_form as wf

n = 7200; phi = np.arange(n) * 2 * np.pi / n
def describe(name, curve):
    c = np.abs(np.fft.rfft(curve - curve.mean())) ** 2; c = c[3::3]; order = np.sort(c)[::-1].cumsum() / c.sum()
    r = curve / curve.mean() - 1
    print(f"{name:52} peak to peak {np.ptp(r):6.1%}, sd {r.std():6.2%}; waves for 95%: {int(np.argmax(order >= .95)) + 1}; share of waves 3, 6, 9, 12: " + " ".join(f"{x / c.sum():.0%}" for x in c[:4]))
    return r

old = describe("quick test (Dolan and Lehn's turbine)", wf.torque(phi))
wf.R, wf.H, wf.ALPHA = 40, 80, 0.3; wf.M = 1 + wf.ALPHA * (wf.ALPHA - 1) * wf.R ** 2 / (8 * wf.H ** 2)
new = describe("2 MW turbine, power follows torque (fixed speed)", wf.torque(phi, 40, 2, 4))
lag = np.sqrt(1 / 0.146 ** 2 - 1) / (3 * 15.5 / 60)                      # seconds times 2 pi, from the published 14.6%
for rpm in (15.5, 7.75):
    F = np.fft.rfft(new); f = np.arange(len(F)) * rpm / 60
    describe(f"2 MW turbine, smoothed by its inertia, {rpm} rpm", 1 + np.fft.irfft(F / (1 + 1j * lag * f), n))
print("\nvariable speed, winds that differ: power ~ speed^3. Turbines that carry the pulsation (1 / sum of squared shares), mean of 1000 farms")
rng = np.random.default_rng(0)
for low, high in ((7.75, 15.5), (12, 15.5), (14, 15.5)):
    p = rng.uniform(low, high, (1000, 10)) ** 6; print(f"  {low} to {high} rpm: {np.mean(p.sum(1) ** 2 / (p ** 2).sum(1)):.1f} of 10")
print("\nfixed speed: seconds until two turbines have passed through all their relative positions, speed 0.5 turns/s")
for d in (0.001, 0.005, 0.01, 0.02): print(f"  speeds {d:.1%} apart: {1 / (3 * 0.5 * d):.0f} s; closest pair of ten, speeds spread over {d:.1%}: {1 / (3 * .5 * d * np.mean([np.diff(np.sort(rng.uniform(0, 1, 10))).min() for _ in range(2000)])):.0f} s")

print("\nThe turbine of Do, Kim, Song 2025, all from one paper: 2.45 MW, radius 41 m, hub 80 m, tower radius 3 m, blades 5 m in front, shear 0.3, 9.1 to 18.3 turns a minute")
wf.R, wf.H, wf.ALPHA = 41, 80, 0.3; wf.M = 1 + wf.ALPHA * (wf.ALPHA - 1) * wf.R ** 2 / (8 * wf.H ** 2)
new = describe("before the inertia", wf.torque(phi, 41, 3, 5)); lag = np.sqrt(1 / 0.146 ** 2 - 1) / (3 * 18.3 / 60)
sd = {}
for rpm in (18.3, 15, 12):
    F = np.fft.rfft(new); f = np.arange(len(F)) * rpm / 60
    sd[rpm] = describe(f"the power, {rpm} rpm", 1 + np.fft.irfft(F / (1 + 1j * lag * f), n)).std()
print(f"ten turbines at 15 rpm, positions at random: sd {sd[15] / np.sqrt(10):.2%} of the farm's power; all in step {sd[15]:.2%}")
for low, high in ((9.1, 18.3), (12, 18.3), (14.6, 18.3)):
    p = rng.uniform(low, high, (1000, 10)) ** 4; print(f"  speeds {low} to {high} rpm (size ~ speed^3 / speed by the inertia): {np.mean(p.sum(1) ** 2 / (p ** 2).sum(1)):.1f} of 10 turbines carry the pulsation")
