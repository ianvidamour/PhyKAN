"""When is the engineering method (waves locked to each turbine, two parameters per wave) not enough? Calculated by least
squares, nothing trained. Ten turbines; share of the pulsation left at best, with the same number of parameters as the networks.
Networks to compare with: the FIT of the quick test (REPORT.md 3.23: 6 sets, one start), the same footing as "at best".
Run:  python classical_turbines.py"""
import numpy as np
import wind_form as wf

n = 7200; phi = np.arange(n) / n * 2 * np.pi / 3                 # from one blade passage to the next
def turbine(r, h, alpha, a, x):
    wf.R, wf.H, wf.ALPHA = r, h, alpha; wf.M = 1 + alpha * (alpha - 1) * r ** 2 / (8 * h ** 2)
    return wf.torque(phi, r, a, x)
def left(curve, waves):
    c = np.abs(np.fft.rfft(curve - curve.mean())) ** 2; c[-1] /= 2; return c[waves + 1:].sum() / c[1:].sum()

quick = turbine(20, 40, 0.3, 0.85, 2.9)
fixed2 = turbine(40, 80, 0.3, 2, 4)
sharp = turbine(41, 80, 0.3, 3, 5); lag = np.sqrt(1 / 0.146 ** 2 - 1); F = np.fft.rfft(sharp / sharp.mean() - 1)
smooth = np.fft.irfft(F / (1 + 1j * lag * np.arange(len(F))), n)
print("share left at best;  parameters:            " + "".join(f"{20 * w + 1:>8d}" for w in (1, 2, 3, 4, 6, 9)))
for name, c in (("older turbine, fixed speed (quick test)", quick), ("2 MW turbine, fixed speed (Tan 2013)", fixed2), ("modern turbine (planned for 9:00)", smooth)):
    print(f"{name:44}" + "".join(f"{left(c, w):8.1%}" for w in (1, 2, 3, 4, 6, 9)))
print("quick test, fit, medians:  61 parameters: PhyKAN filter 14.7%, PhyKAN sigmoid 3.5%;  121: 1.9%, 0.4%")
print("quick test, from reward :  61 parameters: PhyKAN filter 15.6%, PhyKAN sigmoid 4.4%;  121: 0.8%, 0.8%")
print("\na narrow peak once a turn (bell shape): waves needed to leave 5%, two parameters each; one filter has 3 parameters")
t = np.arange(n) / n - 0.5
for width in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02):
    c = np.exp(-0.5 * (t / (width / 2.355)) ** 2); w = next(w for w in range(1, 400) if left(c, w) < 0.05)
    print(f"  full width at half height {width:4.0%} of the turn: {w:2d} waves, {2 * w} parameters")
