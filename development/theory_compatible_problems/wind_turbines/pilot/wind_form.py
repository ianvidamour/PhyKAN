"""Several wind turbines on one grid connection: form and shape only, no training (PhyKAN_notes/RotatingMachines/OTHER_PROBLEMS.md).
Dolan and Lehn, IEEE Trans. Energy Conversion 21(3):717, 2006: equations 28, 30 and 39, with their turbine."""
import numpy as np
R, H, ALPHA, A, X = 20, 40, 0.3, 0.85, 2.9
M = 1 + ALPHA * (ALPHA - 1) * R ** 2 / (8 * H ** 2)


def dip(theta, r=R, a=A, x=X):
    """Wind speed felt by the rotor through the towers' effect (equation 30), as a share of the wind at the hub."""
    total = 0
    for b in range(3):
        t = (theta + 2 * np.pi * b / 3) % (2 * np.pi); s = np.sin(t) ** 2; s = np.where(s < 1e-9, 1e-9, s)
        part = a ** 2 / s * np.log(r ** 2 * s / x ** 2 + 1) - 2 * a ** 2 * r ** 2 / (r ** 2 * s + x ** 2)
        total = total + np.where(np.cos(t) <= 0, part, 0)     # no tower above the hub (their note to equation 8)
    return M / (3 * r ** 2) * total


def torque(theta, r=R, a=A, x=X):
    shear = ALPHA * (ALPHA - 1) / 8 * (R / H) ** 2 + ALPHA * (ALPHA - 1) * (ALPHA - 2) / 60 * (R / H) ** 3 * np.cos(3 * theta)
    return 1 + 2 / M * (shear + dip(theta, r, a, x) + 1 - M)


def width(curve):
    """Full width at half depth of the dip at 180 degrees, degrees of rotor angle."""
    c = curve.max() - curve; mid = len(c) // 2; half = c[mid] / 2; i = mid
    while c[i] > half: i += 1
    return 2 * (i - mid) * 360 / len(c)


if __name__ == "__main__":
    n = 36000; th = np.arange(n) * 2 * np.pi / n; v, T = dip(th), torque(th)
    print(f"check: wind dip {-v.min():.1%} (paper about 3%), torque dip {T.max() - T.min():.1%} (paper about 6%), minimum at {np.degrees(th[n // 3:2 * n // 3][T[n // 3:2 * n // 3].argmin()]):.0f} degrees")
    print(f"one dip: full width at half depth {width(T):.1f} degrees of the turn; torque sd {T.std():.2%} of its mean")
    c = np.abs(np.fft.rfft(T - T.mean())) ** 2; print("power by repetitions per turn:", {k: f"{c[k] / c.sum():.0%}" for k in range(3, 31, 3)})
    rng, N, S = np.random.default_rng(1), 10, 200000
    angle = rng.uniform(0, 2 * np.pi, (N, S)); each = torque(angle) - T.mean()
    print("\nis the total a sum of one curve per turbine? share of the pulsation that no such sum gives, ten turbines")
    for ti in (0, 0.05, 0.10, 0.15):
        pulse = (1 + ti * rng.standard_normal((N, S))) ** 2 * each       # torque grows with the square of the wind
        total = pulse.sum(0); best = (1 + ti ** 2) * each.sum(0)
        print(f"  wind varying by {ti:.0%}: {((total - best) ** 2).mean() / total.var():.1%}")
