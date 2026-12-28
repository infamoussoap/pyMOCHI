"""Align the stored spherical harmonics and compare two fields on one scale.

Run this file from any directory. Only the sampled harmonics and the saved
stationary solutions are needed, with no refits or sampling.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
sys.path.insert(0, str(HERE.parents[1] / "python"))

from step6_theory import FW, FX, fine, harmonics

LMAX = 16
Y, DEG = fine(LMAX)
FILTER = np.exp(-DEG * (DEG + 1) / 64)
PRODUCTS = (FX[:, :, None] * FX[:, None, :]).reshape(-1, 9)
TENSOR = Y[:, 3:8].T @ (FW[:, None] * PRODUCTS)
CASES = [(128, 15, "step7", range(4), 5000, 28000),
         (96, 11, "step6", range(1, 3), 500, 7000)]


def _basis(points):
    z = np.clip(points[:, 2], -1, 1)
    phi = np.arctan2(points[:, 1], points[:, 0])
    return harmonics(z, phi, LMAX)[0]


def _orient(coef, axis, sign):
    # Subtracting antipodal values leaves twice the odd harmonics.
    values = _basis(axis)
    diff = 2 * np.einsum("ij,ij->i", values, coef * (DEG % 2))
    axis = np.where((sign * diff < 0)[:, None], -axis, axis)
    return axis, np.abs(diff)


def _rotate(coef, frames):
    """Evaluate f(Rx) in the original real harmonic basis for each frame R."""
    alpha, beta, gamma = Rotation.from_matrix(frames).as_euler("ZYZ").T
    out = np.empty_like(coef)
    root = np.sqrt(2)

    for l in range(1, LMAX + 1):
        # Convert sine and cosine modes to complex Condon–Shortley modes.
        m = np.arange(-l, l + 1)
        center = l * (l + 1) - 1
        k = np.arange(1, l + 1)
        z = np.empty((len(coef), len(m)), dtype=complex)
        z[:, l] = coef[:, center]
        z[:, l - k] = (coef[:, center + k] + 1j * coef[:, center - k]) / root
        z[:, l + k] = (-1) ** k * z[:, l - k].conj()

        # Pullback uses the adjoint Wigner matrix, here acting on row data.
        scale = np.sqrt((l - m[:-1]) * (l + m[:-1] + 1))
        plus = np.diag(scale, -1)
        d, V = np.linalg.eigh((plus - plus.T) / (2j))
        z *= np.exp(1j * alpha[:, None] * m)
        z = (z @ V.conj() * np.exp(1j * beta[:, None] * d)) @ V.T
        z *= np.exp(1j * gamma[:, None] * m)

        out[:, center] = z[:, l].real
        out[:, center + k] = root * z[:, l - k].real
        out[:, center - k] = root * z[:, l - k].imag

    return out


def align(coef):
    """Smooth and rotate maps into right-handed principal-axis frames.

    Parameters
    ----------
    coef : np.ndarray, shape (n, 288)
        Real coefficients through degree 16, before heat smoothing.

    Returns
    -------
    aligned : np.ndarray, shape (n, 288)
        Smoothed coefficients with the positive and negative axes oriented
        at longitudes -45 and 45 degrees, respectively, on the equator.
    spacing, positive, negative : np.ndarray, each shape (n,)
        Minimum adjacent eigenvalue gap divided by the eigenvalue range,
        then the magnitudes of both smoothed endpoint differences.
    """
    coef = np.asarray(coef) * FILTER
    tensor = (coef[:, 3:8] @ TENSOR).reshape(-1, 3, 3)
    e, v = np.linalg.eigh(tensor)
    spacing = np.diff(e).min(axis=1) / np.ptp(e, axis=1)

    p, positive = _orient(coef, v[:, :, 2], 1)
    n, negative = _orient(coef, v[:, :, 0], -1)
    x = (p + n) / np.sqrt(2)
    y = (n - p) / np.sqrt(2)
    frames = np.stack([x, y, np.cross(p, n)], axis=2)
    aligned = _rotate(coef, frames)

    # Check the rotation direction as well as preservation of the norm.
    np.testing.assert_allclose(np.linalg.det(frames), 1, atol=1e-12, rtol=0)
    before = np.linalg.norm(coef, axis=1)
    after = np.linalg.norm(aligned, axis=1)
    np.testing.assert_allclose(before, after, atol=1e-12, rtol=0)
    sample = slice(None, None, max(1, len(coef) // 25))
    points = FX[::173]
    directions = (frames[sample] @ points.T).transpose(0, 2, 1)
    basis = _basis(directions.reshape(-1, 3))
    values = basis.reshape(-1, len(points), len(DEG))
    truth = np.einsum("ijk,ik->ij", values, coef[sample])
    np.testing.assert_allclose(aligned[sample] @ _basis(points).T, truth,
                               atol=1e-11, rtol=0)
    return aligned, spacing, positive, negative


def _observations(case):
    n, field, directory, runs, burn, moves = case
    coeffs, recorded = [], []

    for start in ("l2oblate", "l2prolate"):
        for index in runs:
            name = f"B_N{n}_seed{field}_{start}_{index}.npz"
            with np.load(RESULTS / directory / name) as data:
                coef = data["coef"]
                kurt = data["kurt_fixed64"]

            if coef.shape != (moves // 10, len(DEG)) or len(kurt) != moves:
                raise ValueError(f"Unexpected sample dimensions for {name}")

            coeffs.append(coef[burn // 10:])
            recorded.append(kurt[burn:])

    recorded = np.concatenate(recorded)
    return np.vstack(coeffs), recorded.mean(), recorded[9::10].mean()


def _prediction(n, field, model):
    folder = RESULTS / "step6" / "theory"
    matches = folder.glob(f"{model}_N{n}_seed{field}_start*.json")
    states = []

    for path in sorted(matches):
        states.extend(s for s in json.loads(path.read_text())["found"]
                      if not s["rising"])

    state = max(states, key=lambda s: s["S"])
    coef = np.array(state["w"])[:len(DEG)]
    return coef[None, :], state["kurt_mean"], state["kurt_mean"]


def _kurtosis(coef):
    parts = []

    for start in range(0, len(coef), 256):
        square = (coef[start:start + 256] @ Y.T) ** 2
        parts.append((square ** 2 @ FW) / (square @ FW) ** 2)

    return np.concatenate(parts)


def _sign_sensitivity(aligned, positive, negative):
    """Reverse near-tied endpoint choices and reorient the pole as needed."""
    p, n = positive < 0.02, negative < 0.02
    swap = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    flip = np.diag([-1, -1, 1])
    shifts = []

    for selection, frame in [(p, swap), (n, flip @ swap), (p & n, flip)]:
        if not np.any(selection):
            continue

        # Measure the change in the pooled mean by spherical quadrature.
        total = aligned[selection].sum(axis=0) / len(aligned)
        diff = (_basis(FX @ frame) - Y) @ total
        shifts.append(np.sqrt(FW @ diff ** 2))

    return dict(small_positive_gaps=p.sum(), small_negative_gaps=n.sum(),
                sign_shift_L2=max(shifts, default=0.0))


def _maps(case):
    n, field = case[:2]
    p, m = np.array([[1, -1, 0], [1, 1, 0]]) / np.sqrt(2)
    endpoints = _basis(np.array([p, -p, m, -m]))
    maps, checks = [], []

    for model in ("hmc", "matrix", "mrs"):
        if model == "hmc":
            data = _observations(case)
        else:
            data = _prediction(n, field, model)

        coef, reported, saved = data
        aligned, spacing, positive, negative = align(coef)
        if not np.all(spacing > 1e-6):
            raise ValueError(f"Degenerate principal frame for {field} {model}")

        mean = aligned.mean(axis=0)
        maps.append(mean)
        a, b, c, d = endpoints @ mean
        np.testing.assert_allclose([a - b, d - c],
                                   [positive.mean(), negative.mean()],
                                   atol=1e-11, rtol=0)

        row = dict(N=n, field=field, model=model, maps=len(coef),
                   min_relative_eigengap=spacing.min(),
                   min_positive_gap=positive.min(),
                   min_negative_gap=negative.min(),
                   positive1=a, positive2=b, negative1=c, negative2=d,
                   reported_kappa=reported, saved_kappa=saved,
                   mean_kappa16=_kurtosis(aligned).mean(),
                   kappa_of_mean16=_kurtosis(mean[None, :])[0],
                   aligned_L2=np.linalg.norm(mean - maps[0]))
        row.update(_sign_sensitivity(aligned, positive, negative))
        print(f"N={n}, field {field}, {model}, L2={row['aligned_L2']:.6f}")
        checks.append(row)

    return np.array(maps), checks


def _mollweide(maps, height=420):
    """Synthesize a Mollweide raster by separating latitude and longitude."""
    y = (np.arange(height) + 0.5) * 2 / height - 1
    x = (np.arange(2 * height) + 0.5) * 2 / height - 2
    theta = np.arcsin(y)
    z = (2 * theta + np.sin(2 * theta)) / np.pi
    lon = np.pi / 2 * x[None, :] / np.cos(theta[:, None])
    basis, modes = harmonics(z, np.zeros_like(z), LMAX)
    order = np.array([m for l, m in modes])
    values = np.zeros((len(maps), len(y), len(x)))

    # At zero longitude, each cosine harmonic gives its latitude factor.
    for m in range(LMAX + 1):
        amplitude = basis[:, order == m]
        c = maps[:, order == m] @ amplitude.T
        values += c[:, :, None] * np.cos(m * lon)
        if m:
            s = maps[:, order == -m] @ amplitude.T
            values += s[:, :, None] * np.sin(m * lon)

    i = np.arange(0, height, 13)
    j = np.arange(0, 2 * height, 26)
    reference = harmonics(z[i], lon[i, j], LMAX)[0]
    np.testing.assert_allclose(values[:, i, j], maps @ reference.T,
                               atol=1e-12, rtol=0)
    return values


def _panel(ax, values, colors, norm):
    ax.set_axis_off()
    ax.set(xlim=(-2.02, 2.02), ylim=(-1.02, 1.02))
    image = ax.imshow(values, extent=(-2, 2, -1, 1), origin="lower",
                      interpolation="bilinear", cmap=colors, norm=norm)
    outline = Ellipse((0, 0), 4, 2, fill=False, color="#4b545f", lw=0.48,
                      zorder=3)
    ax.add_patch(outline)
    image.set_clip_path(outline)

    line = dict(color="#263849", alpha=0.27, lw=0.32)
    t = np.linspace(-np.pi / 2, np.pi / 2, 181)
    for lon in np.arange(-120, 121, 60):
        ax.plot(lon / 90 * np.cos(t), np.sin(t), **line)

    for lat in np.deg2rad(np.arange(-60, 61, 30)):
        def parallel(angle):
            return 2 * angle + np.sin(2 * angle) - np.pi * np.sin(lat)

        angle = brentq(parallel, -np.pi / 2, np.pi / 2)
        edge = 2 * np.cos(angle)
        ax.plot([-edge, edge], [np.sin(angle)] * 2, **line)


def _figure(maps):
    plt.switch_backend("Agg")
    mpl.rcParams.update({"font.family": "STIXGeneral", "font.size": 9,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42})

    raster = _mollweide(maps)
    colors = mpl.colormaps["RdBu_r"].resampled(1025)
    norm = mpl.colors.Normalize(-3.5, 3.5)
    if raster.min() < norm.vmin or raster.max() > norm.vmax:
        raise ValueError("Map exceeds common color limits")

    fig, axes = plt.subplots(2, 3, figsize=(6.5, 2.82))
    fig.subplots_adjust(left=0.097, right=0.998, bottom=0.195, top=0.914,
                        wspace=0.045, hspace=0.105)
    titles = ("Aligned HMC mean", "Matrix theory", "MRS theory")
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, pad=4, fontsize=10.5)

    for row, case in enumerate(CASES):
        n, field = case[:2]
        label = f"Field {field}\n$N = {n}$"
        ax = axes[row, 0]
        ax.text(-0.18, 0.5, label, transform=ax.transAxes, ha="center",
                va="center", fontsize=9.5, linespacing=1.4)

    for ax, values in zip(axes.flat, raster):
        _panel(ax, values, colors, norm)

    cax = fig.add_axes([0.338, 0.092, 0.454, 0.041])
    scale = mpl.cm.ScalarMappable(cmap=colors, norm=norm)
    bar = fig.colorbar(scale, cax=cax, orientation="horizontal",
                       ticks=np.arange(-3, 4))
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(length=2, pad=2, width=0.5)
    fig.text(0.32, 0.111, "Smoothed vorticity", ha="right", va="center")

    path = HERE / "figures" / "maps.pdf"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=450, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    maps = []
    rows = []

    for case in CASES:
        fields, checks = _maps(case)
        maps.extend(fields)
        rows.extend(checks)

    _figure(np.array(maps))
    with (HERE / "map_checks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
