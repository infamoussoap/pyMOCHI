"""Starting fields for the N = 48 and 96 runs. Use with python/zeitlin.py; the same seed gives the same flow at every N >= 32.

    family A   z.random_field(np.random.default_rng(seed), 2, 8)      seeds 1-32   (the family already in use)
    family B   blob_field(z, 3000 + seed)                             seeds 1-16   (30 random Gaussian vortices)
    published  published_field(z)                                     one field    (Dritschel, Qi & Marston 2015, Appendix A)

All have zero angular momentum, which cpp/zeitlin_mc.cpp needs: its sampler always holds L at zero (Sampler::L0).
"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss, legval


def blob_field(z, seed, n=30, k=20.0, L=20):
    """n Gaussian vortices exp(-k |x - x_i|^2), positions uniform, strengths N(0, 1); degrees 2..L kept, unit rms.
    The width k = 20 is that of the four-vortex test of Modin & Viviani (2020), eq. 15."""
    r = np.random.default_rng(seed)
    u = r.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    G = r.normal(size=n)
    x, w = leggauss(200)
    a = [2 * math.pi * (w * np.exp(-2 * k * (1 - x)) * legval(x, [0] * l + [1])).sum() for l in range(L + 1)]
    ct, ph = u[:, 2], np.arctan2(u[:, 1], u[:, 0])
    st = np.sqrt(1 - ct ** 2)
    c = {}
    for l in range(2, L + 1):
        for m in range(l + 1):  # orthonormal associated Legendre function, positive near the north pole
            p = np.full(n, math.sqrt(1 / (4 * math.pi)))
            for q in range(1, m + 1):
                p = p * st * math.sqrt((2 * q + 1) / (2 * q))
            q0, q1 = np.zeros(n), p
            for q in range(m + 1, l + 1):
                f = math.sqrt((4 * q * q - 1) / (q * q - m * m))
                g = math.sqrt(((q - 1) ** 2 - m * m) / (4 * (q - 1) ** 2 - 1)) if q > m + 1 else 0
                q0, q1 = q1, f * (ct * q1 - g * q0)
            c[l, m] = complex(a[l] * (G * q1 * np.exp(-1j * m * ph)).sum())
    return z.field(c)


# stream-function coefficients psi_lm, m = 0..l, of arXiv:1506.01015, Appendix A
PSI = {
    4: [-0.0114727, (0.0255012+0.0337679j), (-0.0366116-0.0312419j), (0.000614585+0.000602384j), (0.0160784-0.0194655j)],
    5: [0.00357198, (-0.000446705-0.0100286j), (0.0100984+0.00778139j), (-0.0142904-0.00864324j), (0.0156104-0.0111872j), (-0.00275238-0.0106832j)],
    6: [-0.00352493, (-0.00739953+0.00218422j), (0.0140976+0.00864871j), (-0.0141289-0.00654953j), (0.0200989-0.0152088j), (0.00682398+0.0132045j), (0.00919374+0.00889445j)],
    7: [0.00269739, (-0.00607359-0.00179029j), (0.00299202-0.0115332j), (-0.00418447-0.000665072j), (0.00853673-0.0011805j), (-0.00229449-0.00731682j), (0.00315312-0.00332254j), (0.0127047+0.000153664j)],
    8: [-0.0070908, (-0.00820113-0.00180399j), (0.00726466-0.00109238j), (0.00327615+0.00732665j), (-0.00418371+0.00764604j), (-0.00506492+0.00152613j), (0.00289222-0.0126644j), (-0.00113653-0.00983086j), (0.00390903+0.00337946j)],
    9: [0.00366743, (-0.00670701-0.0052387j), (-0.00102863-0.00831521j), (-0.00429645+0.00881862j), (0.00487287-0.00708109j), (-0.00183309-0.00476393j), (0.0124893-0.00170479j), (0.00438044+0.00091529j), (-0.00309726-0.000427295j), (-0.0053439+0.00203709j)],
    10: [-0.00507863, (-0.00247735+0.00024564j), (-0.00357194-0.00141963j), (-0.00077508+0.00719427j), (-0.00462811-0.00550109j), (-0.00101044-0.00773111j), (0.00395564+0.0027653j), (0.00121852+0.00310834j), (0.00314655+0.000289766j), (-0.00279021-0.00314691j), (0.00258861-0.000254598j)],
}


def published_field(z):
    return z.field({(l, m): -l * (l + 1) * v for l, row in PSI.items() for m, v in enumerate(row)})
