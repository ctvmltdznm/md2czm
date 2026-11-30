"""
Synthetic test tree in the layout of the 2025 interface simulations.

Two mineral slabs (types 1-3) with a soft layer (type 4) between them. The
upper slab is displaced by a prescribed opening or slip; shear runs tilt the
cell (triclinic) where LAMMPS can represent it. One face is shifted by half a
box along its normal, so that the interface straddles the periodic boundary.
The stress file carries the traction of a known dual-exponent law with
oscillations, so the fit has a target:
    T_peak = 600 MPa, delta_0 = 2.0 A (0.2 nm), mu = 1.0 (eta from envelope)
"""

import sys
from pathlib import Path

import numpy as np

AX = 'xyz'
T_PEAK_GPA, D0_A = 0.6, 2.0


def law(d):
    r = np.maximum(d / D0_A, 1e-12)
    T = np.where(r < 1, np.e * r * np.exp(-r), np.e * r ** 0.8 * np.exp(-r ** 0.8))
    return T_PEAK_GPA * T * (1 + 0.4 * np.sin(2 * np.pi * d / 2.5) * (r > 1))


def write_case(mdir, mode, normal, shift_half=False, sign=1.0, nfr=120, seed=0):
    rng = np.random.default_rng(seed)
    a, b = mode
    n = AX.index(normal)
    L = np.array([30.0, 30.0, 30.0])
    L[n] = 46.0
    m = 150
    base = rng.random((2 * m, 3)) * L
    base[:m, n] = 1 + rng.random(m) * 19          # lower slab 1..20
    base[m:, n] = 24 + rng.random(m) * 21         # upper slab 24..45 (gap 4, wrap gap 2)
    base[:m][np.argmax(base[:m, n]), n] = 20.0    # sharp surfaces
    base[m:][np.argmin(base[m:, n]), n] = 24.0
    soft = rng.random((40, 3)) * L
    soft[:, n] = 20.5 + rng.random(40) * 3
    types = np.r_[rng.integers(1, 4, 2 * m), np.full(40, 4)]
    ids = np.arange(1, len(types) + 1)
    if shift_half:
        base[:, n] += L[n] / 2
        soft[:, n] += L[n] / 2

    d = np.linspace(0, 14, nfr)                   # prescribed opening/slip, A
    shear = a != b
    slip_ax = (b if a == normal else a) if shear else normal
    s = AX.index(slip_ax)
    (mdir / 'trjs').mkdir(parents=True, exist_ok=True)
    (mdir / 'stress_data').mkdir(parents=True, exist_ok=True)
    fname = mdir / 'trjs' / ('shear_{}.lammpstrj'.format(mode) if shear
                             else 'tensile_{}.lammpstrj'.format(a))
    with open(fname, 'w') as f:
        for k, dk in enumerate(d):
            cell = np.diag(L.copy())
            pos = np.r_[base, soft].copy()
            up = np.zeros(len(pos), bool)
            up[m:2 * m] = True
            if shear:
                pos[up, s] += sign * dk
                # tilt the cell vector along the normal by the slip, if LAMMPS allows it
                if s < n:
                    cell[s, n] = sign * dk
            else:
                cell[n, n] = L[n] + dk
                pos[up, n] += dk
            pos += rng.normal(0, 0.03, pos.shape)
            # wrap into the (possibly triclinic) cell
            frac = np.linalg.solve(cell, pos.T).T
            frac -= np.floor(frac)
            pos = (cell @ frac.T).T
            xy, xz, yz = cell[0, 1], cell[0, 2], cell[1, 2]
            lx, ly, lz = cell[0, 0], cell[1, 1], cell[2, 2]
            f.write("ITEM: TIMESTEP\n{}\nITEM: NUMBER OF ATOMS\n{}\n".format(k * 100, len(pos)))
            f.write("ITEM: BOX BOUNDS xy xz yz pp pp pp\n")
            xlo, ylo, zlo = 0.0, 0.0, 0.0
            xlob = xlo + min(0, xy, xz, xy + xz); xhib = xlo + lx + max(0, xy, xz, xy + xz)
            ylob = ylo + min(0, yz); yhib = ylo + ly + max(0, yz)
            f.write("{} {} {}\n{} {} {}\n{} {} {}\n".format(
                xlob, xhib, xy, ylob, yhib, xz, zlo, lz, yz))
            f.write("ITEM: ATOMS id type x y z\n")
            for i in rng.permutation(len(pos)):       # LAMMPS reorders atoms
                f.write("{} {} {:.5f} {:.5f} {:.5f}\n".format(ids[i], types[i], *pos[i]))

    T = law(d) + 0.3                                  # 0.3 GPa pre-stress
    S = np.zeros((nfr, 6))
    col = {'xx': 0, 'yy': 1, 'zz': 2, 'xy': 3, 'xz': 4, 'yz': 5}[''.join(sorted(mode))]
    S[:, col] = sign * T if shear else T
    with open(mdir / 'stress_data' / 'stress_all.dat', 'w') as f:
        f.write("Eng_strain True_strain S11 S22 S33 S12 S13 S23\n")
        for k in range(nfr):
            f.write("{} {} {}\n".format(k * 0.002, k * 0.002, ' '.join('%.6f' % v for v in S[k])))


def build(root):
    root = Path(root)
    write_case(root / '1_2jyp/010/yy', 'yy', 'y', seed=1)
    write_case(root / '1_2jyp/010/xy', 'xy', 'y', sign=-1.0, seed=2)       # tilted, negative slip
    write_case(root / '1_2jyp/010/yz', 'yz', 'y', seed=3)
    write_case(root / '1_2jyp/100/xx', 'xx', 'x', shift_half=True, seed=4)  # interface across PBC
    write_case(root / 'water100/z2test/zz', 'zz', 'z', seed=5)
    write_case(root / 'water100/z2test/xz', 'xz', 'z', shift_half=True, seed=6)  # tilted + PBC
    write_case(root / 'water100/z2test/yz', 'yz', 'z', seed=7)
    write_case(root / 'water100/z2test/xx', 'xx', 'z', seed=8)                # in-plane: skipped


if __name__ == '__main__':
    build(sys.argv[1])
