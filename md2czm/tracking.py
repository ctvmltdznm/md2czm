"""
tracking.py
===========
Interface kinematics from a LAMMPS trajectory (OVITO).

In the first frame the interface is located as the largest gap between mineral
atoms along the interface normal, periodic wrap included. The two atoms
bounding that gap are then followed by ID through the trajectory. Their
relative vector is continued from frame to frame in the current, possibly
triclinic, cell: rel = p_up - p_lo + cell k, with the integer image vector k
that keeps rel continuous. Its normal component is the opening, its in-plane
components (relative to frame 0) the slips.

The previous scripts (separation.py, shear_separation.py) unwrapped with
norm(cell[:, i]), the length of the cell vector. In a tilted cell that is
longer than the box height, so a boundary crossing was corrected by the wrong
amount, and the tilt of the image across the normal boundary was ignored.

CLI:
    python -m md2czm.tracking shear_xy.lammpstrj --normal y -o separation.csv
"""

import argparse
import warnings

import numpy as np
import pandas as pd

AXES = 'xyz'


def _import_file(path):
    warnings.filterwarnings('ignore', message='.*OVITO.*PyPI')
    from ovito.io import import_file
    return import_file(path)



def find_interface_pair(pos, types, ids, cell, normal_idx, mineral_types):
    """IDs of the two mineral atoms bounding the largest gap along the normal."""
    mask = np.isin(types, mineral_types)
    if mask.sum() < 2:
        raise ValueError("fewer than two mineral atoms (types {})".format(mineral_types))
    L = cell[normal_idx, normal_idx]
    c = pos[mask, normal_idx]
    ids_m = ids[mask]
    order = np.argsort(c)
    c, ids_m = c[order], ids_m[order]
    gaps = np.append(np.diff(c), c[0] + L - c[-1])
    k = int(np.argmax(gaps))
    lower, upper = (ids_m[k], ids_m[k + 1]) if k < len(c) - 1 else (ids_m[-1], ids_m[0])
    return int(lower), int(upper), float(gaps[k])


def track_interface(traj, normal, mineral_types=(1, 2, 3), verbose=True):
    """
    Returns a DataFrame with one row per frame:
      frame, timestep, separation_<n>_A, shear_slip_<a>_A, shear_slip_<b>_A
    All lengths in Angstrom, relative to frame 0 for the slips; the separation
    is the absolute normal distance between the two atoms.
    """
    n = AXES.index(normal)
    inplane = [a for a in AXES if a != normal]
    pipe = _import_file(str(traj))
    nfr = pipe.source.num_frames

    d0 = pipe.compute(0)
    cell0 = np.array(d0.cell[:3, :3])
    pos0 = np.array(d0.particles['Position'])
    ids0 = np.array(d0.particles['Particle Identifier'])
    types0 = np.array(d0.particles['Particle Type'])
    lo, up, gap = find_interface_pair(pos0, types0, ids0, cell0, n, list(mineral_types))
    if verbose:
        print("  {}: {} frames, normal {}, gap {:.2f} A, atoms {} / {}".format(
            traj, nfr, normal, gap, lo, up))

    def get(data, pid):
        ids = np.asarray(data.particles['Particle Identifier'])
        i = np.flatnonzero(ids == pid)
        if len(i) == 0:
            return None
        return np.array(data.particles['Position'][i[0]])

    # Relative vector lower -> upper, continued across frames as
    #     rel(t) = p_up(t) - p_lo(t) + cell(t) k(t),
    # with the integer image vector k(t) chosen so that rel changes least from
    # the previous frame. The image of the upper crystal moves with the cell,
    # so box stretching and tilting enter the opening and the slip even when
    # neither atom crosses a periodic boundary.
    p_lo, p_up = get(d0, lo), get(d0, up)
    raw = p_up - p_lo
    k = -np.round(np.linalg.solve(cell0, raw))          # minimum image
    rel = raw + cell0 @ k
    if rel[n] < 0:                                       # upper must lie above the gap
        k[n] += 1
        rel = raw + cell0 @ k
    rel0 = rel.copy()

    rows = []
    for f in range(nfr):
        data = d0 if f == 0 else pipe.compute(f)
        cell = np.array(data.cell[:3, :3])
        ts = data.attributes.get('Timestep', f)
        if f > 0:
            p_lo, p_up = get(data, lo), get(data, up)
            if p_lo is None or p_up is None:
                raise RuntimeError("lost atom {} or {} at frame {}".format(lo, up, f))
            raw = p_up - p_lo
            k = np.round(np.linalg.solve(cell, rel - raw))
            rel = raw + cell @ k
        row = {'frame': f, 'timestep': int(ts),
               'separation_{}_A'.format(normal): rel[n]}
        for a in inplane:
            i = AXES.index(a)
            row['shear_slip_{}_A'.format(a)] = rel[i] - rel0[i]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.attrs['info'] = dict(trajectory=str(traj), normal=normal, frames=nfr, gap_A=gap,
                            lower_id=lo, upper_id=up,
                            box_normal_A=float(cell0[n, n]))
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('trajectory')
    p.add_argument('--normal', required=True, choices=list(AXES))
    p.add_argument('--mineral-types', default='1,2,3',
                   help='comma-separated atom types of the mineral [1,2,3]')
    p.add_argument('-o', '--output', default=None)
    a = p.parse_args()
    df = track_interface(a.trajectory, a.normal,
                         [int(t) for t in a.mineral_types.split(',')])
    out = a.output or a.trajectory.rsplit('.', 1)[0] + '_separation.csv'
    df.to_csv(out, index=False)
    print("  written {}".format(out))


if __name__ == '__main__':
    main()
