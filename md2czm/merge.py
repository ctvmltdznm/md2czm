"""
merge.py
========
Pair the interface kinematics (tracking.py) with the stress of the whole
simulation cell, frame by frame.

Use the whole-cell stress (stress_all.dat). By equilibrium, its sigma_nn and
sigma_ns equal the tractions transmitted across the interface. The stress
averaged over the interfacial layer alone is the stress inside the soft layer,
and for shear it is 6-10x lower.

stress_all.dat: one header line, then
    Eng_strain True_strain S11 S22 S33 S12 S13 S23   (stress in GPa)

The two files are matched by row index, so the stress and the trajectory must
be written at the same frequency. If the row counts differ, the longer one is
truncated and the mismatch is reported (n_frames, n_stress).

CLI:
    python -m md2czm.merge separation.csv stress_all.dat -o merged.dat
"""

import argparse
import pandas as pd

STRESS_COLS = ['Eng_strain', 'True_strain', 'S11', 'S22', 'S33', 'S12', 'S13', 'S23']


def read_stress(path):
    return pd.read_csv(path, sep=r'\s+', skiprows=1, header=None, names=STRESS_COLS)


def merge(separation, stress_path):
    """separation: DataFrame or CSV path. Returns (merged DataFrame, n_frames, n_stress)."""
    sep = pd.read_csv(separation) if isinstance(separation, str) else separation.copy()
    st = read_stress(stress_path)
    n_frames, n_stress = len(sep), len(st)
    n = min(n_frames, n_stress)
    sep = sep.iloc[:n].drop(columns=[c for c in ('frame', 'timestep') if c in sep])
    merged = pd.concat([st.iloc[:n].reset_index(drop=True),
                        sep.reset_index(drop=True)], axis=1)
    return merged, n_frames, n_stress


def write_merged(df, path):
    df.to_csv(path, sep=' ', index=False, float_format='%.6f')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('separation_csv')
    p.add_argument('stress_dat')
    p.add_argument('-o', '--output', default=None)
    a = p.parse_args()
    df, nf, ns = merge(a.separation_csv, a.stress_dat)
    if nf != ns:
        print("  WARNING: {} frames vs {} stress rows; truncated to {}".format(nf, ns, len(df)))
    out = a.output or a.stress_dat.replace('.dat', '_with_separation.dat')
    write_merged(df, out)
    print("  written {} ({} rows)".format(out, len(df)))


if __name__ == '__main__':
    main()
