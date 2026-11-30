"""
average.py
==========
Face-averaged cohesive parameters per interface type, for
HomogenizedExponentialCZM.

Averaging rules
---------------
  normal_strength, delta_0_normal : mean over the normal jobs (one per face)
  shear_strength,  delta_0_tangent: mean over all shear jobs (both in-plane
      directions, all faces). The in-plane directions are local to each face
      and carry no common meaning once averaged, so shear_strength_s =
      shear_strength_t.
  mu, eta : HomogenizedExponentialCZM takes one value of each for all modes,
      so each is the equal-weight mean of its normal-mode and shear-mode means.
Every +- is the sample standard deviation over the jobs of that group.

Groups map a name to a list of label prefixes (dataset/face), e.g.
    protein: [1_2jyp/100, 1_2jyp/010, 1_2jyp/001]
A job belongs to a group if its label starts with one of the prefixes + '/'.

CLI:
    python -m md2czm.average results/czm_summary.dat --manifest manifests/coral_2025.yaml
"""

import argparse
import sys

import numpy as np

LENGTH_UNITS = {'nm': 1.0, 'um': 1e-3, 'mm': 1e-6}


def parse_summary(path):
    """Read czm_summary.dat; columns are matched by the header line."""
    header, rows = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if header is None:
                header = parts
                continue
            if len(parts) != len(header):
                raise ValueError("malformed row in {}: {}".format(path, line))
            row = dict(zip(header, parts))
            for k in row:
                if k not in ('label', 'mode', 'stop'):
                    row[k] = float(row[k])
            rows.append(row)
    if header is None:
        raise ValueError("no header line in {}".format(path))
    return rows


def _stats(vals):
    v = np.asarray(vals, float)
    if len(v) == 0:
        return float('nan'), float('nan'), 0
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float('nan')), len(v)


def _members(rows, prefixes):
    return [r for r in rows if any(r['label'].startswith(p.rstrip('/') + '/') for p in prefixes)]


def average(rows, groups, length_unit='um', source=''):
    """Returns (text of the averaged-parameter file, dict of results per group)."""
    to_model = LENGTH_UNITS[length_unit]
    out = ["# Face-averaged CZM parameters{}".format(' from ' + source if source else ''),
           "# Model length unit: {}".format(length_unit), ""]
    results = {}
    for name, prefixes in groups.items():
        mem = _members(rows, prefixes)
        if not mem:
            print("  group {}: no jobs found for {}".format(name, prefixes))
            continue
        nrm = [r for r in mem if r['mode'] == 'normal']
        shr = [r for r in mem if r['mode'] == 'shear']
        g = {}
        for key, sub in (('n', nrm), ('s', shr)):
            for col in ('T_peak_MPa', 'delta_0_nm', 'mu', 'eta'):
                g[key, col] = _stats([r[col] for r in sub])
        mu = 0.5 * (g['n', 'mu'][0] + g['s', 'mu'][0])
        eta = 0.5 * (g['n', 'eta'][0] + g['s', 'eta'][0])
        Tn, Ts = g['n', 'T_peak_MPa'][0], g['s', 'T_peak_MPa'][0]
        dn, ds = g['n', 'delta_0_nm'][0], g['s', 'delta_0_nm'][0]
        results[name] = dict(normal_strength=Tn, shear_strength=Ts,
                             delta_0_normal_nm=dn, delta_0_tangent_nm=ds, mu=mu, eta=eta,
                             n_normal=len(nrm), n_shear=len(shr))

        flags = [r['label'] for r in mem if r.get('brittle', 0)]
        flips = [r['label'] for r in mem if r.get('flipped', 0)]
        resf = ['{} ({:.2f})'.format(r['label'], r['res_frac'])
                for r in mem if abs(r.get('res_frac', 0.05) - 0.05) > 1e-12]
        short = [r['label'] for r in mem if r['stop'] in ('end_of_data', 'no_peaks')]
        mism = [r['label'] for r in mem if r.get('n_frames', 0) != r.get('n_stress', 0)]

        out.append("# " + "=" * 70)
        out.append("# {}: {} normal, {} shear jobs  ({})".format(
            name, len(nrm), len(shr), ', '.join(prefixes)))
        for key, lab in (('n', 'normal'), ('s', 'shear ')):
            out.append("#   {}: T = {:.1f} +- {:.1f} MPa, delta_0 = {:.4f} +- {:.4f} nm, "
                       "mu = {:.3f} +- {:.3f}, eta = {:.3f} +- {:.3f}".format(
                           lab, *g[key, 'T_peak_MPa'][:2], *g[key, 'delta_0_nm'][:2],
                           *g[key, 'mu'][:2], *g[key, 'eta'][:2]))
        for what, lst in (('elastic-brittle fallback', flags),
                          ('residual_frac override', resf),
                          ('stop end_of_data / no_peaks', short),
                          ('frame/stress row mismatch', mism),
                          ('shear signs flipped', flips)):
            if lst:
                out.append("#   NOTE {}: {}".format(what, ', '.join(lst)))
        out += ["# " + "=" * 70,
                "# [Materials]",
                "#   [czm_{}]".format(name),
                "#     type             = HomogenizedExponentialCZM",
                "#     normal_strength  = {:.2f}   # MPa".format(Tn),
                "#     shear_strength_s = {:.2f}   # MPa".format(Ts),
                "#     shear_strength_t = {:.2f}   # MPa".format(Ts),
                "#     delta_0_normal   = {:.4e}   # {} ({:.4f} nm)".format(dn * to_model, length_unit, dn),
                "#     delta_0_tangent  = {:.4e}   # {} ({:.4f} nm)".format(ds * to_model, length_unit, ds),
                "#     mu               = {:.4f}".format(mu),
                "#     eta              = {:.4f}".format(eta),
                "#   []",
                "# []",
                "# Table row: sigma_n^u & tau^u & delta_0n & delta_0t & mu & eta",
                "#   {:.0f} & {:.0f} & {:.3f} & {:.3f} & {:.2f} & {:.2f}".format(Tn, Ts, dn, ds, mu, eta),
                ""]
    return "\n".join(out), results


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('summary')
    p.add_argument('--manifest', required=True, help='manifest with a "groups" section')
    p.add_argument('--length-unit', default=None, choices=sorted(LENGTH_UNITS))
    p.add_argument('-o', '--output', default='czm_averaged.dat')
    a = p.parse_args()
    import yaml
    man = yaml.safe_load(open(a.manifest))
    unit = a.length_unit or man.get('length_unit', 'um')
    text, _ = average(parse_summary(a.summary), man['groups'], unit, a.summary)
    open(a.output, 'w').write(text)
    print(text)


if __name__ == '__main__':
    sys.exit(main())
