"""
plot.py
=======
Figure of the parameter extraction for selected jobs, e.g. Fig. czm_fitting of the paper.

Each panel is recomputed from <results>/<label>/merged.dat with the functions and
settings of md2czm.fit, so the figure shows exactly what was fitted, and the result
is checked against <results>/czm_summary.dat. Nothing is typed in by hand.

    python -m md2czm.plot results_2025 1_2jyp/001/zz 1_2jyp/001/xz \
        --titles "(a) Mode I, protein-mediated, (001) face" \
                 "(b) Mode II, protein-mediated, (001) face" \
        -o czm_fitting_example
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import fit
from .average import parse_summary

C_RAW, C_SM, C_MOD, C_D0, C_CUT = '#A8C8E8', '#1457A3', '#C62828', '#555555', '#D97000'


def columns(merged_path, label):
    """Traction and kinematic column of a job, from its mode directory and merged.dat."""
    header = open(merged_path).readline().split()
    normal = [c.split('_')[1] for c in header if c.startswith('separation_')][0]
    a, b = label.rstrip('/').split('/')[-1]
    ax = 'xyz'
    if a == b:
        return 'normal', 'S{0}{0}'.format(ax.index(a) + 1), 'separation_{}_A'.format(normal)
    i, j = sorted((ax.index(a) + 1, ax.index(b) + 1))
    other = b if a == normal else a
    return 'shear', 'S{}{}'.format(i, j), 'shear_slip_{}_A'.format(other)


def recompute(merged, mode, tcol, scol, s):
    """Same steps as fit.extract (standard path), returning arrays in nm and MPa."""
    sep_mm, T = fit.load_data(str(merged), tcol, scol, s['stress_unit'])
    if mode == 'normal':
        d, T = fit.prepare_normal(sep_mm, T)
    else:
        d, T, _ = fit.prepare_shear(sep_mm, T)
    Ts = fit.smooth_sg(T, s['smooth_window'], s['smooth_poly'])
    if mode == 'normal':
        pk, _, Tp, d0 = fit.find_peak_normal(d, Ts)
    else:
        pk, _, Tp, d0 = fit.find_peak_shear(d, Ts)
    dl, Tl = fit.get_loading_branch(d, Ts, pk)
    mu, _, _ = fit.fit_mu(dl, Tl, Tp, d0)
    if mu >= 9.5:
        raise ValueError("elastic-brittle job: not suitable as an example")
    dc, _, pd_, pT, n, stop = fit.find_softening_cutoff(d, Ts, pk, Tp, s['env_threshold'], s['max_peaks'])
    eta = fit.solve_eta(dc, Tp, d0, s['residual_frac'])
    return dict(d=d * 1e6, T=T, Ts=Ts, Tp=Tp, d0=d0 * 1e6, mu=mu, eta=eta, dcut=dc * 1e6,
                env_d=pd_[1:] * 1e6, env_T=pT[1:], stop=stop)


def panel(ax, r, mode, title):
    ax.scatter(r['d'], r['T'], s=10, alpha=0.5, c=C_RAW, edgecolors='none', label='Raw MD', zorder=1)
    ax.plot(r['d'], r['Ts'], color=C_SM, lw=1.6, label='Smoothed MD', zorder=2)
    dm = np.concatenate([np.linspace(1e-4 * r['d0'], r['d0'], 150), np.linspace(r['d0'], r['dcut'], 450)])
    ax.plot(dm, fit.czm_traction(dm / 1e6, r['Tp'], r['d0'] / 1e6, r['mu'], r['eta']), color=C_MOD, lw=2.2,
            zorder=3, label='Eq. fit: $\\mu$={:.2f}, $\\eta$={:.2f}'.format(r['mu'], r['eta']))
    if len(r['env_d']):
        ax.scatter(r['env_d'], r['env_T'], marker='D', s=46, color=C_CUT, edgecolors='#7A3A00',
                   linewidths=0.9, zorder=5, label='Envelope maxima (n={})'.format(len(r['env_d'])))
    ax.scatter([r['d0']], [r['Tp']], s=70, color=C_MOD, edgecolors='#7A0000', linewidths=1.4, zorder=6,
               label='$T_{{\\max}}$ = {:.0f} MPa'.format(r['Tp']))
    ax.axvline(r['d0'], color=C_D0, ls='--', lw=1.0, alpha=0.75, zorder=0)
    ax.axvline(r['dcut'], color=C_CUT, ls=':', lw=1.5, alpha=0.9, zorder=0)
    ax.axhline(0, color='k', lw=0.5, alpha=0.3)
    lo, hi = ax.get_ylim()
    y = lo + 0.03 * (hi - lo)
    ax.text(r['d0'], y, r'$\delta_0$', ha='center', va='bottom', color=C_D0, fontsize=10)
    ax.text(r['dcut'], y, r'$\delta_{\mathrm{cut}}$', ha='center', va='bottom', color=C_CUT, fontsize=10)
    ax.set_xlabel('Normal separation [nm]' if mode == 'normal' else 'Tangential slip [nm]')
    ax.set_ylabel('Traction [MPa]')
    ax.set_title(title, fontsize=11, pad=6)
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.92, edgecolor='#cccccc')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('results', help='output directory of md2czm.run')
    p.add_argument('labels', nargs='+', help='job labels, one panel each')
    p.add_argument('--titles', nargs='+', default=None)
    p.add_argument('--smooth-window', type=int, default=15)
    p.add_argument('--smooth-poly', type=int, default=3)
    p.add_argument('--env-threshold', type=float, default=0.12)
    p.add_argument('--max-peaks', type=int, default=6)
    p.add_argument('--residual-frac', type=float, default=0.05)
    p.add_argument('-o', '--output', default='czm_fitting_example')
    a = p.parse_args(argv)
    s = dict(smooth_window=a.smooth_window, smooth_poly=a.smooth_poly, env_threshold=a.env_threshold,
             max_peaks=a.max_peaks, residual_frac=a.residual_frac, stress_unit='GPa')
    res = Path(a.results)
    summary = {r['label']: r for r in parse_summary(res / 'czm_summary.dat')}
    titles = a.titles or a.labels

    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10, 'axes.labelsize': 11})
    fig, axes = plt.subplots(1, len(a.labels), figsize=(5 * len(a.labels), 4.2), squeeze=False)
    for ax, label, title in zip(axes[0], a.labels, titles):
        merged = res / label / 'merged.dat'
        mode, tcol, scol = columns(merged, label)
        r = recompute(merged, mode, tcol, scol, s)
        sm = summary.get(label)
        if sm is None:
            print("  {}: not in czm_summary.dat, cannot cross-check".format(label))
        else:
            for key, mine in (('T_peak_MPa', r['Tp']), ('delta_0_nm', r['d0']), ('mu', r['mu']), ('eta', r['eta'])):
                if abs(mine - sm[key]) > 2e-3 * max(1.0, abs(sm[key])):
                    raise SystemExit("{}: {} = {:.4f} here but {:.4f} in the summary; the settings "
                                     "differ from the run".format(label, key, mine, sm[key]))
        panel(ax, r, mode, title)
        print("  {:<22s} T_max={:.0f} MPa  delta_0={:.3f} nm  mu={:.2f}  eta={:.2f}  "
              "delta_cut={:.2f} nm ({}, {} maxima)".format(label, r['Tp'], r['d0'], r['mu'], r['eta'],
                                                           r['dcut'], r['stop'], len(r['env_d'])))
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig('{}.{}'.format(a.output, ext), dpi=300, bbox_inches='tight', facecolor='white')
    print("  written {}.png / .pdf".format(a.output))


if __name__ == '__main__':
    main()
