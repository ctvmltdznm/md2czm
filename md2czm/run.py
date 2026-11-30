"""
run.py
======
Manifest-driven batch: trajectories -> interface kinematics -> merge with the
cell stress -> fit (T_peak, delta_0, mu, eta) -> summary -> face averages.

Expected layout under the manifest root (one face directory per interface
orientation, or the dataset directory itself if it has a single interface):

    <dataset>/[<face>/]<mode>/trjs/<anything>.lammpstrj
    <dataset>/[<face>/]<mode>/stress_data/stress_all.dat

<mode> is xx, yy, zz (tension) or xy, xz, yz (shear). With interface normal n:
    nn                   -> mode I, traction S_nn, opening along n
    n-containing shears  -> sliding, traction S_ns, slip along the other axis
    everything else      -> in-plane loading, skipped

Nothing is written under the root. Per job, the output directory holds
separation.csv (cached: tracking a 2 GB trajectory is the slow step),
merged.dat, fit_params.dat and fit.png.

Usage:
    python -m md2czm.run manifests/coral_2025.yaml              # everything
    python -m md2czm.run manifests/coral_2025.yaml --dry-run    # list jobs
    python -m md2czm.run manifests/coral_2025.yaml --jobs 4 --only 1_2jyp
    python -m md2czm.run manifests/coral_2025.yaml --stage fit  # refit cached tracks
"""

import argparse
import contextlib
import io
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import average as avg
from . import fit, merge, tracking

AXES = 'xyz'
MODES = ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')
FIT_DEFAULTS = dict(smooth_window=15, smooth_poly=3, env_threshold=0.12,
                    max_peaks=6, residual_frac=0.05, stress_unit='GPa')
SUMMARY_COLS = ['label', 'mode', 'T_peak_MPa', 'delta_0_nm', 'mu', 'eta',
                'Gc_J_per_m2', 'r_cut', 'T_cut_frac', 'n_peaks', 'stop',
                'env_thr', 'res_frac', 'brittle', 'flipped', 'n_frames', 'n_stress',
                'rmse_load_MPa']


# ---------------------------------------------------------------- manifest
def load_manifest(path):
    import yaml
    man = yaml.safe_load(open(path))
    for name, ds in man['datasets'].items():
        faces = ds.get('faces')
        if faces:
            bad = [k for k in faces if not isinstance(k, str)]
            if bad:
                raise ValueError("dataset {}: face keys {} must be quoted in YAML "
                                 "('010' unquoted is read as a number)".format(name, bad))
        elif ds.get('normal') not in AXES:
            raise ValueError("dataset {}: give 'faces' or 'normal'".format(name))
    return man


def discover_jobs(man):
    root = Path(man['root'])
    jobs, skipped = [], []
    for ds, spec in man['datasets'].items():
        faces = spec.get('faces') or {None: spec['normal']}
        for face, normal in faces.items():
            fdir = root / ds / face if face else root / ds
            if not fdir.is_dir():
                skipped.append((str(fdir), 'directory missing'))
                continue
            for mode in MODES:
                mdir = fdir / mode
                if not mdir.is_dir():
                    continue
                label = '/'.join(p for p in (ds, face, mode) if p)
                a, b = mode
                if a == b == normal:
                    kind, trac, sep = 'normal', 'S{0}{0}'.format(AXES.index(a) + 1), \
                                      'separation_{}_A'.format(normal)
                elif a != b and normal in mode:
                    other = b if a == normal else a
                    i, j = sorted((AXES.index(a) + 1, AXES.index(b) + 1))
                    kind, trac, sep = 'shear', 'S{}{}'.format(i, j), 'shear_slip_{}_A'.format(other)
                else:
                    skipped.append((label, 'in-plane loading for normal ' + normal))
                    continue
                trjs = sorted((mdir / 'trjs').glob('*.lammpstrj'))
                stress = mdir / 'stress_data' / 'stress_all.dat'
                if len(trjs) != 1 or not stress.is_file():
                    skipped.append((label, '{} trajectories, stress_all.dat {}'.format(
                        len(trjs), 'found' if stress.is_file() else 'missing')))
                    continue
                jobs.append(dict(label=label, dataset=ds, face=face, mode_dir=mode,
                                 normal=normal, mode=kind, traction_col=trac, sep_col=sep,
                                 trajectory=str(trjs[0]), stress=str(stress)))
    return jobs, skipped


def fit_settings(man, label):
    s = dict(FIT_DEFAULTS)
    s.update(man.get('fit') or {})
    for prefix, ov in (man.get('overrides') or {}).items():
        if label == prefix or label.startswith(prefix.rstrip('/') + '/'):
            s.update(ov)
    return s


# ---------------------------------------------------------------- stages
def _track(job, outdir, mineral_types, force):
    out = Path(outdir) / job['label'] / 'separation.csv'
    if out.is_file() and not force:
        return job['label'], 'cached', 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = tracking.track_interface(job['trajectory'], job['normal'], mineral_types, verbose=False)
    info = df.attrs.get('info', {})
    (out.parent / 'tracking_info.txt').write_text(
        "".join("{} = {}\n".format(k, v) for k, v in info.items()) +
        "# check in OVITO: the two atom IDs must bound the interfacial layer\n")
    tmp = out.with_suffix('.tmp')
    df.to_csv(tmp, index=False)
    os.replace(tmp, out)            # never leave a half-written cache behind
    return job['label'], 'tracked {} frames'.format(len(df)), time.time() - t0


def _fit(job, outdir, settings):
    d = Path(outdir) / job['label']
    df, nf, ns = merge.merge(str(d / 'separation.csv'), job['stress'])
    merge.write_merged(df, d / 'merged.dat')
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        r = fit.extract(str(d / 'merged.dat'), job['mode'], job['traction_col'], job['sep_col'],
                        stress_unit=settings['stress_unit'],
                        smooth_window=settings['smooth_window'],
                        smooth_poly=settings['smooth_poly'],
                        env_threshold=settings['env_threshold'],
                        max_peaks=settings['max_peaks'],
                        residual_frac=settings['residual_frac'],
                        output_base=str(d / 'fit'))
    (d / 'fit_log.txt').write_text(log.getvalue())
    _plot_kinematics(df, job, d / 'kinematics.png')
    r.update(label=job['label'], mode=job['mode'], n_frames=nf, n_stress=ns)
    return r


def _plot_kinematics(df, job, path):
    """Traction and opening/slip against frame: shows at once whether the tracked
    pair actually opens or slides while the traction drops."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fr = np.arange(len(df))
    T = df[job['traction_col']].values * 1e3
    dl = (df[job['sep_col']].values - df[job['sep_col']].values[0]) / 10.0
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(fr, T, 'b-', lw=1.2)
    ax.set_xlabel('frame'); ax.set_ylabel('{} (MPa)'.format(job['traction_col']), color='b')
    ax2 = ax.twinx()
    ax2.plot(fr, dl, 'r-', lw=1.2)
    ax2.set_ylabel('{} (nm)'.format('opening' if job['mode'] == 'normal' else 'slip'), color='r')
    ax.set_title(job['label'], fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def write_summary(results, failed, path):
    with open(path, 'w') as f:
        f.write("# md2czm summary. delta_0 in nm; Gc integrated to delta_cut only;\n")
        f.write("# r_cut = delta_cut/delta_0; T_cut_frac = smoothed MD traction at delta_cut / T_peak;\n")
        f.write("# brittle = elastic-brittle fallback used; flipped = shear signs normalised;\n")
        f.write("# n_frames != n_stress means the two files were truncated to the shorter one.\n")
        f.write(" ".join(SUMMARY_COLS) + "\n")
        for r in results:
            f.write("{} {} {:.2f} {:.5f} {:.4f} {:.4f} {:.5f} {:.3f} {:.3f} {:d} {} "
                    "{:.3f} {:.3f} {:d} {:d} {:d} {:d} {:.2f}\n".format(
                        r['label'], r['mode'], r['T_peak'], r['delta_0'] * 1e6, r['mu'], r['eta'],
                        r['Gc'] * 1e3, r['r_c'], r['T_cut_frac'], int(r['n_peaks']),
                        r['stop_reason'], r['env_threshold'], r['residual_frac'],
                        int(r['elastic_brittle']), int(r['flipped']),
                        int(r['n_frames']), int(r['n_stress']),
                        r['rmse_load'] if not np.isnan(r['rmse_load']) else -1.0))
        for label, reason in failed:
            f.write("# FAILED {} -- {}\n".format(label, reason))


# ---------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('manifest')
    p.add_argument('--stage', choices=['all', 'track', 'fit'], default='all',
                   help='track: kinematics only; fit: reuse cached kinematics [all]')
    p.add_argument('--only', action='append', default=[],
                   help='run only labels containing this string (repeatable)')
    p.add_argument('--jobs', type=int, default=1, help='parallel tracking processes [1]')
    p.add_argument('--force-track', action='store_true', help='ignore cached separation.csv')
    p.add_argument('--dry-run', action='store_true', help='list jobs and exit')
    a = p.parse_args(argv)

    man = load_manifest(a.manifest)
    outdir = Path(man.get('output', 'results'))
    jobs, skipped = discover_jobs(man)
    if a.only:
        jobs = [j for j in jobs if any(s in j['label'] for s in a.only)]

    print("{} jobs, {} skipped".format(len(jobs), len(skipped)))
    if a.dry_run:
        for j in jobs:
            print("  {:<28s} {:6s} {:4s} {:16s} {}".format(
                j['label'], j['mode'], j['traction_col'], j['sep_col'],
                Path(j['trajectory']).name))
        for s in skipped:
            print("  skip {:<23s} {}".format(*s))
        return 0

    outdir.mkdir(parents=True, exist_ok=True)
    mineral = man.get('mineral_types', [1, 2, 3])

    failed = []
    if a.stage in ('all', 'track'):
        print("\n-- tracking")
        with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            futs = {ex.submit(_track, j, str(outdir), mineral, a.force_track): j for j in jobs}
            for fu in as_completed(futs):
                j = futs[fu]
                try:
                    label, what, dt = fu.result()
                    print("  {:<28s} {} ({:.0f} s)".format(label, what, dt))
                except Exception as e:
                    failed.append((j['label'], 'tracking: {}'.format(e)))
                    print("  {:<28s} FAILED: {}".format(j['label'], e))
        if a.stage == 'track':
            return 0

    print("\n-- fitting")
    results = []
    bad = {f[0] for f in failed}
    for j in jobs:
        if j['label'] in bad:
            continue
        if not (outdir / j['label'] / 'separation.csv').is_file():
            failed.append((j['label'], 'no separation.csv (run tracking first)'))
            continue
        try:
            r = _fit(j, outdir, fit_settings(man, j['label']))
            results.append(r)
            note = ''.join([
                '  BRITTLE' if r['elastic_brittle'] else '',
                '  flipped' if r['flipped'] else '',
                '  frames {}/{}'.format(r['n_frames'], r['n_stress'])
                if r['n_frames'] != r['n_stress'] else ''])
            print("  {:<28s} {:6s} T={:7.1f} MPa d0={:.4f} nm mu={:.3f} eta={:.3f} "
                  "r_cut={:5.1f} T_cut={:4.0%} {}{}".format(
                      j['label'], j['mode'], r['T_peak'], r['delta_0'] * 1e6, r['mu'], r['eta'],
                      r['r_c'], r['T_cut_frac'], r['stop_reason'], note))
        except Exception as e:
            failed.append((j['label'], 'fit: {}'.format(e)))
            print("  {:<28s} FAILED: {}".format(j['label'], e))
            traceback.print_exc()

    summary = outdir / 'czm_summary.dat'
    write_summary(results, failed, summary)
    print("\nsummary: {}  ({} ok, {} failed)".format(summary, len(results), len(failed)))

    if man.get('groups') and results:
        text, _ = avg.average(avg.parse_summary(summary), man['groups'],
                              man.get('length_unit', 'um'), str(summary))
        (outdir / 'czm_averaged.dat').write_text(text)
        print("averages: {}\n".format(outdir / 'czm_averaged.dat'))
        print(text)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
