"""
md2czm.fit  (v3 — envelope softening)
======================================================
Extract dual-exponent CZM parameters from MD traction-separation data.

Traction law (matches HomogenizedExponentialCZM exactly):
    Loading  (r < 1):  T = T_peak * e * r^mu  * exp(-r^mu)
    Softening (r > 1): T = T_peak * e * r^eta * exp(-r^eta)
    r = delta / delta_0

USAGE EXAMPLES
--------------
Mode I  (normal):
    python -m md2czm.fit stress_all_xx_with_separation.dat \
        --mode normal --traction-col S11 --sep-col separation_x_A \
        --output face100_normal

Mode II (shear):
    python -m md2czm.fit stress_all_xy_with_separation.dat \
        --mode shear --traction-col S12 --sep-col shear_slip_y_A \
        --output face100_shear_s

SOFTENING FITTING STRATEGY (v3)
--------------------------------
MD traction-separation curves show oscillating post-peak tractions
(stick-slip in shear; periodic re-adhesion in mode I) rather than
monotone decay.  The interface continues to carry load across many
bond-breaking events, and in a multi-interface continuum model this
enables gradual load redistribution rather than sudden failure.

The softening exponent eta is determined from a SINGLE-POINT CONDITION:

    czm_softening(delta_cut, eta, T_peak, delta_0) = T_residual

where delta_cut (the cutoff separation) is the separation of the first
post-peak oscillation maximum whose traction falls below
--env-threshold * T_peak (default 12 %), or of the --max-peaks-th maximum
(default 6) if the envelope stays above the threshold.
T_residual is --residual-frac * T_peak (default 5 %).

delta_cut is NOT the complete-failure opening delta_c of
HomogenizedExponentialCZM (defined there at 1 % of T_peak).

This avoids fitting through non-monotone oscillation peaks while
encoding the length scale of progressive failure.  With the 5 % condition,
eta = ln(5.744) / ln(r_cut), r_cut = delta_cut / delta_0:
    r_cut = 3 -> eta = 1.59,   5 -> 1.09,   10 -> 0.76,   15 -> 0.65.
eta < mu is typical but not enforced.

PRE-PROCESSING
--------------
Lengths: Angstrom in, mm internally (Gc in N/mm), nm in all reports.
Traction and separation are shifted so that T(0) = 0 and delta(0) = 0
(removes the equilibrium pre-stress).  Mode I: frames in which the
separation decreases are dropped.  Smoothing: Savitzky-Golay.

ELASTIC-BRITTLE FALLBACK
------------------------
If the mu fit hits its upper bound (mu >= 9.5: almost no loading frames
before the peak), delta_0 and eta are instead fitted jointly to the
oscillation peaks, and mu is refitted against frame index.  Such jobs are
flagged (brittle = 1) in the summary and must be reported.

STRESS SOURCE NOTE
------------------
Always use ALL-ATOMS stress; interface-only shear stress is ~10x too low.
"""

import sys, os, argparse
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import minimize_scalar, differential_evolution
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================================
# TRACTION MODEL
# =============================================================================

def czm_traction(delta, T_peak, delta_0, mu, eta):
    e = np.exp(1.0)
    r = np.where(delta > 1e-15, delta / delta_0, 1e-15)
    return np.where(r < 1.0,
                    T_peak * e * r**mu  * np.exp(-r**mu),
                    T_peak * e * r**eta * np.exp(-r**eta))

def czm_loading(delta, mu, Tp, d0):
    e = np.exp(1.0)
    r = np.clip(delta / d0, 1e-15, 1.0)
    return Tp * e * r**mu * np.exp(-r**mu)

def czm_softening_val(r, eta):
    """CZM softening T/T_peak at reduced coordinate r >= 1."""
    e = np.exp(1.0)
    r = max(r, 1.0)
    return e * (r ** eta) * np.exp(-(r ** eta))


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data(merged_file, traction_col, sep_col, stress_unit='GPa'):
    data = np.genfromtxt(merged_file, names=True, encoding=None)
    sep_mm  = data[sep_col].astype(float) * 1e-7
    T_mpa   = data[traction_col].astype(float)
    if stress_unit.lower() == 'gpa':
        T_mpa *= 1000.0
    return sep_mm, T_mpa


# =============================================================================
# DATA PREPARATION
# =============================================================================

def prepare_normal(sep_mm, T_mpa):
    delta = sep_mm - sep_mm[0]
    T     = T_mpa  - T_mpa[0]
    mask  = np.concatenate([[True], np.diff(delta) >= 0])
    return delta[mask], T[mask]

def prepare_shear(sep_mm, T_mpa):
    """
    Shift to zero, then fix signs: the slip sign depends on which crystal is
    'upper' across a periodic gap, and the traction sign on the shear
    direction. T is made positive at its extreme and delta positive where T
    peaks. Returns delta, T, flipped (True if either sign was changed).
    """
    delta = sep_mm - sep_mm[0]
    T     = T_mpa  - T_mpa[0]
    flipped = False
    if abs(T.min()) > abs(T.max()):
        T, flipped = -T, True
    if delta[int(np.argmax(T))] < 0:
        delta, flipped = -delta, True
    return delta, T, flipped


# =============================================================================
# SMOOTHING
# =============================================================================

def smooth_sg(y, window, poly):
    w = window if window % 2 == 1 else window + 1
    w = min(w, len(y))
    if w % 2 == 0: w -= 1
    if w < poly + 2: return y.copy()
    return savgol_filter(y, w, poly)


# =============================================================================
# PEAK DETECTION
# =============================================================================

def find_peak_normal(delta, T_smooth):
    thr = 0.05 * T_smooth.max()
    start_idx = next((i for i, t in enumerate(T_smooth) if t > thr), 0)
    peak_idx  = int(np.argmax(T_smooth))
    return peak_idx, start_idx, float(T_smooth[peak_idx]), float(delta[peak_idx])

def find_peak_shear(delta, T_smooth, min_frac=0.25):
    thr  = min_frac * T_smooth.max()
    grad = np.diff(T_smooth)
    for i in range(len(grad) - 1):
        if T_smooth[i+1] > thr and grad[i] >= 0 and grad[i+1] < 0:
            peak_idx = i + 1
            d0 = float(delta[peak_idx])
            if d0 <= 0:
                d0 = float(np.max(np.abs(delta[:peak_idx+1])))
                if d0 == 0: d0 = 1e-9
            return peak_idx, 0, float(T_smooth[peak_idx]), d0
    peak_idx = int(np.argmax(T_smooth))
    return peak_idx, 0, float(T_smooth[peak_idx]), float(np.abs(delta[peak_idx]))


# =============================================================================
# SOFTENING CUTOFF & ETA DETERMINATION
# =============================================================================

def find_softening_cutoff(delta, T_smooth, peak_idx, T_peak,
                           env_threshold=0.12, max_peaks=6):
    """
    Locate the separation delta_c that defines the end of the fitted
    softening branch.

    Tracks local maxima of the oscillating post-peak signal.
    Stops when the oscillation peak traction drops below
    env_threshold * T_peak, or after max_peaks oscillation cycles.
    Returns the separation of the LAST included oscillation peak,
    the traction values at each included peak (for plotting), and a
    stop-reason string.
    """
    local_max_idx = []
    for i in range(peak_idx + 1, len(T_smooth) - 1):
        if (T_smooth[i] > T_smooth[i - 1] and
                T_smooth[i] >= T_smooth[i + 1] and
                T_smooth[i] > 0.05 * T_peak):
            local_max_idx.append(i)

    peak_deltas = [delta[peak_idx]]
    peak_Ts     = [T_smooth[peak_idx]]
    cutoff_delta = delta[peak_idx]
    cutoff_idx   = peak_idx
    stop_reason  = 'end_of_data'
    n_peaks_used = 0

    for count, idx in enumerate(local_max_idx):
        cutoff_delta = float(delta[idx])
        cutoff_idx   = idx
        peak_deltas.append(cutoff_delta)
        peak_Ts.append(float(T_smooth[idx]))
        n_peaks_used = count + 1

        if T_smooth[idx] < env_threshold * T_peak:
            stop_reason = 'threshold'
            break
        if n_peaks_used >= max_peaks:
            stop_reason = 'max_peaks'
            break

    if n_peaks_used == 0:
        stop_reason = 'no_peaks'
        print("  [!] no post-peak oscillation maximum above 5% T_peak: "
              "delta_cut = delta_0, eta falls back to 1.0. Check this curve.")

    return (float(cutoff_delta), cutoff_idx,
            np.array(peak_deltas), np.array(peak_Ts),
            n_peaks_used, stop_reason)


def solve_eta(delta_c, T_peak, delta_0, residual_frac=0.05):
    """
    Solve for eta such that:
        czm_softening(delta_c) = residual_frac * T_peak

    Uses Brent's method on the monotone function czm_soft(r_c, eta).
    czm_softening_val is strictly decreasing from 1 to 0 as eta increases
    for any r_c > 1, so there is always a unique solution.

    With residual_frac = 0.05 and r_c = 5-15, eta ~ 0.4-0.8 (long tail).
    With r_c = 3-5 (normal mode), eta ~ 0.9-1.4, typically < mu.
    """
    from scipy.optimize import brentq

    r_c = delta_c / delta_0
    if r_c <= 1.0:
        return 1.0

    def czm_val_safe(eta):
        u = r_c ** eta
        if u > 700: return 0.0          # exp underflow guard
        return np.exp(1.0) * u * np.exp(-u)

    f = lambda eta: czm_val_safe(eta) - residual_frac

    # Find upper bracket: start at 0.5 and double until f < 0
    eta_lo, eta_hi = 0.001, 0.5
    while f(eta_hi) > 0 and eta_hi < 30:
        eta_hi *= 1.5
    if f(eta_lo) * f(eta_hi) > 0:
        return 1.0          # shouldn't happen; fallback

    return float(brentq(f, eta_lo, eta_hi, xtol=1e-8))


# =============================================================================
# LOADING BRANCH FIT
# =============================================================================

def get_loading_branch(delta, T_smooth, peak_idx):
    pos = delta[:peak_idx + 1] > 0
    return delta[:peak_idx + 1][pos], T_smooth[:peak_idx + 1][pos]

def rmse(y, yp):
    return float(np.sqrt(np.mean((y - yp) ** 2)))

def r2(y, yp):
    ss_res = np.sum((y - yp) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

def fit_mu(delta_load, T_load, T_peak, delta_0):
    if len(delta_load) < 2:
        return 1.0, np.nan, np.nan
    res = minimize_scalar(
        lambda mu: rmse(T_load, czm_loading(delta_load, mu, T_peak, delta_0)),
        bounds=(0.05, 10.0), method='bounded')
    mu = float(res.x)
    pred = czm_loading(delta_load, mu, T_peak, delta_0)
    return mu, rmse(T_load, pred), r2(T_load, pred)


# =============================================================================
# ELASTIC-BRITTLE RECOVERY (joint delta_0 + eta fit)
# =============================================================================

def fit_joint_softening(env_delta, env_T, T_peak):
    """
    Joint (delta_0, eta) fit on the softening branch.
    Used only for elastic-brittle cases where the loading branch is
    indeterminate (mu at bound) and delta_0 from the slip column is
    unreliably small.
    """
    def model(d, d0, eta):
        e = np.exp(1.0)
        r = np.clip(d / d0, 1.0, None)
        return T_peak * e * r**eta * np.exp(-r**eta)

    result = differential_evolution(
        lambda p: rmse(env_T, model(env_delta, p[0], p[1])),
        bounds=[(1e-9, 2e-6), (0.05, 5.0)],
        seed=42, tol=1e-9, maxiter=2000, polish=True)
    d0, eta = float(result.x[0]), float(result.x[1])
    pred = model(env_delta, d0, eta)
    return d0, eta, rmse(env_T, pred), r2(env_T, pred)


# =============================================================================
# FRACTURE ENERGY
# =============================================================================

def compute_Gc(delta_0, mu, eta, T_peak, end_r):
    try:    trapz = np.trapezoid
    except: trapz = np.trapz
    d = np.linspace(1e-12 * delta_0, end_r * delta_0, 8000)
    T = np.clip(czm_traction(d, T_peak, delta_0, mu, eta), 0.0, None)
    return float(trapz(T, d))


# =============================================================================
# OUTPUT
# =============================================================================

def write_params(outfile, mode, T_peak, delta_0, mu, eta, Gc,
                 rmse_load, r2_load, r_c, n_peaks, stop_reason,
                 residual_frac, elastic_brittle=False):
    with open(outfile, 'w') as f:
        f.write("# Dual-Exponent CZM Parameters (v3 — envelope softening)\n")
        f.write("# Mode: {}   elastic_brittle={}\n".format(mode, elastic_brittle))
        f.write("#\n")
        f.write("# Softening: eta solved from single-point condition\n")
        f.write("#   T(delta_cut) = {:.0f}% T_peak  at delta_cut = {:.4f} nm\n".format(
            residual_frac*100, r_c*delta_0*1e6))
        f.write("#   Oscillation peaks used: {}  stop: {}\n".format(
            n_peaks, stop_reason))
        f.write("#\n")
        f.write("# eta < mu  =>  softening tail longer than loading rise (gradual)\n")
        f.write("# eta > mu  =>  softening faster (flag: check max_peaks setting)\n")
        f.write("#\n")
        # Single-face values. For HomogenizedExponentialCZM input use the
        # face-averaged set from average_czm_parameters.py (which writes
        # shear_strength_s/_t and delta_0 in the model length unit).
        key = 'normal_strength' if mode == 'normal' else 'shear_strength'
        d0k = 'delta_0_normal'  if mode == 'normal' else 'delta_0_tangent'
        f.write("{:<16} = {:.4f}   # MPa\n".format(key, T_peak))
        f.write("{:<16} = {:.4f}   # nm  (= {:.4e} um = {:.4e} mm)\n".format(
            d0k, delta_0*1e6, delta_0*1e3, delta_0))
        f.write("mu               = {:.6f}  # loading exponent\n".format(mu))
        f.write("eta              = {:.6f}  # softening exponent\n".format(eta))
        f.write("G_c              = {:.4f}  # J/m^2 (= {:.4e} N/mm), "
                "integrated to delta_cut only\n".format(Gc*1e3, Gc))
        if eta > mu:
            f.write("# [!] eta > mu: consider increasing max_peaks or lowering residual_frac\n")
        if elastic_brittle:
            f.write("# [!] elastic-brittle: delta_0 from joint softening fit\n")
            f.write("#     mu from frame-normalised loading\n")
    print("  Params: {}".format(outfile))


def make_plot(outfile, mode, delta, T_raw, T_smooth,
              delta_0, T_peak, mu, eta,
              peak_deltas, peak_Ts, delta_c,
              n_peaks, stop_reason, residual_frac):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lx = 'Normal Separation (nm)' if mode == 'normal' else 'Tangential Slip (nm)'

    ax = axes[0]
    ax.scatter(delta*1e6, T_raw,    s=4, alpha=0.22, color='steelblue', label='Raw MD')
    ax.plot(   delta*1e6, T_smooth, 'b-', lw=1.8, label='Smoothed MD')

    # Full model over the fitting range
    d_plot = np.linspace(1e-15*delta_0, min(delta_c*1.05, delta.max()), 800)
    ax.plot(d_plot*1e6, czm_traction(d_plot, T_peak, delta_0, mu, eta),
            'r-', lw=2.5,
            label='Dual-exp: mu={:.3f}, eta={:.3f}'.format(mu, eta))

    # Oscillation envelope peaks
    if len(peak_deltas) > 1:
        ax.scatter(peak_deltas[1:]*1e6, peak_Ts[1:],
                   color='darkorange', s=55, zorder=6, marker='D',
                   label='Osc. peaks (n={}, stop={})'.format(n_peaks, stop_reason))

    # Cutoff line
    ax.axvline(delta_c*1e6, color='darkorange', ls=':', lw=1.5,
               label='delta_cut: T={:.0f}% at {:.2f} nm'.format(
                   residual_frac*100, delta_c*1e6))
    ax.axvline(delta_0*1e6, color='gray', ls='--', lw=1, label='delta_0')
    ax.scatter([delta_0*1e6], [T_peak], color='red', s=90, zorder=7,
               label='Peak: {:.0f} MPa'.format(T_peak))
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel(lx); ax.set_ylabel('Traction (MPa)')
    ax.set_title('{} — envelope softening'.format(
        'Mode I' if mode == 'normal' else 'Mode II'))
    ax.set_xlim(left=delta.min()*1e6 - 0.05)
    ax.legend(fontsize=7.5); ax.grid(True, alpha=0.3)

    # Residuals vs smoothed (over the fitted range)
    ax2 = axes[1]
    mask = (delta > 0) & (delta <= delta_c * 1.01)
    if mask.sum() > 1:
        T_pred = czm_traction(delta[mask], T_peak, delta_0, mu, eta)
        ax2.plot(delta[mask]*1e6, T_smooth[mask] - T_pred,
                 color='seagreen', lw=1.5, label='Smoothed - Model')
    ax2.axhline(0, color='k', lw=0.8)
    ax2.axvline(delta_0*1e6, color='gray', ls='--', lw=1, alpha=0.8)
    ax2.axvline(delta_c*1e6, color='darkorange', ls=':', lw=1.2)
    ax2.set_xlabel(lx); ax2.set_ylabel('Residual (MPa)')
    ax2.set_title('Smoothed - Model  (eta from single-point condition)')
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot:   {}".format(outfile))


# =============================================================================
# MAIN EXTRACTION PIPELINE
# =============================================================================

def extract(merged_file, mode, traction_col, sep_col,
            stress_unit='GPa', smooth_window=15, smooth_poly=3,
            env_threshold=0.12, max_peaks=6, residual_frac=0.05,
            output_base='czm'):

    sep_mm, T_mpa = load_data(merged_file, traction_col, sep_col, stress_unit)
    print("  Loaded {} rows  |  T[0]={:.1f} MPa".format(len(sep_mm), T_mpa[0]))

    flipped = False
    if mode == 'normal':
        delta, T_raw = prepare_normal(sep_mm, T_mpa)
    else:
        delta, T_raw, flipped = prepare_shear(sep_mm, T_mpa)
        if flipped:
            print("  shear signs normalised (traction and/or slip flipped)")

    T_sm = smooth_sg(T_raw, smooth_window, smooth_poly)

    if mode == 'normal':
        peak_idx, start_idx, T_peak, delta_0 = find_peak_normal(delta, T_sm)
    else:
        peak_idx, start_idx, T_peak, delta_0 = find_peak_shear(delta, T_sm)

    print("  T_peak={:.1f} MPa  delta_0={:.4f} nm  peak_frame={}".format(
        T_peak, delta_0*1e6, peak_idx))

    # --- loading branch and mu ---
    delta_load, T_load = get_loading_branch(delta, T_sm, peak_idx)
    mu, rmse_load, r2_load = fit_mu(delta_load, T_load, T_peak, delta_0)

    # --- elastic-brittle detection ---
    elastic_brittle = (mu >= 9.5)
    if elastic_brittle:
        print("  [!] Elastic-brittle: two-step recovery.")
        # Use the oscillation peaks + endpoint for the joint fit
        delta_c, cutoff_idx, peak_deltas, peak_Ts, n_peaks, stop_reason = \
            find_softening_cutoff(delta, T_sm, peak_idx, T_peak,
                                  env_threshold, max_peaks)
        # Joint fit for delta_0 and eta on the oscillation peaks.
        # (Previously (delta_c, 0) was appended, but delta_c is already the
        #  last peak, so the fit saw two contradictory tractions at one
        #  separation.)
        env_d, env_T = peak_deltas, peak_Ts
        delta_0, eta, _, _ = fit_joint_softening(env_d, env_T, T_peak)
        # Frame-normalised mu
        n_fr  = peak_idx + 1
        r_eff = np.arange(n_fr) / max(peak_idx, 1)
        d_eff = r_eff * delta_0
        T_la  = T_sm[:n_fr].copy(); T_la[0] = max(0.0, T_la[0])
        mpos  = d_eff > 0
        if mpos.sum() >= 2:
            mu, rmse_load, r2_load = fit_mu(d_eff[mpos], T_la[mpos], T_peak, delta_0)
        print("  delta_0={:.4f} nm  mu={:.4f}".format(delta_0*1e6, mu))
    else:
        # Standard path: find softening cutoff, solve eta from single-point condition
        delta_c, cutoff_idx, peak_deltas, peak_Ts, n_peaks, stop_reason = \
            find_softening_cutoff(delta, T_sm, peak_idx, T_peak,
                                  env_threshold, max_peaks)

    print("  mu={:.4f}  (RMSE {:.1f} MPa  R2 {:.4f})".format(
        mu,
        rmse_load if not np.isnan(rmse_load) else -1,
        r2_load   if not np.isnan(r2_load)   else -1))

    if not elastic_brittle:
        # Solve eta from single-point condition
        eta = solve_eta(delta_c, T_peak, delta_0, residual_frac)

    r_c = delta_c / delta_0
    T_cut_frac = float(T_sm[cutoff_idx] / T_peak)
    print("  Cutoff: {:.4f} nm (r_cut={:.1f})  stop={}  n_peaks={}  "
          "T_MD(cut)={:.0%} T_peak".format(
        delta_c*1e6, r_c, stop_reason, n_peaks, T_cut_frac))
    print("  eta={:.4f}  (T({:.1f}x d0) = {:.0f}% T_peak)".format(
        eta, r_c, residual_frac*100))

    if eta > mu:
        print("  [note] eta > mu ({:.3f} > {:.3f}). Consider more peaks or "
              "larger residual_frac.".format(eta, mu))

    Gc = compute_Gc(delta_0, mu, eta, T_peak, r_c)

    write_params(output_base+'_params.dat', mode,
                 T_peak, delta_0, mu, eta, Gc,
                 rmse_load, r2_load, r_c, n_peaks, stop_reason,
                 residual_frac, elastic_brittle)

    make_plot(output_base+'_fit.png', mode,
              delta, T_raw, T_sm,
              delta_0, T_peak, mu, eta,
              peak_deltas, peak_Ts, delta_c,
              n_peaks, stop_reason, residual_frac)

    return dict(T_peak=T_peak, delta_0=delta_0, mu=mu, eta=eta, Gc=Gc,
                rmse_load=rmse_load, r2_load=r2_load,
                r_c=r_c, T_cut_frac=T_cut_frac,
                n_peaks=n_peaks, stop_reason=stop_reason,
                env_threshold=env_threshold, residual_frac=residual_frac,
                elastic_brittle=bool(elastic_brittle), flipped=bool(flipped))


# =============================================================================
# BATCH RUNNER API (called by md2czm.run)
# =============================================================================
# md2czm.run calls extract() directly.


# =============================================================================
# CLI
# =============================================================================

def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('merged_file')
    p.add_argument('--mode',          required=True, choices=['normal','shear'])
    p.add_argument('--traction-col',  default='S22')
    p.add_argument('--sep-col',       default='separation_y_A')
    p.add_argument('--stress-unit',   default='GPa', choices=['GPa','MPa'])
    p.add_argument('--smooth-window', type=int,   default=15)
    p.add_argument('--smooth-poly',   type=int,   default=3)
    p.add_argument('--env-threshold', type=float, default=0.12,
        help='Stop tracking oscillation peaks when amplitude < threshold*T_peak. [0.12]')
    p.add_argument('--max-peaks',     type=int,   default=6,
        help='Maximum oscillation peaks to include before forcing cutoff. [6]')
    p.add_argument('--residual-frac', type=float, default=0.05,
        help='Residual T/T_peak at the cutoff separation, used to solve for eta. [0.05]')
    p.add_argument('--output',        default='czm')
    return p

def main():
    args = build_parser().parse_args()
    print("="*60)
    print("CZM Extraction v3 (envelope softening)")
    print("  mode={}  traction={}({})  sep={}".format(
        args.mode, args.traction_col, args.stress_unit, args.sep_col))
    print("  env_threshold={:.0%}  max_peaks={}  residual_frac={:.0%}".format(
        args.env_threshold, args.max_peaks, args.residual_frac))
    print("="*60)
    extract(args.merged_file, args.mode,
            args.traction_col, args.sep_col,
            args.stress_unit, args.smooth_window, args.smooth_poly,
            args.env_threshold, args.max_peaks, args.residual_frac,
            args.output)

if __name__ == '__main__':
    main()
