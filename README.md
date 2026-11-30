# md2czm: cohesive-zone parameters from molecular dynamics

md2czm extracts the parameters of the dual-exponent cohesive law of
`HomogenizedExponentialCZM` (tuc-fe-moose) from molecular-dynamics simulations
of interfaces under opening and sliding. With r = δ/δ₀, the law is

```
loading   (r < 1):  T = T_peak · e · r^μ · exp(−r^μ)
softening (r ≥ 1):  T = T_peak · e · r^η · exp(−r^η)
```

It fits T_peak, δ₀, μ and η to each traction–separation curve, then averages
them over crystal faces into one parameter set per interface type.

## Installation

```bash
pip install -r requirements.txt        # numpy scipy pandas matplotlib pyyaml ovito
```

## Quick start

```bash
python -m md2czm.run manifests/coral_2025.yaml --dry-run       # list the jobs it found
python -m md2czm.run manifests/coral_2025.yaml --jobs 4        # track, fit, average
python -m md2czm.run manifests/coral_2025.yaml --stage fit     # refit from cached tracks
python -m md2czm.run manifests/coral_2025.yaml --only 1_2jyp   # a subset
```

Results go to the `output` directory of the manifest. Nothing is written next
to the MD data.

```
<output>/<dataset>/[<face>/]<mode>/separation.csv   interface kinematics (cached)
                                   merged.dat       kinematics + cell stress
                                   fit_params.dat   T_peak, δ₀, μ, η, G_c
                                   fit.png          fit and residuals
                                   fit_log.txt
<output>/czm_summary.dat                            one row per job
<output>/czm_averaged.dat                           face averages, MOOSE blocks, table rows
```

## Data layout and manifest

The runner expects

```
<root>/<dataset>/[<face>/]<mode>/trjs/*.lammpstrj
<root>/<dataset>/[<face>/]<mode>/stress_data/stress_all.dat
```

Here `<mode>` is one of `xx yy zz` (tension) or `xy xz yz` (shear). The
manifest names the interface normal of each face directory, or of the dataset
directory if it holds a single interface. The rest follows from the mode name.
For normal n:

| mode | treated as | traction | kinematics |
|---|---|---|---|
| nn | mode I | S_nn | opening along n |
| n-containing shear, e.g. ny | sliding | S_ny | slip along y |
| all others | in-plane loading, skipped | | |

```yaml
root: '\\server\share\2025_Interface_traj_files'
output: results_2025
length_unit: um                  # length unit of the MOOSE mesh
mineral_types: [1, 2, 3]
fit: {smooth_window: 15, smooth_poly: 3, env_threshold: 0.12, max_peaks: 6, residual_frac: 0.05}
datasets:
  1_2jyp:   {faces: {'100': x, '010': y, '001': z}}   # quote face keys
  1_1l3q:   {normal: z}
groups:                                               # face averages
  protein:  [1_2jyp/100, 1_2jyp/010, 1_2jyp/001]
overrides: {}                                         # per-job fit settings, label prefix -> dict
```

`manifests/coral_2025.yaml` describes the 2025 coral interface simulations.

## Method

### 1. Interface kinematics (`md2czm.tracking`)

The first frame locates the interface as the largest gap between mineral atoms
along the normal, periodic wrap included. The two atoms bounding the gap are
then followed by ID. Their relative vector is continued from frame to frame in
the current, possibly triclinic, cell:

```
rel = p_up − p_lo + cell·k
```

The integer image vector k is chosen to keep `rel` continuous. The image of
the upper crystal therefore moves with the cell, so stretching and tilting of
the box are part of the measured opening and slip, also when the interface
lies across the periodic boundary. The normal component of `rel` is the
opening. Its in-plane components, relative to frame 0, are the slips.

### 2. Stress (`md2czm.merge`)

The traction is the stress averaged over the whole cell (`stress_all.dat`, in
GPa). By equilibrium, its σ_nn and σ_ns equal the tractions transmitted
across the interface. The stress of the interfacial layer alone is the stress
inside the soft layer, and for shear it is 6–10× lower.

Kinematics and stress are paired by row. If the counts differ, both are
truncated to the shorter one, and the summary reports `n_frames` and
`n_stress`.

### 3. Fit (`md2czm.fit`)

1. **Pre-processing.** Shift traction and separation to zero at the first
   frame, which removes the equilibrium pre-stress. In mode I, drop frames in
   which the separation decreases. In shear, fix the signs so that the traction
   is positive and the slip is positive at the peak (`flipped` in the summary).
   Smooth with a Savitzky–Golay filter (window 15, cubic).
2. **Peak.** T_peak and δ₀ are the maximum of the smoothed curve and its
   separation. In shear, the first local maximum above 25 % of the global
   maximum is used instead, since the stick–slip maxima after it belong to the
   softening branch.
3. **μ.** Least squares on the loading branch, with T_peak and δ₀ fixed and
   0.05 ≤ μ ≤ 10.
4. **η, by the envelope rule.** Follow the local maxima of the post-peak curve.
   The cutoff δ_cut is the first maximum below 12 % of T_peak, or the sixth
   maximum if the envelope stays above that level. η then solves
   `e·r^η·exp(−r^η) = 0.05` at r = δ_cut/δ₀, which gives
   η = ln 5.744 / ln(δ_cut/δ₀).

   δ_cut is a fitting cutoff. It is not the complete-failure opening δ_c of the
   CZM, which is defined at 1 % of T_peak.

**Elastic-brittle fallback.** If μ reaches its bound (almost no loading
frames), δ₀ and η are fitted jointly to the envelope maxima, and μ is refitted
against frame index (`brittle = 1`).

### 4. Face averages (`md2czm.average`)

- σ_n^u and δ₀,n are averaged over the mode-I jobs of a group.
- τ^u and δ₀,t are averaged over all shear jobs, in both in-plane directions
  and on all faces. The result is written to both `shear_strength_s` and
  `shear_strength_t`.
- μ and η are each the equal-weight mean of their mode-I and shear means,
  since the CZM takes one value of each.
- δ₀ is written in `length_unit`. The coral meshes are in µm, so 0.2 nm is
  written as 2e-4.

## Reading the summary

| column | meaning |
|---|---|
| `r_cut` | δ_cut/δ₀ |
| `T_cut_frac` | smoothed MD traction at δ_cut divided by T_peak. With stop `max_peaks` or `end_of_data` this can be well above 5 %, so the fitted tail decays faster than the MD curve. |
| `stop` | `threshold`, `max_peaks`, `end_of_data`, or `no_peaks` (no post-peak oscillation; η falls back to 1, check the curve) |
| `brittle`, `flipped` | the fallback was used / the shear signs were changed |
| `n_frames`, `n_stress` | rows of kinematics and stress. They should be equal. |
| `res_frac`, `env_thr` | the settings used, including overrides |

`czm_averaged.dat` lists these flags per group.

## Single steps

```bash
python -m md2czm.tracking shear_xy.lammpstrj --normal y -o separation.csv
python -m md2czm.merge separation.csv stress_all.dat -o merged.dat
python -m md2czm.fit merged.dat --mode shear --traction-col S12 --sep-col shear_slip_x_A --output fit
python -m md2czm.average results/czm_summary.dat --manifest manifests/coral_2025.yaml
```

## Tests

```bash
python -m pytest tests        # synthetic LAMMPS dumps, needs ovito
```

The test builds synthetic trajectories with a known opening or slip. They
cover an interface across the periodic boundary, tilted cells and a negative
slip. It checks the tracked kinematics to 0.3 Å, and checks that all jobs give
the same fitted parameters.
