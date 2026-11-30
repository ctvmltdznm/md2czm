"""
End-to-end test on synthetic LAMMPS dumps (needs ovito).

    python -m pytest tests          or          python tests/test_pipeline.py

Checks that the tracked opening/slip equals the prescribed 14 A for every
case (interface across the periodic boundary, tilted cells, negative slip),
that the in-plane case is skipped, and that all jobs built from the same law
give the same fitted parameters.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_synthetic                                   # noqa: E402
from md2czm import average, run                         # noqa: E402


def test_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_synthetic.build(tmp / 'data')
        man = tmp / 'm.yaml'
        man.write_text(
            "root: '{0}'\noutput: '{1}'\nlength_unit: um\n"
            "datasets:\n"
            "  1_2jyp:   {{faces: {{'100': x, '010': y}}}}\n"
            "  water100: {{faces: {{z2test: z}}}}\n"
            "groups:\n"
            "  protein: [1_2jyp/100, 1_2jyp/010]\n"
            "  water:   [water100/z2test]\n".format(tmp / 'data', tmp / 'res'))
        assert run.main([str(man)]) == 0

        res = tmp / 'res'
        tracked = sorted(res.glob('**/separation.csv'))
        assert len(tracked) == 7                         # water100/z2test/xx skipped
        for f in tracked:
            df = pd.read_csv(f)
            mode = f.parent.name
            normal = {'1_2jyp/100': 'x', '1_2jyp/010': 'y'}.get(
                '/'.join(f.parts[-4:-2]), 'z')
            col = ('separation_{}_A'.format(normal) if mode[0] == mode[1] else
                   'shear_slip_{}_A'.format(mode.replace(normal, '', 1)))
            v = df[col].values - df[col].values[0]
            assert abs(abs(v[-1]) - 14.0) < 0.3, (f, v[-1])

        rows = average.parse_summary(res / 'czm_summary.dat')
        for mode in ('normal', 'shear'):
            T = [r['T_peak_MPa'] for r in rows if r['mode'] == mode]
            d0 = [r['delta_0_nm'] for r in rows if r['mode'] == mode]
            assert np.ptp(T) / np.mean(T) < 0.02, (mode, T)
            assert np.ptp(d0) / np.mean(d0) < 0.15, (mode, d0)
        assert (res / 'czm_averaged.dat').is_file()


if __name__ == '__main__':
    test_pipeline()
    print('ok')
