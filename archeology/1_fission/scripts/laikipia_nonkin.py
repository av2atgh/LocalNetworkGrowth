"""Split A robustness: grooming within-future-group share on non-kin pairs only (r < 0.125), and
which female the Fiedler cut misplaces. Usage: python -I laikipia_nonkin.py <data_dir>"""
import sys, numpy as np
sys.argv = [sys.argv[0], sys.argv[1], '/dev/null']
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import importlib.util
spec = importlib.util.spec_from_file_location('lf', __file__.rsplit('/', 1)[0] + '/laikipia_fission.py')
src = open(spec.origin).read().split('\nresults = [')[0]
g = {'__file__': spec.origin}; exec(src, g)
rng = np.random.default_rng(1)
for tag, period, group, lab in [('A', 'Stable', 'PHG', g['leaves_phg']), ('B_D2', 'Dispersal 2', 'ENK', g['to_ynt'])]:
    ids, W, R, E, rank, born = g['build'](period, group)
    y = np.array([lab(i) for i in ids]).astype(int)
    f = g['fiedler'](np.log1p(1e3 * W)); c = (f > 0).astype(int)
    if (c == y).mean() < .5: c = 1 - c
    print(tag, 'misplaced:', [(i, int(t)) for i, t, cc in zip(ids, y, c) if t != cc])
    nk = (R < 0.125); np.fill_diagonal(nk, False)
    same = (y[:, None] == y[None, :])
    def share(yy):
        s = (yy[:, None] == yy[None, :])
        return (W * nk * s).sum() / (W * nk).sum()
    obs = share(y); null = np.array([share(rng.permutation(y)) for _ in range(20000)])
    print(f'  non-kin pairs: {nk.sum()//2}, same-side among them {(nk & same).sum()//2}; groom within-share obs={obs:.3f} null={null.mean():.3f} p={(np.sum(null >= obs) + 1) / 20001:.4f}')
    # kin pairs straddling the future line, and their grooming
    cross = nk.__invert__() & ~same; np.fill_diagonal(cross, False)
    print('  kin pairs (r>=.125) across the line:', cross.sum() // 2, ' same side:', ((~nk) & same).sum() // 2 - len(y) // 1 * 0)
