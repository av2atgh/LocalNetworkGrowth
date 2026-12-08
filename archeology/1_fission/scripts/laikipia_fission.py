"""Laikipia olive baboons (Feder, Strum & Silk 2025 PLOS ONE e0333541; Zenodo 10.5281/zenodo.15398005).

Two splits, each scored on the grooming network of the period *before* the split:
  A  PHG, Stable period: which females leave PHG (to ENK, later YNT).
  B  ENK, Dispersal 2 period: which females found YNT in the Fission period.
     Dispersal 1 is a robustness window (fewer immigrants present).
Rivals to the pre-split network: kinship (r, as attribute-like score and as a network),
dominance rank, age, and (split B) natal group = prior co-membership.

Usage: python -I laikipia_fission.py <data_dir> <out_json>
"""
import sys, csv, json, itertools
from datetime import datetime
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sklearn_free import ari

rng = np.random.default_rng(20261208)
NPERM = 20000
D = sys.argv[1]; OUT = sys.argv[2]

ff = list(csv.DictReader(open(f'{D}/FF_Dyads_Laikipia.csv')))
disp = list(csv.DictReader(open(f'{D}/Laikipia_Dispersals.csv')))
traj = {}
for x in disp:
    traj.setdefault(x['id'], {'sex': x['sex'], 'ageclass': x['ageclass'], 'start': x['start'],
                              'dest': x['destination'], 'g': {}})['g'][x['period']] = x['group']

def dob(s):
    return datetime.strptime(s, '%m/%d/%y').timestamp() if s not in ('NA', '') else np.nan


def fnum(s):
    return float(s) if s not in ('NA', '') else np.nan


def build(period, group):
    rows = [x for x in ff if x['period'] == period]
    ids = sorted({i for x in rows for i in (x['id1'], x['id2'])
                  if traj.get(i, {}).get('g', {}).get(period) == group})
    ix = {i: k for k, i in enumerate(ids)}; n = len(ids)
    W = np.zeros((n, n)); R = np.zeros((n, n)); E = np.zeros((n, n))
    rank = {}; born = {}
    for x in rows:
        a, b = x['id1'], x['id2']
        rank[a] = fnum(x['avg.rank1']); rank[b] = fnum(x['avg.rank2'])
        born[a] = dob(x['dob1']); born[b] = dob(x['dob2'])
        if a in ix and b in ix:
            i, j = ix[a], ix[b]
            W[i, j] = W[j, i] = float(x['Grooming']) / float(x['Obs.effort'])
            R[i, j] = R[j, i] = float(x['rval'])
            E[i, j] = E[j, i] = float(x['Obs.effort'])
    return ids, W, R, E, np.array([rank[i] for i in ids]), np.array([born[i] for i in ids])


def fiedler(W):
    d = W.sum(1); d[d == 0] = 1e-12
    L = np.eye(len(W)) - W / np.sqrt(np.outer(d, d))
    w, v = np.linalg.eigh(L)
    return v[:, 1] / np.sqrt(d)


def cut_acc(score, y):
    c = (score > np.median(score)).astype(int) if False else (score > 0).astype(int)
    acc = max((c == y).mean(), (c != y).mean())
    return acc, ari(c, y)


def best_cut_acc(score, y):
    """best threshold on a 1-D embedding (sweep cut), sign-free"""
    o = np.argsort(score); best = 0
    for k in range(1, len(y)):
        c = np.zeros(len(y), int); c[o[k:]] = 1
        best = max(best, (c == y).mean(), (c != y).mean())
    return best


def auc(s, y):
    s = np.asarray(s, float); y = np.asarray(y)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return gt


def vote(M, y):
    """LOO neighbour vote: share of i's weight going to future-leavers (i's own label hidden)."""
    M = M.copy(); np.fill_diagonal(M, 0)
    s = M.sum(1); s[s == 0] = np.nan
    return (M @ y) / s


def within_share(M, y):
    same = (y[:, None] == y[None, :]).astype(float); np.fill_diagonal(same, 0)
    T = M.copy(); np.fill_diagonal(T, 0)
    return (T * same).sum() / T.sum()


def perm_p(stat_fn, y, obs, two=False):
    null = np.array([stat_fn(rng.permutation(y)) for _ in range(NPERM)])
    if two:
        return float(((np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12).sum() + 1) / (NPERM + 1)), float(null.mean())
    return float(((null >= obs - 1e-12).sum() + 1) / (NPERM + 1)), float(null.mean())


def logit(X, y, ridge=1e-3):
    X = np.column_stack([np.ones(len(y)), X]); b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b)); Wd = p * (1 - p)
        H = X.T @ (X * Wd[:, None]) + ridge * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b); b += step
        if np.abs(step).max() < 1e-9: break
    return b[1:]


def dyadic(W, R, rank, age, y, nqap=5000):
    """same-destination ~ log grooming + r + |rank diff| + |age diff|; QAP p for each term
    (node-permute that predictor matrix only, others fixed)."""
    n = len(y); iu = np.triu_indices(n, 1)
    same = (y[:, None] == y[None, :]).astype(float)[iu]
    mats = {'groom': np.log1p(1e3 * W), 'r': R,
            'rankdiff': np.abs(rank[:, None] - rank[None, :]), 'agediff': np.abs(age[:, None] - age[None, :])}
    def fit(ms):
        X = np.column_stack([ms[k][iu] for k in mats]); X = (X - X.mean(0)) / X.std(0)
        return logit(X, same)
    b = fit(mats); out = {}
    for k, name in enumerate(mats):
        null = []
        for _ in range(nqap):
            p = rng.permutation(n); ms = dict(mats); ms[name] = mats[name][np.ix_(p, p)]
            null.append(fit(ms)[k])
        null = np.array(null)
        out[name] = {'beta_std': float(b[k]), 'qap_p_two': float(((np.abs(null) >= abs(b[k])).sum() + 1) / (nqap + 1))}
    return out


def analyse(tag, period, group, label_fn, extra=None):
    ids, W, R, E, rank, born = build(period, group)
    y = np.array([label_fn(i) for i in ids]).astype(int)
    age = (datetime(2014, 1, 1).timestamp() - born) / (365.25 * 86400)
    res_missing = {'age_NA': [i for i, a in zip(ids, age) if np.isnan(a)], 'rank_NA': [i for i, a in zip(ids, rank) if np.isnan(a)]}
    age = np.where(np.isnan(age), np.nanmean(age), age); rank = np.where(np.isnan(rank), np.nanmean(rank), rank)
    res = {'tag': tag, 'period': period, 'group': group, 'n': len(ids), 'n_label1': int(y.sum()),
           'ids': ids, 'y': y.tolist(), 'missing_imputed_mean': res_missing, 'groom_density': float((W[np.triu_indices(len(y), 1)] > 0).mean())}
    Wl = np.log1p(1e3 * W)
    f = fiedler(Wl); fk = fiedler(R + 1e-6)
    a, r = cut_acc(f, y)
    res['groom_fiedler'] = {'acc': a, 'ari': r, 'p': perm_p(lambda yy: cut_acc(f, yy)[0], y, a)[0],
                            'sweep_best_acc': best_cut_acc(f, y)}
    a, r = cut_acc(fk, y)
    res['kin_fiedler'] = {'acc': a, 'ari': r, 'p': perm_p(lambda yy: cut_acc(fk, yy)[0], y, a)[0]}
    for nm, M in [('groom', W), ('kin', R)]:
        obs = within_share(M, y); p, m = perm_p(lambda yy: within_share(M, yy), y, obs)
        res[f'{nm}_within_share'] = {'obs': obs, 'null_mean': m, 'p': p}
        v = vote(M, y); ok = ~np.isnan(v); A = auc(v[ok], y[ok])
        p, m = perm_p(lambda yy: auc(vote(M, yy)[ok], yy[ok]), y, A)
        res[f'{nm}_vote_auc'] = {'auc': A, 'null_mean': m, 'p': p, 'n': int(ok.sum())}
    for nm, s in [('rank', rank), ('age', age)]:
        A = auc(s, y); p, m = perm_p(lambda yy: auc(s, yy), y, A, two=True)
        res[f'{nm}_auc'] = {'auc': A, 'p_two': p}
    if extra:
        for nm, s in extra(ids).items():
            s = np.asarray(s, float); A = auc(s, y)
            res[f'{nm}_auc'] = {'auc': A, 'p_two': perm_p(lambda yy: auc(s, yy), y, A, two=True)[0]}
    # does grooming vote add to kin vote? partial: residual of groom vote on kin vote
    vg, vk = vote(W, y), vote(R, y); ok = ~np.isnan(vg) & ~np.isnan(vk)
    res['groom_vs_kin_vote_corr'] = float(np.corrcoef(vg[ok], vk[ok])[0, 1])
    res['dyadic'] = dyadic(W, R, rank, age, y)
    return res


leaves_phg = lambda i: traj[i]['dest'] != 'PHG'
to_ynt = lambda i: traj[i]['dest'] == 'YNT'
natal = lambda ids: {'natal_PHG': [traj[i]['start'] == 'PHG' for i in ids]}

results = [analyse('A_PHG_leavers', 'Stable', 'PHG', leaves_phg),
           analyse('B_ENK_to_YNT_D2', 'Dispersal 2', 'ENK', to_ynt, natal),
           analyse('B_ENK_to_YNT_D1', 'Dispersal 1', 'ENK', to_ynt, natal)]
json.dump(results, open(OUT, 'w'), indent=1, default=float)
for r in results:
    print(f"\n== {r['tag']}  n={r['n']} label1={r['n_label1']} density={r['groom_density']:.2f}")
    for k, v in r.items():
        if isinstance(v, dict) and k not in ('dyadic', 'missing_imputed_mean'): print(f"  {k}: " + ', '.join(f'{a}={b:.3g}' for a, b in v.items()))
    for k, v in r['dyadic'].items(): print(f"  dyadic {k}: beta={v['beta_std']:+.2f} qap p={v['qap_p_two']:.3f}")
    print('  groom-vs-kin vote corr', round(r['groom_vs_kin_vote_corr'], 2))
