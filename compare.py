"""Compare a fresh rerun against the reference results shipped in this folder.

    python compare.py reference rerun

Both folders hold the result sub-folders (results_v2, results_a06, results_ports, results18, results18_a06).
Values are averaged over seeds and withheld families, as in the manuscript tables, and shown in percent.
Training is not bit-identical across machines, so small differences are expected; the script lists every
table value that moves by more than TOL percentage points.
"""
import sys, os, glob, json
import numpy as np, pandas as pd

TOL = 3.0
SETS = ['results_v2', 'results_a06', 'results_ports', 'results18', 'results18_a06']


def load(root):
    rows = []
    for f in glob.glob(os.path.join(root, '*', '*', '*', '*.json')):
        r = json.load(open(f)); S = r['stages']
        for rule in ('kernel', 'alert'):
            fin = S[-1][rule]
            d = dict(ds=r['ds'], held=r['held'], seed=r['seed'], method=r['method'], rule=rule,
                     false_alerts=fin['false_alert'], macro_f1=fin['macro_f1'],
                     seen_recall=float(np.mean(list(fin['recall'].values()))), withheld_alerted=fin['held_alert'])
            for n, v in fin.get('extra', {}).items(): d['never_seen_' + n] = v
            rows.append(d)
    return pd.DataFrame(rows)


def table(root):
    d = load(root)
    if d.empty: return None, 0
    num = [c for c in d.columns if c not in ('ds', 'held', 'seed', 'method', 'rule')]
    fam = d.groupby(['ds', 'rule', 'method', 'held'])[num].mean()
    return fam.groupby(['ds', 'rule', 'method']).mean() * 100, len(d) // 2


ref, new = sys.argv[1], sys.argv[2]
worst, bad = 0.0, 0
for s in SETS:
    a, na = table(os.path.join(ref, s)); b, nb = table(os.path.join(new, s))
    if a is None or b is None:
        print(f'{s}: missing ({na} reference runs, {nb} rerun runs)'); continue
    idx = a.index.intersection(b.index); diff = (b.loc[idx] - a.loc[idx]).abs()
    m = float(np.nanmax(diff.to_numpy())); worst = max(worst, m)
    print(f'\n{s}: {na} reference runs, {nb} rerun runs, {len(idx)} table rows compared, largest difference {m:.2f} points')
    over = diff.stack(); over = over[over > TOL]
    for (ds, rule, method, col), v in over.items():
        bad += 1
        print(f'   {ds:5s} {rule:6s} {method:12s} {col:28s} reference {a.loc[(ds, rule, method), col]:6.2f}  rerun {b.loc[(ds, rule, method), col]:6.2f}')
print(f'\nLargest difference overall: {worst:.2f} percentage points; values beyond {TOL} points: {bad}')
