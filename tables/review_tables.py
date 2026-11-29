"""Tables added in the revision. Usage: python tables/review_tables.py <results root, e.g. rerun>
Prints: (1) stage-level false alerts, (2) training-component ablation at the 6% target,
(3) macro-F1 paired test, (4) operating curve from results_sweep, and writes fig6.png."""
import sys, os, json, glob, collections as C
import numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else 'rerun'
def runs(root, ds, m): return [json.load(open(f)) for f in glob.glob(os.path.join(R, root, ds, '*', '*', m + '.json'))]
NAME = dict(replay='Replay', ns2_oe='+ pseudo-attacks', ns2_rec='+ reconstruction', ns2_gauss='+ both, Gaussian', ns2='+ both (NeuroShield)', derpp='DER++', gram='Gram')

print('\n(1) Total benign false alerts (%) of NeuroShield per stage, 1% target, alert-aligned rule')
for root, ds in (('results_v2', 'cic'), ('results18', 'cic18'), ('results_v2', 'unsw')):
    st = C.defaultdict(list)
    for r in runs(root, ds, 'ns2'):
        for i, s in enumerate(r['stages']): st[i].append(100 * s['alert']['false_alert'])
    if not st: continue
    allv = [v for k in st for v in st[k]]
    print(f"  {ds:6s} stage means {[round(float(np.mean(st[k])), 2) for k in sorted(st)]}  above 1%: {sum(v > 1 for v in allv)} of {len(allv)}  max {max(allv):.2f}")

print('\n(2) Never-seen family detection (%) and macro-F1 at the 6% target, alert-aligned rule')
for root, ds in (('results_a06', 'cic'), ('results18_a06', 'cic18')):
    for m in ('replay', 'ns2_oe', 'ns2_rec', 'ns2_gauss', 'ns2'):
        rr = runs(root, ds, m); x = C.defaultdict(list)
        for r in rr:
            f = r['stages'][-1]['alert']
            for k, v in f.get('extra', {}).items(): x[k].append(100 * v)
            x['macro-F1'].append(100 * f['macro_f1']); x['withheld alerted'].append(100 * f['held_alert'])
        if rr: print(f"  {ds:6s} {NAME[m]:24s} n={len(rr):2d} " + '  '.join(f"{k} {np.mean(v):.1f}" for k, v in sorted(x.items())))

print('\n(3) Macro-F1 at the 1% target, paired by withheld family and seed (Wilcoxon signed-rank)')
try:
    from scipy import stats
    for root, ds in (('results_v2', 'cic'), ('results_v2', 'unsw'), ('results18', 'cic18')):
        f1 = {m: {(r['held'], r['seed']): 100 * r['stages'][-1]['alert']['macro_f1'] for r in runs(root, ds, m)} for m in ('ns2', 'gram', 'replay', 'derpp')}
        for o in ('gram', 'replay', 'derpp'):
            keys = sorted(set(f1['ns2']) & set(f1[o]))
            if keys:
                d = np.array([f1['ns2'][k] - f1[o][k] for k in keys])
                print(f"  {ds:6s} NeuroShield - {NAME[o]:6s} mean {d.mean():+.2f} sd {d.std(ddof=1):.2f} n={len(d)} p={stats.wilcoxon(d).pvalue:.3f}")
except ImportError:
    print('  scipy not installed; skipped')

print('\n(4) Operating curve (results_sweep): realised false alerts and detection (%) by rule and target')
RULES = ('kernel', 'margin', 'alert', 'fused'); curve = {}
for ds in ('cic', 'cic18'):
    for m in ('replay', 'derpp', 'ns2'):
        rr = [r for r in runs('results_sweep', ds, m) if 'sweep' in r]
        if not rr: continue
        for i, al in enumerate([row['alpha'] for row in rr[0]['sweep']]):
            keys = [k for k in rr[0]['sweep'][i] if k != 'alpha']
            mean = {k: {u: 100 * float(np.mean([r['sweep'][i][k][u] for r in rr])) for u in RULES} for k in keys}
            curve[(ds, m, al)] = mean
            ex = [k for k in keys if k.startswith('extra:')]
            print(f"  {ds:6s} {NAME[m]:22s} target {100 * al:4.1f}%  FA " + '/'.join(f"{mean['benign'][u]:.2f}" for u in RULES)
                  + '  withheld ' + '/'.join(f"{mean['held'][u]:.1f}" for u in RULES)
                  + ''.join(f"  {k[6:]} " + '/'.join(f"{mean[k][u]:.0f}" for u in RULES) for k in ex))
if curve:
    print('  (rule order: novelty-only / margin-only / alert-aligned / fused)')
    json.dump({f"{a}|{b}|{c}": v for (a, b, c), v in curve.items()}, open(os.path.join(R, 'sweep_summary.json'), 'w'), indent=1)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6)); lab = dict(kernel='Novelty-only', margin='Margin-only', alert='Alert-aligned', fused='Fused score')
        for ax, ds, title in zip(axs, ('cic', 'cic18'), ('CIC-IDS2017', 'CIC-IDS2018')):
            als = sorted(a for (d, m, a) in curve if d == ds and m == 'ns2')
            if not als: continue
            for u in RULES:
                ex = [k for k in curve[(ds, 'ns2', als[0])] if k.startswith('extra:')]
                ax.plot([curve[(ds, 'ns2', a)]['benign'][u] for a in als], [np.mean([curve[(ds, 'ns2', a)][k][u] for k in ex]) for a in als], marker='o', ms=3, label=lab[u])
            ax.set_xlabel('Realised benign false alerts (%)'); ax.set_ylabel('Never-seen families detected (%)'); ax.set_title(title, fontsize=10)
        axs[0].legend(frameon=False, fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(R, 'fig6.png'), dpi=300, bbox_inches='tight')
        print('  wrote', os.path.join(R, 'fig6.png'))
    except ImportError:
        print('  matplotlib not installed; figure skipped')
else:
    print('  no results_sweep runs found')
