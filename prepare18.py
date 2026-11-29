"""Build cache/cic18.npz from cic2018_reduced.npz (output of reduce_cic2018.py).
Family grouping mirrors CIC-IDS2017. The three web-attack labels are never trained on in any run."""
import sys, json, numpy as np
src, out = sys.argv[1], sys.argv[2]
z = np.load(src + '/cic2018_reduced.npz'); meta = json.load(open(src + '/cic2018_reduced.json'))
lab = z['label']
G = {'Benign': 'BENIGN', 'DoS attacks-Hulk': 'DoS', 'DoS attacks-GoldenEye': 'DoS', 'DoS attacks-Slowloris': 'DoS',
     'DoS attacks-SlowHTTPTest': 'DoS', 'DDOS attack-HOIC': 'DDoS', 'DDoS attacks-LOIC-HTTP': 'DDoS',
     'DDOS attack-LOIC-UDP': 'DDoS', 'SSH-Bruteforce': 'BruteForce', 'FTP-BruteForce': 'BruteForce', 'Bot': 'Bot',
     'Infilteration': 'Infiltration', 'Brute Force -Web': 'Web-BruteForce', 'Brute Force -XSS': 'Web-XSS',
     'SQL Injection': 'Web-SQLi'}
never = ['Web-BruteForce', 'Web-XSS', 'Web-SQLi']
fam = np.array([G[l] for l in lab])
classes = ['BENIGN'] + sorted(set(fam) - {'BENIGN'})
y = np.array([classes.index(f) for f in fam], np.int16)
def mix2(k):
    """Second, independent hash (splitmix64 finaliser). The reduction step sampled rows by the first hash,
    so roles must not reuse it."""
    with np.errstate(over='ignore'):
        k = k.astype(np.uint64) + np.uint64(0xD1B54A32D192ED03)
        k = (k ^ (k >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        k = (k ^ (k >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return k ^ (k >> np.uint64(31))
u = (mix2(z['key']) >> np.uint64(11)).astype(np.float64) / float(1 << 53)
role = np.digitize(u, [.15, .30, .70, .85]).astype(np.int8)
np.savez(out + '/cic18.npz', X=z['X'], y=y, role=role, key=z['key'])
audit = {k: meta[k] for k in ('rows_labelled', 'rows_conflicting_label', 'rows_duplicate_tuple', 'rows_after_dedup', 'rows_written')}
audit['counts_by_class_role'] = {c: [int(((y == i) & (role == r)).sum()) for r in range(5)] for i, c in enumerate(classes)}
json.dump(dict(features=meta['features'], classes=classes, cat_idx=[], never=never, audit=audit), open(out + '/cic18.json', 'w'), indent=1)
for c, v in audit['counts_by_class_role'].items(): print(c, v)
