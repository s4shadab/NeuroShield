"""Dataset intake for NeuroShield. Builds one cached .npz per corpus.

Usage:
  python prepare.py unsw <folder with UNSW_NB15_training-set.csv / testing-set.csv> cache
  python prepare.py cic  <folder with the eight TrafficLabelling_ CSVs>            cache

Cleaning follows the pilot script: identifiers, labels and ct_* counters are
excluded from predictors, rows are fingerprinted on the predictor tuple, tuples
with conflicting labels are dropped and one row per tuple is kept.
Roles: 0 dev, 1 calibration, 2 learning, 3 pre-exposure audit, 4 post-update audit.
"""
import sys, json, glob, os
import numpy as np, pandas as pd

MIX = np.uint64(0x9E3779B97F4A7C15)


def unit(key):
    """Deterministic uniform in [0,1) from a 64-bit fingerprint."""
    with np.errstate(over='ignore'):
        h = key.astype(np.uint64) * MIX
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def fingerprint(df):
    return pd.util.hash_pandas_object(df, index=False).to_numpy()


def dedup(X, y, key, pool, audit):
    lab = pd.DataFrame({'k': key, 'y': y}).groupby('k')['y'].nunique()
    bad = set(lab.index[lab > 1])
    keep = ~pd.Series(key).isin(bad).to_numpy()
    audit['rows_conflicting_label'] = int((~keep).sum())
    X, y, key, pool = X[keep], y[keep], key[keep], pool[keep]
    first = ~pd.DataFrame({'k': key, 'p': pool}).duplicated().to_numpy()
    audit['rows_duplicate_tuple'] = int((~first).sum())
    return X[first], y[first], key[first], pool[first]


def unsw(folder):
    audit, frames = {}, []
    for role in ('training', 'testing'):
        df = pd.read_csv(os.path.join(folder, f'UNSW_NB15_{role}-set.csv'), encoding='utf-8-sig')
        df['attack_cat'] = df['attack_cat'].str.strip()
        audit[f'rows_{role}'] = len(df)
        audit[f'label_mismatch_{role}'] = int(((df['label'] == 0) != (df['attack_cat'] == 'Normal')).sum())
        df['__pool'] = 0 if role == 'training' else 1
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    feats = [c for c in df.columns if c not in ('id', 'attack_cat', 'label', '__pool') and not c.startswith('ct_')]
    cats = ['proto', 'service', 'state']
    key = fingerprint(df[feats].astype(str))
    classes = ['Normal'] + sorted(set(df['attack_cat']) - {'Normal'})
    y = df['attack_cat'].map({c: i for i, c in enumerate(classes)}).to_numpy()
    pool = df['__pool'].to_numpy()
    for c in cats:
        df[c] = pd.factorize(df[c].astype(str).str.strip())[0]
    X = df[feats].apply(pd.to_numeric, errors='coerce').to_numpy(np.float64)
    X[~np.isfinite(X)] = np.nan
    # remove training tuples that also occur in the official test file
    testkeys = set(key[pool == 1])
    cross = (pool == 0) & pd.Series(key).isin(testkeys).to_numpy()
    audit['train_rows_seen_in_test'] = int(cross.sum())
    X, y, key, pool = X[~cross], y[~cross], key[~cross], pool[~cross]
    X, y, key, pool = dedup(X, y, key, pool, audit)
    u = unit(key)
    role = np.where(pool == 0, np.where(u < .15, 0, np.where(u < .30, 1, 2)), np.where(u < .5, 3, 4))
    return X, y, key, role, feats, classes, [feats.index(c) for c in cats], audit


def cic_label(l):
    if l == 'BENIGN': return 'BENIGN'
    if l.startswith('DoS '): return 'DoS'
    if l in ('FTP-Patator', 'SSH-Patator'): return 'BruteForce'
    if l.startswith('Web Attack'): return 'WebAttack'
    return l  # DDoS, PortScan, Bot, Infiltration, Heartbleed


def cic(folder, ports=False):
    audit = {'files': 0, 'rows_raw': 0, 'rows_blank': 0}
    drop = {'Flow ID', 'Source IP', 'Destination IP', 'Source Port', 'Destination Port', 'Timestamp', 'Label'}
    if ports: drop.discard('Destination Port')  # pre-declared with-ports sensitivity analysis
    Xs, ys, keys, feats = [], [], [], None
    files = sorted(glob.glob(os.path.join(folder, '**', '*.csv'), recursive=True))
    for f in files:
        df = pd.read_csv(f, encoding='cp1252', low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        audit['files'] += 1; audit['rows_raw'] += len(df)
        blank = df['Label'].isna()
        audit['rows_blank'] += int(blank.sum())
        df = df[~blank]
        cols = [c for c in df.columns if c not in drop and not c.endswith('.1')]
        feats = feats or cols
        assert cols == feats, f
        x = np.array(df[cols].apply(pd.to_numeric, errors='coerce').to_numpy(np.float64))
        x[~np.isfinite(x)] = np.nan
        keys.append(fingerprint(pd.DataFrame(x)))
        Xs.append(x.astype(np.float32)); del x
        ys.append(df['Label'].astype(str).str.strip().map(cic_label).to_numpy())
        print(os.path.basename(f), len(df), flush=True); del df
    X = np.concatenate(Xs); del Xs
    lab = np.concatenate(ys); key = np.concatenate(keys)
    audit['rows_labeled'] = len(X)
    audit['raw_label_counts'] = {k: int(v) for k, v in pd.Series(lab).value_counts().items()}
    classes = ['BENIGN'] + sorted(set(lab) - {'BENIGN'})
    y = pd.Series(lab).map({c: i for i, c in enumerate(classes)}).to_numpy()
    X, y, key, _ = dedup(X, y, key, np.zeros(len(y), np.int8), audit)
    u = unit(key)
    role = np.digitize(u, [.15, .30, .70, .85])
    return X, y, key, role, feats, classes, [feats.index('Destination Port')] if ports else [], audit


if __name__ == '__main__':
    name, folder, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    X, y, key, role, feats, classes, cat_idx, audit = unsw(folder) if name == 'unsw' else cic(folder, ports=(name == 'cicp'))
    audit['rows_final'] = len(y)
    audit['counts_by_class_role'] = {c: [int(((y == i) & (role == r)).sum()) for r in range(5)]
                                     for i, c in enumerate(classes)}
    np.savez(os.path.join(out, f'{name}.npz'), X=X.astype(np.float32), y=y.astype(np.int16),
             role=role.astype(np.int8), key=key)
    json.dump(dict(features=feats, classes=classes, cat_idx=cat_idx, audit=audit),
              open(os.path.join(out, f'{name}.json'), 'w'), indent=1)
    print(json.dumps(audit, indent=1))
