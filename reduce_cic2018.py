"""Reduce CSE-CIC-IDS2018 (ten daily CSVs, ~7 GB) to one compact file.

Run once on the machine that holds the CSVs:

    python reduce_cic2018.py "C:\\Users\\HP\\Downloads\\CIC-IDS2018"

Writes cic2018_reduced.npz and cic2018_reduced.json into the same folder.
Safe to rerun after an interruption: finished files are skipped in pass 1.

What it does (same cleaning rules as the CIC-IDS2017 intake):
  pass 1  fingerprint every row on its predictor tuple (identifiers, ports, timestamp and label excluded)
  select  drop tuples with conflicting labels, keep one row per tuple, then keep a deterministic
          hash-ordered sample: at most CAP_BENIGN benign and CAP_ATTACK rows per raw attack label
  pass 2  extract the selected rows
"""
import sys, os, glob, json
import numpy as np, pandas as pd

CAP_BENIGN, CAP_ATTACK, CHUNK = 300_000, 60_000, 200_000
DROP = {'Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Timestamp', 'Label'}
MIX = np.uint64(0x9E3779B97F4A7C15)


def chunks(path):
    """Yield (row offset within file, cleaned frame). Repeated header rows and blank labels are dropped."""
    off = 0
    for df in pd.read_csv(path, chunksize=CHUNK, low_memory=False, encoding='utf-8',
                          encoding_errors='replace', on_bad_lines='skip'):
        df.columns = [c.strip() for c in df.columns]
        idx = np.arange(off, off + len(df)); off += len(df)
        lab = df['Label'].astype(str).str.strip()
        ok = (lab != 'Label') & (lab != 'nan') & (lab != '')
        yield idx[ok.to_numpy()], df[ok.to_numpy()], lab[ok].to_numpy()


def numeric(df, feats):
    x = np.array(df[feats].apply(pd.to_numeric, errors='coerce').to_numpy(np.float64))
    x[~np.isfinite(x)] = np.nan
    return x


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, '*TrafficForML_CICFlowMeter.csv')))
    assert files, 'no *_TrafficForML_CICFlowMeter.csv files in ' + folder
    tmp = os.path.join(folder, '_reduce_tmp'); os.makedirs(tmp, exist_ok=True)
    feats, audit = None, {'files': {}, 'caps': dict(benign=CAP_BENIGN, attack_per_label=CAP_ATTACK)}
    # ---- pass 1
    for fi, f in enumerate(files):
        name = os.path.basename(f); out = os.path.join(tmp, name + '.npz')
        if feats is None:
            head = [c.strip() for c in pd.read_csv(f, nrows=0).columns]
            feats = [c for c in head if c not in DROP]
        if os.path.exists(out):
            print('pass 1 (cached)', name, flush=True); continue
        K, I, L, raw = [], [], [], 0
        for idx, df, lab in chunks(f):
            K.append(pd.util.hash_pandas_object(pd.DataFrame(numeric(df, feats)), index=False).to_numpy())
            I.append(idx); L.append(lab); raw = max(raw, int(idx[-1]) + 1 if len(idx) else raw)
        np.savez(out + '.part.npz', key=np.concatenate(K), idx=np.concatenate(I), lab=np.concatenate(L).astype(str))
        os.replace(out + '.part.npz', out)
        print('pass 1', name, 'labelled rows', sum(len(k) for k in K), flush=True)
    # ---- select
    key, lab, fid, idx = [], [], [], []
    for fi, f in enumerate(files):
        z = np.load(os.path.join(tmp, os.path.basename(f) + '.npz'))
        key.append(z['key']); lab.append(z['lab']); idx.append(z['idx']); fid.append(np.full(len(z['key']), fi, np.int8))
        audit['files'][os.path.basename(f)] = {k: int(v) for k, v in pd.Series(z['lab']).value_counts().items()}
    key, lab, fid, idx = map(np.concatenate, (key, lab, fid, idx))
    audit['rows_labelled'] = int(len(key))
    audit['raw_label_counts'] = {k: int(v) for k, v in pd.Series(lab).value_counts().items()}
    d = pd.DataFrame({'k': key, 'l': lab})
    nun = d.groupby('k')['l'].nunique()
    conflict = d['k'].isin(nun.index[nun > 1]).to_numpy()
    first = ~d['k'].duplicated().to_numpy()
    audit['rows_conflicting_label'] = int(conflict.sum())
    audit['rows_duplicate_tuple'] = int((~first & ~conflict).sum())
    keep = first & ~conflict
    audit['rows_after_dedup'] = int(keep.sum())
    audit['dedup_label_counts'] = {k: int(v) for k, v in pd.Series(lab[keep]).value_counts().items()}
    with np.errstate(over='ignore'):
        pri = key * MIX
    sel = np.zeros(len(key), bool)
    for l in np.unique(lab[keep]):
        m = np.flatnonzero(keep & (lab == l))
        cap = CAP_BENIGN if l.lower() == 'benign' else CAP_ATTACK
        sel[m[np.argsort(pri[m], kind='stable')[:cap]]] = True
    audit['selected_label_counts'] = {k: int(v) for k, v in pd.Series(lab[sel]).value_counts().items()}
    # ---- pass 2
    X, Y, P, D, KK = [], [], [], [], []
    for fi, f in enumerate(files):
        want = set(idx[sel & (fid == fi)].tolist())
        if not want: continue
        wk = dict(zip(idx[sel & (fid == fi)].tolist(), key[sel & (fid == fi)].tolist()))
        for ix, df, lb in chunks(f):
            m = np.fromiter((i in want for i in ix), bool, len(ix))
            if not m.any(): continue
            X.append(numeric(df[m], feats).astype(np.float32)); Y.append(lb[m])
            P.append(pd.to_numeric(df['Dst Port'][m], errors='coerce').fillna(-1).to_numpy(np.int32))
            D.append(np.full(int(m.sum()), fi, np.int8)); KK.append(np.array([wk[i] for i in ix[m]], np.uint64))
        print('pass 2', os.path.basename(f), 'kept', len(want), flush=True)
    X = np.concatenate(X)
    np.savez_compressed(os.path.join(folder, 'cic2018_reduced.npz'), X=X, label=np.concatenate(Y).astype(str),
                        dst_port=np.concatenate(P), day=np.concatenate(D), key=np.concatenate(KK))
    audit.update(features=feats, days=[os.path.basename(f) for f in files], rows_written=int(len(X)))
    json.dump(audit, open(os.path.join(folder, 'cic2018_reduced.json'), 'w'), indent=1)
    print('\nDONE: wrote cic2018_reduced.npz and cic2018_reduced.json,', len(X), 'rows')
    print(json.dumps(audit['selected_label_counts'], indent=1))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
