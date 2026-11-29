import glob
"""NeuroShield continual-learning experiments (resumable, CPU PyTorch).

  python run.py --ds unsw cic --seeds 11 23 37 53 71

One JSON per (dataset, withheld family, seed, method) is written under results/.
Finished runs are skipped, so the command can be restarted after an interruption.
"""
import os, json, time, argparse, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, f1_score

P = dict(B=2048, m=32, alpha=0.01, lr=1e-3, wd=1e-4, init_steps=2000, steps=500, bs=128,
         rho=1.0, lam=1.0, w1=0.20, w2=0.40, m1=0.25, m2=0.02, der_alpha=0.5,
         cap_train=8000, cap_benign=8000, cap_cal=4000, cap_dev=2000,
         cap_audit_benign=10000, cap_audit=3000, sigmas=[0.25, 0.5, 1.0, 2.0],
         min_learn=100, min_audit=50)
METHODS = ['frozen', 'finetune', 'replay', 'derpp', 'gram', 'neuroshield', 'ns2', 'ns2_oe', 'ns2_rec', 'ns2_gauss']
# NeuroShield v2 training flags: (shuffled-benign outlier exposure, reconstruction)
FLAGS = {'ns2': (1, 1), 'ns2_oe': (1, 0), 'ns2_rec': (0, 1), 'ns2_gauss': (2, 1)}  # 2 = Gaussian-noise negatives
LOCAL_K, LOCAL_SIGMA = 5, 0.5
DEV, CAL, LEARN, PRE, POST = range(5)


# ---------------------------------------------------------------- data
def load(ds, cache):
    z = np.load(os.path.join(cache, f'{ds}.npz'))
    meta = json.load(open(os.path.join(cache, f'{ds}.json')))
    return dict(X=z['X'], y=z['y'], role=z['role'], classes=meta['classes'], cat_idx=meta['cat_idx'],
                never=meta.get('never', []))


def eligible(D):
    out = []
    for c in range(1, len(D['classes'])):
        if D['classes'][c] in D.get('never', []): continue
        n = [int(((D['y'] == c) & (D['role'] == r)).sum()) for r in range(5)]
        if n[LEARN] >= P['min_learn'] and n[PRE] >= P['min_audit'] and n[POST] >= P['min_audit']:
            out.append(c)
    return out


class Prep:
    """Median imputation, 0.1/99.9 percentile clipping, scaling, missingness
    indicators and categorical vocabularies, all fitted on initialization training rows."""

    def __init__(self, X, cat_idx):
        self.cat = list(cat_idx)
        self.num = [j for j in range(X.shape[1]) if j not in self.cat]
        A = X[:, self.num].astype(np.float64)
        with np.errstate(all='ignore'):
            self.med = np.nan_to_num(np.nanmedian(A, 0))
            self.lo = np.nan_to_num(np.nanpercentile(A, 0.1, 0))
            self.hi = np.nan_to_num(np.nanpercentile(A, 99.9, 0))
        self.miss = np.isnan(A).any(0)
        B = np.clip(np.where(np.isnan(A), self.med, A), self.lo, self.hi)
        self.mu, self.sd = B.mean(0), B.std(0)
        self.keep = self.sd > 0
        self.vocab = []
        for j in self.cat:
            v, n = np.unique(X[:, j][~np.isnan(X[:, j])], return_counts=True)
            self.vocab.append(v[n >= 50] if len(v) > 200 else v)  # large vocabularies (ports): frequent values only

    def __call__(self, X):
        A = X[:, self.num].astype(np.float64)
        parts = [((np.clip(np.where(np.isnan(A), self.med, A), self.lo, self.hi) - self.mu)[:, self.keep]
                  / self.sd[self.keep])]
        if self.miss.any():
            parts.append(np.isnan(A)[:, self.miss].astype(np.float64))
        for j, v in zip(self.cat, self.vocab):
            oh = (X[:, j][:, None] == v[None, :]).astype(np.float64)
            parts.append(np.concatenate([oh, 1 - oh.sum(1, keepdims=True)], 1))  # last column = unseen
        return torch.tensor(np.concatenate(parts, 1), dtype=torch.float32)


def build(D, H, seed):
    """All index sets for one outer run. Class 0 = benign, 1-2 initial, 3.. arriving."""
    rng = np.random.default_rng([seed, H])
    fams = [c for c in eligible(D) if c != H]
    order = [int(c) for c in rng.permutation(fams)]
    T = len(order) - 2
    assert T >= 2, 'need two initial and two emerging families'
    I = lambda r, c: np.flatnonzero((D['role'] == r) & (D['y'] == c))
    S = lambda a, cap: rng.permutation(a)[:cap]
    raw = dict(
        train=[S(I(LEARN, c), P['cap_train']) for c in order],
        benign=np.array_split(S(I(LEARN, 0), (T + 1) * P['cap_benign']), T + 1),
        cal=np.array_split(S(I(CAL, 0), (T + 1) * P['cap_cal']), T + 1),
        dev_b=S(I(DEV, 0), 2 * P['cap_dev']),
        dev=[S(I(DEV, c), P['cap_dev']) for c in order],
        post_b=S(I(POST, 0), P['cap_audit_benign']),
        post=[S(I(POST, c), P['cap_audit']) for c in order],
        pre=[S(I(PRE, c), P['cap_audit']) for c in order],
        held=S(np.concatenate([I(PRE, H), I(POST, H)]), 2 * P['cap_audit']),
    )
    # families too small to be eligible are never trained on: score every row as an always-withheld stratum
    small = [c for c in range(1, len(D['classes'])) if c not in eligible(D)]
    raw['extra'] = [np.flatnonzero(D['y'] == c) for c in small]
    fit = np.concatenate([raw['benign'][0], raw['train'][0], raw['train'][1]])
    prep = Prep(D['X'][fit], D['cat_idx'])
    tx = lambda v: [prep(D['X'][a]) for a in v] if isinstance(v, list) else prep(D['X'][v])
    data = {k: tx(v) for k, v in raw.items()}
    data.update(extra_names=[D['classes'][c] for c in small], T=T, order=order, n_cls=len(order) + 1, dim=data['post_b'].shape[1])
    return data


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, d, n_cls):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 256), nn.LayerNorm(256), nn.GELU(),
                                 nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 64))
        self.head = nn.Linear(64, n_cls + 1)  # last row = background (pseudo-attack) logit
        self.dec = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, d))
        nn.init.xavier_uniform_(self.head.weight); nn.init.zeros_(self.head.bias)

    def emb(self, x):
        z = self.enc(x)
        return z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def forward(self, x, C):
        z = self.emb(x)
        return z, self.head(z)[:, :C]


def kern(a, b, sigma):
    return torch.exp(-torch.cdist(a, b).pow(2) / (2 * sigma ** 2))


def novelty(z, sup, sigma):
    """a(x) = 1 - max_c mean_{s in S_c} k(x, s); sup is a list of support embeddings."""
    return 1 - torch.stack([kern(z, s, sigma).mean(1) for s in sup], 1).max(1).values


def shuffle_neg(xb, lo=0.2, hi=0.6):
    """Pseudo-attacks: each benign row gets 20-60% of its features replaced by values from other benign rows."""
    n, d = xb.shape
    perm = torch.argsort(torch.rand(n, d), 0)
    mask = torch.rand(n, d) < (torch.rand(n, 1) * (hi - lo) + lo)
    return torch.where(mask, torch.gather(xb, 0, perm), xb)


def gauss_neg(xb, lo=0.2, hi=0.6):
    """Ablation: same feature mask as shuffle_neg, but masked features get additive N(0,1) noise
    (features are standardised) instead of a value from another benign row."""
    n, d = xb.shape
    mask = torch.rand(n, d) < (torch.rand(n, 1) * (hi - lo) + lo)
    return torch.where(mask, xb + torch.randn(n, d), xb)


@torch.no_grad()
def score(net, X, sup_rows, C, sigma, ben_rows, use_bg):
    """L class logits; a class-mean kernel novelty; e energy; ab benign-anchored local kernel novelty;
    mb attack-vs-benign margin (background logit included when trained); bgwin background beats every attack."""
    net.eval()
    sup = [net.emb(s) for s in sup_rows]
    zb = net.emb(ben_rows); k = min(LOCAL_K, len(zb))
    L, A, AB, BG = [], [], [], []
    for i in range(0, len(X), 4096):
        z = net.emb(X[i:i + 4096]); full = net.head(z)
        L.append(full[:, :C]); BG.append(full[:, -1]); A.append(novelty(z, sup, sigma))
        AB.append(1 - kern(z, zb, LOCAL_SIGMA).topk(k, dim=1).values.mean(1))
    L, A, AB, BG = torch.cat(L), torch.cat(A), torch.cat(AB), torch.cat(BG)
    att = L[:, 1:].max(1).values
    top = torch.maximum(att, BG) if use_bg else att
    return dict(L=L.numpy(), a=A.numpy(), e=(-torch.logsumexp(L, 1)).numpy(), ab=AB.numpy(),
                mb=(top - L[:, 0]).numpy(), bgwin=(BG > att).numpy() if use_bg else np.zeros(len(L), bool))


def conformal(s, alpha):
    n = len(s); r = int(np.ceil((n + 1) * (1 - alpha)))
    return float('inf') if r > n else float(np.sort(s)[r - 1])


def margin(L):
    return L[:, 1:].max(1) - L[:, 0]


def pval(ref_sorted, s):
    """Fraction of benign calibration scores at or above s."""
    return 1 - np.searchsorted(ref_sorted, s, side='left') / len(ref_sorted)


def predict(rule, S, th):
    L = S['L']; arg = L.argmax(1); att = 1 + L[:, 1:].argmax(1)
    if rule == 'kernel':
        return np.where(S['a'] > th['kernel'], -1, arg)
    if rule == 'energy':
        return np.where(S['e'] > th['energy'], -1, arg)
    if rule == 'alert':
        return np.where(S['a'] > th['a'], -1, np.where(margin(L) > th['d'], att, 0))
    pm, pa = pval(th['_ref_m'], S['mb']), pval(th['_ref_a'], S['ab'])  # fused rank rule
    alert = -np.minimum(pm, pa) > th['fused']
    return np.where(~alert, 0, np.where((pm <= pa) & ~S['bgwin'], att, -1))


RULES = ['kernel', 'energy', 'alert', 'fused']


# ---------------------------------------------------------------- continual state
class State:
    def __init__(self, data, rng):
        self.pool = {}      # class -> released training rows, in priority order
        self.slog = {}      # class -> stored logits for DER++ (NaN = not stored yet)
        self.data, self.rng = data, rng

    def release(self, c, rows):
        if c in self.pool:
            rows = torch.cat([self.pool[c], rows])
            pri = np.concatenate([self.pri[c], self.rng.random(len(rows) - len(self.pri[c]))])
            o = np.argsort(pri, kind='stable')
            self.slog[c] = torch.cat([self.slog[c], torch.full((len(rows) - len(self.slog[c]),
                                     self.data['n_cls']), float('nan'))])[o]
            self.pool[c], self.pri[c] = rows[o], pri[o]
        else:
            if not hasattr(self, 'pri'): self.pri = {}
            self.pri[c] = np.sort(self.rng.random(len(rows)))
            self.pool[c] = rows
            self.slog[c] = torch.full((len(rows), self.data['n_cls']), float('nan'))

    def quota(self):
        cs = sorted(self.pool); q, r = divmod(P['B'], len(cs))
        return {c: min(len(self.pool[c]), q + (i < r)) for i, c in enumerate(cs)}

    def buffer(self):
        return {c: self.pool[c][:n] for c, n in self.quota().items()}

    def supports(self):
        return [self.pool[c][:P['m']] for c in sorted(self.pool)]

    @torch.no_grad()
    def store_logits(self, net, C):
        net.eval()
        for c, n in self.quota().items():
            new = torch.isnan(self.slog[c][:n, 0])
            if new.any():
                idx = torch.nonzero(new).flatten()
                self.slog[c][idx, :C] = net(self.pool[c][idx], C)[1]


def pick(rng, n, k):
    return torch.as_tensor(rng.choice(n, k, replace=k > n))


def train(net, steps, cur, st, method, sigma, tau_prev, rng):
    """cur: list of (class, rows) for the current partition. Replay state st is the previous stage's."""
    C = max(c for c, _ in cur) + 1
    oe, rec = FLAGS.get(method, (0, 0))
    replay = st is not None and method != 'finetune'
    if replay:
        buf, slog, sup_rows = st.buffer(), st.slog, st.supports()
        teacher = copy.deepcopy(net).eval()
        for p in teacher.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=P['lr'], weight_decay=P['wd'])
    k = P['bs'] // len(cur)
    for _ in range(steps):
        net.train()
        xs, ys = [], []
        for c, rows in cur:
            xs.append(rows[pick(rng, len(rows), k)]); ys.append(torch.full((k,), c))
        if oe:
            xs.append(shuffle_neg(xs[0]) if oe == 1 else gauss_neg(xs[0])); ys.append(torch.full((k,), C))  # background target = column C
        n_cur = sum(len(x) for x in xs)
        if replay:
            kr = P['bs'] // len(buf); ridx = {}
            for c, rows in buf.items():
                ridx[c] = pick(rng, len(rows), kr)
                xs.append(rows[ridx[c]]); ys.append(torch.full((kr,), c))
        x, y = torch.cat(xs), torch.cat(ys)
        z = net.emb(x); full = net.head(z)
        logit = torch.cat([full[:, :C], full[:, -1:]], 1) if oe else full[:, :C]
        loss = F.cross_entropy(logit[:n_cur], y[:n_cur])
        if rec:
            loss = loss + F.mse_loss(net.dec(z), x)
        if replay:
            loss = loss + P['rho'] * F.cross_entropy(logit[n_cur:], y[n_cur:])
            zr, xr = z[n_cur:], x[n_cur:]
            if method == 'gram':
                with torch.no_grad():
                    kt = kern(teacher.emb(xr), teacher.emb(xr), sigma)
                loss = loss + P['lam'] * (kern(zr, zr, sigma) - kt).pow(2).sum() / len(zr) ** 2
            elif method == 'derpp':
                tgt = torch.cat([slog[c][ridx[c]] for c in buf])[:, :C]
                ok = ~torch.isnan(tgt)
                loss = loss + P['der_alpha'] * (logit[n_cur:, :C] - torch.nan_to_num(tgt)).pow(2)[ok].mean()
            elif method == 'neuroshield':
                ben = y == 0
                lb, zb = logit[ben], z[ben]
                d = lb[:, 1:].max(1).values - lb[:, 0]
                with torch.no_grad():
                    sup = [net.emb(s) for s in sup_rows]
                a_old = novelty(zb, sup, sigma)
                loss = loss + (P['w1'] * F.relu(d + P['m1']) + P['w2'] * F.relu(a_old - tau_prev + P['m2'])).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net


# ---------------------------------------------------------------- evaluation
def calibrate(net, cal, st, C, sigma, use_bg):
    S = score(net, cal, st.supports(), C, sigma, st.buffer()[0], use_bg)
    al = P['alpha']; h = len(cal) // 2
    rm, ra = np.sort(S['mb'][:h]), np.sort(S['ab'][:h])
    u = -np.minimum(pval(rm, S['mb'][h:]), pval(ra, S['ab'][h:]))
    return dict(kernel=conformal(S['a'], al), energy=conformal(S['e'], al), a=conformal(S['a'], al / 2),
                d=conformal(margin(S['L']), al / 2), fused=conformal(u, al), n=len(cal), _ref_m=rm, _ref_a=ra)


def evaluate(net, data, st, C, sigma, th, use_bg):
    sc = lambda X: score(net, X, st.supports(), C, sigma, st.buffer()[0], use_bg)
    Sb, Sh = sc(data['post_b']), sc(data['held'])
    Sk = [sc(data['post'][c - 1]) for c in range(1, C)]
    nxt = sc(data['pre'][C - 1]) if C - 1 < len(data['pre']) else None
    out = {}
    for r in RULES:
        pb, ph = predict(r, Sb, th), predict(r, Sh, th)
        pk = [predict(r, s, th) for s in Sk]
        yt = np.concatenate([np.zeros(len(pb), int)] + [np.full(len(p), c) for c, p in enumerate(pk, 1)])
        yp = np.concatenate([pb] + pk)
        m = dict(false_alert=float((pb != 0).mean()), benign_reject=float((pb == -1).mean()),
                 held_unknown=float((ph == -1).mean()), held_alert=float((ph != 0).mean()),
                 recall={c: float((p == c).mean()) for c, p in enumerate(pk, 1)},
                 detect={c: float((p != 0).mean()) for c, p in enumerate(pk, 1)},
                 macro_f1=float(f1_score(yt, yp, labels=list(range(C)), average='macro', zero_division=0)))
        m['extra'] = {n: float((predict(r, sc(X), th) != 0).mean()) for n, X in zip(data['extra_names'], data['extra']) if len(X)}
        if nxt is not None:
            pn = predict(r, nxt, th)
            m.update(next_unknown=float((pn == -1).mean()), next_alert=float((pn != 0).mean()))
        out[r] = m
    au = lambda k: float(roc_auc_score(np.r_[np.zeros(len(Sb[k])), np.ones(len(Sh[k]))], np.r_[Sb[k], Sh[k]]))
    out['auroc'] = dict(kernel_vs_benign=au('a'), energy_vs_benign=au('e'), local_vs_benign=au('ab'), margin_vs_benign=au('mb'))
    return out


SWEEP = [0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10]


def sweep(net, data, st, C, sigma, cal, use_bg):
    """Final-stage operating curve: four calibrated alert rules at each target in SWEEP, thresholds from the
    final benign panel. kernel = novelty-only threshold (classifier route uncalibrated); margin = attack-margin
    threshold only; alert = both thresholds at target/2; fused = one calibrated joint score."""
    sc = lambda X: score(net, X, st.supports(), C, sigma, st.buffer()[0], use_bg)
    S = sc(cal); h = len(cal) // 2
    rm, ra = np.sort(S['mb'][:h]), np.sort(S['ab'][:h])
    u = -np.minimum(pval(rm, S['mb'][h:]), pval(ra, S['ab'][h:]))
    sets = dict(benign=sc(data['post_b']), held=sc(data['held']))
    for c in range(1, C): sets['seen%d' % c] = sc(data['post'][c - 1])
    for n, X in zip(data['extra_names'], data['extra']):
        if len(X): sets['extra:' + n] = sc(X)
    out = []
    for al in SWEEP:
        tk, tm, tf = conformal(S['a'], al), conformal(margin(S['L']), al), conformal(u, al)
        ta, td = conformal(S['a'], al / 2), conformal(margin(S['L']), al / 2)
        row = dict(alpha=al)
        for name, X in sets.items():
            d = margin(X['L'])
            row[name] = dict(kernel=float(((X['a'] > tk) | (X['L'].argmax(1) != 0)).mean()),
                             margin=float((d > tm).mean()),
                             alert=float(((X['a'] > ta) | (d > td)).mean()),
                             fused=float((-np.minimum(pval(rm, X['mb']), pval(ra, X['ab'])) > tf).mean()))
        out.append(row)
    return out


def check_settings(out_dir, ds, steps_scale):
    """Refuse to resume into a folder whose finished runs used other settings."""
    old = sorted(glob.glob(os.path.join(out_dir, ds, '*', '*', '*.json')))
    if not old: return
    r = json.load(open(old[0])); now = json.loads(json.dumps(P))
    diff = {k: (r['params'].get(k), now[k]) for k in now if r['params'].get(k) != now[k]}
    if r.get('steps_scale', 1.0) != steps_scale: diff['steps_scale'] = (r.get('steps_scale'), steps_scale)
    if diff:
        raise SystemExit(f"{out_dir}/{ds} holds runs made with other settings {diff} (stored, requested). "
                         f"Use a new --out folder or delete the old one.")


def tune_sigma(net, data, st):
    """Development-only choice: pseudo-unknown recall of non-withheld later families at the 1% benign target."""
    half = len(data['dev_b']) // 2
    best = (-1, None, {})
    log = {}
    for s in P['sigmas']:
        sc = lambda X: score(net, X, st.supports(), 3, s, st.buffer()[0], False)['a']
        tau = conformal(sc(data['dev_b'][:half]), P['alpha'])
        rec = [float((sc(d) > tau).mean()) for d in data['dev'][2:] if len(d)]
        log[s] = float(np.mean(rec))
        if log[s] > best[0]: best = (log[s], s)
    return best[1], log


def run(D, ds, H, seed, methods, out_dir, steps_scale=1.0):
    tag = os.path.join(out_dir, ds, D['classes'][H], str(seed))
    todo = [m for m in methods if not os.path.exists(os.path.join(tag, m + '.json'))]
    if not todo: return
    os.makedirs(tag, exist_ok=True)
    data = build(D, H, seed)
    T, K = data['T'], data['n_cls']
    init_steps, steps = int(P['init_steps'] * steps_scale), int(P['steps'] * steps_scale)
    init_cur = [(0, data['benign'][0]), (1, data['train'][0]), (2, data['train'][1])]
    clean = lambda th: {k: v for k, v in th.items() if not k.startswith('_')}
    for method in todo:
        t0 = time.time()
        oe, rec = FLAGS.get(method, (0, 0)); use_bg = bool(oe)
        # initialization is shared by all methods with the same training flags (cached on disk)
        ck = os.path.join(tag, f'init_{oe}{rec}.pt')
        torch.manual_seed(seed * 1000 + H)
        net = Net(data['dim'], K)
        if os.path.exists(ck):
            net.load_state_dict(torch.load(ck))
        else:
            train(net, init_steps, init_cur, None, method if (oe or rec) else 'init', None, None,
                  np.random.default_rng([seed, H, 1]))
            torch.save(net.state_dict(), ck)
        rng = np.random.default_rng([seed, H, 2])
        torch.manual_seed(seed * 1000 + H + 1)
        st = State(data, np.random.default_rng([seed, H, 3]))
        for c, rows in init_cur: st.release(c, rows)
        sigma, sig_log = tune_sigma(net, data, st)
        C = 3
        th = calibrate(net, data['cal'][0], st, C, sigma, use_bg)
        st.store_logits(net, C)
        stages = [dict(stage=0, C=C, th=clean(th), **evaluate(net, data, st, C, sigma, th, use_bg))]
        train_s = 0.0
        for t in range(1, T + 1):
            if method != 'frozen':
                old_sup, old_C, old_tau, old_ben = st.supports(), C, th['kernel'], st.buffer()[0]
                a_before = score(net, data['post_b'], old_sup, old_C, sigma, old_ben, use_bg)['a']
                C += 1
                cur = [(0, data['benign'][t]), (C - 1, data['train'][C - 2])]
                t1 = time.time()
                train(net, steps, cur, st, method, sigma, th['a'], rng)
                train_s += time.time() - t1
                a_after = score(net, data['post_b'], old_sup, old_C, sigma, old_ben, use_bg)['a']
                drift = np.abs(a_after - a_before)
                diag = dict(drift_median=float(np.median(drift)), drift_p95=float(np.percentile(drift, 95)),
                            flips=float(((a_before > old_tau) != (a_after > old_tau)).mean()))
                for c, rows in cur: st.release(c, rows)
                st.store_logits(net, C)
            else:
                diag = {}
            th = calibrate(net, data['cal'][t], st, C, sigma, use_bg)
            stages.append(dict(stage=t, C=C, th=clean(th), diag=diag, **evaluate(net, data, st, C, sigma, th, use_bg)))
        res = dict(ds=ds, held=D['classes'][H], seed=seed, method=method, sigma=sigma, sigma_dev=sig_log,
                   order=[D['classes'][c] for c in data['order']], stages=stages, train_s=train_s,
                   wall_s=time.time() - t0, params=P, steps_scale=steps_scale,
                   sweep=sweep(net, data, st, C, sigma, data['cal'][T], use_bg),
                   n=dict(extra={n: len(X) for n, X in zip(data['extra_names'], data['extra'])}, held=len(data['held']), post_b=len(data['post_b']), post=[len(x) for x in data['post']]))
        tmp = os.path.join(tag, method + '.json.tmp')
        json.dump(res, open(tmp, 'w'))
        os.replace(tmp, os.path.join(tag, method + '.json'))
        f = stages[-1]['fused']
        print(f"{ds} held={D['classes'][H]} seed={seed} {method:11s} sigma={sigma} "
              f"FA={f['false_alert']:.4f} held_unk={f['held_unknown']:.3f} held_alert={f['held_alert']:.3f} "
              f"F1={f['macro_f1']:.3f} [{time.time() - t0:.0f}s]", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', nargs='+', default=['unsw', 'cic'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[11, 23, 37, 53, 71])
    ap.add_argument('--methods', nargs='+', default=METHODS)
    ap.add_argument('--held', nargs='*', default=None, help='withheld family names (default: all eligible)')
    ap.add_argument('--cache', default='cache'); ap.add_argument('--out', default='results_v2')
    ap.add_argument('--steps_scale', type=float, default=1.0)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--alpha', type=float, default=0.01, help='target benign false-alert rate')
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    P['alpha'] = a.alpha
    for ds in a.ds:
        D = load(ds, a.cache)
        fams = eligible(D)
        check_settings(a.out, ds, a.steps_scale)
        print(ds, 'eligible withheld families:', [D['classes'][c] for c in fams], flush=True)
        for seed in a.seeds:
            for H in fams:
                if a.held and D['classes'][H] not in a.held: continue
                run(D, ds, H, seed, a.methods, a.out, a.steps_scale)
