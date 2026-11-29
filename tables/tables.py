import json, glob, os, numpy as np, pandas as pd
import os
R=os.environ.get('NS_ROOT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','rerun'))
NAME={'frozen':'Frozen','finetune':'Fine-tuning','replay':'Replay','derpp':'DER++','gram':'Gram','neuroshield':'Margin','ns2_oe':'NeuroShield w/o reconstruction','ns2_rec':'NeuroShield w/o pseudo-attacks','ns2':'NeuroShield'}
ORDER=list(NAME)
def load(root):
    rows=[]
    for f in glob.glob(f'{R}/{root}/*/*/*/*.json'):
        r=json.load(open(f)); S=r['stages']
        for rule in ('kernel','energy','alert','fused'):
            fin=S[-1][rule]; fc=[]
            for c in fin['recall']:
                h=[s[rule]['recall'][c] for s in S[:-1] if c in s[rule]['recall']]
                if h: fc.append(max(0.0,max(h)-fin['recall'][c]))
            d=dict(ds=r['ds'],held=r['held'],seed=r['seed'],method=r['method'],rule=rule,
                   held_alert=fin['held_alert'],held_unknown=fin['held_unknown'],fa=fin['false_alert'],rej=fin['benign_reject'],
                   seen=np.mean(list(fin['recall'].values())),f1=fin['macro_f1'],
                   forget=np.mean(fc) if (fc and r['method']!='frozen') else np.nan,
                   auroc=S[-1]['auroc']['kernel_vs_benign'],train_s=r['train_s'],
                   drift=np.mean([s['diag']['drift_median'] for s in S[1:] if s.get('diag')]) if r['method']!='frozen' else np.nan,
                   flips=np.mean([s['diag']['flips'] for s in S[1:] if s.get('diag')]) if r['method']!='frozen' else np.nan)
            for n,v in fin.get('extra',{}).items(): d['x_'+n]=v
            rows.append(d)
    return pd.DataFrame(rows)
def fam_mean(df, cols):
    f=df.groupby(['ds','rule','method','held'])[cols].mean()
    return f.groupby(['ds','rule','method']).mean(), f.groupby(['ds','rule','method']).std(), f
if __name__=='__main__':
    pd.set_option('display.width',250)
    v2=load('results_v2'); cols=['held_alert','held_unknown','fa','rej','seen','f1','forget','auroc','train_s','drift','flips']
    m,s,f=fam_mean(v2,cols)
    for ds in ('cic','unsw'):
        for rule in ('kernel','alert','fused','energy'):
            t=m.loc[ds,rule].reindex(ORDER).copy(); t[['held_alert','held_unknown','fa','rej','seen','f1','forget']]*=100
            print(f'\n== v2 {ds} {rule}\n',t.round(3).to_string())
    a6=load('results_a06'); xc=[c for c in a6.columns if c.startswith('x_')]
    m6,s6,_=fam_mean(a6,cols+xc)
    for ds in ('cic','cicp'):
        for rule in ('alert','kernel'):
            t=m6.loc[ds,rule].copy(); print(f'\n== a06 {ds} {rule}\n',(t[['held_alert','fa','seen','f1','forget']+xc]*100).round(2).to_string())
    # seed-level sd for extras
    print(a6[a6.rule=='alert'].groupby(['ds','method','seed'])[xc].mean().groupby(['ds','method']).agg(['mean','std']).mul(100).round(1).to_string())
    pp=load('results_ports'); mp,_,_=fam_mean(pp,cols)
    print((mp.loc['cicp','alert'][['held_alert','held_unknown','fa','seen','f1','forget']]*100).round(2).to_string())
