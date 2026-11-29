import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import tables as T
from build_assets import md
N=dict(T.NAME); N['ns2_gauss']='Gaussian-noise negatives'
cols=['held_alert','held_unknown','fa','rej','seen','f1','forget']
F={}
d1=T.load('results18'); d6=T.load('results18_a06'); c6=T.load('results_a06'); c6=c6[c6.ds=='cic']
X18=['x_Web-BruteForce','x_Web-XSS','x_Web-SQLi']
m1,_,_=T.fam_mean(d1,cols+X18); m6,_,f6=T.fam_mean(d6,cols+X18)
P=lambda m,rule,me,c: m.loc[('cic18',rule,me),c]*100
rows=[[N[me], f'{P(m1,"kernel",me,"fa"):.2f}', f'{P(m1,"alert",me,"fa"):.2f}', f'{P(m1,"alert",me,"f1"):.1f}', f'{P(m1,"alert",me,"seen"):.1f}', f'{P(m1,"alert",me,"forget"):.1f}', f'{P(m1,"alert",me,"held_alert"):.1f}'] for me in ('replay','derpp','gram','neuroshield','ns2')]
F['t11']=md(['Method','False alerts, novelty-only (%)','False alerts, alert-aligned (%)','Macro-F1','Seen-attack recall','Forgetting','Withheld alerted (%)'],rows)
def sd(d,me,c): return (d[(d.rule=='alert')&(d.method==me)].groupby('seed')[c].mean().std()*100)
rows=[['CLEAR (reported)','--','--','--','0.89','0.05','0.23']]
for me in ('replay','derpp','ns2'):
    rows.append([N[me]]+[f'{P(m6,"alert",me,c):.1f} ± {sd(d6,me,c):.1f}' for c in X18]+[f'{m6.loc[("cic18","alert",me),"f1"]:.3f}', f'{m6.loc[("cic18","alert",me),"fa"]:.3f}', f'{m6.loc[("cic18","alert",me),"forget"]:.3f}'])
F['t12']=md(['Method','Brute Force-Web detected (%)','Brute Force-XSS detected (%)','SQL Injection detected (%)','F1','False-positive rate','Forgetting'],rows)
fa=f6.reset_index(); fa=fa[fa.rule=='alert']
rows=[[h]+[f'{fa[(fa.held==h)&(fa.method==me)].held_alert.iloc[0]*100:.1f}' for me in ('replay','derpp','ns2')] for h in sorted(fa.held.unique())]
rows.append(['Mean']+[f'{P(m6,"alert",me,"held_alert"):.1f}' for me in ('replay','derpp','ns2')])
F['t12b']=md(['Withheld family','Replay','DER++','NeuroShield'],rows)
mc,_,_=T.fam_mean(c6,cols+['x_Heartbleed','x_Infiltration'])
rows=[]
for me,lab in (('replay','None (replay)'),('ns2_gauss','Gaussian-noise perturbation'),('ns2','Marginal shuffle (NeuroShield)')):
    rows.append([lab]+[f'{mc.loc[("cic","alert",me),c]*100:.1f}' for c in ('x_Heartbleed','x_Infiltration')]+[f'{P(m6,"alert",me,c):.1f}' for c in X18]+[f'{mc.loc[("cic","alert",me),"f1"]*100:.1f}', f'{P(m6,"alert",me,"f1"):.1f}'])
F['t13']=md(['Pseudo-attack generator','Heartbleed','Infiltration','Brute Force-Web','Brute Force-XSS','SQL Injection','Macro-F1, CIC-IDS2017','Macro-F1, CIC-IDS2018'],rows)
json.dump(F,open('tables18.json','w'),indent=1)
C={'replay':'#0072B2','derpp':'#E69F00','ns2':'#D55E00'}
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(5.6,2.9)); x=np.arange(3); w=0.26
for k,me in enumerate(('replay','derpp','ns2')):
    v=[P(m6,'alert',me,c) for c in X18]; e=[sd(d6,me,c) for c in X18]
    ax.bar(x+(k-1)*w,v,w,color=C[me],label=N[me],yerr=e,capsize=2)
    for xi,vi,ei in zip(x+(k-1)*w,v,e): ax.text(xi,vi+ei+1.5,f'{vi:.0f}',ha='center',fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(['Brute Force-Web','Brute Force-XSS','SQL Injection']); ax.set_ylabel('Never-seen flows detected (%)'); ax.set_ylim(0,82)
ax.legend(frameon=False,fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(0.5,-0.12)); plt.tight_layout(); plt.savefig('fig5.png',dpi=300,bbox_inches='tight')
for k,v in F.items(): print(k); print(v)
