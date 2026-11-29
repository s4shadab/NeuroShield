import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import tables as T
v2=T.load('results_v2'); a6=T.load('results_a06'); pp=T.load('results_ports')
N=T.NAME; F={}
def md(header, rows):
    out='| '+' | '.join(header)+' |\n|'+'|'.join([':--']+['--:']*(len(header)-1))+'|\n'
    return out+''.join('| '+' | '.join(r)+' |\n' for r in rows)
f2=lambda x: f'{x:.2f}'; f1=lambda x: f'{x:.1f}'
cols=['held_alert','held_unknown','fa','rej','seen','f1','forget','drift','flips','train_s']
m,s,fam=T.fam_mean(v2,cols)
P=lambda ds,rule,meth,c: m.loc[(ds,rule,meth),c]*100
# ---- Table 4: false alerts and accuracy at 1% target
for ds,key in (('cic','t4_cic'),('unsw','t4_unsw')):
    rows=[]
    for me in ['frozen','finetune','replay','derpp','gram','neuroshield','ns2']:
        rows.append([N[me], f2(P(ds,'kernel',me,'fa')), f2(P(ds,'alert',me,'fa')), f1(P(ds,'alert',me,'f1')), f1(P(ds,'alert',me,'seen')),
                     '--' if me=='frozen' else f1(P(ds,'alert',me,'forget')), f1(P(ds,'kernel',me,'f1'))])
    F[key]=md(['Method','False alerts, novelty-only (%)','False alerts, alert-aligned (%)','Macro-F1, alert-aligned','Seen-attack recall, alert-aligned','Forgetting, alert-aligned','Macro-F1, novelty-only'],rows)
# ---- Table 5: per-family withheld detection (alert rule, 1%)
fa=fam.reset_index(); fa=fa[fa.rule=='alert']
rows=[]
for ds,lab in (('cic','CIC-IDS2017'),('unsw','UNSW-NB15')):
    for h in sorted(fa[fa.ds==ds].held.unique()):
        g=lambda me: fa[(fa.ds==ds)&(fa.held==h)&(fa.method==me)].held_alert.iloc[0]*100
        rows.append([lab,h]+[f1(g(me)) for me in ('replay','derpp','gram','ns2')])
    rows.append([lab,'Mean']+[f1(P(ds,'alert',me,'held_alert')) for me in ('replay','derpp','gram','ns2')])
F['t5']=md(['Dataset','Withheld family','Replay','DER++','Gram','NeuroShield'],rows)
# ---- Table 3: CLEAR comparison at 6%
m6,s6,_=T.fam_mean(a6,['fa','f1','forget','seen','held_alert','x_Heartbleed','x_Infiltration'])
sd=a6[a6.rule=='alert'].groupby(['ds','method','seed'])[['x_Heartbleed','x_Infiltration']].mean().groupby(['ds','method']).std()*100
def row6(ds,me,label):
    g=lambda c: m6.loc[(ds,'alert',me),c]
    return [label, f"{g('x_Heartbleed')*100:.1f} ± {sd.loc[(ds,me),'x_Heartbleed']:.1f}", f"{g('x_Infiltration')*100:.1f} ± {sd.loc[(ds,me),'x_Infiltration']:.1f}",
            f"{g('f1'):.3f}", f"{g('fa'):.3f}", f"{g('forget'):.3f}"]
rows=[['CLEAR (reported; ports included)','84.2','87.3','0.91','0.06','0.22']]
rows+= [row6('cic',me,N[me]+', ports excluded') for me in ('replay','derpp','ns2')]
rows+= [row6('cicp',me,N[me]+', ports included') for me in ('replay','derpp','ns2')]
F['t3']=md(['Method','Heartbleed detected (%)','Infiltration detected (%)','F1','False-positive rate','Forgetting'],rows)
# ---- Table 6: ablation (alert rule 1%) + decision rules for NeuroShield
rows=[]
for me in ['replay','ns2_rec','ns2_oe','ns2']:
    lab={'replay':'Replay (no pseudo-attacks, no reconstruction)','ns2_rec':'+ reconstruction','ns2_oe':'+ pseudo-attacks','ns2':'+ both (NeuroShield)'}[me]
    rows.append([lab]+[f1(P(ds,'alert',me,c)) for ds in ('cic','unsw') for c in ('held_alert','held_unknown','f1')])
F['t6a']=md(['Training objective','CIC: withheld alerted','CIC: withheld unknown','CIC: macro-F1','UNSW: withheld alerted','UNSW: withheld unknown','UNSW: macro-F1'],rows)
rows=[]
for rule,lab in (('kernel','Novelty-only, kernel score'),('energy','Novelty-only, energy score'),('alert','Alert-aligned (NeuroShield)'),('fused','Rank-fused benign-anchored')):
    rows.append([lab]+[f2(P(ds,rule,'ns2','fa')) if c=='fa' else f1(P(ds,rule,'ns2',c)) for ds in ('cic','unsw') for c in ('fa','held_alert','f1')])
F['t6b']=md(['Decision rule','CIC: false alerts','CIC: withheld alerted','CIC: macro-F1','UNSW: false alerts','UNSW: withheld alerted','UNSW: macro-F1'],rows)
# ---- Table 7: ports at 1%
mp,_,_=T.fam_mean(pp,cols)
rows=[[N[me]]+[f2(mp.loc[('cicp','alert',me),c]*100) if c=='fa' else f1(mp.loc[('cicp','alert',me),c]*100) for c in ('fa','f1','seen','forget','held_alert')] for me in ('replay','derpp','ns2')]
F['t7']=md(['Method','False alerts (%)','Macro-F1','Seen-attack recall','Forgetting','Withheld alerted (%)'],rows)
# ---- Table 8: drift and cost
rows=[[N[me]]+[f"{m.loc[(ds,'alert',me),c]:.3f}" for ds in ('cic','unsw') for c in ('drift','flips')]+[f1(m.loc[('cic','alert',me),'train_s'])] for me in ('replay','derpp','gram','neuroshield','ns2')]
F['t8']=md(['Method','CIC: median score drift','CIC: decision flips','UNSW: median score drift','UNSW: decision flips','Update time per run (s)'],rows)
json.dump(F,open('tables.json','w'),indent=1)
# ---------------- figures
C={'replay':'#0072B2','derpp':'#E69F00','gram':'#009E73','ns2':'#D55E00','clear':'#999999'}
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
# Fig 2 false alerts
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
for i,(ds,lab) in enumerate((('cic','CIC-IDS2017'),('unsw','UNSW-NB15'))):
    ms=['replay','derpp','gram','ns2']; x=np.arange(4)
    a=[P(ds,'kernel',me,'fa') for me in ms]; b=[P(ds,'alert',me,'fa') for me in ms]
    ax[i].bar(x-0.19,a,0.36,color='#B0B0B0',label='Novelty-only threshold'); ax[i].bar(x+0.19,b,0.36,color='#D55E00',label='Alert-aligned calibration')
    for xi,v in zip(x-0.19,a): ax[i].text(xi,v,f'{v:.1f}',ha='center',va='bottom',fontsize=8)
    for xi,v in zip(x+0.19,b): ax[i].text(xi,v,f'{v:.1f}',ha='center',va='bottom',fontsize=8)
    ax[i].axhline(1,color='k',lw=0.8,ls='--',label='1% target'); ax[i].set_xticks(x); ax[i].set_xticklabels(['Replay','DER++','Gram','Neuro-\nShield'],fontsize=8); ax[i].set_title(lab,fontsize=9.5)
    ax[i].set_ylabel('Benign false alerts (%)')
ax[0].legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(1.1,-0.2),ncol=3)
plt.tight_layout(); plt.savefig('fig2.png',dpi=300,bbox_inches='tight'); plt.close()
# Fig 3 Heartbleed / Infiltration
fig,ax=plt.subplots(figsize=(5.6,2.9)); x=np.arange(2); w=0.19
vals={'clear':[84.2,87.3]}
for me in ('replay','derpp','ns2'):
    vals[me]=[m6.loc[('cic','alert',me),'x_Heartbleed']*100, m6.loc[('cic','alert',me),'x_Infiltration']*100]
for k,(me,lab) in enumerate((('replay','Replay'),('derpp','DER++'),('ns2','NeuroShield'),('clear','CLEAR (reported)'))):
    err=None if me=='clear' else [sd.loc[('cic',me),'x_Heartbleed'],sd.loc[('cic',me),'x_Infiltration']]
    ax.bar(x+(k-1.5)*w,vals[me],w,color=C[me],label=lab,yerr=err,capsize=2,hatch='//' if me=='clear' else None,edgecolor='white' if me!='clear' else '#555555',linewidth=0.5)
    for xi,v in zip(x+(k-1.5)*w,vals[me]): ax.text(xi,v+ (6 if me!='clear' else 1.5),f'{v:.0f}',ha='center',fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(['Heartbleed','Infiltration']); ax.set_ylabel('Never-seen flows detected (%)'); ax.set_ylim(0,118)
ax.legend(frameon=False,fontsize=8,ncol=4,loc='upper center',bbox_to_anchor=(0.5,-0.12)); plt.tight_layout(); plt.savefig('fig3.png',dpi=300,bbox_inches='tight'); plt.close()
# Fig 4 per-family
fig,ax=plt.subplots(figsize=(7.2,2.9)); labs=[]; pos=0; xt=[]
for ds,tag in (('cic','CIC'),('unsw','UNSW')):
    for h in sorted(fa[fa.ds==ds].held.unique()):
        for k,me in enumerate(('replay','derpp','ns2')):
            v=fa[(fa.ds==ds)&(fa.held==h)&(fa.method==me)].held_alert.iloc[0]*100
            ax.bar(pos+(k-1)*0.27,v,0.27,color=C[me],label=N[me] if pos==0 else None)
        xt.append(pos); labs.append(h); pos+=1
    pos+=0.6
ax.set_xticks(xt); ax.set_xticklabels(labs,rotation=35,ha='right'); ax.set_ylabel('Withheld flows alerted (%)')
ax.set_ylim(0,68); ax.text(2.5,63,'CIC-IDS2017',ha='center',fontsize=9); ax.text(9.1,63,'UNSW-NB15',ha='center',fontsize=9)
ax.legend(frameon=False,fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(0.5,1.18)); plt.tight_layout(); plt.savefig('fig4.png',dpi=300,bbox_inches='tight'); plt.close()
# Fig 1 framework
fig,ax=plt.subplots(figsize=(7.2,2.7)); ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,4)
def box(x,y,w,h,t,fc='#EAF2F8'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.03,rounding_size=0.08',fc=fc,ec='#34495E',lw=0.9)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8.5)
def arr(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=0.9,color='#34495E'))
box(0.1,2.55,1.5,0.9,'Flow\nfeatures'); box(2.0,2.55,1.6,0.9,'Deep\nencoder'); box(4.1,3.1,1.9,0.7,'Class head'); box(4.1,2.2,1.9,0.7,'Deep kernel score')
box(6.5,2.55,1.7,0.9,'Alert-aligned\ncalibration',fc='#FDEBD0'); box(8.6,2.55,1.3,0.9,'Benign /\nknown /\nunknown',fc='#E8F8F5')
box(0.1,0.35,1.9,0.9,'Pseudo-attack\ngenerator',fc='#F4ECF7'); box(2.5,0.35,1.7,0.9,'Replay\nbuffer',fc='#F4ECF7'); box(4.7,0.35,1.7,0.9,'Reconstruction\ndecoder',fc='#F4ECF7'); box(6.9,0.35,2.0,0.9,'Benign calibration\npanel per stage',fc='#FDEBD0')
arr(1.6,3.0,2.0,3.0); arr(3.6,3.1,4.1,3.4); arr(3.6,2.9,4.1,2.6); arr(6.0,3.4,6.5,3.1); arr(6.0,2.6,6.5,2.9); arr(8.2,3.0,8.6,3.0)
arr(1.05,1.25,2.5,2.55); arr(3.35,1.25,2.9,2.55); arr(5.55,1.25,3.2,2.55); arr(7.9,1.25,7.4,2.55)
ax.text(0.1,1.5,'Continual update',fontsize=8.5,style='italic'); ax.text(0.1,3.65,'Inference',fontsize=8.5,style='italic')
plt.savefig('fig1.png',dpi=300,bbox_inches='tight'); plt.close()
print('ok'); print(F['t3']); print(F['t5'])
