"""Figures of the paper from results/replay.json, results/runs.csv and results/week.npz -> results/figures/."""
import json,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42,'axes.titlelocation':'left'})
O='results/figures/'; C={'int':'#8C6BB1','arx':'#D95F02','op':'#1B6CA8'}; M={'int':'^','arx':'s','op':'o'}; LS={'int':':','arx':'--','op':'-'}; NM={'int':'Integrator','arx':'Linear, identified','op':'Neural operator'}
R={r['n']:r for r in json.load(open('results/replay.json'))}
f,a=plt.subplots(figsize=(3.7,2.6),layout='constrained')
for k in C: a.plot(range(1,25),R[k+'_c0']['hr'],LS[k],color=C[k],marker=M[k],ms=3,markevery=3,label=NM[k])
a.axhline(12,color='#6B6B6B',lw=.9,ls=(0,(1,2))); a.text(.5,12.5,'band half-width',color='#6B6B6B'); a.set(xlabel='Hours ahead',ylabel='RMS level error, cm',xticks=[0,6,12,18,24],xlim=(0,25),ylim=(0,24)); a.legend(loc='upper left'); f.savefig(O+'fig1.pdf'); plt.close(f)
D=pd.read_csv('results/runs.csv'); D=D[(D.week_set=='tuning')&(D.manning_n0==.03)].groupby('controller').cost_J_1000_per_day.mean(); mg=[0,3,6,9]
f,ax=plt.subplots(1,2,figsize=(6,2.6),layout='constrained')
for a,u,t in zip(ax,'cu',('a  Continuous pump flow','b  Whole pump units')):
    for i,k in enumerate(C):
        n=[f'{k}{s}_{u}' for s in ('','09','06','03')]; x=np.array(mg)+(i-1)*.12
        for xx,m in zip(x,n):
            v=[D[m+s] for s in '012' if m+s in D]
            if len(v)==3: a.plot([xx,xx],[min(v),max(v)],color=C[k],lw=1.1,marker='_',ms=5)
        a.plot(x,[D[m+'0'] for m in n],LS[k],color=C[k],marker=M[k],ms=4.5,label=NM[k])
    a.set(xlabel='Margin $m$, cm',xticks=mg,title=t)
ax[0].set_ylabel('Cost $J$, thousand per day'); ax[0].set_ylim(37,43.6); ax[1].set_ylim(41,48); f.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',ncols=3); f.savefig(O+'fig2.pdf'); plt.close(f)
W=np.load('results/week.npz'); T=(np.arange(168)+6)/24; f,ax=plt.subplots(2,1,figsize=(6,3.9),sharex=True,layout='constrained')
for n,l,c,s in (('arx_c0','Policy, linear, no margin','#D95F02','--'),('MPC_TOU@0.09@0.05','MPC, integrator','#6B6B6B','-'),('op_c0','Policy, operator','#1B6CA8','-')):
    ax[0].plot(T+1/24,100*W[n+'|e'][:168,0],s,color=c,lw=1.3,label=l); ax[1].step(T,W[n+'|Q'][:168],s,color=c,lw=1.2,where='post')
ax[0].axhspan(-12,12,color='#6B6B6B',alpha=.13,lw=0); [ax[1].axvspan(d+.75,min(d+22/24,7.3),color='#6B6B6B',alpha=.18,lw=0) for d in range(7)]
[a.set_title(x,fontweight='bold') for a,x in zip(ax,'ab')]; ax[0].set_ylabel('Level deviation, cm'); ax[1].set(ylabel='Pump flow, m$^3$/s',xlabel='Day',xlim=(.2,7.3)); f.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',ncols=3); f.savefig(O+'fig3.pdf'); print('figures written')
