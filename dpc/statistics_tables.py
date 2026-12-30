"""Statistics of the paper from results/runs.csv alone.
The independent unit is the random seed (20 test seeds). The three weeks of a seed (start day 120, 190, 240) share random numbers, so they are
averaged first. Policies: average over three training seeds first. Differences are paired by seed.
 - 95% t-interval on the 20 seed means;  - sign-flip permutation test on the seed means (2^20 sign patterns, enumerated exactly);
 - Holm correction over all comparisons of one table;  - equivalence: two one-sided t-tests (TOST) against +-1% of the reference cost;
 - check: two-stage bootstrap over test seeds and training seeds."""
import numpy as np,pandas as pd,sys
from scipy.stats import t
D=pd.read_csv('results/runs.csv'); D=D[D.week_set.isin(['test','confirmation'])]; SEEDS=list(range(11,31)); FRESH=list(range(41,61)); DAYS=[120,190,240]
IX={k:g.set_index(['seed','start_day']) for k,g in D.groupby(['controller','manning_n0'])}
# predictive controllers with the best margin and observer gain on the tuning weeks (name@band@gain, margin = 0.12 - band)
TOU,ARX,FLAT,TOUR,ARXR='MPC_TOU@0.09@0.05','MPC_ARX@0.09@0.1','MPC2@0.12@0.1','MPC2_TOU_r@0.09@0.02','MPC2_ARX_rg@0.09@0.05'
WB,WBU='WB@6@0.05','WB_u@3@0.1'      # water balance, observer and proportional level correction, no network
P=lambda a:[a+str(s) for s in (0,1,2)]
C={'c':[('Policy, operator, $m=0$',P('op_c')),('Policy, linear, $m=6$ cm',P('arx06_c')),('Policy, linear, $m=0$',P('arx_c')),('Policy, integrator, $m=9$ cm',P('int03_c')),('Policy, integrator, $m=0$',P('int_c')),('MPC, integrator$^{\\dagger}$',[TOU]),('MPC, linear$^{\\dagger}$',[ARX]),('MPC, integrator, flat tariff',[FLAT]),('Water balance, no network',[WB])],
'u':[('Policy, operator, $m=0$',P('op_u')),('Policy, linear, $m=6$ cm',P('arx06_u')),('Policy, linear, $m=0$',P('arx_u')),('Policy, integrator, $m=3$ cm',P('int09_u')),('Policy, integrator, $m=0$',P('int_u')),('Rounded MPC, linear$^{\\dagger}$',[ARXR]),('Rounded MPC, integrator$^{\\dagger}$',[TOUR]),('Water balance, no network',[WBU])],
'n':[('Policy, operator, $m=0$',P('op_c')),('Same, nominal training',P('opN_c')),('Policy, linear, $m=6$ cm',P('arx06_c')),('Same, nominal training',P('arx06N_c')),('MPC, integrator$^{\\dagger}$',[TOU]),('MPC, linear$^{\\dagger}$',[ARX])]}
def arr(names,col,n0=.03,seeds=SEEDS):
    ix=pd.MultiIndex.from_product([seeds,DAYS]); return np.array([IX[(n,n0)][col].reindex(ix).to_numpy().reshape(len(seeds),3) for n in names])   # training seed x test seed x season
def perm(d):
    n=len(d); T=np.zeros(1)
    for x in d: T=np.concatenate([T+x,T-x])
    return float((np.abs(T)>=abs(d.sum())-1e-9).mean())
def holm(p):
    o=np.argsort(p); q=np.empty(len(p)); m=0
    for r,i in enumerate(o): m=max(m,min(1,(len(p)-r)*p[i])); q[i]=m
    return q
rng=np.random.default_rng(0)
def comp(names,ref,n0=.03,seeds=SEEDS,boot=4000):
    a,b=arr(names,'cost_J_1000_per_day',n0,seeds).mean(2),arr(ref,'cost_J_1000_per_day',n0,seeds).mean(2); d=a.mean(0)-b.mean(0); n=len(d); se=d.std(ddof=1)/n**.5; J=b.mean(); h=.01*J
    r=dict(J=a.mean(),d=d.mean(),ci=t.ppf(.975,n-1)*se,p=perm(d),worse=int((d>0).sum()),rel=100*d.mean()/J,tost=float(max(1-t.cdf((d.mean()+h)/se,n-1),t.cdf((d.mean()-h)/se,n-1))),n=n)
    B=[]
    for _ in range(boot):
        i=rng.integers(0,n,n); B.append(a[rng.integers(0,len(a),len(a))][:,i].mean()-b[rng.integers(0,len(b),len(b))][:,i].mean())
    r['blo'],r['bhi']=np.quantile(B,[.025,.975]); return r
def table(k,n0=.03,seeds=SEEDS,show=True):
    L=C[k]; ref=L[0][1]; R=[comp(n,ref,n0,seeds) for _,n in L[1:]]; q=holm(np.array([r['p'] for r in R]))
    for r,h in zip(R,q): r['holm']=h
    out=[]
    for (l,n),r in zip(L,[None]+R):
        m={c:arr(n,c,n0,seeds).mean() for c in ('cost_J_1000_per_day','energy_bill_kUSD_per_week','level_rms_cm','time_pool_outside_12cm_pct','unit_starts_per_day')}
        out.append((l,m,r))
        if show:
            s=f"{l:32s} J={m['cost_J_1000_per_day']:.2f} E={m['energy_bill_kUSD_per_week']/7:.2f} rms={m['level_rms_cm']:.2f} band={m['time_pool_outside_12cm_pct']:.1f} st={m['unit_starts_per_day']:.1f}"
            if r: s+=f" d={r['d']:+.2f}+-{r['ci']:.2f} ({r['rel']:+.1f}%) p={r['p']:.2g} holm={r['holm']:.2g} worse {r['worse']}/{r['n']} tost={r['tost']:.2g} boot[{r['blo']:+.2f},{r['bhi']:+.2f}]"
            print(s)
    return out
if __name__=='__main__':
    for k,n0 in (('c',.03),('u',.03),('n',.03),('c',.038),('u',.038)):
        print('---',{'c':'continuous flow','u':'whole units','n':'ablation: training without demand deviations'}[k],'n0 =',n0); L=C[k]
        if n0!=.03 and k=='c': C[k]=[x for x in L if not x[0].endswith('integrator, $m=0$')]
        table(k,n0); C[k]=L
    print('--- only the 14 seeds added after all controllers were fixed'); [table(k,.03,list(range(17,31))) for k in 'cu']
    print('--- confirmation run: fresh seeds 41-60, settings frozen beforehand (PROTOCOL.md)')
    for k,n0 in (('c',.03),('u',.03),('c',.038),('u',.038)): print('n0 =',n0); table(k,n0,FRESH)
    print('--- whole units on the finer grid (228 segments, 900 s), difference from the operator policy')
    F=pd.read_csv('results/convergence.csv'); F=F[(F.segments==228)&(F.dt_s==900)].set_index(['controller','seed','start_day']).cost_J_1000_per_day
    g=lambda ns:np.array([[[F[(n,s,d)] for d in DAYS] for s in SEEDS] for n in ns]).mean((0,2)); b=g(P('op_u'))
    for l,ns in (('Policy, linear, $m=6$ cm',P('arx06_u')),('Rounded MPC, linear',[ARXR])):
        d=g(ns)-b; se=d.std(ddof=1)/20**.5; h=.01*b.mean(); print(f"{l:32s} J={g(ns).mean():.2f} d={d.mean():+.2f}+-{t.ppf(.975,19)*se:.2f} p={perm(d):.2g} tost={max(1-t.cdf((d.mean()+h)/se,19),t.cdf((d.mean()-h)/se,19)):.2g}")
