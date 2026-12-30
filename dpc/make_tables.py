"""LaTeX tables of the paper from results/runs.csv and results/convergence.csv.  python3 dpc/make_tables.py [output folder]"""
import sys,os,numpy as np,pandas as pd
import statistics_tables as S
O=sys.argv[1] if len(sys.argv)>1 else 'results/tables'; os.makedirs(O,exist_ok=True)
Jc,Ec,Rc,Bc,Sc='cost_J_1000_per_day','energy_bill_kUSD_per_week','level_rms_cm','time_pool_outside_12cm_pct','unit_starts_per_day'
def pv(p): return '$<0.001$' if p<.001 else f'{p:.2g}' if p<.1 else f'{p:.2f}'
def eq(r): return 'different' if r['holm']<.05 and r['tost']>=.05 else 'equivalent' if r['tost']<.05 and r['holm']>=.05 else 'below 1\\%' if r['tost']<.05 else 'undecided'
def main_table(k,n0,cap,lab,last):
    rows=[]
    for l,m,r in S.table(k,n0,show=False):
        a='--&--&--&--' if r is None else f"${r['d']:+.2f}\\pm{r['ci']:.2f}$&{pv(r['holm'])}&{r['worse']}/{r['n']}&{eq(r)}"
        rows.append(f"{l}&{m[Jc]:.2f}&{m[Jc]-m[Ec]/7:.2f}&{m[Rc]:.1f}&{m[Bc]:.1f}&{m[Sc]:.1f}&{a}\\\\")
    return ("\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{1.5pt}\n\\caption{"+cap+"}\\label{"+lab+"}\n\\begin{tabular}{lccccccccc}\\toprule\n&&&RMS&Out of&"+last[0]+"&Difference&&Seeds&\\\\\nController&$J$&Penalty&cm&band, \\%&"+last[1]+"&from row 1&$p$&worse&Verdict\\\\\\midrule\n"+"\n".join(rows)+"\\bottomrule\\end{tabular}\\end{table}\n")
N=" Means over 60 test weeks (20 seeds) and, for policies, three training seeds. $J$ and penalty in thousands per day. Difference: mean over the 20 seeds with 95\\% interval; $p$: exact sign-flip test, Holm-corrected; verdict: Section~\\ref{sec:design}."
def rough():
    R={}
    for k in 'cu':
        L=S.C[k]; S.C[k]=[x for x in L if not (k=='c' and x[0].endswith('integrator, $m=0$'))]; R[k]=S.table(k,.038,show=False); S.C[k]=L
    med=lambda n:np.median(S.arr(n,Jc,.038).mean((0,2)))
    out=[]
    for k,t in (('c','Continuous pump flow'),('u','Whole pump units')):
        out.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{t}}}}}\\\\"); nm=dict(S.C[k])
        for l,m,r in R[k]:
            a='--&--&--&--' if r is None else f"${r['d']:+.1f}\\pm{r['ci']:.1f}$&{pv(r['holm'])}&{r['worse']}/{r['n']}&{eq(r)}"
            out.append(f"{l}&{m[Jc]:.1f}&{med(nm[l]):.1f}&{m[Bc]:.0f}&{a}\\\\")
    return "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{2pt}\n\\caption{Rougher canal ($n_0=0.038$), same weeks and statistics as in Tables~\\ref{tab:cont} and~\\ref{tab:int}. Mean and median over the 20 seeds. $^{\\dagger}$~Margin 3~cm.}\\label{tab:rough}\n\\begin{tabular}{lccccccc}\\toprule\n&\\multicolumn{2}{c}{$J$}&Out of&Difference&&Seeds&\\\\\nController&mean&median&band, \\%&from row 1&$p$&worse&Verdict\\\\\\midrule\n"+"\n".join(out)+"\\bottomrule\\end{tabular}\\end{table}\n"
def nominal():
    r=[]
    for l,ref,new in (('Operator, $m=0$',S.P('op_c'),S.P('opN_c')),('Linear, $m=6$ cm',S.P('arx06_c'),S.P('arx06N_c'))):
        c=S.comp(new,ref); r.append((l,S.arr(ref,Jc).mean(),S.arr(new,Jc).mean(),c,S.comp([S.TOU],new)))
    q=S.holm(np.array([a[3]['p'] for a in r]+[a[4]['p'] for a in r]))
    rows=[f"{l}&{a:.2f}&{b:.2f}&${c['d']:+.2f}\\pm{c['ci']:.2f}$&{pv(q[i])}&${e['d']:+.2f}\\pm{e['ci']:.2f}$&{pv(q[i+2])}\\\\" for i,(l,a,b,c,e) in enumerate(r)]
    print('\n'.join(rows))
    return "\\begin{table}[t]\\centering\\footnotesize\n\\caption{Policies trained with and without random deviations of the demand from the plan (continuous pump flow, 20 seeds). MPC: integrator model, $J="+f"{S.arr([S.TOU],Jc).mean():.2f}"+"$.}\\label{tab:nom}\n\\begin{tabular}{lcccccc}\\toprule\n&\\multicolumn{2}{c}{$J$, training}&\\multicolumn{2}{c}{Nominal minus random}&\\multicolumn{2}{c}{MPC minus nominal policy}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nPolicy&random&nominal&difference&$p$&difference&$p$\\\\\\midrule\n"+"\n".join(rows)+"\\bottomrule\\end{tabular}\\end{table}\n"
def conv():
    D=pd.read_csv('results/convergence.csv'); G=[(57,1800),(114,1800),(228,1800),(456,1800),(114,900),(228,900),(456,450)]
    L=[('op_c0','Policy, operator'),('arx06_c0','Policy, linear, $m=6$ cm'),('arx_c0','Policy, linear, $m=0$'),(S.TOU,'MPC, integrator'),(S.ARX,'MPC, linear'),('op_u0','Policy, operator, units'),('arx06_u0','Policy, linear, $m=6$ cm, units'),(S.ARXR,'Rounded MPC, linear, units')]
    D=D[D.seed.isin([11,12])]; P=D.pivot_table(index='controller',columns=['segments','dt_s'],values=Jc); rows=[l+'&'+'&'.join(f"{P.loc[n,g]:.2f}" for g in G)+'\\\\' for n,l in L]; print('\n'.join(rows))
    return "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n\\caption{Cost $J$ on other grids and time steps (six test weeks, training seed 0). Bold: discretisation used in this paper.}\\label{tab:conv}\n\\begin{tabular}{lccccccc}\\toprule\nSegments&57&\\textbf{114}&228&456&114&228&456\\\\\nTime step, s&1800&\\textbf{1800}&1800&1800&900&900&450\\\\\\midrule\n"+"\n".join(rows)+"\\bottomrule\\end{tabular}\\end{table}\n"
def margin():
    rows=[]
    for m,t in ((0,'arx_'),(3,'arx09_'),(6,'arx06_'),(9,'arx03_')):
        c=[]
        for k in 'cu':
            a=S.arr(S.P(t+k),Jc); r=None if m==6 else S.comp(S.P(t+k),S.P('arx06_'+k))
            c.append(f"{a.mean():.2f}&{S.arr(S.P(t+k),Bc).mean():.1f}&"+('--' if r is None else f"${r['d']+0:+.2f}\\pm{r['ci']:.2f}$".replace('$-0.00','$0.00')))
            if r: print(m,k,{x:round(float(y),4) for x,y in r.items()})
        rows.append(f"{m}&"+'&'.join(c)+'\\\\')
    return "\\begin{table}[t]\\centering\\footnotesize\n\\caption{Policy trained through the linear model with other margins: 60 test weeks, three training seeds. Difference from $m=6$~cm with 95\\% interval over the 20 seeds. The test weeks were not used to choose the margin.}\\label{tab:margin}\n\\begin{tabular}{ccccccc}\\toprule\n&\\multicolumn{3}{c}{Continuous pump flow}&\\multicolumn{3}{c}{Whole pump units}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n$m$, cm&$J$&out of band, \\%&difference&$J$&out of band, \\%&difference\\\\\\midrule\n"+"\n".join(rows)+"\\bottomrule\\end{tabular}\\end{table}\n"
def confirm():
    out=[]
    for k,t in (('c','Continuous pump flow'),('u','Whole pump units')):
        out.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{t}}}}}\\\\"); A=S.table(k,.03,show=False); B=S.table(k,.03,S.FRESH,show=False)
        for (l,m,_),(_,m2,r) in zip(A,B):
            a='--&--&--&--' if r is None else f"${r['d']:+.2f}\\pm{r['ci']:.2f}$&{pv(r['holm'])}&{r['worse']}/{r['n']}&{eq(r)}"
            out.append(f"{l}&{m[Jc]:.2f}&{m2[Jc]:.2f}&{m2[Bc]:.1f}&{a}\\\\")
    return "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{2pt}\n\\caption{Confirmation run: 60 weeks from 20 fresh seeds, all settings and the analysis fixed beforehand. The first cost column repeats the test weeks of Tables~\\ref{tab:cont} and~\\ref{tab:int}; all other columns refer to the fresh weeks. $^{\\dagger}$~Margin 3~cm.}\\label{tab:confirm}\n\\begin{tabular}{lccccccc}\\toprule\n&\\multicolumn{2}{c}{$J$}&Out of&Difference&&Seeds&\\\\\nController&test&fresh&band, \\%&from row 1&$p$&worse&Verdict\\\\\\midrule\n"+"\n".join(out)+"\\bottomrule\\end{tabular}\\end{table}\n"
def severity():
    Mc,Ac='max_level_deviation_cm','time_any_pool_outside_15cm_pct'
    L=[('Policy, operator, $m=0$',S.P('op_c'),S.P('op_u')),('Policy, linear, $m=6$ cm',S.P('arx06_c'),S.P('arx06_u')),('MPC, integrator$^{\\dagger}$',[S.TOU],[S.TOUR]),('MPC, linear$^{\\dagger}$',[S.ARX],[S.ARXR]),('Water balance, no network',[S.WB],[S.WBU])]
    f=lambda n:f"{S.arr(n,Mc).mean():.1f}&{S.arr(n,Mc).max():.1f}&{S.arr(n,Ac).mean():.2f}"
    rows=[f"{l}&{f(a)}&{f(b)}\\\\" for l,a,b in L]
    return "\\begin{table}[t]\\centering\\footnotesize\n\\caption{Size of the level deviations in the 60 test weeks: largest deviation of a week (mean over the weeks and worst week) and share of hours with at least one pool more than 15~cm from the target. $^{\\dagger}$~Margin 3~cm.}\\label{tab:sev}\n\\begin{tabular}{lcccccc}\\toprule\n&\\multicolumn{3}{c}{Continuous pump flow}&\\multicolumn{3}{c}{Whole pump units}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nController&mean, cm&worst, cm&hours, \\%&mean, cm&worst, cm&hours, \\%\\\\\\midrule\n"+"\n".join(rows)+"\\bottomrule\\end{tabular}\\end{table}\n"
def cl():
    import json
    N={'op_c0':'Operator','arx_c0':'Linear','arx06_c0':'Linear','arx03_c0':'Linear','int_c0':'Integrator','int03_c0':'Integrator','op_u0':'Operator, units','arx06_u0':'Linear, units'}; R={r['policy']:r for r in json.load(open('results/closed_loop_error.json'))}
    rows=[f"{l}&{R[n]['margin_cm']}&{R[n]['rms_h6']:.1f}&{R[n]['rms_h24']:.1f}&{R[n]['max_median']:.1f}&{R[n]['max_q95']:.1f}&{R[n]['max_max']:.1f}&"+(f"{100*R[n]['share_within_margin']:.0f} ({100*R[n]['share_low95']:.0f})" if R[n]['margin_cm'] else '--')+'\\\\' for n,l in N.items()]
    return "\\begin{table}[t]\\centering\\small\n\\caption{Closed-loop level error: the same policy on its training model and on the plant (300 initial states, 24~h, training seed 0). Largest error: maximum over four pools and 24~h of one trajectory. Last column: share of trajectories with a largest error not above the margin, in brackets the one-sided 95\\% lower limit.}\\label{tab:cl}\n\\begin{tabular}{lccccccc}\\toprule\n&&\\multicolumn{2}{c}{RMS error, cm}&\\multicolumn{3}{c}{Largest error, cm}&Within\\\\\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\nTraining model&$m$, cm&at 6 h&at 24 h&median&95\\% quantile&maximum&margin, \\%\\\\\\midrule\n"+"\n".join(rows)+"\\bottomrule\\end{tabular}\\end{table}\n"
J=[('tabconf',confirm),('tabsev',severity),('tabcl',cl),('tabm',margin),('tabc',lambda:main_table('c',.03,"Continuous pump flow."+N+" Increases of the pump flow are counted in units of 15~m$^3$/s. $^{\\dagger}$~Margin 3~cm.",'tab:cont',('Moves','per day'))),('tabu',lambda:main_table('u',.03,"Whole pump units."+N+" $^{\\dagger}$~Margin 3~cm.",'tab:int',('Starts','per day'))),('tabr',rough),('tabn',nominal),('tabconv',conv)]
for n,f in J: open(f'{O}/{n}.tex','w').write(f()); print('written',n)
