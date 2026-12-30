"""Collect all closed-loop runs (res/*.json, conv/*.json) into results/runs.csv and results/convergence.csv."""
import json,glob,os,csv,re
os.makedirs('results',exist_ok=True)
F=[('n','controller'),('model','training_or_planning_model'),('margin_cm','margin_cm'),('L','observer_gain'),('tseed','training_seed'),('pump','pump'),('set','week_set'),('seed','seed'),('doy','start_day'),('n0','manning_n0'),
('J','cost_J_1000_per_day'),('Jlev','level_penalty'),('Jtail','tail_penalty'),('Jmove','move_and_start_penalty'),('cost','energy_bill_kUSD_per_week'),('MWh','energy_MWh_per_week'),('short','shortage_pct'),('spill','spill_pct'),('rmse','level_rms_cm'),('band','time_pool_outside_12cm_pct'),('safe','time_any_pool_outside_15cm_pct'),('mx','max_level_deviation_cm'),('starts','unit_starts_per_day'),('dQ','mean_abs_pump_change_m3s')]
MOD={'op':'operator','opS1':'operator, network seed 1','opS2':'operator, network seed 2','op300':'operator, 300 samples','op1500':'operator, 1500 samples','opN':'operator, no plan deviations in training','arx':'linear','arxN':'linear, no plan deviations in training','int':'integrator'}
def meta(n):
    if n.startswith('WB'):                # WB[_u]@time constant@gain: water balance without a network
        q=n.split('@'); return dict(model='none (water balance)',margin_cm=0,L=float(q[2]),tseed='',pump='units' if '_u' in q[0] else 'continuous')
    if '@' in n:
        q=n.split('@'); return dict(model='linear' if 'ARX' in q[0] else 'operator' if 'OP' in q[0] else 'integrator',margin_cm=round(12-100*float(q[1])),L=float(q[2]) if len(q)>2 else .25,tseed='',pump='integer-aware' if 'int' in q[0] else 'rounded' if '_r' in q[0] else 'continuous')
    m=re.match(r'(opS1|opS2|opN|op300|op1500|op|arx|int)(03|06|09)?(N?)_([cu])(\d)$',n)
    if m: return dict(model=MOD[m[1]+m[3]],margin_cm=12-int(m[2] or 12),L=.25,tseed=int(m[5]),pump='units' if m[4]=='u' else 'continuous')
    return dict(model='integrator' if 'MPC' in n else 'none',margin_cm=0,L=.25,tseed='',pump='rounded' if n.endswith('_r') else 'integer-aware' if n.endswith('int') else 'continuous')
def put(files,out,extra=()):
    R=[]
    for f in files:
        d=json.load(open(f)); d.update(meta(d['n'])); s=d['seed']; d['set']='tuning' if s in (31,32) else 'test' if 11<=s<=30 else 'confirmation' if 41<=s<=60 else 'other'
        if d['set']=='other': continue
        if extra: d['segments'],d['dt_s']=map(int,os.path.basename(f)[:-5].split('_')[-2:])
        R.append(d)
    H=F+[(e,e) for e in extra]; R.sort(key=lambda d:(d['n'],d['n0'],d['seed'],d['doy'])+tuple(d[e] for e in extra))
    with open(out,'w',newline='') as g:
        w=csv.writer(g); w.writerow([b for _,b in H]); w.writerows([[round(d[a],6) if isinstance(d[a],float) else d[a] for a,_ in H] for d in R])
    print(out,len(R))
if __name__=='__main__':
    put(glob.glob('res/*.json'),'results/runs.csv')
    if os.path.isdir('conv'): put(glob.glob('conv/*.json'),'results/convergence.csv',('segments','dt_s'))
