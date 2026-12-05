"""Analyze linear/nonlinear RBST benchmark CSVs without selecting on test outcomes."""
import argparse
from pathlib import Path
import itertools
import json
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = {'steady_state_error':'Steady-state normalized chordal distance',
           'restricted_recovery':'Restricted recovery (samples)',
           'mean_post_error':'Mean tracking error',
           'converged':'Recovery success rate',
           'q95_tracking_error':'95th percentile tracking error',
           'failed':'Numerical failure rate'}
POLICIES = {'min_steady':'steady_state_error','min_post':'mean_post_error','fastest':'restricted_recovery'}
COLORS = {'Oja (QR)':'#0072B2','GROUSE':'#009E73','GRASTA':'#CC79A7','PAST':'#E69F00',
          'Residual-gated PAST':'#56B4E9','RBST (psi=0)':'#D55E00','RBST (psi=1)':'#D55E00',
          'RBST (psi=2)':'#D55E00','Rotation-PCA':'#D55E00'}
MARKERS = {'RBST (psi=0)':'o','RBST (psi=1)':'s','RBST (psi=2)':'^','Oja (QR)':'D','GROUSE':'v','GRASTA':'P','PAST':'X','Residual-gated PAST':'*'}
STYLES = {'RBST (psi=0)':'-','RBST (psi=1)':'--','RBST (psi=2)':':'}

def slug(s): return re.sub(r'[^a-zA-Z0-9_-]+','_',str(s)).strip('_')
def style(m):
    return dict(color=COLORS.get(m,'#555555'),marker=MARKERS.get(m,'x'),linestyle=STYLES.get(m,'-'))
def label(m): return m.replace('RBST (psi=',r'RBST ($\psi=').replace('0)','0$)').replace('1)','1$)').replace('2)','2$)') if m.startswith('RBST (psi=') else m

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir',type=Path,nargs='+',help='One or more benchmark output roots')
    p.add_argument('--labels',nargs='+',help='Unique labels for results directories')
    p.add_argument('--trials',type=Path,default=Path('test_trials.csv'))
    p.add_argument('--development',type=Path,default=Path('development_selection.csv'))
    p.add_argument('--summary',type=Path,default=Path('test_summary.csv'))
    p.add_argument('--outdir',type=Path,default=Path('results/rotation_robustness_inference'))
    p.add_argument('--bootstrap-reps',type=int,default=5000)
    p.add_argument('--confidence',type=float,default=.95)
    p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--policies',nargs='+',choices=POLICIES,default=list(POLICIES))
    p.add_argument('--methods',nargs='+')
    p.add_argument('--reference',default='GROUSE',help='Baseline for paired differences; all other methods minus this baseline')
    p.add_argument('--formats',nargs='+',choices=['pdf','svg','png'],default=['pdf','svg','png'])
    p.add_argument('--columns',type=int,choices=[1,2],default=2)
    p.add_argument('--timing',action='store_true',help='Plot timing only for runs with settings.json workers=1')
    a=p.parse_args()
    if a.bootstrap_reps<100 or not 0<a.confidence<1: p.error('Invalid bootstrap settings')
    if a.labels and (not a.results_dir or len(a.labels)!=len(a.results_dir) or len(set(a.labels))!=len(a.labels)): p.error('--labels must match directories and be unique')
    return a

def read_runs(a):
    roots=a.results_dir or [None]
    for i,root in enumerate(roots):
        name=a.labels[i] if a.labels else (root.name if root else 'linear')
        if root is None:
            yield name, 'linear', pd.read_csv(a.trials), pd.read_csv(a.development), {}
            continue
        settings=json.loads((root/'settings.json').read_text()) if (root/'settings.json').exists() else {}
        if (root/'test_trials.csv').exists() and (root/'development_selection.csv').exists():
            yield name,'linear',pd.read_csv(root/'test_trials.csv'),pd.read_csv(root/'development_selection.csv'),settings
        else:
            folders=[root] if (root/'selection.csv').exists() else sorted(root.glob('*/selection.csv'))
            folders=[p if p.is_dir() else p.parent for p in folders]
            if not folders: raise ValueError(f'No recognized benchmark CSVs in {root}')
            ts=[]; ds=[]
            for folder in folders:
                # A summary is written only after the held-out phase completes.
                if not (folder/'summary.csv').exists():
                    warnings.warn(f'Skipping unfinished condition {folder}'); continue
                t=pd.read_csv(folder/'test_trials.csv'); d=pd.read_csv(folder/'selection.csv')
                for f in (t,d): f['scenario_id']=folder.name
                ts.append(t); ds.append(d)
            if not ts: raise ValueError(f'No completed conditions in {root}')
            yield name,'nonlinear',pd.concat(ts,ignore_index=True),pd.concat(ds,ignore_index=True),settings

def scenario_label(s,t):
    if 'outlier_mode' in t:
        r=t.iloc[0]; p=r.outlier_prob
        return f'Clean (σ={r.noise_sigma:g})' if p==0 else f'{r.outlier_mode.capitalize()}\np={p:g}, a={r.outlier_scale:g}' + f', σ={r.noise_sigma:g}'
    return s.replace('_',' ')

def validate(t,d,settings,kind):
    keys=['scenario_id','method','config_id','trial','seed']+(['angle'] if kind=='linear' else [])
    if t.empty or t.duplicated(keys).any(): raise ValueError('Empty or duplicate test trial rows')
    if 'phase' in t and not t.phase.eq('test').all(): raise ValueError('Non-test rows in test file')
    if d.duplicated(['scenario_id','method','config_id']).any(): raise ValueError('Duplicate development configurations')
    if settings.get('test_trials'):
        counts=t.groupby(['scenario_id','method','config_id']+(['angle'] if kind=='linear' else [])).size()
        if not counts.eq(settings['test_trials']).all(): raise ValueError('Incomplete held-out trials')
        if kind=='linear' and settings.get('angles'):
            counts=t.groupby(['scenario_id','method','config_id']).angle.nunique()
            if not counts.eq(len(settings['angles'])).all(): raise ValueError('Incomplete held-out angles')
    if 'failed' in t and t.failed.gt(0).any(): warnings.warn('Numerical failures present; nonfinite metrics are not silently discarded in inference.')

def choose(t,d,policies):
    d=d.rename(columns={'mean_steady':'steady_state_error','mean_restricted_recovery':'restricted_recovery'})
    keys=['scenario_id','method','config_id']
    avail=t[keys].drop_duplicates()
    flag='pareto_selected' if 'pareto_selected' in d else 'selected' if 'selected' in d else None
    if flag:
        selected=d[d[flag].astype(str).str.lower().isin(['true','1','1.0'])]
        missing=selected.merge(avail,on=keys,how='left',indicator=True)
        if missing._merge.ne('both').any(): raise ValueError('Development-selected configurations missing from held-out data')
    eligible=d.merge(avail,on=keys,validate='one_to_one')
    rows=[]
    for (s,m),g in eligible.groupby(['scenario_id','method']):
        for p in policies:
            metric=POLICIES[p]
            if metric not in g or not np.isfinite(g[metric]).any(): continue
            q=g[np.isfinite(g[metric])].copy()
            order=(['failed'] if 'failed' in q else [])+[metric,'config_id']
            r=q.sort_values(order).iloc[0]
            rows.append(dict(scenario_id=s,method=m,policy=p,config_id=r.config_id,development_objective=metric,development_value=r[metric]))
    return pd.DataFrame(rows)

def interval(x,idx,alpha):
    x=np.asarray(x,float)
    if not np.isfinite(x).all(): return (np.nan,np.nan,np.nan)
    lo,hi=np.quantile(x[idx].mean(axis=1),[alpha/2,1-alpha/2])
    return float(x.mean()),float(lo),float(hi)

def infer(t,chosen,a,kind):
    data=t.merge(chosen,on=['scenario_id','method','config_id'],validate='many_to_many')
    stats=[]; pairs=[]; rng=np.random.default_rng(a.seed)
    for (s,p),g in data.groupby(['scenario_id','policy']):
        groups=[('pooled',g)]+([(str(k),v) for k,v in g.groupby('angle')] if kind=='linear' else [])
        for angle,q in groups:
            keys=['trial','seed']+(['angle'] if kind=='linear' else [])
            methods=sorted(q.method.unique())
            for metric in METRICS:
                if metric not in q or q[metric].isna().all(): continue
                wide=q.pivot(index=keys,columns='method',values=metric).sort_index().astype(float)
                # Verify complete pairing independently of the metric values.
                count=q.assign(present=1).pivot(index=keys,columns='method',values='present')
                if count.isna().any().any(): raise ValueError(f'Incomplete pairing: {s}, {p}, {angle}')
                if angle=='pooled' and kind=='linear':
                    # Preserve original analysis: aggregate angles per trial, then resample trial blocks.
                    n_angles=q.angle.nunique()
                    if not wide.groupby(level='trial').size().eq(n_angles).all(): raise ValueError('Incomplete angle blocks')
                    wide=wide.groupby(level='trial').agg(lambda x: x.mean(skipna=False))
                n=len(wide)
                if n<2: warnings.warn(f'Only {n} trial(s): intervals are uninformative')
                idx=rng.integers(n,size=(a.bootstrap_reps,n))
                for m in methods:
                    mean,lo,hi=interval(wide[m],idx,1-a.confidence)
                    stats.append(dict(scenario_id=s,policy=p,angle=angle,metric=metric,method=m,n_independent_trials=n,mean=mean,ci_low=lo,ci_high=hi))
                for m,b in itertools.combinations(methods,2):
                    mean,lo,hi=interval(wide[m]-wide[b],idx,1-a.confidence)
                    pairs.append(dict(scenario_id=s,policy=p,angle=angle,metric=metric,method_a=m,method_b=b,n_independent_trials=n,mean_difference=mean,ci_low=lo,ci_high=hi))
    return pd.DataFrame(stats),pd.DataFrame(pairs)

def save(fig,path,a):
    fig.tight_layout()
    for ext in a.formats: fig.savefig(path.with_suffix('.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)

def axes(a,height=2.6):
    return plt.subplots(figsize=(3.5 if a.columns==1 else 7.16,height))

def frontier(t,out,a):
    if not {'steady_state_error','restricted_recovery'}.issubset(t): return
    for s,g in t.groupby('scenario_id'):
        q=g.groupby(['method','config_id'],as_index=False)[['steady_state_error','restricted_recovery']].agg(lambda x:x.mean(skipna=False)).dropna()
        if q.empty: continue
        fig,ax=axes(a,3.1)
        for m,v in q.groupby('method'):
            x=v.restricted_recovery.to_numpy(); y=v.steady_state_error.to_numpy()
            keep=np.array([not np.any((x<=xx)&(y<=yy)&((x<xx)|(y<yy))) for xx,yy in zip(x,y)])
            st=style(m); ax.scatter(x,y,color=st['color'],marker=st['marker'],s=15,alpha=.35)
            z=v[keep].sort_values('restricted_recovery'); ax.plot(z.restricted_recovery,z.steady_state_error,**st,label=label(m))
        ax.set(xlabel=METRICS['restricted_recovery'],ylabel=METRICS['steady_state_error']); ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=2)
        save(fig,out/f'pareto_{slug(s)}',a)

def errorbars(ax,x,g,m):
    st=style(m); y=g['mean'].to_numpy(float); lo=g.ci_low.to_numpy(float); hi=g.ci_high.to_numpy(float)
    ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],capsize=2,markersize=3,label=label(m),**st)

def plots(stats,pairs,t,out,a):
    names={s:scenario_label(s,g) for s,g in t.groupby('scenario_id')}
    pooled=stats[stats.angle=='pooled']
    for (p,metric),g in pooled.groupby(['policy','metric']):
        if not np.isfinite(g['mean']).any(): continue
        sc=list(dict.fromkeys(g.scenario_id)); sc.sort(key=lambda s: ('gaussian' not in s and '_none_' not in s,s))
        fig,ax=axes(a,3.1)
        methods=sorted(g.method.unique()); offsets=np.linspace(-.22,.22,len(methods)) if len(methods)>1 else [0]
        for m,off in zip(methods,offsets):
            q=g[g.method==m].set_index('scenario_id').reindex(sc); errorbars(ax,np.arange(len(sc))+off,q,m)
        ax.set_xticks(range(len(sc)),[names[s] for s in sc],rotation=35,ha='right'); ax.set_ylabel(METRICS[metric]); ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=2)
        save(fig,out/f'{p}_{metric}_by_scenario',a)
    for (s,p,metric),g in stats[stats.angle!='pooled'].groupby(['scenario_id','policy','metric']):
        if not np.isfinite(g['mean']).any(): continue
        fig,ax=axes(a)
        for m,q in g.groupby('method'):
            q=q.assign(deg=q.angle.astype(float)).sort_values('deg'); errorbars(ax,q.deg,q,m)
        ax.set(xlabel='Principal angle (degrees)',ylabel=METRICS[metric]); ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=2)
        save(fig,out/f'{p}_{metric}_angle_{slug(s)}',a)
    if pairs.empty: return
    for (p,metric),g in pairs[(pairs.angle=='pooled')&((pairs.method_a==a.reference)|(pairs.method_b==a.reference))].groupby(['policy','metric']):
        g=g.copy(); rev=g.method_a.eq(a.reference); g['method']=np.where(rev,g.method_b,g.method_a)
        g['mean']=np.where(rev,-g.mean_difference,g.mean_difference); lo=g.ci_low.copy(); hi=g.ci_high.copy()
        g['ci_low']=np.where(rev,-hi,lo); g['ci_high']=np.where(rev,-lo,hi)
        g=g[np.isfinite(g['mean'])];
        if g.empty: continue
        fig,ax=axes(a,max(2.6,.25*len(g)+.7)); g=g.sort_values(['scenario_id','method']).reset_index(drop=True)
        for m,q in g.groupby('method'):
            st=style(m); y=q['mean']; ax.errorbar(y,q.index,xerr=[np.maximum(0,y-q.ci_low),np.maximum(0,q.ci_high-y)],fmt=st['marker'],color=st['color'],capsize=2)
        ax.axvline(0,color='black',ls='--',lw=.7); ax.set_yticks(g.index,[f'{names[s].replace(chr(10)," ")} | {m}' for s,m in zip(g.scenario_id,g.method)],fontsize=6); ax.invert_yaxis()
        ax.set_xlabel(f'Mean difference vs. {a.reference}'); ax.grid(axis='x',alpha=.2)
        save(fig,out/f'{p}_{metric}_paired_difference',a)

def main():
    a=parse_args(); a.outdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none'})
    allstats=[]; allpairs=[]
    for name,kind,t,d,settings in read_runs(a):
        if a.methods: t=t[t.method.isin(a.methods)]; d=d[d.method.isin(a.methods)]
        validate(t,d,settings,kind)
        out=a.outdir/slug(name); out.mkdir(exist_ok=True)
        chosen=choose(t,d,a.policies); chosen.to_csv(out/'development_chosen_configs.csv',index=False)
        if chosen.empty: raise ValueError('No eligible development-selected configurations')
        stats,pairs=infer(t,chosen,a,kind)
        stats.to_csv(out/'bootstrap_intervals.csv',index=False); pairs.to_csv(out/'paired_differences.csv',index=False)
        stats[stats.angle=='pooled'].to_csv(out/'pooled_comparison.csv',index=False)
        frontier(t,out,a); plots(stats,pairs,t,out,a)
        if a.timing:
            if settings.get('workers')!=1 or 'iterator_us_per_sample' not in t: warnings.warn(f'{name}: timing omitted (requires recorded workers=1 and timing data)')
            else:
                q=t.merge(chosen,on=['scenario_id','method','config_id']).groupby(['scenario_id','policy','method'],as_index=False).iterator_us_per_sample.mean()
                q.to_csv(out/'serial_timing.csv',index=False)
                for p,g in q.groupby('policy'):
                    fig,ax=axes(a,3); piv=g.pivot(index='scenario_id',columns='method',values='iterator_us_per_sample'); piv.plot.bar(ax=ax,color=[style(m)['color'] for m in piv.columns]); ax.set_ylabel('Iterator time (μs/sample)'); save(fig,out/f'{p}_serial_timing',a)
        (out/'settings.json').write_text(json.dumps(settings,indent=2))
        allstats.append(stats.assign(experiment=name,kind=kind)); allpairs.append(pairs.assign(experiment=name,kind=kind))
        print(f'{name}: {len(chosen)} selections, {len(stats)} intervals -> {out}')
    combined=pd.concat(allstats,ignore_index=True); combined.to_csv(a.outdir/'all_bootstrap_intervals.csv',index=False); pd.concat(allpairs,ignore_index=True).to_csv(a.outdir/'all_paired_differences.csv',index=False)
    if len(allstats)>1:
        for (p,metric),g in combined[combined.angle=='pooled'].groupby(['policy','metric']):
            g=g[np.isfinite(g['mean'])];
            if g.empty: continue
            g=g.copy(); g['condition']=g.experiment+' | '+g.scenario_id; sc=list(g.condition.unique()); fig,ax=axes(a,max(3,.18*len(sc)+2))
            for m,q in g.groupby('method'):
                q=q.set_index('condition').reindex(sc); errorbars(ax,np.arange(len(sc)),q,m)
            ax.set_xticks(range(len(sc)),sc,rotation=45,ha='right',fontsize=6); ax.set_ylabel(METRICS[metric]); ax.legend(ncol=2); save(fig,a.outdir/f'cross_run_{p}_{metric}',a)
    (a.outdir/'README.txt').write_text('Configurations selected exclusively using development objectives among held-out eligible configurations. Scenario-specific tuning is not clean-tuned transfer. Held-out Pareto frontiers are descriptive, not selection rules. Pooled linear bootstrap averages angles within trial ID before resampling paired trial blocks (matching original analysis); angle seeds are distinct in current generator. Nonlinear bootstrap pairs trial and seed. Intervals are pointwise and conditional on tuning, not adjusted for multiplicity. Nonfinite metric groups have undefined intervals; no silent deletion. Timing requires explicitly recorded single-worker execution; no cross-dimensional scalability claims inferred from disparate runs.\n')
if __name__=='__main__': main()
