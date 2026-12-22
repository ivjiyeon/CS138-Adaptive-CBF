"""Rebuild the paper figures and cross-check the reported means from raw logs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "runs/dim2"
METHODS = ["cbf", "cbf_fixed", "cbf_adaptive"]
NAMES = ["Uniform", "Fixed", "Adaptive"]
COLORS = ["#16538a", "#278068", "#bb4925"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titlelocation":"left", "axes.titleweight":"bold"})

def load():
    curves, exposure, stages, outcomes = [], [], [], []
    steps = None
    for method in METHODS:
        series, shares, paths, finals = [], [], [], []
        for seed in range(10):
            folder = ROOT / method / f"seed{seed}"
            metrics = pd.read_csv(folder/"metrics.csv")
            if steps is None:
                steps = metrics.step.values
            assert np.array_equal(steps, metrics.step) and metrics.filter_on.eq(1).all()
            assert steps[-1] == 1998848
            series.append(metrics.heldout_safe_success.values)
            totals = metrics.filter(regex="^steps_difficulty_bin").iloc[-1].to_numpy().reshape(3,3).sum(1)
            assert totals.sum() == steps[-1]
            shares.append(totals/steps[-1])
            stage = pd.read_csv(folder/"curriculum.csv")
            paths.append(stage.stage.values)
            final = pd.read_csv(folder/"final_evaluation.csv")
            held = final[final.split=="heldout"]
            assert len(held)==6
            finals.append([held[held['filter']==state].safe_success.mean() for state in ('on','off')])
        curves.append(series)
        exposure.append(shares)
        stages.append(paths)
        outcomes.append(finals)
    return steps, np.array(curves), np.array(exposure), np.array(stages), np.array(outcomes)

def check_first_timeout():
    """Check the update spanning the first time limit in the analysis figure."""
    first_limit = 256 * 1000
    for method, name in zip(METHODS, NAMES):
        checks = []
        for seed in range(10):
            folder = ROOT / method / f'seed{seed}'
            log = pd.read_csv(folder/'train_losses.csv')
            history = pd.read_csv(folder/'curriculum.csv')
            steps = log.step.to_numpy()
            # The training log records update ends, while the curriculum log
            # records starts. Difference cumulative completions over each rollout.
            assert np.array_equal(history.step, np.r_[0, steps[:-1]])
            completed = history.filter(regex='^episodes_difficulty_bin').sum(axis=1).diff()
            k = np.searchsorted(steps, first_limit)
            checks.append([completed.iloc[k], completed.iloc[k+1],
                           log.mean_step_reward.iloc[k-1], log.mean_step_reward.iloc[k],
                           history.stage.iloc[:k+2].nunique()])
        checks = np.array(checks)
        print(name, 'episode endings and reward before/during first limit:', checks.mean(0)[:4],
              'runs with both increases:', ((checks[:,1]>checks[:,0]) & (checks[:,3]>checks[:,2])).sum(),
              'runs with a stage change:', (checks[:,4]>1).sum())


def main():
    check_first_timeout()
    steps, curves, shares, stages, outcomes = load()
    auc = np.sum((curves[:,:,1:]+curves[:,:,:-1])*.5*np.diff(steps),axis=2)/(steps[-1]-steps[0])
    for label, data in [('Final on',outcomes[:,:,0]),('Final off',outcomes[:,:,1]),('AUC',auc)]:
        print(label, data.mean(1)*100)
        for baseline in [0,1]:
            delta = 100*(data[2]-data[baseline])
            print(NAMES[baseline],delta.mean(),delta.mean()+np.array([-1,1])*t.ppf(.975,9)*delta.std(ddof=1)/np.sqrt(10))
    fig,(a,b)=plt.subplots(1,2,figsize=(7.05,2.65),gridspec_kw={'width_ratios':[1.45,1]},layout='constrained')
    for i,(name,c) in enumerate(zip(NAMES,COLORS)):
        y=100*curves[i]
        a.plot(steps/1e6,y.mean(0),color=c,label=name,lw=1.8,ls=['-','--','-.'][i])
        a.fill_between(steps/1e6,y.mean(0)-y.std(0,ddof=1),y.mean(0)+y.std(0,ddof=1),color=c,alpha=.095)
    a.set(xlabel="PPO steps (millions)",ylabel="Safe success (%)",ylim=(0,100),title="A   Held-out learning curves")
    a.legend(frameon=False,fontsize=8,loc='lower right')
    b.axvline(0,lw=.9,color='.38')
    for i,(data,idx) in enumerate([(outcomes[:,:,0],0),(outcomes[:,:,0],1),(auc,0),(auc,1)]):
        d=100*(data[2]-data[idx])
        b.errorbar(d.mean(),3-i,xerr=t.ppf(.975,9)*d.std(ddof=1)/np.sqrt(10),fmt='o',color=COLORS[idx],capsize=3,lw=1.6)
    b.set(yticks=range(4),yticklabels=['AUC vs fixed','AUC vs uniform','Final vs fixed','Final vs uniform'],
          xlabel="Difference (percentage points)",title="B   Adaptive minus baseline",ylim=(-.6,3.6))
    b.tick_params(axis='y',labelsize=8)
    fig.savefig(HERE/'images/learning.pdf')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.05,2.45),layout='constrained')
    for y in stages[2]:
        a.step(np.arange(len(y))*8192/1e6,y,where='post',color=COLORS[2],alpha=.32,lw=1.25)
    a.step(np.arange(len(y))*8192/1e6,stages[1,0],where='post',color=COLORS[1],ls='--',lw=1.8)
    a.set(yticks=range(5),xlabel='PPO steps (millions)',ylabel='Stage',title='A   Adaptive seeds and fixed schedule',ylim=(-.2,4.2))
    left=np.zeros(3)
    for tier, (name,c) in enumerate(zip(['Easy','Medium','Hard'],['#a4ced6','#407e90','#193e56'])):
        width=shares.mean(1)[:,tier]*100
        b.barh(range(3),width,left=left,color=c,label=name,height=.65)
        for i,w in enumerate(width):
            b.text(left[i]+w/2,i,f'{w:.1f}',ha='center',va='center',fontsize=8,color='white' if tier else '#132d39')
        left+=width
    b.set(yticks=range(3),yticklabels=NAMES,xlim=(0,100),ylim=(2.5,-1.4),xlabel='Share of PPO steps (%)',title='B   Realized training exposure')
    b.legend(frameon=False,loc='upper center',ncol=3,fontsize=8,columnspacing=1,handlelength=1.1)
    fig.savefig(HERE/'images/exposure.pdf')

if __name__ == '__main__':
    main()
