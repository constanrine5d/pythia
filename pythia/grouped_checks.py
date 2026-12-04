"""Read-only validation of all 43,200 fixed-setup test evaluations.

Uses saved cache scores, independent metric implementations and a direct
validation-threshold grid. Deep mode independently refits sampled calibrators
and reconstructs a 4,000-draw interval for one fixed setup per polymer.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score,average_precision_score,matthews_corrcoef
from sklearn.linear_model import LogisticRegression
R=Path(__file__).resolve().parents[1]
EPS=['avicel','chitin','ldpe','pet','ps','starch']

def verify_grouped(deep=False):
 from pythia.seqsearch import polymer_table,build_features
 from pythia.classifiers import build_classifiers
 from pythia.nested import _holm,_array_fingerprint,ALGORITHM_VERSION,SEEDS
 checks=[];details={}
 def check(name,ok,detail=''):
  checks.append({'check':name,'passed':bool(ok),'detail':detail})
 def same(a,b,tol=1e-9):return bool(np.allclose(a,b,atol=tol,rtol=0,equal_nan=True))
 allm=pd.read_csv(R/'results/grouped_evaluation/all_models.csv')
 check('grouped.complete',len(allm)==2160 and not allm.duplicated(['polymer','cell']).any() and allm.n_outer_evaluations.eq(20).all())
 pn=norm.sf((allm.auc-.5)/((allm.auc_hi-allm.auc_lo)/3.92))
 check('grouped.Holm2160',same(pn,allm.screening_p_normal_approx) and same(_holm(pn),allm.screening_p_holm_2160) and np.array_equal(allm.screening_p_holm_2160<.05,allm.screening_holm_0_05))
 check('grouped.bootstrap_budget',allm.n_bootstrap.eq(4000).all() and allm.bootstrap_seed.eq(7).all())
 for ep in EPS:
  z=np.load(R/f'results/grouped_evaluation/preds/{ep}.npz',allow_pickle=False)
  y,fold=z['y'],z['fold'];raw,p,call=z['raw_score'],z['probability'],z['call'];threshold=z['threshold'];cells=z['cells'].astype(str)
  t=polymer_table(ep);n=len(y)
  check(ep+'.grouped.identity',np.array_equal(y,t.label) and np.array_equal(fold,t.sequence_fold) and np.array_equal(z['protein_id'].astype(str),t.protein_id.astype(str)) and np.array_equal(z['group_id'].astype(str),t.group_id.astype(str)))
  check(ep+'.grouped.isolation',t.groupby('group_id').sequence_fold.nunique().max()==1)
  check(ep+'.grouped.axes',raw.shape==p.shape==call.shape==(360,4,n) and threshold.shape==(360,4,5))
  check(ep+'.grouped.finite',np.isfinite(raw).all() and np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.isfinite(threshold).all())
  check(ep+'.grouped.decisions',np.array_equal(call,p>=threshold[:,:,fold]))
  a=pd.read_csv(R/f'results/grouped_evaluation/fold_calibration_{ep}.csv',float_precision='round_trip').set_index(['cell','outer_fold','validation_offset'])
  v=pd.read_csv(R/f'results/grouped_evaluation/outer_metrics_{ep}.csv').set_index(['cell','outer_fold','validation_offset'])
  inner=np.load(R/f'results/nested/checkpoints/{ep}/pairwise_scores.npy',mmap_mode='r')
  state=json.loads((R/f'results/nested/checkpoints/{ep}/state.json').read_text())
  check(ep+'.grouped.cache_provenance',state['fingerprint']==_array_fingerprint(cells,y,fold,z['protein_id'].astype(str)) and state['seeds']==SEEDS and state['algorithm_version']==ALGORITHM_VERSION and sorted(state['completed_cells'])==list(range(360)))
  check(ep+'.grouped.records',len(a)==len(v)==7200 and not a.index.duplicated().any() and not v.index.duplicated().any())
  if deep:
   # Validate the estimator's input assumptions as well as its finite scores.
   # Refit each NB feature setup on all ten distinct three-fold fold assignments.
   features=build_features(t.protein_id.to_numpy())
   nonnegative=nb_scores=True
   for k,cell in enumerate(cells):
    fs,model=cell.rsplit('|',1)
    if model!='multinomial_nb':continue
    x=np.asarray(features[fs],dtype=float)
    for f in range(5):
     for g in range(f+1,5):
      train=(fold!=f)&(fold!=g);held=~train
      estimator=build_classifiers(SEEDS[0])[model][0].fit(x[train],y[train])
      transformed=estimator.named_steps['scale'].transform(x[held])
      nonnegative &= estimator.named_steps['scale'].clip and np.isfinite(transformed).all() and ((transformed>=0)&(transformed<=1)).all()
      for excluded,scored in [(f,g),(g,f)]:
       expected=estimator.predict_proba(x[fold==scored])[:,1].astype(np.float32)
       nb_scores &= np.array_equal(expected,inner[k,excluded,fold==scored])
   check(ep+'.grouped.multinomial_nonnegative_inputs',nonnegative)
   check(ep+'.grouped.independent_multinomial_scores',nb_scores)
  correspondence=maps=thresholds=metrics=roles=True;refits=True
  refit_cells=set([0,60,120,180,240,300,359]) | {k for k,c in enumerate(cells) if c.endswith('|multinomial_nb')}
  for outer in range(5):
   test=fold==outer
   for offset in range(1,5):
    val=(outer+offset)%5;vr=fold==val
    block=a.xs((outer,offset),level=(1,2)).loc[cells]
    correspondence &= np.array_equal(raw[:,offset-1,test],inner[:,val,test].astype(float)) and np.isnan(inner[:,outer,test]).all()
    expected=expit(block.platt_slope.to_numpy()[:,None]*raw[:,offset-1,test]+block.platt_intercept.to_numpy()[:,None])
    maps &= same(expected,p[:,offset-1,test])
    roles &= block.validation_fold.eq(val).all() and block.n_train.eq(((fold!=outer)&(fold!=val)).sum()).all() and block.n_calibration.eq(vr.sum()).all() and block.n_test.eq(test.sum()).all() and block.train_folds.astype(str).eq(','.join(str(f) for f in range(5) if f not in [outer,val])).all()
    if deep:
     for k in range(360):
      ar=a.loc[(cells[k],outer,offset)];rr=v.loc[(cells[k],outer,offset)]
      validation=expit(ar.platt_slope*inner[k,outer,vr].astype(float)+ar.platt_intercept)
      grid=np.unique(np.quantile(validation,np.linspace(.02,.98,193)))
      calls=validation[:,None]>=grid
      yy=y[vr,None];tp=((yy==1)&calls).sum(0);tn=((yy==0)&~calls).sum(0);fp=((yy==0)&calls).sum(0);fn=((yy==1)&~calls).sum(0)
      den=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)).astype(float)
      mc=np.divide(tp*tn-fp*fn,den,out=np.full(len(grid),-np.inf),where=den>0)
      thr=float(grid[np.argmax(mc)]) if np.isfinite(mc).any() else .5
      thresholds &= same(thr,ar.threshold,1e-8) and same(thr,threshold[k,offset-1,outer],1e-8)
      vals=[roc_auc_score(y[test],raw[k,offset-1,test]),average_precision_score(y[test],raw[k,offset-1,test]),matthews_corrcoef(y[test],call[k,offset-1,test]),np.mean((p[k,offset-1,test]-y[test])**2)]
      metrics &= same(vals,rr[['auc','ap','mcc','brier']].to_numpy(dtype=float))
      if k in refit_cells:
       fit=LogisticRegression(C=1e6,solver='lbfgs',random_state=0).fit(inner[k,outer,vr].astype(float).reshape(-1,1),y[vr])
       refits &= same([fit.coef_[0,0],fit.intercept_[0]],[ar.platt_slope,ar.platt_intercept])
  check(ep+'.grouped.cache_orientation',correspondence)
  check(ep+'.grouped.probability_maps',maps)
  check(ep+'.grouped.fold_roles',roles)
  if deep:
   check(ep+'.grouped.independent_7200_metrics',metrics)
   check(ep+'.grouped.independent_7200_validation_thresholds',thresholds)
   check(ep+'.grouped.independent_calibrators',refits,f'{20*len(refit_cells)} fits, including every multinomial-NB calibration')
  m=allm[allm.polymer==ep].set_index('cell').loc[cells]
  means=v.groupby(level=0)[['auc','ap','mcc','brier']].mean().loc[cells]
  check(ep+'.grouped.mean20',same(means,m[['auc','ap','mcc','brier']]) and v.groupby(level=0).size().eq(20).all())
  check(ep+'.grouped.negative_calibration_audit',np.array_equal(a.groupby(level=0).platt_slope.apply(lambda s:(s<0).sum()).loc[cells],m.negative_platt_folds))
  if deep:
   # Independent weighted Mann–Whitney statistic: compare every positive–negative
   # score pair directly, without the production group-by-score rank formula.
   groups,gi=np.unique(z['group_id'].astype(str),return_inverse=True);rng=np.random.default_rng(7);weights=[]
   while len(weights)<4000:
    size=min(256,4000-len(weights));picked=rng.integers(0,len(groups),size=(size,len(groups)))
    for draw in picked:
     w=np.bincount(draw,minlength=len(groups))[gi]
     if all(w[(fold==f)&(y==label)].sum()>0 for f in range(5) for label in [0,1]):weights.append(w)
   w=np.array(weights);au=np.zeros(4000)
   interval_cell=next(k for k,c in enumerate(cells) if c.endswith('|multinomial_nb'))
   for outer in range(5):
    pos=np.flatnonzero((fold==outer)&(y==1));neg=np.flatnonzero((fold==outer)&(y==0))
    for offset in range(4):
     delta=raw[interval_cell,offset,pos,None]-raw[interval_cell,offset,neg][None,:]
     win=(delta>0)+.5*(delta==0)
     au+=(np.einsum('bi,ij,bj->b',w[:,pos],win,w[:,neg],optimize=True)/(w[:,pos].sum(1)*w[:,neg].sum(1)))/20
   ci=np.percentile(au.astype(np.float32),[2.5,97.5])
   check(ep+'.grouped.independent_4000_interval',same(ci,m.iloc[interval_cell][['auc_lo','auc_hi']].to_numpy(dtype=float),1e-7),{'cell':cells[interval_cell],'interval':ci.tolist()})
  details[ep]={'recipes':360,'individual_outer_evaluations':7200,'negative_platt_fits':int(m.negative_platt_folds.sum()),'auc_median':float(m.auc.median()),'auc_range':[float(m.auc.min()),float(m.auc.max())]}
 return checks,details
