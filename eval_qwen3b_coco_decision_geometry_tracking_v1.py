#!/usr/bin/env python3
"""E6: spatial-to-character decision geometry, CPU-only from E5 cache.

S = ground-truth spatial relation; O = actually emitted character.
D = relation implied by O and prompt mapping, NOT an independent decision
representation. Used only to exclude semantic overlap in a transfer test.

1. Balanced S x O factorial geometry: four pair-distance cells, comparing
   independent image AND mapping halves. Complete 2x2 blocks balance
   spatial/character contrasts. No same-question or same-map cross-half pair.
2. Cross-half direction alignment: within vs across spatial relations for
   identical character contrasts; analogous spatial contrasts across symbols.
3. Fit character directions on correct answers from OTHER spatial relations,
   evaluate on held-out images/mappings. For wrong answers also exclude their
   selected (wrong) relation from training. Compare actual vs expected symbol.
4. Gray and fold-local label-free mapping centering as sensitivity controls.
All metrics descriptive; cache uses fixed random sketch, not full hidden space.
Cross-context generalization is not causal evidence or proof of spatial purity.
"""
from __future__ import annotations
import argparse
import csv
import itertools
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

REL = ('left','right','above','below')
LETTERS = ('A','B','C','D')
MODES = ('real','gray','real_minus_gray')
CARRIERS = ('visual_mean','object_pair','option_mean','prompt_last')
SUBSETS = ('ALL','correct','wrong','G1','G2','G3','G4')
DIST = ('SS_SO','SS_DO','DS_SO','DS_DO')


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--e5-dir',default='output/di_e5_formation')
    p.add_argument('--output-dir',default='output/di_e6_geometry')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--min-questions',type=int,default=3)
    p.add_argument('--min-mappings',type=int,default=2)
    p.add_argument('--carriers',default='all')
    p.add_argument('--layers',default='all')
    p.add_argument('--normalizations',default='raw,map_centered')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    if min(a.repeats,a.min_questions,a.min_mappings)<1: p.error('Positive counts required')
    if not set(a.normalizations.split(',')) <= {'raw','map_centered'}: p.error('Invalid normalization')
    return a


def save_json(path,o):
    path.write_text(json.dumps(o,indent=2,allow_nan=False),encoding='utf-8')


def write_csv(path,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def avg(v):
    a=[float(x) for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(a)) if a else None


def unit(x):
    x=np.asarray(x,dtype=np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def cosine(x,y):
    den=float(np.linalg.norm(x)*np.linalg.norm(y))
    return float(x@y/den) if den>1e-10 else None


def load(root):
    cfg=json.loads((root/'formation_config.json').read_text())
    rows=json.loads((root/'formation_meta.json').read_text())
    done=[json.loads(t) for t in (root/'completed.jsonl').read_text().splitlines() if t.strip()]
    wanted=set(cfg['settings']['selected_sids'])
    if len(done)!=len(wanted) or {r['sid'] for r in done}!=wanted:
        raise RuntimeError('E5 extraction is incomplete')
    if len(rows)!=cfg['settings']['n_rows'] or any(r['index']!=i for i,r in enumerate(rows)):
        raise RuntimeError('Invalid E5 metadata')
    x=np.load(root/'features.npy',mmap_mode='r')
    if list(x.shape)!=cfg['shape'] or x.dtype!=np.float16:
        raise RuntimeError('Invalid E5 cache')
    if tuple(cfg['settings']['carriers'])!=CARRIERS or tuple(cfg['settings']['modes'])!=MODES:
        raise RuntimeError('Unexpected E5 cache axes')
    if len({(r['sid'],r['condition_id']) for r in rows})!=len(rows): raise RuntimeError('Duplicate E5 rows')
    if any(r['mapping'][r['D']]!=r['O'] or r['mapping'][r['S']]!=r['expected_symbol'] for r in rows):
        raise RuntimeError('E5 mapping mismatch')
    if any(bool(r['correct'])!=(r['O']==r['expected_symbol']) for r in rows):
        raise RuntimeError('E5 correctness mismatch')
    m={k:np.array([r[k] for r in rows]) for k in ('sid','image_id','condition_id','group','correct')}
    for k in ('S','D'): m[k]=np.array([REL.index(r[k]) for r in rows],dtype=int)
    for k in ('O','expected_symbol'): m[k]=np.array([LETTERS.index(r[k]) for r in rows],dtype=int)
    m['correct']=m['correct'].astype(bool)
    return cfg,rows,x,m


def split_half(keys,rng):
    keys=np.unique(keys)
    if len(keys)<2: raise RuntimeError('Need at least two images/maps')
    keys=rng.permutation(keys)
    return keys[:len(keys)//2],keys[len(keys)//2:]


def build_splits(m,a):
    splits=[]
    for rep in range(a.repeats):
        rng=np.random.default_rng(a.seed+1009*rep)
        ia,ib=split_half(m['image_id'],rng)
        pa,pb=split_half(m['condition_id'],rng)
        aa=np.isin(m['image_id'],ia)&np.isin(m['condition_id'],pa)
        bb=np.isin(m['image_id'],ib)&np.isin(m['condition_id'],pb)
        if not aa.any() or not bb.any(): raise RuntimeError('Empty crossed split')
        splits.append((aa,bb,dict(repeat=rep,images_a=ia.tolist(),images_b=ib.tolist(),
                                maps_a=pa.tolist(),maps_b=pb.tolist(),n_a=int(aa.sum()),n_b=int(bb.sum()))))
    return splits


def weighted_indices(ix,m,a,require=True):
    # Equal question weight within a cell, independent of how often a
    # question emitted a particular symbol across its available mappings.
    if not len(ix): return None
    u,inv,c=np.unique(m['sid'][ix],return_inverse=True,return_counts=True)
    nm=len(np.unique(m['condition_id'][ix]))
    if require and (len(u)<a.min_questions or nm<a.min_mappings): return None
    w=(1./c[inv]/len(u)).astype(np.float32)
    return ix,w,len(u),nm


def cell_plans(m,mask,a):
    p={}
    for s,o in itertools.product(range(4),repeat=2):
        ix=np.flatnonzero(mask&(m['S']==s)&(m['O']==o))
        v=weighted_indices(ix,m,a)
        if v is not None: p[s,o]=v
    return p


def cells(f,plans):
    result={}
    for k,(ix,w,nq,nm) in plans.items():
        z=f[ix]
        result[k]=(w@z,float(w@np.einsum('ij,ij->i',z,z)))
    return result


def distance(x,y):
    # Expected squared Euclidean distance between independent samples in
    # cells, not merely distance between class means. Works with zero vectors.
    return float(max(0.,x[1]+y[1]-2.*(x[0]@y[0])))


def factorial(ca,cb):
    blocks=[]
    for s,t in itertools.combinations(range(4),2):
        for o,p in itertools.combinations(range(4),2):
            k=[(s,o),(s,p),(t,o),(t,p)]
            if not all(v in ca and v in cb for v in k): continue
            vals={z:[] for z in DIST}
            for u,v in itertools.product(k,repeat=2):
                name=('SS' if u[0]==v[0] else 'DS')+'_'+('SO' if u[1]==v[1] else 'DO')
                vals[name].append(distance(ca[u],cb[v]))
            d={z:avg(v) for z,v in vals.items()}
            d['spatial_gap']=.5*((d['DS_SO']-d['SS_SO'])+(d['DS_DO']-d['SS_DO']))
            d['decision_gap']=.5*((d['SS_DO']-d['SS_SO'])+(d['DS_DO']-d['DS_SO']))
            d['interaction_gap']=d['DS_DO']-d['DS_SO']-d['SS_DO']+d['SS_SO']
            d['distance_scale']=avg([d[z] for z in DIST])
            blocks.append(d)
    names=(*DIST,'spatial_gap','decision_gap','interaction_gap','distance_scale')
    r={k:avg([b[k] for b in blocks]) for k in names}
    r['n_blocks']=len(blocks)
    scale=r['distance_scale']
    for k in ('spatial','decision'):
        r[k+'_gap_normalized']=r[k+'_gap']/scale if scale is not None and scale>1e-6 else None
    r['decision_minus_spatial']=r['decision_gap_normalized']-r['spatial_gap_normalized'] if r['decision_gap_normalized'] is not None else None
    return r


def directions(ca,cb,axis):
    # axis 1: symbol direction (A-B) in each fixed S; axis 0: spatial
    # direction in each fixed O. Use disjoint splits for every dot/cosine.
    def d(c,k,u,v):
        a,b=((k,u),(k,v)) if axis==1 else ((u,k),(v,k))
        return c[a][0]-c[b][0] if a in c and b in c else None
    same=[]; cross=[]; same_dot=[]; cross_dot=[]; details=[]
    for u,v in itertools.combinations(range(4),2):
        for k,t in itertools.product(range(4),repeat=2):
            x,y=d(ca,k,u,v),d(cb,t,u,v)
            if x is None or y is None: continue
            cs=cosine(x,y); dot=float(x@y)
            (same if k==t else cross).append(cs)
            (same_dot if k==t else cross_dot).append(dot)
            details.append(dict(contrast_a=u,contrast_b=v,context_a=k,context_b=t,
                                same_context=k==t,cosine=cs,cross_dot=dot,
                                norm_a=float(np.linalg.norm(x)),norm_b=float(np.linalg.norm(y))))
    sd,cd=avg(same_dot),avg(cross_dot)
    return dict(within_cos=avg(same),cross_cos=avg(cross),within_dot=sd,cross_dot=cd,
                cross_to_within_dot=cd/sd if sd is not None and cd is not None and sd>1e-8 else None,
                n_within=len(same_dot),n_cross=len(cross_dot)),details


def normalize(f,m,aa,bb,kind):
    z=unit(f)
    if kind=='raw': return z
    # Descriptive, label-free transductive sensitivity control: subtract
    # each mapping's mean using ALL rows in that half, not the S/O subset.
    # This can remove true decision signal too. No use of outcome labels.
    z=z.copy()
    for mask in (aa,bb):
        for mp in np.unique(m['condition_id'][mask]):
            ix=np.flatnonzero(mask&(m['condition_id']==mp))
            z[ix]-=z[ix].mean(0,dtype=np.float64).astype(np.float32)
    # Do not magnify roundoff in constant/zero features into unit vectors.
    n=np.linalg.norm(z,axis=1,keepdims=True)
    return np.where(n>1e-6,z/np.maximum(n,1e-6),0.).astype(np.float32)


def transfer_plans(m,train,test,a):
    plans=[]
    for target_s in range(4):
        for target_d in range(4):
            # Correct donor examples have selected relation == GT. Exclude
            # both target GT and target selected semantic relation, so even
            # for wrong recipients neither relation is seen in donor training.
            donor_rel=[s for s in range(4) if s not in (target_s,target_d)]
            ix=np.flatnonzero(test&(m['S']==target_s)&(m['D']==target_d))
            if not len(ix): continue
            cp={}
            for s,o in itertools.product(donor_rel,range(4)):
                p=weighted_indices(np.flatnonzero(train&m['correct']&(m['S']==s)&(m['O']==o)),m,a)
                if p is not None: cp[s,o]=p
            # Same donor relation support for every character; avoid
            # accidental S/O correlation in training centroid construction.
            good=[s for s in donor_rel if all((s,o) in cp for o in range(4))]
            if not good: continue
            cp={k:p for k,p in cp.items() if k[0] in good}
            plans.append((target_s,target_d,ix,cp,good))
    return plans


def transfer(f,plans,m):
    scores=np.full((len(f),4),np.nan,dtype=np.float32)
    support=np.zeros(len(f),dtype=int)
    for s,d,ix,cp,rels in plans:
        c=cells(f,cp)
        mu=np.stack([np.mean([c[r,o][0] for r in rels],axis=0) for o in range(4)])
        center=mu.mean(0)
        w=unit(mu-center)
        if np.any(np.linalg.norm(mu-center,axis=1)<1e-8): continue
        scores[ix]=unit(f[ix]-center)@w.T
        support[ix]=len(rels)
    return scores,support


def question_avg(values,sids):
    if not len(values): return None
    _,inv=np.unique(sids,return_inverse=True)
    return float(np.mean(np.bincount(inv,weights=values)/np.bincount(inv)))


def transfer_stats(z,support,m,mask):
    valid=mask&np.isfinite(z).all(1)
    ix=np.flatnonzero(valid); total=int(mask.sum())
    r=dict(n_requested=total,n=len(ix),coverage=len(ix)/max(total,1),
           n_questions=len(np.unique(m['sid'][ix])),n_images=len(np.unique(m['image_id'][ix])))
    if not len(ix):
        return dict(**r,actual_accuracy=None,actual_balanced_accuracy=None,expected_accuracy=None,
                    actual_wins=None,actual_minus_expected=None,mean_donor_relations=None)
    # Ties split uniformly, crucial for zero/equivalent features.
    q=z[ix]; a=m['O'][ix]; e=m['expected_symbol'][ix]; sid=m['sid'][ix]
    tied=np.abs(q-q.max(1,keepdims=True))<=1e-7
    prob=tied/tied.sum(1,keepdims=True)
    actual=prob[np.arange(len(ix)),a]; expected=prob[np.arange(len(ix)),e]
    wrong=a!=e
    gap=q[np.arange(len(ix)),a]-q[np.arange(len(ix)),e]
    # Balance over (GT, actual char), question-weighted within each cell.
    key=m['S'][ix]*4+a
    macro=avg([question_avg(actual[key==k],sid[key==k]) for k in np.unique(key)])
    wins=(gap>1e-7).astype(float)+.5*(np.abs(gap)<=1e-7)
    return dict(**r,actual_accuracy=question_avg(actual,sid),actual_balanced_accuracy=macro,
                expected_accuracy=question_avg(expected,sid),
                actual_wins=question_avg(wins[wrong],sid[wrong]),
                actual_minus_expected=question_avg(gap[wrong],sid[wrong]),
                mean_donor_relations=float(support[ix].mean()))


def aggregate(rows,keys):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in keys)].append(r)
    result=[]
    for k,rs in sorted(groups.items()):
        row=dict(zip(keys,k),n_repeats=len({r['repeat'] for r in rs}),n_split_directions=len(rs))
        for f in rs[0]:
            if f in keys or f in ('repeat','side'): continue
            vs=[r[f] for r in rs if r[f] is not None]
            if not vs or not isinstance(vs[0],(int,float,np.number)): continue
            row[f]=avg(vs)
            if f in ('spatial_gap_normalized','decision_gap_normalized','decision_minus_spatial',
                     'cross_cos','cross_dot','actual_accuracy','actual_balanced_accuracy','actual_wins'):
                row[f+'_min']=float(min(vs)); row[f+'_max']=float(max(vs))
        result.append(row)
    return result


def main():
    a=args(); root=Path(a.e5_dir); out=Path(a.output_dir)
    if root.resolve()==out.resolve(): raise RuntimeError('Use separate E6 output directory')
    out.mkdir(parents=True,exist_ok=True)
    names=('geometry_by_split.csv','geometry_curve.csv','direction_by_split.csv','direction_curve.csv',
           'direction_details.csv','transfer_by_split.csv','transfer_curve.csv','geometry_report.json','geometry_splits.json')
    if any((out/n).exists() for n in names) and not a.overwrite:
        raise RuntimeError('Outputs exist; use --overwrite')
    cfg,rows,x,m=load(root)
    splits=build_splits(m,a)
    save_json(out/'geometry_splits.json',[s[2] for s in splits])
    layers=cfg['layers'] if a.layers=='all' else sorted(set(int(l) for l in a.layers.split(',')))
    carriers=list(CARRIERS) if a.carriers=='all' else a.carriers.split(',')
    if not set(layers)<=set(cfg['layers']) or not set(carriers)<=set(CARRIERS): raise RuntimeError('Invalid layer/carrier')
    masks={'ALL':np.ones(len(rows),dtype=bool),'correct':m['correct'],'wrong':~m['correct'],
           **{g:m['group']==g for g in ('G1','G2','G3','G4')}}
    # Geometry for all groups; transfer also reports errors inside G2/G3/G4.
    tmasks={**masks,**{g+'_wrong':masks[g]&~m['correct'] for g in ('G2','G3','G4')}}
    plans=[]
    for aa,bb,info in splits:
        cp={g:(cell_plans(m,aa&mask,a),cell_plans(m,bb&mask,a)) for g,mask in masks.items()}
        tp=(transfer_plans(m,aa,bb,a),transfer_plans(m,bb,aa,a))
        plans.append((aa,bb,info,cp,tp))
    geom=[]; dirs=[]; details=[]; trans=[]
    jobs=list(itertools.product(MODES,layers,carriers,a.normalizations.split(',')))
    print(f'[E6] {len(rows)} prompts; {len(set(m["sid"]))} questions; {len(jobs)} feature slices; {a.repeats} crossed splits',flush=True)
    for count,(mode,l,carrier,kind) in enumerate(jobs,1):
        f=np.asarray(x[MODES.index(mode),cfg['layers'].index(l),CARRIERS.index(carrier)],dtype=np.float32)
        base=dict(mode=mode,layer=l,depth=(l+1)/len(cfg['layers'][1:]),carrier=carrier,normalization=kind)
        for aa,bb,info,cp,tp in plans:
            rep=info['repeat']; z=normalize(f,m,aa,bb,kind)
            for g,(pa,pb) in cp.items():
                ca,cb=cells(z,pa),cells(z,pb)
                geom.append(dict(**base,repeat=rep,subset=g,n_cells_a=len(ca),n_cells_b=len(cb),**factorial(ca,cb)))
                for axis,name in ((1,'decision'),(0,'spatial')):
                    d,dd=directions(ca,cb,axis)
                    dirs.append(dict(**base,repeat=rep,subset=g,axis=name,**d))
                    if carrier=='prompt_last' and kind=='raw' and g in ('ALL','correct','wrong'):
                        details.extend(dict(**base,repeat=rep,subset=g,axis=name,**v) for v in dd)
            for side,p,test in (('a_to_b',tp[0],bb),('b_to_a',tp[1],aa)):
                zs,support=transfer(z,p,m)
                for g,mask in tmasks.items():
                    trans.append(dict(**base,repeat=rep,side=side,subset=g,**transfer_stats(zs,support,m,test&mask)))
        if count%24==0 or count==len(jobs): print(f'[GEOMETRY] {count}/{len(jobs)}',flush=True)
    common=('mode','layer','depth','carrier','normalization','subset')
    gc=aggregate(geom,common); dc=aggregate(dirs,(*common,'axis')); tc=aggregate(trans,common)
    for name,data in (('geometry_by_split.csv',geom),('geometry_curve.csv',gc),
                      ('direction_by_split.csv',dirs),('direction_curve.csv',dc),
                      ('direction_details.csv',details),('transfer_by_split.csv',trans),('transfer_curve.csv',tc)):
        write_csv(out/name,data)
    selected=set([-1,0,4,8,12,16,20,23,24,25,26,27,28,29,32,layers[-1]])
    filt=lambda r:r['carrier']=='prompt_last' and r['layer'] in selected and r['normalization']=='raw'
    gg=[r for r in gc if filt(r) and r['subset'] in ('ALL','correct','wrong')]
    dd=[r for r in dc if filt(r) and r['subset'] in ('ALL','correct','wrong') and r['axis']=='decision']
    tt=[r for r in tc if filt(r) and r['subset'] in ('correct','wrong','G2_wrong','G3_wrong','G4_wrong')]
    report=dict(n_questions=len(set(m['sid'])),n_images=len(set(m['image_id'])),n_prompts=len(rows),
                projection_dim=cfg['dim'],original_width=cfg['width'],repeats=a.repeats,
                relation_order=list(REL),letter_order=list(LETTERS),layers=layers,carriers=carriers,
                subsets={g:int(mask.sum()) for g,mask in tmasks.items()},
                geometry_selected=gg,direction_selected=dd,transfer_selected=tt,
                caveats=['Four pair distances are balanced over supported S x O rectangles; support varies by subset/split.',
                         'Different images and different mappings in opposite halves; same-cell distances retain question variation.',
                         'D is only the semantic label implied by output, not an intermediate state.',
                         'Transfer trains on correct examples excluding both test GT and test chosen relation; no shared image or mapping.',
                         'Map centering is label-free but transductive within each half and may remove real decision signal.',
                         'Repeat min/max are sensitivity ranges, NOT confidence intervals; repeated splits overlap.',
                         'Gray is a matched image control, not text-only. Real-minus-gray is not an isolated spatial component.',
                         'Descriptive geometry and transfer readout do not establish a causal transformation or zero spatial information.'])
    save_json(out/'geometry_report.json',report)
    def fmt(v): return 'NA' if v is None else f'{v:.4f}'
    print('\n=== BALANCED FACTORIAL GEOMETRY: PROMPT LAST, ALL, RAW ===')
    print('mode layer blocks SS_SO SS_DO DS_SO DS_DO spatial_gap_norm decision_gap_norm')
    for r in gg:
        if r['subset']=='ALL':
            print(r['mode'],r['layer'],fmt(r.get('n_blocks')),*(fmt(r.get(k)) for k in (*DIST,'spatial_gap_normalized','decision_gap_normalized')))
    print('\n=== CROSS-SPATIAL CHARACTER DIRECTION ALIGNMENT: PROMPT LAST, RAW ===')
    print('mode subset layer within_cos cross_cos within_dot cross_dot')
    for r in dd:
        if r['subset'] in ('correct','wrong'):
            print(r['mode'],r['subset'],r['layer'],*(fmt(r.get(k)) for k in ('within_cos','cross_cos','within_dot','cross_dot')))
    print('\n=== HELD-OUT CHARACTER READOUT: PROMPT LAST, RAW ===')
    print('mode subset layer coverage actual_balanced_accuracy actual_accuracy expected_accuracy actual_wins')
    for r in tt:
        if r['subset'] in ('correct','wrong'):
            print(r['mode'],r['subset'],r['layer'],*(fmt(r.get(k)) for k in ('coverage','actual_balanced_accuracy','actual_accuracy','expected_accuracy','actual_wins')))
    print(f'\n[DONE] {out}',flush=True)


if __name__=='__main__':
    main()
