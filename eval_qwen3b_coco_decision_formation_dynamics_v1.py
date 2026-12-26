#!/usr/bin/env python3
"""E7: fixed-coordinate character decision formation dynamics (CPU, E5 cache).

Decision = actually generated character, not the spatial meaning of that
character. Train balanced character prototypes on correct answers from
other spatial relations, with disjoint images and answer mappings.
Freeze the late-anchor coordinate system; project UNNORMALIZED residual
states and adjacent-block updates in the shared E5 sketch. A separate
moving reader is descriptive only, never differenced across layers.

G2 paired controls compare correct/wrong prompts of the same question
with fixed GT and foil symbols, using the SAME held-out coordinate system.
This is a geometric attribution, not a causal decomposition of logits.
"""
from __future__ import annotations
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import eval_qwen3b_coco_decision_geometry_tracking_v1 as e6

REL, LETTERS, MODES, CARRIERS = e6.REL,e6.LETTERS,e6.MODES,e6.CARRIERS


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--e5-dir',default='output/di_e5_formation')
    p.add_argument('--output-dir',default='output/di_e7_dynamics')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--min-questions',type=int,default=3)
    p.add_argument('--min-mappings',type=int,default=2)
    p.add_argument('--anchor-depths',default='0.90,1.0',help='Fraction of block outputs, frozen in advance')
    p.add_argument('--carriers',default='prompt_last,object_pair,option_mean,visual_mean')
    p.add_argument('--modes',default='real,gray,real_minus_gray')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    a.depths=sorted(set(float(x) for x in a.anchor_depths.split(',')))
    if not a.depths or any(not 0<x<=1 for x in a.depths): p.error('Invalid anchor depths')
    if min(a.repeats,a.min_questions,a.min_mappings)<1: p.error('Positive counts required')
    return a


def qmean(x,sid):
    return e6.question_avg(np.asarray(x,dtype=float),sid)


def norm(x,axis=-1):
    return np.linalg.norm(x,axis=axis)


def fit(f,cp,rels):
    # Equal weights over donor relation, character, and question.
    c=e6.cells(f,cp)
    mu=np.stack([np.mean([c[r,o][0] for r in rels],axis=0) for o in range(4)]).astype(np.float64)
    center=mu.mean(0)
    M=mu-center
    _,sv,Vt=np.linalg.svd(M,full_matrices=False)
    scale=float(np.sqrt(np.mean(np.sum(M*M,axis=1))))
    if scale<1e-7 or not np.isfinite(scale): return None
    rank=min(3,int(np.sum(sv>max(sv[0]*1e-5,1e-7))))
    if rank<1: return None
    # Common scale rather than independently normalized class directions.
    # q=(h-center) @ M.T / scale**2, dimensionless and zero-sum over letters.
    return dict(center=center,W=M.T/(scale*scale),U=Vt[:rank].T,
                scale=scale,rank=rank,singular_values=sv.tolist())


def make_plans(m,train,test,a):
    # Main basis excludes target GT but not the selected wrong semantic
    # label. Same coordinates for correct/wrong prompts of one question.
    # Additional strict basis excludes both GT and chosen relation.
    result=[]
    for s in range(4):
        for regime in ('shared','strict'):
            ds=[-1] if regime=='shared' else list(range(4))
            for d in ds:
                ix=np.flatnonzero(test&(m['S']==s)&((m['D']==d) if d>=0 else True))
                if not len(ix): continue
                rels=[r for r in range(4) if r!=s and r!=d]
                cp={}
                for r,o in itertools.product(rels,range(4)):
                    p=e6.weighted_indices(np.flatnonzero(train&m['correct']&(m['S']==r)&(m['O']==o)),m,a)
                    if p is not None: cp[r,o]=p
                good=[r for r in rels if all((r,o) in cp for o in range(4))]
                if good:
                    result.append(dict(regime=regime,s=s,d=d,ix=ix,rels=good,
                                       cp={k:p for k,p in cp.items() if k[0] in good}))
    return result


def pair_plan(rows,m,test):
    # All eligible G2 pairs, not selected by large final margin.
    # Match correct symbol and the incorrect prompt's chosen semantic foil
    # symbol. Both prompts are inside the same held-out mapping half.
    by=defaultdict(list)
    for i in np.flatnonzero(test&(m['group']=='G2')):
        by[int(m['sid'][i])].append(i)
    C=[]; W=[]; F=[]
    for ix in by.values():
        for c in ix:
            if not m['correct'][c]: continue
            for w in ix:
                if m['correct'][w] or m['expected_symbol'][c]!=m['expected_symbol'][w]: continue
                foil=rows[w]['D']
                if rows[c]['mapping'][foil]!=rows[w]['O']: continue
                C.append(c); W.append(w); F.append(m['O'][w])
    return tuple(np.asarray(v,dtype=int) for v in (C,W,F))


def margins(q,gt,actual,wrong):
    # Correct sample: GT versus mean of other three (no selected foil).
    # Wrong sample: GT versus its fixed actually selected wrong character.
    # Individual correct/incorrect scores are reported for wrong samples.
    g=q[np.arange(len(q)),gt]
    a=q[np.arange(len(q)),actual]
    foil=np.where(wrong,a,(q.sum(1)-g)/3)
    return g,foil,g-foil


def write_curve_record(base,ids,q,qprev,q0,f,prev,energy,random_energy,m,mask,moving):
    good=mask[ids]&np.isfinite(q).all(1)
    ix=ids[good]; n=len(ix)
    r=dict(**base,n_requested=int(mask[ids].sum()),n=n,n_questions=len(np.unique(m['sid'][ix])))
    if not n: return r
    z,zp,z0=q[good],qprev[good],q0[good]
    gt,actual=m['expected_symbol'][ix],m['O'][ix]
    wrong=gt!=actual
    sid=m['sid'][ix]
    g,b,margin=margins(z,gt,actual,wrong)
    gp,bp,mp=margins(zp,gt,actual,wrong)
    g0,b0,m0=margins(z0,gt,actual,wrong)
    pred=np.abs(z-z.max(1,keepdims=True))<=1e-7
    prob=pred/pred.sum(1,keepdims=True)
    v=dict(gt_score=g,foil_score=b,margin=margin,initial_margin=m0,
           gt_update=g-gp,foil_update=b-bp,margin_update=margin-mp,
           gt_cumulative=g-g0,foil_cumulative=b-b0,margin_cumulative=margin-m0,
           actual_accuracy=prob[np.arange(n),actual],expected_accuracy=prob[np.arange(n),gt],
           gt_beats_foil=(margin>1e-7).astype(float)+.5*(np.abs(margin)<=1e-7),
           residual_update_norm=norm(f[good]-prev[good]),
           decision_update_energy=energy[good],random_update_energy=random_energy[good])
    for k,val in v.items(): r[k]=qmean(val,sid)
    mov=moving[good]; finite=np.isfinite(mov).all(1)
    if finite.any():
        mm=mov[finite]; ties=np.abs(mm-mm.max(1,keepdims=True))<=1e-7
        r['moving_actual_accuracy']=qmean((ties/ties.sum(1,keepdims=True))[np.arange(len(mm)),actual[finite]],sid[finite])
    else: r['moving_actual_accuracy']=None
    return r


def pair_record(base,q,qprev,q0,pair,m):
    c,w,foil=pair
    ok=np.isfinite(q[c]).all(1)&np.isfinite(q[w]).all(1)
    c,w,foil=c[ok],w[ok],foil[ok]
    r=dict(**base,n_pairs=len(c),n_questions=len(np.unique(m['sid'][c])))
    if not len(c): return r
    gt=m['expected_symbol'][c]
    sid=m['sid'][c]
    def extract(z):
        return z[c,gt],z[c,foil],z[w,gt],z[w,foil]
    now=extract(q); old=extract(qprev); initial=extract(q0)
    labels=('correct_gt','correct_foil','wrong_gt','wrong_foil')
    for i,k in enumerate(labels):
        r[k]=qmean(now[i],sid)
        r[k+'_update']=qmean(now[i]-old[i],sid)
        r[k+'_cumulative']=qmean(now[i]-initial[i],sid)
    mgc=now[0]-now[1]; mgw=now[2]-now[3]
    prevc=old[0]-old[1]; prevw=old[2]-old[3]
    initc=initial[0]-initial[1]; initw=initial[2]-initial[3]
    r.update(correct_margin=qmean(mgc,sid),wrong_margin=qmean(mgw,sid),
             margin_gap=qmean(mgc-mgw,sid),
             margin_gap_update=qmean((mgc-mgw)-(prevc-prevw),sid),
             margin_gap_cumulative=qmean((mgc-mgw)-(initc-initw),sid),
             gt_write_gap=qmean((now[0]-old[0])-(now[2]-old[2]),sid),
             foil_write_gap=qmean((now[3]-old[3])-(now[1]-old[1]),sid))
    return r


def final_stats(base,ids,qall,m,mask):
    # Heuristic signatures, not mutually exclusive mechanisms.
    good=mask[ids]&~m['correct'][ids]&np.isfinite(qall).all(axis=(0,2))
    ix=ids[good]
    r=dict(**base,n=len(ix),n_questions=len(np.unique(m['sid'][ix])))
    if not len(ix): return r
    z=qall[:,good,:]
    gt=m['expected_symbol'][ix]; ac=m['O'][ix]; j=np.arange(len(ix))
    g=z[:,j,gt]; b=z[:,j,ac]; margin=g-b
    cumulative=margin-margin[0]
    final=margin[-1]
    peak=margin.max(0)
    # Threshold in frozen anchor-score units; descriptive only.
    threshold=.1
    # Also compare cumulative write trajectories relative to embedding.
    gc=g-g[0]; bc=b-b[0]
    sig=dict(final_wrong_direction=final<-threshold,
             ever_gt_advantage=peak>threshold,
             gt_to_wrong_reversal=(peak>threshold)&(final<-threshold),
             gt_peak_then_drop=(gc.max(0)-gc[-1])>threshold,
             wrong_char_net_increase=bc[-1]>threshold,
             gt_char_net_increase=gc[-1]>threshold,
             gt_char_net_decrease=gc[-1]<-threshold,
             wrong_char_overtakes_cumulative=(cumulative.max(0)>threshold)&(cumulative[-1]<-threshold),
             never_gt_advantage=peak<=threshold)
    for k,v in sig.items(): r[k]=qmean(v.astype(float),m['sid'][ix])
    r['final_margin']=qmean(final,m['sid'][ix])
    r['mean_peak_margin']=qmean(peak,m['sid'][ix])
    r['mean_peak_to_final_drop']=qmean(peak-final,m['sid'][ix])
    return r


def aggregate(rows,keys):
    buckets=defaultdict(list)
    for r in rows: buckets[tuple(r[k] for k in keys)].append(r)
    out=[]
    for key,rs in sorted(buckets.items()):
        q=dict(zip(keys,key),n_repeats=len({r['repeat'] for r in rs}),n_split_directions=len(rs))
        for f in dict.fromkeys(k for r in rs for k in r):
            if f in keys or f in ('repeat','side'): continue
            vals=[r[f] for r in rs if f in r and isinstance(r[f],(int,float)) and np.isfinite(r[f])]
            if vals: q[f]=float(np.mean(vals))
        if 'n' in q and 'n_requested' in q: q['coverage']=q['n']/max(q['n_requested'],1)
        out.append(q)
    return out


def main():
    a=args(); root=Path(a.e5_dir); out=Path(a.output_dir)
    if out.resolve()==root.resolve(): raise RuntimeError('Use separate output directory')
    out.mkdir(parents=True,exist_ok=True)
    files=('dynamics_curve.csv','dynamics_by_split.csv','dynamics_pairs.csv',
           'dynamics_pairs_by_split.csv','dynamics_signatures.csv','dynamics_signatures_by_split.csv',
           'dynamics_basis.csv','dynamics_splits.json','dynamics_report.json','dynamics_trajectories.npz')
    if not a.overwrite and any((out/f).exists() for f in files): raise RuntimeError('Output exists; use --overwrite')
    cfg,rows,x,m=e6.load(root)
    layers=cfg['layers']
    if layers!=[-1]+list(range(len(layers)-1)): raise RuntimeError('Expected embedding + consecutive blocks')
    anchors=sorted(set(layers[max(1,int(np.ceil(d*(len(layers)-1))))] for d in a.depths))
    carriers=a.carriers.split(','); modes=a.modes.split(',')
    if not set(carriers)<=set(CARRIERS) or not set(modes)<=set(MODES): raise RuntimeError('Invalid carrier/mode')
    masks={'ALL':np.ones(len(rows),dtype=bool),'correct':m['correct'],'wrong':~m['correct'],
           **{g:m['group']==g for g in ('G1','G2','G3','G4')},
           **{g+'_wrong':(m['group']==g)&~m['correct'] for g in ('G2','G3','G4')}}
    splits=e6.build_splits(m,a)
    e6.save_json(out/'dynamics_splits.json',[v[2] for v in splits])
    plans=[]
    for aa,bb,info in splits:
        for side,train,test in [('a_to_b',aa,bb),('b_to_a',bb,aa)]:
            plans.append((info['repeat'],side,test,make_plans(m,train,test,a),pair_plan(rows,m,test)))
    curves=[]; pair_rows=[]; signatures=[]; basis_rows=[]; trajectories={}
    max_telescope=0.
    print(f'[E7] n={len(rows)} layers={layers[0]}..{layers[-1]} anchors={anchors} splits={len(plans)}',flush=True)
    for mode,carrier in itertools.product(modes,carriers):
        # Load only one mode/carrier into RAM. Do NOT L2-normalize each
        # layer/example: a changing normalization breaks residual additivity.
        f=np.asarray(x[MODES.index(mode),:,CARRIERS.index(carrier)],dtype=np.float32)
        print(f'[CARRIER] {mode}/{carrier}',flush=True)
        for rep,side,test,pp,pair in plans:
            ids=np.flatnonzero(test)
            for anchor in anchors:
                ai=layers.index(anchor)
                for regime in ('shared','strict'):
                    q=np.full((len(layers),len(rows),4),np.nan,dtype=np.float64)
                    moving=np.full_like(q,np.nan)
                    en=np.full((len(layers),len(rows)),np.nan,dtype=np.float64)
                    rand=np.full_like(en,np.nan)
                    for p in pp:
                        if p['regime']!=regime: continue
                        ix=p['ix']; cp=p['cp']; rels=p['rels']
                        b=fit(f[ai],cp,rels)
                        if b is None: continue
                        rng=np.random.default_rng(a.seed+rep*1009+p['s']*37+(p['d']+1)*113)
                        R=np.linalg.qr(rng.normal(size=b['U'].shape))[0]
                        states=f[:,ix].astype(np.float64)
                        q[:,ix]=(states-b['center'])@b['W']
                        # Direct projected residuals versus adjacent score
                        # differences: should agree to numerical precision.
                        diff=np.diff(states,axis=0)
                        error=float(np.max(np.abs(diff@b['W']-np.diff(q[:,ix],axis=0))))
                        max_telescope=max(max_telescope,error)
                        den=np.sum(diff*diff,axis=-1)
                        en[0,ix]=0.; rand[0,ix]=0.
                        en[1:,ix]=np.sum((diff@b['U'])**2,axis=-1)/np.maximum(den,1e-20)
                        rand[1:,ix]=np.sum((diff@R)**2,axis=-1)/np.maximum(den,1e-20)
                        basis_rows.append(dict(mode=mode,carrier=carrier,repeat=rep,side=side,anchor=anchor,
                            regime=regime,gt=REL[p['s']],excluded_selected=REL[p['d']] if p['d']>=0 else '',
                            donor_relations=';'.join(REL[t] for t in rels),n_test=len(ix),
                            anchor_scale=b['scale'],rank=b['rank'],singular_values=json.dumps(b['singular_values'])))
                        # Moving readout: independent layer-specific centroids
                        # on the same donors. Diagnostic, not an additive path.
                        for li,l in enumerate(layers):
                            fb=fit(f[li],cp,rels)
                            if fb is not None: moving[li,ix]=(states[li]-fb['center'])@fb['W']
                    common=dict(mode=mode,carrier=carrier,anchor=anchor,regime=regime,repeat=rep,side=side)
                    for li,l in enumerate(layers):
                        pi=max(li-1,0)
                        base=dict(**common,layer=l,depth=(l+1)/(len(layers)-1))
                        for name,mask in masks.items():
                            curves.append(write_curve_record(dict(**base,subset=name),ids,q[li,ids],q[pi,ids],q[0,ids],
                                f[li,ids],f[pi,ids],en[li,ids],rand[li,ids],m,mask,moving[li,ids]))
                        if regime=='shared':
                            pair_rows.append(pair_record(base,q[li],q[pi],q[0],pair,m))
                    for name,mask in masks.items():
                        if name=='correct': continue
                        signatures.append(final_stats(dict(**common,subset=name),ids,q[:,ids],m,mask))
                    # Preserve individual fixed-coordinate trajectories for
                    # the last-token carrier only; no hidden-width cache copy.
                    if carrier=='prompt_last':
                        key=f'{mode}_a{anchor}_{regime}_r{rep}_{side}'
                        trajectories[key+'_index']=ids.astype(np.int32)
                        trajectories[key+'_scores']=q[:,ids].astype(np.float32)
    base=('mode','carrier','anchor','regime')
    gc=aggregate(curves,(*base,'layer','depth','subset'))
    gp=aggregate(pair_rows,(*base,'layer','depth'))
    gs=aggregate(signatures,(*base,'subset'))
    for name,data in [('dynamics_by_split.csv',curves),('dynamics_curve.csv',gc),
                      ('dynamics_pairs_by_split.csv',pair_rows),('dynamics_pairs.csv',gp),
                      ('dynamics_signatures_by_split.csv',signatures),('dynamics_signatures.csv',gs),
                      ('dynamics_basis.csv',basis_rows)]:
        e6.write_csv(out/name,data)
    np.savez_compressed(out/'dynamics_trajectories.npz',**trajectories)
    report=dict(n_questions=len(set(m['sid'])),n_prompts=len(rows),layers=layers,anchors=anchors,
                sketch_dim=cfg['dim'],original_width=cfg['width'],max_projection_additivity_error=max_telescope,
                notes=['Fixed late-anchor class contrasts; arbitrary anchor-centered origin, use cumulative updates for early-state interpretation.',
                       'Scores are geometric, not logit margins; fixed anchor can miss earlier alternative encodings.',
                       'All residual changes are computed in the shared E5 random sketch from FP16 cache, not exact original residuals.',
                       'Gray/real/real-minus-gray use separately trained bases; cannot add their scores or interpret differences as causal effects.',
                       'Energy is fraction of squared residual-update norm in sketch, not original hidden-space energy or causal importance.',
                       'Shared regime excludes GT; strict additionally excludes chosen spatial semantics. Pair comparisons use shared coordinates.',
                       'Correct vs wrong unpaired margins use different foil definitions; compare matched G2 pairs for like-for-like differences.',
                       'Signature thresholds are descriptive and not calibrated causal categories; repeated splits overlap.'])
    e6.save_json(out/'dynamics_report.json',report)
    print(json.dumps(report,indent=2),flush=True)
    selected=set([-1,0,4,8,12,16,20,21,22,23,24,25,26,27,28,29,30,32,layers[-1]])
    def fmt(v): return 'NA' if v is None else f'{v:+.4f}'
    print('\n=== FIXED CHARACTER DYNAMICS: WRONG, PROMPT LAST, STRICT ===')
    print('mode anchor layer coverage gt foil margin gt_update foil_update margin_update actual_acc moving_acc decision_energy random_energy')
    for r in gc:
        if r['carrier']=='prompt_last' and r['regime']=='strict' and r['subset']=='wrong' and r['layer'] in selected:
            print(r['mode'],r['anchor'],r['layer'],*(fmt(r.get(k)) for k in
                ('coverage','gt_score','foil_score','margin','gt_update','foil_update','margin_update',
                 'actual_accuracy','moving_actual_accuracy','decision_update_energy','random_update_energy')))
    print('\n=== G2 MATCHED PAIRS: FIXED GT AND FOIL, PROMPT LAST ===')
    print('mode anchor layer n_questions correct_margin wrong_margin gap gap_update gt_write_gap foil_write_gap')
    for r in gp:
        if r['carrier']=='prompt_last' and r['layer'] in selected:
            print(r['mode'],r['anchor'],r['layer'],*(fmt(r.get(k)) for k in
                ('n_questions','correct_margin','wrong_margin','margin_gap','margin_gap_update','gt_write_gap','foil_write_gap')))
    print('\n=== WRONG TRAJECTORY SIGNATURES: PROMPT LAST, STRICT ===')
    print('mode anchor subset n reversal gt_drop wrong_increase gt_increase gt_decrease never_gt_advantage')
    for r in gs:
        if r['carrier']=='prompt_last' and r['regime']=='strict' and r['subset'] in ('wrong','G2_wrong','G3_wrong','G4_wrong'):
            print(r['mode'],r['anchor'],r['subset'],*(fmt(r.get(k)) for k in
                ('n','gt_to_wrong_reversal','gt_peak_then_drop','wrong_char_net_increase','gt_char_net_increase',
                 'gt_char_net_decrease','never_gt_advantage')))
    print(f'[DONE] {out}',flush=True)


if __name__=='__main__':
    main()
