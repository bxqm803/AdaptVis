#!/usr/bin/env python3
"""Decision Representation Formation Tracking (E5), AdaptVis llava16.

Track S=ground-truth relation, D=actual generated semantic decision,
O=actual generated answer symbol, using all E1 standard permutations.
Labels D/O are E1 native generation labels, including wrong answers.
Probe input: decoder block input (-1) and every block output; four carriers.
Fit separate held-out centroid readers on real, gray and real-minus-gray
features. Image AND mapping folds are disjoint between train and test.
Conditional reads use true S/O/D as diagnostic strata, not deployable
predictions. Pair tests compare assignments on the same image/question,
within the same held-out mapping fold and reader stratum.
No steering. Readability/onset is not proof of causal origin or ordering.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import eval_qwen3b_coco_paired_randmap_invariance_v1 as e1
import eval_qwen3b_coco_spatial_decision_tracking_v1 as e2

REL = e1.REL
LETTERS = e1.LETTERS
CARRIERS = ('visual_mean','object_pair','option_mean','prompt_last')
MODES = ('real','gray','real_minus_gray')
TASKS = {
    'S': ('S', ()),
    'D': ('D', ()),
    'O': ('O', ()),
    'D_given_S': ('D', ('S',)),
    'O_given_S': ('O', ('S',)),
    'D_given_S_O': ('D', ('S','O')),
    'O_given_S_D': ('O', ('S','D')),
}
FILES = ('formation_config.json','formation_meta.json','features.npy',
         'completed.jsonl','formation_audit.json','folds.json',
         'formation_curve.csv','formation_pairs.csv','formation_transition.csv','formation_report.json',
         'probe_scores.npy','data_audit.json')


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','extract','probe'],default='all')
    p.add_argument('--e1-dir',default='output/di_e1_all440')
    p.add_argument('--e2-dir',default='output/di_e2_tracking')
    p.add_argument('--output-dir',default='output/di_e5_formation')
    p.add_argument('--data-root',default='data')
    p.add_argument('--prompt-jsonl',default='prompts/COCO_QA_two_obj_with_answer_four_options.jsonl')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--limit',type=int,default=0,help='0=all E2 samples; all 24 mappings per selected sample')
    p.add_argument('--projection-dim',type=int,default=256,help='Fixed shared Gaussian sketch; 0=full hidden width')
    p.add_argument('--image-folds',type=int,default=3)
    p.add_argument('--mapping-folds',type=int,default=3)
    p.add_argument('--min-class-rows',type=int,default=8)
    p.add_argument('--min-class-images',type=int,default=3)
    p.add_argument('--probe-seed',type=int,default=17)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    if min(a.limit,a.projection_dim)<0 or min(a.image_folds,a.mapping_folds)<2:
        p.error('Invalid limit/projection/fold count')
    if min(a.min_class_rows,a.min_class_images)<1: p.error('Invalid support threshold')
    if a.resume and a.overwrite: p.error('Choose resume or overwrite')
    if a.phase=='probe' and (a.resume or a.overwrite):
        p.error('Probe phase reuses complete cache and replaces only probe outputs')
    return a


def write_csv(path,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def option_positions(tokenizer,ids,reference_end,mapping):
    # Decode the ASCII mapping suffix token by token to retain exact token
    # boundaries. Verify all four rows against the actual E1 mapping.
    pieces=[tokenizer.decode([int(t)],skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)
            for t in ids[reference_end+1:]]
    text=''.join(pieces)
    spans=list(re.finditer(r'(?m)^[ \t]*([ABCD])[ \t]*=[ \t]*(left|right|above|below)[ \t]*(?=\r?$)',text))
    found={m.group(2):m.group(1) for m in spans}
    if len(spans)!=4 or found!=mapping:
        raise RuntimeError(f'Could not locate exact mapping rows: {found} != {mapping}; suffix={text!r}')
    edges=np.concatenate(([0],np.cumsum([len(t) for t in pieces])))
    ix=[]
    for m in spans:
        ix.extend(reference_end+1+i for i in range(len(pieces))
                  if edges[i]<m.end() and edges[i+1]>m.start())
    ix=sorted(set(ix))
    if not ix or ix[-1]>=len(ids)-1: raise RuntimeError('Invalid mapping token positions')
    return ix


class Capture:
    def __init__(self,run,projection_dim,seed):
        self.run=run
        self.layers=[-1]+list(range(len(run.layers)))
        self.width=int(run.model.get_input_embeddings().weight.shape[1])
        self.dim=projection_dim or self.width
        if self.dim>self.width: raise ValueError('projection exceeds hidden width')
        self.projection=None
        if projection_dim and self.dim!=self.width:
            rng=np.random.default_rng(seed)
            P=rng.standard_normal((self.width,self.dim)).astype(np.float32)/np.sqrt(self.dim)
            self.projection=torch.as_tensor(P,device=run.device,dtype=torch.float32)
        tok=run.processor.tokenizer
        self.visual_id=tok.convert_tokens_to_ids('<|image_pad|>')
        if self.visual_id is None or self.visual_id==tok.unk_token_id:
            raise RuntimeError('Cannot resolve Qwen image token ID')

    def positions(self,batch,m,mp):
        ids=batch['input_ids'][0].tolist()
        s,r=self.run.pos(batch,m)
        v=[i for i,t in enumerate(ids) if t==self.visual_id]
        if not v or not (max(v)<s<r<len(ids)-1): raise RuntimeError('Unexpected image/object positions')
        o=option_positions(self.run.processor.tokenizer,ids,r,mp)
        return (s,r,v,o)

    def forward(self,batch,mp,gt,pos):
        run=self.run
        s,r,vi,oi=pos
        seq=int(batch['input_ids'].shape[1])
        vi=torch.tensor(vi,device=run.device,dtype=torch.long)
        oi=torch.tensor(oi,device=run.device,dtype=torch.long)
        states={}; handles=[]
        def save(l,h):
            if l in states or h.ndim!=3 or tuple(h.shape[:2])!=(1,seq):
                raise RuntimeError(f'Invalid capture shape or repeated hook at {l}')
            h=h[0]
            states[l]=torch.stack((
                h.index_select(0,vi).float().mean(0),
                h[s].float()-h[r].float(),
                h.index_select(0,oi).float().mean(0),
                h[-1].float(),
            )).detach()
        def pre(mod,inp,kw):
            h=kw.get('hidden_states')
            if h is None: h=inp[0]
            save(-1,h)
        def hook(l):
            def f(mod,inp,out): save(l,run.traj.first_tensor(out))
            return f
        try:
            handles.append(run.layers[0].register_forward_pre_hook(pre,with_kwargs=True))
            for l,b in enumerate(run.layers): handles.append(b.register_forward_hook(hook(l)))
            with torch.inference_mode():
                o=run.model(**batch,use_cache=False,return_dict=True)
                if sorted(states)!=self.layers: raise RuntimeError('Missing layer captures')
                z=torch.stack([states[l] for l in self.layers])
                if self.projection is not None: z=z@self.projection
                score=e1.logit_record(o.logits[0,-1].detach().float().cpu().numpy(),run.ids,mp,gt)
                return z.cpu().numpy(),score
        finally:
            for h in handles: h.remove()


def sample_metadata(meta,read,by):
    rows=[]
    for m in meta:
        p=read[m['sid']]
        for cid,r in sorted(by[m['sid']].items()):
            if r['pred_relation'] not in REL or r['pred_letter'] not in LETTERS:
                raise RuntimeError('E1 output not parsed')
            if r['mapping'][r['pred_relation']]!=r['pred_letter']:
                raise RuntimeError('E1 output mapping mismatch')
            rows.append(dict(index=len(rows),sid=int(m['sid']),image_id=str(m['image_id']),
                group=p['group'],behavior_group=p['behavior_group'],
                S=m['gt'],D=r['pred_relation'],O=r['pred_letter'],
                expected_symbol=r['mapping'][m['gt']],condition_id=cid,
                mapping=r['mapping'],correct=bool(r['correct']),
                e1_restricted=r['restricted_pred_relation']))
    return rows


def extract(a,out):
    import analyze_coco_centroid_generation_step1_v4 as base
    import eval_coco_multilayer_relation_trajectory_repair_v1 as traj
    import eval_qwen_coco_randmap_late_spatial_deconfound_quick as rm
    root=Path(a.e2_dir)
    if out.resolve() in (root.resolve(),Path(a.e1_dir).resolve()):
        raise RuntimeError('Use separate E5 output directory')
    cfg=json.loads((root/'readout_config.json').read_text())
    for k in ('model','attn_impl','seed','gray_value'): setattr(a,k,cfg[k])
    a.max_samples=0
    if e1.sha256(Path(a.e1_dir)/'runs.jsonl')!=cfg['e1_sha256']:
        raise RuntimeError('E1 runs changed since E2')
    two=base.import_two_object_module()
    meta,recs,by,audit=e2.data(a,out,base,traj,rm,two)
    for k in ('prompt_sha256','annotation_sha256'):
        if audit[k]!=cfg[k]: raise RuntimeError(f'Data mismatch {k}')
    readrows=e1.read_rows(root/'readout.jsonl')
    read={r['sid']:r for r in readrows}
    if len(read)!=len(readrows) or set(read)!={m['sid'] for m in meta} or set(read)!=set(cfg['selected_sids']):
        raise RuntimeError('Require full matching E2 readout')
    chosen=e2.cap_groups(readrows,a.limit,a.seed)
    selected={r['sid'] for r in chosen}
    meta=sorted((m for m in meta if m['sid'] in selected),key=lambda m:m['sid'])
    rows=sample_metadata(meta,read,by)
    if not rows: raise RuntimeError('No samples')
    settings=dict(version=1,e1_sha256=cfg['e1_sha256'],e2_readout_sha256=e1.sha256(root/'readout.jsonl'),
                  e2_config_sha256=e1.sha256(root/'readout_config.json'),
                  model=a.model,attn_impl=a.attn_impl,gray_value=a.gray_value,seed=a.seed,
                  projection_dim=a.projection_dim,selected_sids=[m['sid'] for m in meta],
                  n_rows=len(rows),carriers=list(CARRIERS),modes=list(MODES))
    config_path=out/'formation_config.json'
    if a.resume:
        old=json.loads(config_path.read_text())
        if old['settings']!=settings: raise RuntimeError('Cache configuration mismatch')
        if json.loads((out/'formation_meta.json').read_text())!=rows: raise RuntimeError('Cached metadata differs')
    elif a.overwrite:
        for name in FILES:
            if name!='data_audit.json': (out/name).unlink(missing_ok=True)
    elif any((out/n).exists() for n in FILES if n!='data_audit.json'):
        raise RuntimeError('Existing E5 outputs; use --resume or --overwrite')
    run=e2.Runner(a,base,rm,traj,two)
    cap=Capture(run,a.projection_dim,a.seed+8321)
    shape=(len(MODES),len(cap.layers),len(CARRIERS),len(rows),cap.dim)
    manifest=dict(settings=settings,layers=cap.layers,width=cap.width,dim=cap.dim,shape=list(shape),dtype='float16')
    if a.resume:
        if old!=manifest: raise RuntimeError('Feature shape/configuration mismatch')
        feats=np.load(out/'features.npy',mmap_mode='r+')
        if feats.shape!=shape or feats.dtype!=np.float16: raise RuntimeError('Cache array mismatch')
    else:
        e1.json_write(config_path,manifest)
        e1.json_write(out/'formation_meta.json',rows)
        feats=np.lib.format.open_memmap(out/'features.npy',mode='w+',dtype=np.float16,shape=shape)
    done_rows=e1.read_rows(out/'completed.jsonl')
    done={r['sid'] for r in done_rows}
    if len(done)!=len(done_rows) or not done<=selected: raise RuntimeError('Invalid completion log')
    indices=defaultdict(list)
    for r in rows: indices[r['sid']].append(r)
    print(f'[EXTRACT] samples={len(meta)} prompts={len(rows)} layers={cap.layers[0]}..{cap.layers[-1]} dim={cap.dim} cache={np.prod(shape)*2/2**30:.2f} GiB',flush=True)
    try:
        for m in tqdm(meta,desc='Decision formation features',initial=0):
            sid=m['sid']
            if sid in done: continue
            agree=0; native=0; prefix_diff=0.; prev=None; prevpos=None; first=None
            with run.rm.make_real_image(recs[sid]) as im,run.gray(im) as gray:
                for row in indices[sid]:
                    r=by[sid][row['condition_id']]; mp=r['mapping']; j=row['index']
                    rb,gb=run.batch(im,r['prompt']),run.batch(gray,r['prompt'])
                    e2.assert_same_inputs(rb,gb)
                    pos=cap.positions(rb,m,mp)
                    if prev is not None: e2.prefix_audit(prev,rb,prevpos,pos[:2])
                    prev,prevpos=rb,pos[:2]
                    real,rr=cap.forward(rb,mp,m['gt'],pos)
                    g,_=cap.forward(gb,mp,m['gt'],pos)
                    # Difference computed before FP16 caching, not from rounded caches.
                    stack=np.stack([real,g,real-g])
                    if not np.isfinite(stack).all() or np.max(np.abs(stack))>65504:
                        raise RuntimeError('Feature overflow/nonfinite')
                    if first is None: first=stack[:,:,:2].copy()
                    else: prefix_diff=max(prefix_diff,float(np.max(np.abs(stack[:,:,:2]-first))))
                    feats[:,:,:,j,:]=stack.astype(np.float16)
                    agree+=int(rr['restricted_pred_relation']==row['e1_restricted'])
                    native+=int(rr['restricted_pred_relation']==row['D'])
            feats.flush()
            item=dict(sid=sid,n=len(indices[sid]),e1_restricted_agree=agree,e1_native_agree=native,
                      max_prefix_feature_diff=prefix_diff)
            e1.append_row(out/'completed.jsonl',item); done_rows.append(item)
    finally:
        feats.flush()
        total=sum(r['n'] for r in done_rows)
        summary=dict(n=len(done_rows),expected=len(meta),n_prompts=total,expected_prompts=len(rows),
            e1_restricted_agreement=sum(r['e1_restricted_agree'] for r in done_rows)/total if total else None,
            e1_native_agreement=sum(r['e1_native_agree'] for r in done_rows)/total if total else None,
            max_prefix_feature_diff=max((r['max_prefix_feature_diff'] for r in done_rows),default=None))
        e1.json_write(out/'formation_audit.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
    del feats,cap,run
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def unit_rows(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def make_folds(values,k,seed):
    keys=sorted(set(values))
    if k>len(keys): raise RuntimeError('Too many folds')
    rng=np.random.default_rng(seed)
    rng.shuffle(keys)
    return {v:i%k for i,v in enumerate(keys)}


def labels_and_plans(a,rows,out):
    S=np.array([REL.index(r['S']) for r in rows])
    D=np.array([REL.index(r['D']) for r in rows])
    O=np.array([LETTERS.index(r['O']) for r in rows])
    labels=dict(S=S,D=D,O=O)
    images=[r['image_id'] for r in rows]
    mapping=[r['condition_id'] for r in rows]
    imap=make_folds(images,a.image_folds,a.probe_seed)
    mmap=make_folds(mapping,a.mapping_folds,a.probe_seed+1)
    image_fold=np.array([imap[x] for x in images])
    map_fold=np.array([mmap[x] for x in mapping])
    _,image_codes=np.unique(images,return_inverse=True)
    sids=np.array([r['sid'] for r in rows])
    e1.json_write(out/'folds.json',dict(image_folds=imap,mapping_folds=mmap,
                                        probe_seed=a.probe_seed,
                                        min_class_rows=a.min_class_rows,min_class_images=a.min_class_images))
    plans={}
    for name,(target,conds) in TASKS.items():
        y=labels[target]
        strata=np.zeros(len(rows),dtype=int)
        for c in conds: strata=4*strata+labels[c]
        entries=[]
        # Cartesian cross-fitting: each test row is predicted exactly once.
        # Exclude ALL images in the test image fold and ALL mappings in the
        # test mapping fold, including their nonintersecting rows.
        for i,j in itertools.product(range(a.image_folds),range(a.mapping_folds)):
            tr=(image_fold!=i)&(map_fold!=j)
            te=(image_fold==i)&(map_fold==j)
            for st in np.unique(strata[te]):
                ti=np.flatnonzero(tr&(strata==st))
                ei=np.flatnonzero(te&(strata==st))
                cls=[]; ci=[]
                for c in range(4):
                    ix=ti[y[ti]==c]
                    if len(ix)>=a.min_class_rows and len(np.unique(image_codes[ix]))>=a.min_class_images:
                        cls.append(c); ci.append(ix)
                # A one-class stratum cannot distinguish decisions.
                if len(cls)<2: continue
                counts=[len(ix) for ix in ci]
                entries.append((ei,np.array(cls,dtype=int),ci,cls[int(np.argmax(counts))]))
        pair_groups=defaultdict(list)
        if target!='S':
            for j in range(len(rows)):
                # Same question + same mapping fold + same conditional stratum.
                pair_groups[int(sids[j]),int(map_fold[j]),int(strata[j])].append(j)
        left=[]; right=[]
        for ix in pair_groups.values():
            for u,v in itertools.combinations(ix,2):
                if y[u]!=y[v]: left.append(u); right.append(v)
        plans[name]=dict(y=y,strata=strata,entries=entries,
                         u=np.array(left,dtype=int),v=np.array(right,dtype=int),sids=sids)
    return plans


def predict(x,plan):
    # Same class-balanced centered cosine centroid readout at every layer,
    # carrier, and mode. No in-sample test fitting or hyperparameter search.
    scores=np.full((len(x),4),np.nan,dtype=np.float32)
    prior=np.full(len(x),-1,dtype=int)
    for ei,cls,ci,majority in plan['entries']:
        centers=np.stack([x[ix].mean(axis=0) for ix in ci])
        origin=centers.mean(axis=0)
        dirs=unit_rows(centers-origin)
        test=unit_rows(x[ei]-origin)
        scores[np.ix_(ei,cls)]=test@dirs.T
        prior[ei]=majority
    return scores,prior


def score_metrics(scores,prior,plan,mask):
    y=plan['y']; strata=plan['strata']
    valid=mask&np.isfinite(scores[np.arange(len(y)),y])
    n=int(valid.sum()); requested=int(mask.sum())
    if not n:
        return dict(n_requested=requested,n=0,coverage=0.,accuracy=None,
                    balanced_accuracy=None,balanced_chance=None,prior_accuracy=None)
    pred=np.argmax(np.where(np.isfinite(scores),scores,-np.inf),axis=1)
    hit=pred==y; chance=1/np.maximum(np.isfinite(scores).sum(1),1)
    # Macro over available (conditional stratum, class), not over mappings.
    keys=4*strata+y
    cells=[valid&(keys==k) for k in np.unique(keys[valid])]
    return dict(n_requested=requested,n=n,coverage=n/max(requested,1),
                accuracy=float(hit[valid].mean()),
                balanced_accuracy=float(np.mean([hit[c].mean() for c in cells])),
                balanced_chance=float(np.mean([chance[c].mean() for c in cells])),
                prior_accuracy=float((prior[valid]==y[valid]).mean()))


def pair_metrics(scores,plan,mask):
    u,v=plan['u'],plan['v']; y=plan['y']
    if not len(u): return None
    requested=mask[u]&mask[v]
    # Compare true assignment versus swapped labels with the SAME trained
    # reader. Equal scores count as 1/2, rather than an arbitrary tie break.
    delta=scores[u,y[u]]+scores[v,y[v]]-scores[u,y[v]]-scores[v,y[u]]
    valid=requested&np.isfinite(delta)
    n=int(valid.sum()); total=int(requested.sum())
    if not n:
        return dict(n_requested_pairs=total,n_pairs=0,coverage=0.,
                    pair_accuracy=None,tie_rate=None,mean_assignment_gap=None)
    d=delta[valid]
    hit=(d>1e-7).astype(float)+.5*(np.abs(d)<=1e-7)
    # Equal question weighting in addition to ordinary pair weighting.
    ids=plan['sids'][u[valid]]
    _,inv=np.unique(ids,return_inverse=True)
    question_hit=np.bincount(inv,weights=hit)/np.bincount(inv)
    return dict(n_requested_pairs=total,n_pairs=n,coverage=n/max(total,1),
                n_questions=len(question_hit),question_pair_accuracy=float(question_hit.mean()),
                pair_accuracy=float(hit.mean()),tie_rate=float((np.abs(d)<=1e-7).mean()),
                mean_assignment_gap=float(d.mean()))


def transition_metrics(scores,actual,expected,mask):
    # Compare scores of the actually chosen wrong candidate and the
    # ground-truth candidate in the SAME held-out reader.
    i=np.arange(len(actual))
    requested=mask&(actual!=expected)
    valid=requested&np.isfinite(scores[i,actual])&np.isfinite(scores[i,expected])
    d=(scores[i,actual]-scores[i,expected])[valid]
    n=int(valid.sum()); total=int(requested.sum())
    return dict(n_requested=total,n=n,coverage=n/max(total,1),
                actual_minus_expected=float(d.mean()) if n else None,
                actual_wins=float(np.mean((d>1e-7)+.5*(np.abs(d)<=1e-7))) if n else None,
                expected_wins=float(np.mean((d<-1e-7)+.5*(np.abs(d)<=1e-7))) if n else None,
                tie_rate=float(np.mean(np.abs(d)<=1e-7)) if n else None)


def probe(a,out):
    cfg=json.loads((out/'formation_config.json').read_text())
    rows=json.loads((out/'formation_meta.json').read_text())
    done=e1.read_rows(out/'completed.jsonl')
    wanted=set(cfg['settings']['selected_sids'])
    if len(done)!=len(wanted) or {r['sid'] for r in done}!=wanted:
        raise RuntimeError('Complete feature extraction first')
    if len(rows)!=cfg['settings']['n_rows'] or any(r['index']!=i for i,r in enumerate(rows)):
        raise RuntimeError('Invalid cached metadata')
    x=np.load(out/'features.npy',mmap_mode='r')
    if list(x.shape)!=cfg['shape'] or x.dtype!=np.float16:
        raise RuntimeError('Invalid cached feature array')
    plans=labels_and_plans(a,rows,out)
    layers=cfg['layers']
    groups=np.array([r['group'] for r in rows])
    correct=np.array([r['correct'] for r in rows],dtype=bool)
    masks={'ALL':np.ones(len(rows),dtype=bool),'correct':correct,'wrong':~correct,
           **{g:groups==g for g in ('G1','G2','G3','G4')}}
    # OOF score tensor retains the entire candidate trajectory, not just
    # aggregate accuracy. Last axis is REL or LETTERS in the declared order.
    scores_cache=np.lib.format.open_memmap(out/'probe_scores.npy',mode='w+',dtype=np.float16,
                  shape=(len(MODES),len(layers),len(CARRIERS),len(TASKS),len(rows),4))
    curves=[]; pair_curves=[]; transitions=[]
    expected_S=plans['S']['y']
    expected_O=np.array([LETTERS.index(r['expected_symbol']) for r in rows])
    jobs=list(itertools.product(range(len(MODES)),range(len(layers)),range(len(CARRIERS))))
    for mi,li,ci in tqdm(jobs,desc='Cross-fitted formation readers'):
        # Per-example normalization, no test-population normalization/fitting.
        f=unit_rows(np.asarray(x[mi,li,ci],dtype=np.float32))
        for ti,(task,plan) in enumerate(plans.items()):
            z,prior=predict(f,plan)
            scores_cache[mi,li,ci,ti]=z.astype(np.float16)
            base=dict(mode=MODES[mi],layer=layers[li],carrier=CARRIERS[ci],task=task)
            if task in ('D','D_given_S','D_given_S_O','O','O_given_S','O_given_S_D'):
                expected=expected_S if TASKS[task][0]=='D' else expected_O
                for name in ('ALL','G1','G2','G3','G4'):
                    transitions.append(dict(**base,subset=name,**transition_metrics(z,plan['y'],expected,masks[name]&~correct)))
            for name,mask in masks.items():
                curves.append(dict(**base,subset=name,**score_metrics(z,prior,plan,mask)))
                # Separate correct/wrong masks cannot test switching pairs.
                # G2 (same spatial readout, switching decisions) is central.
                if name in ('ALL','G1','G2','G3','G4'):
                    p=pair_metrics(z,plan,mask)
                    if p is not None: pair_curves.append(dict(**base,subset=name,**p))
    scores_cache.flush()
    write_csv(out/'formation_curve.csv',curves)
    write_csv(out/'formation_pairs.csv',pair_curves)
    write_csv(out/'formation_transition.csv',transitions)
    selected=set([-1,0,4,8,12,16,20,23,26,27,28,29,32,layers[-1]])
    display=[r for r in curves if r['carrier']=='prompt_last' and r['subset']=='ALL'
             and r['mode'] in ('real','real_minus_gray') and r['layer'] in selected]
    report=dict(n_samples=len(wanted),n_prompts=len(rows),image_folds=a.image_folds,mapping_folds=a.mapping_folds,
                groups=dict(Counter(r['group'] for r in rows)),layers=layers,carriers=list(CARRIERS),
                modes=list(MODES),tasks=list(TASKS),relation_order=list(REL),letter_order=list(LETTERS),
                score_axes=['mode','layer','carrier','task','metadata_index','class'],
                audit=json.loads((out/'formation_audit.json').read_text()),
                prompt_last_selected=display,
                wrong_candidate_selected=[r for r in transitions if r['carrier']=='prompt_last' and r['mode'] in ('real','real_minus_gray') and r['subset']=='ALL' and r['task'] in ('D','O') and r['layer'] in selected],
                caveats=['Centroid readout is descriptive; onset depends on reader sensitivity.',
                         'D/O targets are final native generation labels, not independent intermediate decisions.',
                         'Conditioning on actual labels is an oracle analysis, not an inference method.',
                         'Gray receives the same real-output labels; it is not text-only.',
                         'Mapping itself constrains D given O and O given D; conditional readability alone cannot prove independent decision states.',
                         'Pair tests are within the same held-out mapping fold; pairs are correlated.',
                         'Fixed random sketch can reduce readout sensitivity; use projection-dim 0 for full-width confirmation.'])
    e1.json_write(out/'formation_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('prompt_last_selected','wrong_candidate_selected','layers')},indent=2),flush=True)
    print('\n=== PROMPT-LAST READOUT (balanced accuracy; chance and coverage in CSV) ===')
    print('mode layer '+' '.join(f'{t:>13s}' for t in TASKS))
    index={(r['mode'],r['layer'],r['task']):r for r in display}
    for mode in ('real','real_minus_gray'):
        for l in sorted(set(layers)&selected):
            vals=[index[mode,l,t]['balanced_accuracy'] for t in TASKS]
            print(f'{mode:15s} {l:3d} '+' '.join(f'{v:13.4f}' if v is not None else f'{"NA":>13s}' for v in vals))
    print('\n=== WRONG ANSWERS: ACTUAL CANDIDATE VS GT CANDIDATE (held-out reader) ===')
    print('mode layer task n coverage actual_wins actual_minus_expected')
    for r in report['wrong_candidate_selected']:
        if r['n']:
            print(f"{r['mode']:15s} {r['layer']:3d} {r['task']:2s} {r['n']:5d} "
                  f"{r['coverage']:.3f} {r['actual_wins']:.4f} {r['actual_minus_expected']:+.4f}",flush=True)
    print('\n=== G2 STRICT CONDITIONAL PAIR ASSIGNMENT (chance=.5) ===')
    print('mode carrier layer task n_pairs accuracy tie_rate')
    for r in pair_curves:
        if r['subset']=='G2' and r['task'] in ('D_given_S_O','O_given_S_D') and r['layer'] in selected and r['carrier'] in ('object_pair','prompt_last') and r['mode'] in ('real','real_minus_gray'):
            if r['pair_accuracy'] is not None:
                print(f"{r['mode']:15s} {r['carrier']:12s} {r['layer']:3d} {r['task']:13s} "
                      f"{r['n_pairs']:5d} {r['pair_accuracy']:.4f} {r['tie_rate']:.4f}",flush=True)


def main():
    a=args(); out=Path(a.output_dir)
    if out.resolve() in (Path(a.e1_dir).resolve(),Path(a.e2_dir).resolve()):
        raise RuntimeError('Use separate E5 output directory')
    out.mkdir(parents=True,exist_ok=True)
    if a.phase in ('all','extract'): extract(a,out)
    if a.phase in ('all','probe'): probe(a,out)


if __name__=='__main__':
    main()
