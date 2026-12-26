#!/usr/bin/env python3
"""E8: Spatial-to-character computational decomposition, Qwen2.5-VL.

Reuses E1/E2 data and frozen synthetic spatial basis. Full-width decision
basis fitted ONLY on correct donor prompts from disjoint images/maps and
relations other than recipient GT (same basis for G2 paired prompts).
All decoder blocks/heads. Natural writing and +/- object-pair perturbations.
No image flipping. Last-query attention: actual A, repeated GQA V, per-head
O-projection slices. Routing/value central contrast is an algebraic
decomposition, not path-specific causal mediation. Explicit residual and
AV rounding terms; no normalized-per-layer states in the additive analysis.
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
import eval_qwen3b_coco_decision_geometry_tracking_v1 as e6

REL,LETTERS=e1.REL,e1.LETTERS
REGIONS=('visual','object_anchors','option_A','option_B','option_C','option_D','last','other')


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','basis','trace','summary'],default='all')
    p.add_argument('--e1-dir',default='output/di_e1_all440')
    p.add_argument('--e2-dir',default='output/di_e2_tracking')
    p.add_argument('--output-dir',default='output/di_e8_computation')
    p.add_argument('--data-root',default='data')
    p.add_argument('--prompt-jsonl',default='prompts/COCO_QA_two_obj_with_answer_four_options.jsonl')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--limit',type=int,default=40,help='Total test questions, stratified by group/GT')
    p.add_argument('--groups',default='G1,G2,G3,G4')
    p.add_argument('--donors-per-cell',type=int,default=8)
    p.add_argument('--anchor-depths',default='0.90,1.0')
    p.add_argument('--source-layers',default='20,23,26')
    p.add_argument('--alphas',default='1,5')
    p.add_argument('--split-seed',type=int,default=17)
    p.add_argument('--random-control',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    a.sources=sorted(set(int(t) for t in a.source_layers.split(',')))
    a.doses=sorted(set(float(t) for t in a.alphas.split(',')))
    a.depths=sorted(set(float(t) for t in a.anchor_depths.split(',')))
    if a.limit<1 or a.donors_per_cell<3 or not a.sources or min(a.sources)<0: p.error('Invalid sample/source counts')
    if not a.doses or any(not np.isfinite(x) or x<=0 for x in a.doses): p.error('Invalid alphas')
    if not a.depths or any(not 0<x<=1 for x in a.depths): p.error('Invalid anchors')
    if not set(a.groups.split(','))<={'G1','G2','G3','G4'}: p.error('Invalid groups')
    if a.resume and a.overwrite: p.error('Choose resume or overwrite')
    return a


def norm(x): return float(np.linalg.norm(x))
def unit(x): return x/max(norm(x),1e-12)
def cpu(t): return t.detach().float().cpu().numpy().copy()
def proj(x,w): return x.float()@w
def margin(score,gt,foil): return float(score['semantic_logits'][gt]-score['semantic_logits'][foil])
def atomic_npz(path,**kw):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**kw)
    tmp.replace(path)


def select(a,meta,read,by):
    # One deterministic crossed image/mapping holdout, chosen before
    # inspecting E8 activations. Use all available E1 conditions to select.
    rng=np.random.default_rng(a.split_seed)
    images=np.array(sorted({str(m['image_id']) for m in meta}))
    images=rng.permutation(images); train_i=set(images[:len(images)//2].tolist())
    maps=rng.permutation(sorted(next(iter(by.values()))))
    train_p=set(maps[:len(maps)//2].tolist())
    train=[m for m in meta if str(m['image_id']) in train_i]
    test=[m for m in meta if str(m['image_id']) not in train_i]
    donors=[]; donor_shortfalls=[]
    for s,o in itertools.product(REL,LETTERS):
        cand=[(m,r) for m in train if m['gt']==s for r in by[m['sid']].values()
              if r['condition_id'] in train_p and r['correct'] and r['pred_letter']==o
              and r['restricted_pred_relation']==s]
        rng.shuffle(cand); used=set(); cell=[]
        # Round-robin mappings to avoid a cell supported by only one mapping.
        per=defaultdict(list)
        for m,r in cand: per[r['condition_id']].append((m,r))
        while len(cell)<a.donors_per_cell:
            added=False
            for cid in rng.permutation(sorted(per)):
                while per[cid]:
                    m,r=per[cid].pop()
                    im=str(m['image_id'])
                    if im in used: continue
                    used.add(im); cell.append((m,r)); added=True; break
                if len(cell)>=a.donors_per_cell: break
            if not added: break
        if len(cell)<3 or len({r['condition_id'] for m,r in cell})<2:
            donor_shortfalls.append(dict(S=s,O=o,n=len(cell),n_mappings=len({r['condition_id'] for m,r in cell})))
            continue
        donors.extend(dict(sid=m['sid'],condition_id=r['condition_id'],S=s,O=o) for m,r in cell)
    candidates=defaultdict(list)
    for m in test:
        sid=m['sid']; p=read[sid]; g=p['group']; gt=m['gt']
        if g not in a.groups.split(','): continue
        rr=sorted([r for r in by[sid].values() if r['condition_id'] not in train_p],key=lambda r:r['condition_id'])
        if g=='G2':
            # Both true and actual wrong symbols fixed across the pair.
            # Uniform random eligible pair, not maximal final margin.
            pairs=[]
            for c,w in itertools.product(rr,repeat=2):
                foil=w['pred_relation']
                if not c['correct'] or w['correct'] or foil==gt: continue
                if c['restricted_pred_relation']!=gt or w['restricted_pred_relation']!=foil: continue
                if any(c['mapping'][r]!=w['mapping'][r] for r in (gt,foil)): continue
                if margin(c,gt,foil)<=0 or margin(w,gt,foil)>=0: continue
                pairs.append((c,w,foil))
            if not pairs: continue
            c,w,foil=pairs[int(rng.integers(len(pairs)))]
            prompts=[dict(side='correct',condition_id=c['condition_id']),dict(side='wrong',condition_id=w['condition_id'])]
        else:
            if not rr: continue
            r=rr[int(rng.integers(len(rr)))]
            foil=r['pred_relation'] if not r['correct'] else max((t for t in REL if t!=gt),key=lambda t:r['semantic_logits'][t])
            prompts=[dict(side='single',condition_id=r['condition_id'])]
        candidates[g,gt].append(dict(sid=sid,group=g,gt=gt,foil=foil,prompts=prompts))
    for v in candidates.values(): rng.shuffle(v)
    picked=[]; groups=a.groups.split(',')
    # Group-balanced round robin, with relation rotation within each group.
    turn=Counter()
    while len(picked)<a.limit:
        changed=False
        for g in groups:
            for _ in REL:
                s=REL[turn[g]%len(REL)]; turn[g]+=1
                if candidates[g,s]:
                    picked.append(candidates[g,s].pop()); changed=True; break
            if len(picked)>=a.limit: break
        if not changed: break
    if not picked: raise RuntimeError('No eligible held-out questions')
    return dict(train_images=sorted(train_i),train_mappings=sorted(train_p),donors=donors,
                test=sorted(picked,key=lambda p:p['sid']),requested=a.limit,donor_shortfalls=donor_shortfalls,
                eligible_remaining={f'{g}/{s}':len(v) for (g,s),v in candidates.items()})


def positions(run,batch,m,mp):
    ids=batch['input_ids'][0].tolist(); s,r=run.pos(batch,m); n=len(ids)
    tok=run.processor.tokenizer
    vis=tok.convert_tokens_to_ids('<|image_pad|>')
    parts=[tok.decode([int(t)],skip_special_tokens=False,clean_up_tokenization_spaces=False) for t in ids[r+1:]]
    text=''.join(parts)
    spans=list(re.finditer(r'(?m)^[ \t]*([ABCD])[ \t]*=[ \t]*(left|right|above|below)[ \t]*(?=\r?$)',text))
    if len(spans)!=4 or {x.group(2):x.group(1) for x in spans}!=mp:
        raise RuntimeError('Option span audit failed: '+repr(text))
    edges=np.r_[0,np.cumsum([len(t) for t in parts])]
    label=np.full(n,REGIONS.index('other'),dtype=np.int64)
    label[np.array(ids)==vis]=0
    label[[s,r]]=1
    for x in spans:
        ix=[r+1+i for i in range(len(parts)) if edges[i]<x.end() and edges[i+1]>x.start()]
        if not ix: raise RuntimeError('Empty option region')
        if np.any(label[ix]!=REGIONS.index('other')): raise RuntimeError('Overlapping option regions')
        label[ix]=2+LETTERS.index(x.group(1))
    label[-1]=6
    if not (0<=s<r<n-1) or not np.any(label==0): raise RuntimeError('Invalid object/image positions')
    return (s,r),label


def donor_basis(a,run,meta,recs,by,plan,anchors,out):
    cells=defaultdict(list); support=defaultdict(set); audit=[]
    for p in tqdm(plan['donors'],desc='Full-width decision donors'):
        m=meta[p['sid']]; row=by[p['sid']][p['condition_id']]
        with run.rm.make_real_image(recs[p['sid']]) as im:
            batch=run.batch(im,row['prompt']); pos=run.pos(batch,m)
            score,states=run.forward(batch,row['mapping'],p['S'],pos,anchors)
        agree=score['restricted_pred_relation']==p['S']
        audit.append(dict(**p,restricted_correct=bool(agree)))
        if agree:
            cells[p['S'],p['O']].append(np.stack([states[l]['last'] for l in anchors]))
            support[p['S'],p['O']].add(p['condition_id'])
    mus={}
    for s,o in itertools.product(REL,LETTERS):
        z=cells[s,o]
        if len(z)>=3 and len(support[s,o])>=2: mus[s,o]=np.mean(z,axis=0,dtype=np.float64)
    good=[s for s in REL if all((s,o) in mus for o in LETTERS)]
    weights=[]; centers=[]; scales=[]; ranks=[]; orth=[]; basis_relations=[]
    for gt in REL:
        # Common coordinate for G2 pair, exclude GT relation. Centered
        # prototypes have rank <=3. Scale common across four letters.
        rels=[s for s in good if s!=gt]
        if len(rels)<2: raise RuntimeError(f'Need >=2 fully supported donor relations excluding {gt}; available={good}. Try another split seed or more donors.')
        basis_relations.append(rels)
        mu=np.stack([np.mean([mus[s,o] for s in rels],axis=0) for o in LETTERS],axis=1)
        center=mu.mean(1); M=mu-center[:,None,:]
        scale=np.sqrt(np.mean(np.sum(M*M,axis=-1),axis=1))
        if np.any(scale<1e-6): raise RuntimeError('Degenerate decision basis')
        U=[]; rank=[]
        for mm in M:
            _,sv,vt=np.linalg.svd(mm,full_matrices=False)
            k=min(3,int(np.sum(sv>sv[0]*1e-5)))
            if k!=3: raise RuntimeError(f'Expected rank3, got {k}')
            U.append(vt[:3].T); rank.append(k)
        weights.append((M/scale[:,None,None]**2).transpose(0,2,1))
        centers.append(center); scales.append(scale); ranks.append(rank); orth.append(U)
    e6.save_json(out/'donor_audit.json',dict(rows=audit,relations_by_excluded_gt=dict(zip(REL,basis_relations)),shortfalls=plan['donor_shortfalls']))
    atomic_npz(out/'decision_basis.npz',W=np.asarray(weights,dtype=np.float32),center=np.asarray(centers,dtype=np.float32),
               scale=np.asarray(scales),U=np.asarray(orth,dtype=np.float32),ranks=np.asarray(ranks),
               anchors=np.array(anchors),counts=np.array([[len(cells[s,o]) for o in LETTERS] for s in REL]))
    print('[BASIS] done',flush=True)


class Capture:
    """Full width model, only final-query A and V@O@decision axes retained.
    Capture actual head contributions from the input to o_proj. Compare with
    algebraic A V W_O reconstruction; BF16 discrepancies kept explicitly.
    """
    def __init__(self,run,W):
        self.run=run; self.W=torch.as_tensor(W,device=run.device,dtype=torch.float32)
        self.K=W.shape[1]; self.L=len(run.layers)
        self.H=run.layers[0].self_attn.num_heads
        self.proj=[]
        for b in run.layers:
            att=b.self_attn
            if att.num_heads!=self.H: raise RuntimeError('Variable head count unsupported')
            # o_proj.weight is [model_width, heads*head_dim].
            self.proj.append((att.o_proj.weight.detach().float().T@self.W).reshape(self.H,att.head_dim,self.K))

    def forward(self,batch,mp,gt,pos,source=None,delta=None):
        run=self.run; s,r=pos; n=int(batch['input_ids'].shape[1])
        hooks=[]; tmp={}; rec={}; first={}; patches=0
        def block_pre(l):
            def f(mod,inp,kw):
                h=kw.get('hidden_states',inp[0] if inp else None)
                if h is None or h.shape[:2]!=(1,n): raise RuntimeError('Unexpected block input')
                tmp[l]={'pre':proj(h[0,-1],self.W)}
                if l==0: first['last']=cpu(tmp[l]['pre'])
            return f
        def force_weights(mod,inp,kw):
            # Only self-attn returns weights, decoder discards them; avoids
            # model retaining every layer's quadratic attention matrix.
            kw=dict(kw); kw['output_attentions']=True
            return inp,kw
        def vhook(l,att):
            def f(mod,inp,out):
                v=out[0].reshape(n,att.num_key_value_heads,att.head_dim).transpose(0,1)
                v=v.repeat_interleave(att.num_key_value_groups,dim=0).float()
                tmp[l]['V']=torch.einsum('htd,hdk->htk',v,self.proj[l])
            return f
        def ohook(l,att):
            def f(mod,inp):
                z=inp[0][0,-1].float().reshape(self.H,att.head_dim)
                tmp[l]['head']=torch.einsum('hd,hdk->hk',z,self.proj[l])
            return f
        def ahook(l,att):
            def f(mod,inp,out):
                if not isinstance(out,tuple) or out[1] is None: raise RuntimeError('Eager attention weights unavailable')
                A=out[1][0,:,-1,:].float()
                d=tmp[l]
                if tuple(A.shape)!=(self.H,n) or tuple(d['V'].shape)!=(self.H,n,self.K):
                    raise RuntimeError(f'Unexpected AV shapes: {A.shape}/{d["V"].shape}')
                d['A']=A
                d['attn']=proj(out[0][0,-1],self.W)
                bias=att.o_proj.bias
                d['bias']=proj(bias,self.W) if bias is not None else torch.zeros_like(d['attn'])
            return f
        def mlphook(l):
            def f(mod,inp,out): tmp[l]['mlp']=proj(out[0,-1],self.W)
            return f
        def block_post(l):
            def f(mod,inp,out):
                nonlocal patches
                h=run.traj.first_tensor(out); d=tmp.pop(l)
                y=h
                if l==source and delta is not None:
                    y=h.clone(); v=torch.as_tensor(delta,device=h.device,dtype=torch.float32)*.5
                    y[0,s]=(h[0,s].float()+v).to(h.dtype)
                    y[0,r]=(h[0,r].float()-v).to(h.dtype); patches+=1
                # Source patch leaves last position unchanged.
                last=proj(y[0,-1],self.W)
                obj=cpu(y[0,s].float()-y[0,r].float())
                # Use actual projected head input, separately account for
                # o_proj arithmetic and residual-add rounding.
                projerr=d['attn']-d['head'].sum(0)-d['bias']
                residerr=last-d['pre']-d['attn']-d['mlp']
                rec[l]=dict(A=cpu(d['A']),V=cpu(d['V']),head=cpu(d['head']),mlp=cpu(d['mlp']),
                            bias=cpu(d['bias']),projerr=cpu(projerr),residerr=cpu(residerr),
                            last=cpu(last),obj=obj,attn=cpu(d['attn']))
                if y is not h: return run.traj.replace_first_tensor(out,y)
            return f
        try:
            for l,b in enumerate(run.layers):
                att=b.self_attn
                hooks.extend([b.register_forward_pre_hook(block_pre(l),with_kwargs=True),
                    att.register_forward_pre_hook(force_weights,with_kwargs=True),
                    att.v_proj.register_forward_hook(vhook(l,att)),
                    att.o_proj.register_forward_pre_hook(ohook(l,att)),
                    att.register_forward_hook(ahook(l,att)),
                    b.mlp.register_forward_hook(mlphook(l)),
                    b.register_forward_hook(block_post(l))])
            with torch.inference_mode():
                o=run.model(**batch,use_cache=False,return_dict=True,output_attentions=False)
                score=e1.logit_record(cpu(o.logits[0,-1]),run.ids,mp,gt)
            if len(rec)!=self.L or patches!=int(delta is not None): raise RuntimeError('Incomplete capture or edit')
            z={k:np.stack([rec[l][k] for l in range(self.L)]) for k in rec[0]}
            z['last']=np.concatenate([first['last'][None],z['last']],axis=0)
            z['score']=score
            for k,v in z.items():
                if isinstance(v,np.ndarray) and not np.isfinite(v).all(): raise RuntimeError(f'Nonfinite {k}')
            return z
        finally:
            for h in hooks: h.remove()


def av(A,V): return np.einsum('lht,lhtk->lhk',A.astype(np.float64),V.astype(np.float64),optimize=True)
def group_av(A,V,label):
    return np.stack([av(A[:,:,label==i],V[:,:,label==i,:]) for i in range(len(REGIONS))],axis=2)
def group_mass(A,label):
    return np.stack([A[:,:,label==i].sum(2,dtype=np.float64) for i in range(len(REGIONS))],axis=2)


def natural(z,label):
    # [L, H+4, K] with head, MLP, o_proj bias, o_proj rounding, residual rounding.
    comp=np.concatenate([z['head'],*(z[k][:,None,:] for k in ('mlp','bias','projerr','residerr'))],axis=1)
    reconstructed=av(z['A'],z['V'])
    return comp,group_av(z['A'],z['V'],label),group_mass(z['A'],label),z['head']-reconstructed


def response(p,m,label,alpha):
    # The exact midpoint identity is in FP64 for captured A and projected V.
    den=2*alpha
    A=(p['A'].astype(np.float64)+m['A'])/2
    V=(p['V'].astype(np.float64)+m['V'])/2
    dA=(p['A'].astype(np.float64)-m['A'])/den
    dV=(p['V'].astype(np.float64)-m['V'])/den
    rt=group_av(dA,V,label); vl=group_av(A,dV,label)
    pc,*_=natural_no_regions(p); mc,*_=natural_no_regions(m)
    comp=(pc.astype(np.float64)-mc)/den
    rem=comp[:,:p['head'].shape[1]]-rt.sum(2)-vl.sum(2)
    return comp,rt,vl,rem,group_mass(dA,label),(p['last'].astype(np.float64)-m['last'])/den


def natural_no_regions(z):
    return (np.concatenate([z['head'],*(z[k][:,None,:] for k in ('mlp','bias','projerr','residerr'))],axis=1),)


def read_margin(obj,gray,dirs,gt,foil):
    x=unit(obj-gray)
    return float(x@(dirs[REL.index(gt)]-dirs[REL.index(foil)]))


def audit_natural(z,comp,avrem):
    diff=np.diff(z['last'].astype(np.float64),axis=0)
    gap=diff-comp.sum(1,dtype=np.float64)
    return dict(residual_max_abs=float(np.max(np.abs(gap))),
                residual_relative=norm(gap)/max(norm(diff),1e-12),
                av_relative=norm(avrem)/max(norm(z['head']),1e-12),
                av_max_abs=float(np.max(np.abs(avrem))),
                row_sum_error=float(np.max(np.abs(z['A'].sum(2)-1))))


def trace_question(a,run,m,rec,by,p,sp,basis,anchors):
    sid=m['sid']; gt=p['gt']; foil=p['foil']
    W=basis['W'][REL.index(gt)].transpose(1,0,2).reshape(basis['W'].shape[2],-1)
    # Stored shape [GT, anchors, width, 4]; flatten anchors then letters.
    cap=Capture(run,W)
    arrays={}; info=[]; prev=None; prevpos=None; clean_obj=None
    with run.rm.make_real_image(rec) as im,run.gray(im) as gray:
        for j,pp in enumerate(p['prompts']):
            row=by[pp['condition_id']]; mp=row['mapping']; rb=run.batch(im,row['prompt']); gb=run.batch(gray,row['prompt'])
            e2.assert_same_inputs(rb,gb); pos,label=positions(run,rb,m,mp)
            if prev is not None: e2.prefix_audit(prev,rb,prevpos,pos)
            prev,prevpos=rb,pos
            z=cap.forward(rb,mp,gt,pos); _,g=run.forward(gb,mp,gt,pos,a.sources)
            comp,regions,mass,avrem=natural(z,label)
            audit=audit_natural(z,comp,avrem)
            if audit['residual_relative']>0.02 or audit['av_relative']>0.06 or audit['row_sum_error']>0.02:
                raise RuntimeError(f'Capture reconstruction failed {sid}/{j}: {audit}')
            if clean_obj is not None:
                for k in a.sources:
                    if not np.array_equal(clean_obj[k],z['obj'][k]): raise RuntimeError('Paired prefix states differ')
            else: clean_obj={k:z['obj'][k].copy() for k in a.sources}
            key=f'p{j}'
            arrays[key+'_natural']=comp.astype(np.float32)
            arrays[key+'_regions']=regions.astype(np.float32)
            arrays[key+'_mass']=mass.astype(np.float32)
            arrays[key+'_av_rounding']=avrem.astype(np.float32)
            arrays[key+'_last']=z['last']
            item=dict(side=pp['side'],condition_id=pp['condition_id'],mapping=mp,gt=gt,foil=foil,
                      gt_letter=mp[gt],foil_letter=mp[foil],actual_letter=row['pred_letter'],correct=bool(row['correct']),
                      clean_pred=z['score']['restricted_pred_relation'],e1_restricted=row['restricted_pred_relation'],
                      clean_margin=margin(z['score'],gt,foil),audit=audit,responses=[])
            for k in a.sources:
                d=e2.direction(sp[f'L{k}_M'],gt).astype(np.float32)
                dirs=sp[f'L{k}_dirs']; go=g[k]['obj']
                if norm(d)<1e-10 or not np.isfinite(d).all(): raise RuntimeError('Invalid spatial direction')
                rng=np.random.default_rng(a.split_seed+sid*1009+k*37)
                vectors={'spatial':d}
                if a.random_control: vectors['random']=unit(rng.normal(size=d.shape)).astype(np.float32)*norm(d)
                for kind,v in vectors.items():
                    for ai,alpha in enumerate(a.doses):
                        plus=cap.forward(rb,mp,gt,pos,k,alpha*v)
                        minus=cap.forward(rb,mp,gt,pos,k,-alpha*v)
                        c,rt,vl,rem,dm,dl=response(plus,minus,label,alpha)
                        # Compare additive component response with the change
                        # in consecutive projected last-token residual states.
                        err=np.diff(dl,axis=0)-c.sum(1)
                        actual=(plus['obj'][k]-minus['obj'][k])/(2*alpha)
                        src=dict(source=k,kind=kind,alpha=alpha,
                                 source_norm=norm(v),actual_norm=norm(actual),
                                 source_ratio=norm(actual)/max(norm(v),1e-12),
                                 source_cos=float(unit(actual)@unit(v)),
                                 source_relative_error=norm(actual-v)/max(norm(v),1e-12),
                                 spatial_margin_clean=read_margin(z['obj'][k],go,dirs,gt,foil),
                                 spatial_margin_plus=read_margin(plus['obj'][k],go,dirs,gt,foil),
                                 spatial_margin_minus=read_margin(minus['obj'][k],go,dirs,gt,foil),
                                 margin_plus=margin(plus['score'],gt,foil),margin_minus=margin(minus['score'],gt,foil),
                                 logit_gain=(margin(plus['score'],gt,foil)-margin(minus['score'],gt,foil))/(2*alpha),
                                 plus_pred=plus['score']['restricted_pred_relation'],minus_pred=minus['score']['restricted_pred_relation'],
                                 response_residual_max=float(np.max(np.abs(err))),
                                 av_response_remainder_norm=norm(rem),
                                 av_response_relative=norm(rem)/max(norm(c[:,:cap.H]),1e-12))
                        tag=f'{key}_s{k}_{kind}_a{ai}'; src['tag']=tag
                        item['responses'].append(src)
                        for name,val in [('component',c),('routing',rt),('value',vl),('av_rounding',rem),
                                         ('mass',dm),('last',dl)]:
                            arrays[tag+'_'+name]=val.astype(np.float32)
                        del plus,minus
            info.append(item)
            del z
    arrays['metadata']=np.array(json.dumps(dict(sid=sid,group=p['group'],anchors=anchors,prompts=info)))
    return arrays


def aggregate(out,plan,anchors):
    # Keep sample-level NPZ for exact reanalysis. Produce question-weighted
    # signed GT-vs-foil component, regional AV and paired gap summaries.
    sums={}; source_rows=[]; audits=[]; perq=[]; complete=[]
    def add(key,val):
        v=np.asarray(val,dtype=np.float64)
        if key not in sums: sums[key]=[np.zeros_like(v),np.zeros_like(v),0]
        z=sums[key]; z[0]+=v; z[1]+=v*v; z[2]+=1
    def contrast(v,idx,gt,foil):
        v=v.reshape(*v.shape[:-1],len(anchors),4)
        return v[...,idx,gt]-v[...,idx,foil]
    for p in plan['test']:
        path=out/'samples'/f'{p["sid"]}.npz'
        if not path.exists(): continue
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata'].item()))
            if meta['sid']!=p['sid'] or meta['anchors']!=anchors: raise RuntimeError('Sample metadata mismatch')
            complete.append(p['sid']); q=defaultdict(list); pairs=defaultdict(dict)
            for j,item in enumerate(meta['prompts']):
                key=f'p{j}'; gt=LETTERS.index(item['gt_letter']); foil=LETTERS.index(item['foil_letter'])
                # Native E1 labels retained; do not silently discard replay
                # mismatch. It is separately reported in audits.
                audits.append(dict(sid=p['sid'],group=p['group'],side=item['side'],
                                   clean_margin=item['clean_margin'],agree=item['clean_pred']==item['e1_restricted'],**item['audit']))
                subsets=['ALL',p['group'],'correct' if item['correct'] else 'wrong',p['group']+('_correct' if item['correct'] else '_wrong')]
                for ai,anchor in enumerate(anchors):
                    for field in ('natural','regions','av_rounding','last'):
                        v=contrast(data[key+'_'+field],ai,gt,foil)
                        for g in subsets: q[('natural',g,anchor,-1,'none',0.,field)].append(v)
                        pairs[('natural','G2_gap',anchor,-1,'none',0.,field)][item['side']]=v
                    v=data[key+'_mass']
                    for g in subsets: q[('natural',g,anchor,-1,'none',0.,'mass')].append(v)
                for src in item['responses']:
                    source_rows.append(dict(sid=p['sid'],group=p['group'],side=item['side'],correct=item['correct'],
                                            condition_id=item['condition_id'],clean_margin=item['clean_margin'],**src))
                    for ai,anchor in enumerate(anchors):
                        for field in ('component','routing','value','av_rounding','last','mass'):
                            arr=data[src['tag']+'_'+field]
                            v=arr if field=='mass' else contrast(arr,ai,gt,foil)
                            stem=('response',None,anchor,src['source'],src['kind'],src['alpha'],field)
                            for g in subsets: q[(stem[0],g,*stem[2:])].append(v)
                            pairs[(stem[0],'G2_gap',*stem[2:])][item['side']]=v
            for k,vs in q.items(): add(k,np.mean(vs,axis=0))
            if p['group']=='G2':
                for k,ss in pairs.items():
                    if set(ss)=={'correct','wrong'}: add(k,ss['correct']-ss['wrong'])
    rows=[]; layer_rows=[]; state_rows=[]
    # Stream the largest table rather than keeping millions of Python dicts.
    regional_path=out/'regional_curve.csv'
    regional_tmp=regional_path.with_suffix('.csv.tmp')
    regional_file=regional_tmp.open('w',newline='',encoding='utf-8')
    regional_writer=csv.DictWriter(regional_file,fieldnames=['phase','subset','anchor','source','kind','alpha','field','n_questions','layer','head','region','mean','sd'])
    regional_writer.writeheader()
    for (phase,subset,anchor,source,kind,alpha,field),(total,sq,n) in sorted(sums.items()):
        mean=total/n; sd=np.sqrt(np.maximum(sq/n-mean**2,0.))
        base=dict(phase=phase,subset=subset,anchor=anchor,source=source,kind=kind,alpha=alpha,field=field,n_questions=n)
        if field=='last':
            for l,v in enumerate(mean): state_rows.append(dict(**base,layer=l-1,mean=float(v),sd=float(sd[l])))
        elif field in ('regions','routing','value','mass'):
            for l,h,r in np.ndindex(mean.shape):
                regional_writer.writerow(dict(**base,layer=l,head=h,region=REGIONS[r],mean=float(mean[l,h,r]),sd=float(sd[l,h,r])))
            for l in range(len(mean)):
                layer_rows.append(dict(**base,layer=l,component='all_regions_heads',mean=float(mean[l].sum())))
        else:
            H=mean.shape[1]-(4 if field in ('natural','component') else 0)
            names=[f'H{h:02d}' for h in range(H)]+(['MLP','O_BIAS','O_ROUNDING','RESID_ROUNDING'] if field in ('natural','component') else [])
            for l,h in np.ndindex(mean.shape):
                rows.append(dict(**base,layer=l,component=names[h],mean=float(mean[l,h]),sd=float(sd[l,h])))
            for l in range(len(mean)):
                layer_rows.append(dict(**base,layer=l,component='attention_heads',mean=float(mean[l,:H].sum())))
                if field in ('natural','component'):
                    for h,name in enumerate(names[H:],H):
                        layer_rows.append(dict(**base,layer=l,component=name,mean=float(mean[l,h])))
                    layer_rows.append(dict(**base,layer=l,component='total',mean=float(mean[l].sum())))
    regional_file.close(); regional_tmp.replace(regional_path)
    for name,data in [('component_curve.csv',rows),('layer_curve.csv',layer_rows),
                      ('state_curve.csv',state_rows),('source_audit.csv',source_rows),('capture_audit.csv',audits)]:
        e6.write_csv(out/name,data)
    if not complete: raise RuntimeError('No completed samples')
    def avg(key,rs): return float(np.mean([r[key] for r in rs])) if rs else None
    report=dict(n=len(complete),expected=len(plan['test']),complete_sids=complete,anchors=anchors,
                groups=dict(Counter(p['group'] for p in plan['test'] if p['sid'] in complete)),
                n_prompts=len(audits),replay_restricted_agreement=avg('agree',audits),
                donor_support=json.loads((out/'donor_audit.json').read_text())['relations_by_excluded_gt'],
                max_residual_relative=max(r['residual_relative'] for r in audits),
                max_av_relative=max(r['av_relative'] for r in audits),
                max_row_sum_error=max(r['row_sum_error'] for r in audits),
                max_response_residual=max(r['response_residual_max'] for r in source_rows),
                caveats=['Full width, late fixed basis; GT relation excluded, not necessarily actual wrong relation.',
                         'All heads and MLP at last query. Other-token processing can mediate these effects.',
                         'AV midpoint decomposition is exact for captured arrays; actual forward rounding separately recorded.',
                         'Source edit is a local intervention, not causal isolation of a particular downstream path.',
                         'GT vs foil projection is not logit margin. Signed components can cancel.',
                         'One crossed holdout; descriptive question-weighted averages, not independent prompt observations.'])
    e6.save_json(out/'computation_report.json',report); print(json.dumps(report,indent=2),flush=True)
    print('\n=== SOURCE CALIBRATION ===')
    print('group source kind alpha n source_ratio source_cos spatial_gain logit_gain av_response_relative')
    buckets=defaultdict(list)
    for r in source_rows:
        for g in ('ALL',r['group']): buckets[g,r['source'],r['kind'],r['alpha']].append(r)
    for (g,k,kind,a),rs in sorted(buckets.items()):
        # Equal question weight even when a G2 sample has two prompts.
        sid=np.array([r['sid'] for r in rs])
        qm=lambda v:e6.question_avg(np.asarray(v),sid)
        print(g,k,kind,a,len(set(sid)),*(f'{qm(v):+.5f}' for v in
            ([r['source_ratio'] for r in rs],[r['source_cos'] for r in rs],
             [(r['spatial_margin_plus']-r['spatial_margin_minus'])/(2*a) for r in rs],
             [r['logit_gain'] for r in rs],[r['av_response_relative'] for r in rs])))
    print('\n=== NATURAL DECISION WRITING: G2 GAP ===')
    print('anchor layer attention mlp total')
    lu={(r['phase'],r['subset'],r['anchor'],r['source'],r['kind'],r['alpha'],r['field'],r['layer'],r['component']):r['mean'] for r in layer_rows}
    for anchor in anchors:
        ls=sorted({r['layer'] for r in layer_rows if r['phase']=='natural' and r['subset']=='G2_gap' and r['field']=='natural'})
        for l in ls:
            k=('natural','G2_gap',anchor,-1,'none',0.,'natural',l)
            print(anchor,l,*(f'{lu.get((*k,c),float("nan")):+.6f}' for c in ('attention_heads','MLP','total')))
    print('\n=== SPATIAL RESPONSE: SELECTED TERMINAL VIEW (ALL LAYERS IN CSV) ===')
    print('anchor source kind alpha layer attention mlp routing value av_rounding total')
    max_dose=max(x['alpha'] for x in source_rows)
    final_layer=max(x['layer'] for x in layer_rows)
    for r in layer_rows:
        if r['phase']!='response' or r['subset']!='ALL' or r['field']!='component' or r['component']!='total': continue
        a,k,kind,alpha,l=[r[t] for t in ('anchor','source','kind','alpha','layer')]
        if l<=k: continue
        # Compact terminal view; full layer/anchor/dose/control results in CSV.
        if a!=anchors[0] or alpha!=max_dose or l not in sorted(set([k+1,20,23,24,25,26,27,28,29,30,32,35,final_layer])): continue
        prefix=('response','ALL',a,k,kind,alpha)
        vals=[lu.get((*prefix,'component',l,c),float('nan')) for c in ('attention_heads','MLP')]
        vals.extend(lu.get((*prefix,f,l,'all_regions_heads'),float('nan')) for f in ('routing','value'))
        vals.append(lu.get((*prefix,'av_rounding',l,'attention_heads'),float('nan')))
        vals.append(r['mean'])
        print(a,k,kind,alpha,l,*(f'{v:+.6f}' for v in vals))
    print('\n=== HEAD WRITERS: LARGEST SIGNED G2 GAP MAGNITUDES ===')
    print('anchor layer head mean sd')
    for anchor in anchors:
        hrows=[r for r in rows if r['phase']=='natural' and r['subset']=='G2_gap'
               and r['anchor']==anchor and r['field']=='natural' and r['component'].startswith('H')]
        for r in sorted(hrows,key=lambda r:abs(r['mean']),reverse=True)[:12]:
            print(anchor,r['layer'],r['component'],f"{r['mean']:+.6f}",f"{r['sd']:.6f}")
    print('\n=== SPATIAL-RESPONSIVE HEADS: TOP 10 PER SOURCE ===')
    print('anchor source alpha layer head signed_response sd')
    for k in sorted({r['source'] for r in source_rows}):
        hrows=[r for r in rows if r['phase']=='response' and r['subset']=='ALL' and
               r['anchor']==anchors[0] and r['source']==k and r['kind']=='spatial' and
               r['alpha']==max_dose and r['field']=='component' and r['layer']>k and
               r['component'].startswith('H')]
        for r in sorted(hrows,key=lambda r:abs(r['mean']),reverse=True)[:10]:
            print(anchors[0],k,max_dose,r['layer'],r['component'],f"{r['mean']:+.6f}",f"{r['sd']:.6f}")
    print(f'[DONE] {out}',flush=True)


def main():
    a=args(); out=Path(a.output_dir); root=Path(a.e2_dir)
    if out.resolve() in (root.resolve(),Path(a.e1_dir).resolve()): raise RuntimeError('Separate E8 output required')
    out.mkdir(parents=True,exist_ok=True); (out/'samples').mkdir(exist_ok=True)
    if a.phase=='summary':
        saved=json.loads((out/'config.json').read_text())
        aggregate(out,json.loads((out/'plan.json').read_text()),saved['anchors']); return
    import analyze_coco_centroid_generation_step1_v4 as base
    import eval_coco_multilayer_relation_trajectory_repair_v1 as traj
    import eval_qwen_coco_randmap_late_spatial_deconfound_quick as rm
    cfg=json.loads((root/'readout_config.json').read_text())
    for k in ('model','attn_impl','seed','gray_value'): setattr(a,k,cfg[k])
    a.max_samples=0
    if e1.sha256(Path(a.e1_dir)/'runs.jsonl')!=cfg['e1_sha256']: raise RuntimeError('E1 runs changed')
    two=base.import_two_object_module()
    meta,recs,by,audit=e2.data(a,out,base,traj,rm,two)
    if any(audit[k]!=cfg[k] for k in ('prompt_sha256','annotation_sha256')): raise RuntimeError('Dataset fingerprint mismatch')
    readrows=e1.read_rows(root/'readout.jsonl'); read={r['sid']:r for r in readrows}
    if len(read)!=len(readrows) or set(read)!={m['sid'] for m in meta}: raise RuntimeError('Incomplete E2 readout')
    plan=select(a,meta,read,by); md={m['sid']:m for m in meta}
    with np.load(root/'basis.npz') as npz: sp={k:npz[k] for k in npz.files}
    if any(f'L{k}_M' not in sp or f'L{k}_dirs' not in sp for k in a.sources):
        raise RuntimeError('Requested source missing from frozen E2 basis')
    # Eager required for actual attention weights; if E1 backend differs,
    # report replay agreement rather than pretending it is identical.
    native_backend=a.attn_impl; a.attn_impl='eager'
    run=e2.Runner(a,base,rm,traj,two)
    L=len(run.layers); anchors=sorted(set(int(np.ceil(x*L))-1 for x in a.depths))
    if max(a.sources)>=L-1: raise RuntimeError('Source must precede final block')
    settings=dict(model=a.model,native_backend=native_backend,capture_backend=a.attn_impl,
                  e1_sha256=cfg['e1_sha256'],e2_readout_sha256=e1.sha256(root/'readout.jsonl'),
                  e2_basis_sha256=e1.sha256(root/'basis.npz'),e2_config_sha256=e1.sha256(root/'readout_config.json'),
                  source_layers=a.sources,alphas=a.doses,random_control=a.random_control,anchors=anchors,
                  split_seed=a.split_seed,donors_per_cell=a.donors_per_cell,limit=a.limit,groups=a.groups)
    cp=out/'config.json'; pp=out/'plan.json'
    if a.resume or a.phase=='trace':
        if not cp.exists() or json.loads(cp.read_text())!=settings or json.loads(pp.read_text())!=plan:
            raise RuntimeError('Configuration/plan mismatch')
    else:
        if cp.exists() and not a.overwrite: raise RuntimeError('Use --resume or --overwrite')
        if a.overwrite:
            for f in (out/'samples').glob('*.npz'): f.unlink()
            for name in ('decision_basis.npz','donor_audit.json','computation_report.json','component_curve.csv',
                         'layer_curve.csv','regional_curve.csv','state_curve.csv','source_audit.csv','capture_audit.csv'):
                (out/name).unlink(missing_ok=True)
        e6.save_json(cp,settings); e6.save_json(pp,plan)
    print(f'[PLAN] donors={len(plan["donors"])} questions={len(plan["test"])} groups={dict(Counter(p["group"] for p in plan["test"]))} anchors={anchors}',flush=True)
    bp=out/'decision_basis.npz'
    if not bp.exists():
        if a.phase=='trace': raise RuntimeError('Run basis phase first')
        donor_basis(a,run,md,recs,by,plan,anchors,out)
    if a.phase=='basis': return
    with np.load(bp) as npz: basis={k:npz[k] for k in npz.files}
    if basis['anchors'].tolist()!=anchors: raise RuntimeError('Anchor mismatch')
    for p in tqdm(plan['test'],desc='Component formation tracing'):
        sid=p['sid']; f=out/'samples'/f'{sid}.npz'
        if f.exists(): continue
        data=trace_question(a,run,md[sid],recs[sid],by[sid],p,sp,basis,anchors)
        atomic_npz(f,**data)
        print(f'[SAVED] sid={sid} group={p["group"]}',flush=True)
    aggregate(out,plan,anchors)


if __name__=='__main__':
    main()
