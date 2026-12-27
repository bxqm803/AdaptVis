#!/usr/bin/env python3
"""E11: context-conditioned semantic-to-character operator tomography.

Exact E8 held-out images and mapping split, all held-out mappings by default.
No outcome-dependent selection of prompts. Build a single pooled character
reader from the existing independent E8 donor centroids, and SVD the frozen
E2 synthetic spatial centroids. Central +/- edits of orthogonal coordinates
at object-pair positions. Full-width model, all downstream blocks, all heads.
Measure complete local linear response, not a global nonlinear function.
Reconstruct four centered semantic prototype directions from measured basis
responses; check held-out mixed direction, even response and dose dependence.
Q/K symmetric mixed-softmax attribution (E9) plus native V/head/MLP updates.
These are additive response matrices, not additive causal mediation effects.
"""
from __future__ import annotations
import argparse
import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
import eval_qwen3b_coco_spatial_decision_tracking_v1 as e2
import eval_qwen3b_coco_paired_randmap_invariance_v1 as e1
import eval_qwen3b_coco_spatial_decision_computation_v1 as e8
import eval_qwen3b_coco_token_qkv_transformation_v1 as e9
import eval_qwen3b_coco_decision_geometry_tracking_v1 as e6

REL, LETTERS=e8.REL,e8.LETTERS
FIELDS=('query','key','routing_remainder','value','av_rounding','o_rounding',
        'residual_rounding','mlp','attention','routing','total')
HEAD_FIELDS=('query','key','routing_remainder','value','av_rounding','head')
H4=np.eye(4)-np.ones((4,4))/4


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','trace','summary','selftest'],default='all')
    p.add_argument('--e1-dir',default='output/di_e1_all440')
    p.add_argument('--e2-dir',default='output/di_e2_tracking')
    p.add_argument('--e8-dir',default='output/di_e8_computation')
    p.add_argument('--output-dir',default='output/di_e11_operator')
    p.add_argument('--data-root',default='data')
    p.add_argument('--prompt-jsonl',default='prompts/COCO_QA_two_obj_with_answer_four_options.jsonl')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--source-layers',default='20,23,26')
    p.add_argument('--alphas',default='5')
    p.add_argument('--kinds',default='spatial,random')
    p.add_argument('--limit',type=int,default=0,help='0=all E8 questions')
    p.add_argument('--mappings',type=int,default=0,help='0=all held-out mappings; deterministic subset otherwise')
    p.add_argument('--svd-rtol',type=float,default=1e-4)
    p.add_argument('--mixed',type=int,default=1,help='Number of independently tested unit mixed directions per kind/dose; 0=off')
    p.add_argument('--qkv',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--heads',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    a.sources=sorted(set(int(x) for x in a.source_layers.split(',')))
    a.doses=sorted(set(float(x) for x in a.alphas.split(',')))
    a.kinds=sorted(set(a.kinds.split(',')))
    if a.limit<0 or a.mappings<0 or a.mixed<0 or not 0<a.svd_rtol<1: p.error('Invalid settings')
    if not a.sources or min(a.sources)<0 or not a.doses or any(x<=0 or not np.isfinite(x) for x in a.doses): p.error('Invalid source/dose')
    if not a.kinds or not set(a.kinds)<={'spatial','random'}: p.error('Invalid kinds')
    if a.resume and a.overwrite: p.error('Choose resume or overwrite')
    return a


def norm(x): return float(np.linalg.norm(x))
def cos(x,y):
    d=norm(x)*norm(y)
    return float(np.sum(np.asarray(x)*np.asarray(y))/d) if d>1e-15 else float('nan')
def center(x): return x-np.mean(x,axis=-1,keepdims=True)
def csvwrite(path,rows):
    if not rows: return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def common_reader(basis,donor_audit):
    # E8 stored per-excluded-GT centroids mu_o=center+W_o*scale^2.
    # Recover equal weight over all fully supported training relations,
    # using the known relation mixtures. No test images, labels or new fit.
    rels=donor_audit['relations_by_excluded_gt']
    good=[r for r in REL if any(r in rels[g] for g in REL)]
    A=np.array([[float(s in rels[g])/len(rels[g]) for s in good] for g in REL])
    target=np.ones(len(good))/len(good)
    coeff=np.linalg.lstsq(A.T,target,rcond=None)[0]
    if norm(A.T@coeff-target)>1e-8: raise RuntimeError('Cannot recover equal-relation pooled E8 donor means')
    mu=basis['W'].astype(np.float64).transpose(0,1,3,2)*basis['scale'][:,:,None,None]**2
    mu+=basis['center'][:,:,None,:]
    mu=np.einsum('g,gawd->awd',coeff,mu)
    c=mu.mean(1); M=mu-c[:,None]
    scale=np.sqrt(np.mean(np.sum(M*M,axis=-1),axis=1))
    if np.any(scale<1e-8): raise RuntimeError('Degenerate pooled reader')
    W=(M/scale[:,None,None]**2).transpose(0,2,1)
    ranks=[int(np.linalg.matrix_rank(x,tol=np.linalg.svd(x,compute_uv=False)[0]*1e-5)) for x in M]
    if min(ranks)<2: raise RuntimeError('Degenerate pooled decision space')
    return W.astype(np.float32),c.astype(np.float32),dict(relations=good,coefficients=coeff.tolist(),
           mixture_error=norm(A.T@coeff-target),scale=scale.tolist(),ranks=ranks)


def spatial_basis(sp,k,rtol):
    mu=sp[f'L{k}_centroids'].astype(np.float64)
    c=mu-mu.mean(0)
    _,sv,vt=np.linalg.svd(c,full_matrices=False)
    rank=int(np.sum(sv>sv[0]*rtol))
    if not 1<=rank<=3: raise RuntimeError(f'Invalid centered semantic rank: {rank}')
    U=vt[:rank].T
    # Deterministic sign convention for reproducible mixed probes.
    for j in range(rank):
        if U[np.argmax(np.abs(U[:,j])),j]<0: U[:,j]*=-1
    M=sp[f'L{k}_M'].astype(np.float64)
    scale=float(np.sqrt(np.mean(np.sum(M*M,axis=0))))
    if scale<1e-10: raise RuntimeError('Degenerate E2 edit scale')
    # Class directions in the measured input basis, RMS norm 1 across
    # classes. C @ J reconstructs centered prototype-direction responses.
    C=c@U; C/=np.sqrt(np.mean(np.sum(C*C,axis=1)))
    target=C@np.linalg.pinv(C,rcond=rtol)@H4
    return dict(U=U.astype(np.float32),C=C.astype(np.float32),scale=scale,
                singular_values=sv.tolist(),rank=rank,target=target.astype(np.float32),
                dual_axis_coverage=float(norm(U.T@M)/max(norm(M),1e-12)))


def control_basis(U,rng):
    x=rng.normal(size=U.shape); u=U.astype(np.float64)
    x-=u@(u.T@x)
    q,_=np.linalg.qr(x)
    return q[:,:U.shape[1]].astype(np.float32)


def mixed_coords(rank,n,seed):
    if rank==1 or not n: return np.empty((0,rank),dtype=np.float32)
    rng=np.random.default_rng(seed)
    z=[np.ones(rank)/np.sqrt(rank)]
    while len(z)<n:
        x=rng.normal(size=rank); z.append(x/norm(x))
    return np.asarray(z[:n],dtype=np.float32)


class Capture(e8.Capture):
    """Piggyback on validated E8 capture; add actual rotated Q/K only on
    downstream layers. One model Forward per edit; no duplicate E9 run.
    Retain compact GQA keys, not all-head keys or quadratic weights.
    """
    def forward_qkv(self,batch,mp,gt,pos,source=None,delta=None,qkv=True):
        if not qkv or source is None:
            return super().forward(batch,mp,gt,pos,source,delta)
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
        run=self.run; n=batch['input_ids'].shape[1]; hooks=[]; tmp={}; raw={}
        def pre(l):
            def f(mod,inp,kw):
                rope=kw.get('position_embeddings'); mask=kw.get('attention_mask')
                if rope is None or kw.get('past_key_value') is not None: raise RuntimeError('Missing shared RoPE or unexpected KV cache')
                if mask is None: mask=torch.zeros((1,1,1,n),device=run.device,dtype=self.W.dtype)
                if mask.ndim!=4: raise RuntimeError('Unexpected attention mask')
                tmp[l]=dict(rope=rope,mask=mask[0,:,-1,:n])
            return f
        def hook(l,k):
            def f(mod,inp,out): tmp[l][k]=out
            return f
        def post(l,att):
            def f(mod,inp,out):
                d=tmp.pop(l); H=att.num_heads; G=att.num_key_value_heads; D=att.head_dim
                q=d['q'].reshape(1,n,H,D).transpose(1,2)
                k=d['k'].reshape(1,n,G,D).transpose(1,2)
                q,k=apply_multimodal_rotary_pos_emb(q,k,*d['rope'],att.rope_scaling['mrope_section'])
                raw[l]=dict(q=e8.cpu(q[0,:,-1:,:]),k=e8.cpu(k[0]),mask=e8.cpu(d['mask']),
                            dtype=str(q.dtype),groups=int(att.num_key_value_groups),head_dim=int(D))
            return f
        try:
            for l in range(source+1,self.L):
                att=run.layers[l].self_attn
                hooks.extend([att.register_forward_pre_hook(pre(l),with_kwargs=True),
                              att.q_proj.register_forward_hook(hook(l,'q')),
                              att.k_proj.register_forward_hook(hook(l,'k')),
                              att.register_forward_hook(post(l,att))])
            z=super().forward(batch,mp,gt,pos,source,delta)
            if set(raw)!=set(range(source+1,self.L)): raise RuntimeError('Incomplete QK capture')
            z['qk']=raw
            return z
        finally:
            for h in hooks: h.remove()


def logits(z):
    return center(np.array([z['score']['option_logits'][o] for o in LETTERS],dtype=np.float64))


def pair_response(p,m,k,alpha,anchors,device,qkv,keep_heads):
    den=2*alpha; L,H,K=p['head'].shape; A=len(anchors)
    def diff(name): return (p[name].astype(np.float64)-m[name])/den
    shape=(L,H,K)
    Q=np.zeros(shape); Key=np.zeros(shape); rem=np.zeros(shape); value=np.zeros(shape)
    routing=np.zeros(shape); max_l1=0.; max_endpoint=0.
    for l in range(k+1,L):
        ap=p['A'][l].astype(np.float64); am=m['A'][l].astype(np.float64)
        vp=p['V'][l].astype(np.float64); vm=m['V'][l].astype(np.float64)
        ab=(ap+am)/2; vb=(vp+vm)/2
        da=ap-am; dv=vp-vm
        def product(a,v): return np.einsum('ht,htk->hk',a,v,optimize=True)/den
        routing[l]=product(da,vb); value[l]=product(ab,dv)
        if qkv:
            pp=dict(p['qk'][l],A=p['A'][l]); mm=dict(m['qk'][l],A=m['A'][l])
            dq,dk,dr,_,audit=e9.mix_patterns(pp,mm,device)
            Q[l]=product(dq,vb); Key[l]=product(dk,vb); rem[l]=product(dr,vb)
            max_l1=max(max_l1,audit['endpoint_mean_l1']); max_endpoint=max(max_endpoint,audit['endpoint_max_abs'])
        else: rem[l]=routing[l] # explicitly unresolved routing when --no-qkv
    head=diff('head'); avrem=head-routing-value
    attn=diff('attn'); mlp=diff('mlp'); last=diff('last')
    orem=attn-head.sum(1); total=np.diff(last,axis=0)
    resid=total-attn-mlp
    comp=np.stack([Q.sum(1),Key.sum(1),rem.sum(1),value.sum(1),avrem.sum(1),
                   orem,resid,mlp,attn,routing.sum(1),total])
    # Additive response identity uses first 8 fields. Attention, routing
    # and total are redundant aggregates, never added a second time.
    err=float(np.max(np.abs(comp[:8].sum(0)-total)))
    if err>1e-5 or max_l1>.12 or max_endpoint>.08:
        raise RuntimeError(f'Component decomposition audit failed: {err}/{max_l1}/{max_endpoint}')
    head_arr=np.stack([Q,Key,rem,value,avrem,head]).reshape(len(HEAD_FIELDS),L,H,A,4) if keep_heads else None
    return dict(state=last.reshape(L+1,A,4),component=comp.reshape(len(FIELDS),L,A,4),
                head=head_arr,logit=(logits(p)-logits(m))/den,
                source=(p['obj'][k].astype(np.float64)-m['obj'][k])/den,
                audit=dict(additivity=err,max_qk_l1=max_l1,max_qk_endpoint=max_endpoint))


def make_plan(e8plan,a,by):
    chosen=e9.pick(e8plan,a.limit)
    held=sorted(set(next(iter(by.values())))-set(e8plan['train_mappings']))
    if not held: raise RuntimeError('No held-out mappings')
    if a.mappings:
        if a.mappings>len(held): raise RuntimeError('Requested more mappings than held-out split')
        # Same mapping subset for all questions; selected before any E11
        # outcome. Sort afterward for deterministic output.
        rng=np.random.default_rng(1717)
        held=sorted(rng.choice(held,a.mappings,replace=False).tolist())
    return [dict(sid=p['sid'],group=p['group'],gt=p['gt'],conditions=held) for p in chosen]


def trace_one(a,run,m,rec,by,p,spaces,W,reader_center,anchors,cfg,out):
    sid=p['sid']; gt=p['gt']; A=len(anchors); K=W.shape[1]
    flat=W.transpose(1,0,2).reshape(K,-1)
    cap=Capture(run,flat)
    arrays={}; info=[]; prev=None; prevpos=None; clean_obj=None
    with run.rm.make_real_image(rec) as im,run.gray(im) as gray:
        # Source prefix through the reference is mapping-invariant; audit
        # exact states and reuse gray anchor states across mappings.
        gray_obj=None
        for j,cid in enumerate(p['conditions']):
            row=by[cid]; mp=row['mapping']; batch=run.batch(im,row['prompt']); pos=run.pos(batch,m)
            if prev is not None: e2.prefix_audit(prev,batch,prevpos,pos)
            prev,prevpos=batch,pos
            clean=cap.forward_qkv(batch,mp,gt,pos,qkv=False)
            if clean_obj is None: clean_obj={k:clean['obj'][k].copy() for k in a.sources}
            else:
                for k in a.sources:
                    if not np.array_equal(clean_obj[k],clean['obj'][k]): raise RuntimeError('Source prefix state mismatch')
            if gray_obj is None:
                gb=run.batch(gray,row['prompt']); e2.assert_same_inputs(batch,gb)
                _,g=run.forward(gb,mp,gt,pos,a.sources)
                gray_obj={k:g[k]['obj'] for k in a.sources}
            base=f'p{j}'
            clean_state=clean['last'].reshape(-1,A,4)-np.einsum('ad,ado->ao',reader_center,W)[None]
            arrays[base+'_clean_state']=clean_state.astype(np.float32)
            arrays[base+'_clean_logit']=logits(clean).astype(np.float32)
            clean_correct=bool(clean['score']['restricted_correct'])
            item=dict(condition_id=cid,mapping=mp,correct=clean_correct,
                      e1_restricted=row['restricted_pred_relation'],
                      replay_agree=clean['score']['restricted_pred_relation']==row['restricted_pred_relation'],
                      clean_pred=clean['score']['restricted_pred_relation'],responses=[])
            for k in a.sources:
                space=spaces[k]; U=space['U']; rank=space['rank']; scale=space['scale']
                rng=np.random.default_rng(cfg['split_seed']+sid*1009+k*37)
                R=control_basis(U,rng); mixes=mixed_coords(rank,a.mixed,cfg['split_seed']+k*719)
                coords=np.concatenate([np.eye(rank,dtype=np.float32),mixes],axis=0)
                for kind,alpha in itertools.product(a.kinds,a.doses):
                    directions=U if kind=='spatial' else R
                    responses=[]; audits=[]; actual_inputs=[]; leak=[]; even=[]; read=[]; input_errors=[]
                    for x in coords:
                        vec=scale*(directions@x)
                        plus=cap.forward_qkv(batch,mp,gt,pos,k,alpha*vec,a.qkv)
                        minus=cap.forward_qkv(batch,mp,gt,pos,k,-alpha*vec,a.qkv)
                        z=pair_response(plus,minus,k,alpha,anchors,run.device,a.qkv,a.heads)
                        actual=z['source']; actual_inputs.append(actual@directions/scale)
                        leak.append(norm(actual-directions@(directions.T@actual))/max(norm(actual),1e-12))
                        input_errors.append(norm(actual-vec)/max(norm(vec),1e-12))
                        # Cosine scores to frozen source prototype directions
                        # and actual normalized source coordinates, not
                        # probabilities or independent causal semantic units.
                        q0=clean['obj'][k]-gray_obj[k]
                        q1=plus['obj'][k]-gray_obj[k]; q2=minus['obj'][k]-gray_obj[k]
                        read.append(np.stack([q/max(norm(q),1e-12)@space['dirs'].T for q in (q0,q1,q2)]))
                        # Even term: departure from antisymmetry around the
                        # clean state. No 1/alpha^2 claim; compare raw scale.
                        st=(plus['last'].astype(np.float64)+minus['last']-2*clean['last'])/2
                        lg=(logits(plus)+logits(minus)-2*logits(clean))/2
                        even.append(dict(state=st.reshape(-1,A,4),logit=lg))
                        audits.append(z['audit']); responses.append(z)
                        del plus,minus
                    tag=f'{base}_s{k}_{kind}_a{a.doses.index(alpha)}'
                    arrays[tag+'_coords']=coords
                    arrays[tag+'_actual_input']=np.asarray(actual_inputs,dtype=np.float32)
                    arrays[tag+'_source_readout']=np.asarray(read,dtype=np.float32)
                    arrays[tag+'_even_state']=np.stack([z['state'] for z in even]).astype(np.float32)
                    arrays[tag+'_even_logit']=np.stack([z['logit'] for z in even]).astype(np.float32)
                    for name in ('state','component','logit','head'):
                        if name=='head' and not a.heads: continue
                        arrays[tag+'_'+name]=np.stack([z[name] for z in responses]).astype(np.float32)
                    item['responses'].append(dict(tag=tag,source=k,kind=kind,alpha=alpha,rank=rank,scale=scale,
                         mixed=len(mixes),max_input_leak=max(leak),max_input_error=max(input_errors),
                         actual_input_condition=float(np.linalg.cond(np.asarray(actual_inputs)[:rank])),
                         max_additivity=max(z['additivity'] for z in audits),
                         max_qk_l1=max(z['max_qk_l1'] for z in audits),
                         max_qk_endpoint=max(z['max_qk_endpoint'] for z in audits)))
            info.append(item)
            print(f'[MAP] sid={sid} {j+1}/{len(p["conditions"])} {cid}',flush=True)
    arrays['metadata']=np.array(json.dumps(dict(sid=sid,image_id=str(m['image_id']),gt=gt,group=p['group'],
                                              anchors=anchors,prompts=info)))
    e8.atomic_npz(out/'samples'/f'{sid}.npz',**arrays)


PERMS=np.asarray([p for p in itertools.permutations(range(4)) if p!=(0,1,2,3)])
METRICS=('strength','alignment','diag_minus_off','row_top1','effective_rank','sv1','sv2','sv3','null_alignment','mapping_percentile')


def batch_cos(x,y):
    dot=np.sum(x*y,axis=(-2,-1)); den=np.linalg.norm(x,axis=(-2,-1))*np.linalg.norm(y,axis=(-2,-1))
    return np.divide(dot,den,out=np.full_like(dot,np.nan,dtype=float),where=den>1e-15)


def relative_batch(x,y):
    den=np.linalg.norm(x,axis=(-2,-1))+np.linalg.norm(y,axis=(-2,-1))
    num=2*np.linalg.norm(x-y,axis=(-2,-1))
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den>1e-12)


def matrix_metrics(T,C,target):
    """Vectorized over arbitrary leading axes. T [...,4,4] aligned.
    Alignment is signed cosine, not accuracy. Fractional top-1 ties.
    Exact mapping null compares all 23 wrong column permutations.
    """
    T=np.asarray(T,dtype=np.float64); target=np.asarray(target,dtype=np.float64)
    sv=np.linalg.svd(T,compute_uv=False); mass=sv.sum(-1)
    p=np.divide(sv,mass[...,None],out=np.zeros_like(sv),where=mass[...,None]>1e-12)
    er=np.where(mass>1e-12,np.exp(-np.sum(p*np.log(np.maximum(p,1e-300)),axis=-1)),0.)
    diag=np.diagonal(T,axis1=-2,axis2=-1); off=(T.sum(-1)-diag)/3
    strength=np.linalg.norm(T,axis=(-2,-1)); active=strength>1e-10
    top=np.isclose(T,np.max(T,axis=-1,keepdims=True),rtol=1e-7,atol=1e-12)
    row_acc=np.mean(np.diagonal(top,axis1=-2,axis2=-1)/top.sum(-1),axis=-1)
    row_acc=np.where(active,row_acc,np.nan)
    align=np.where(active,batch_cos(T,target),np.nan)
    # Column permutation preserves Frobenius norm. Pre-permute target
    # instead of constructing a large [...,23,4,4] response tensor.
    null_targets=np.stack([target[:,np.argsort(p)] for p in PERMS])
    ndot=np.einsum('...ij,pij->...p',T,null_targets)
    denom=strength*norm(target)
    null=np.divide(ndot,denom[...,None],out=np.full_like(ndot,np.nan),where=active[...,None])
    nullmean=np.where(active,np.sum(np.nan_to_num(null),axis=-1)/len(PERMS),np.nan)
    gt=align[...,None]
    pct=np.where(active,np.mean((gt>null+1e-10)+.5*(np.abs(gt-null)<=1e-10),axis=-1),np.nan)
    return np.stack([strength,align,np.mean(diag-off,axis=-1),row_acc,er,
                     sv[...,0],sv[...,1],sv[...,2],nullmean,pct],axis=-1)

def linear_errors(arr,coords,rank,alpha,even=None):
    # arr [direction, ... ,4], first rank nominal unit coordinates.
    J=arr[:rank].astype(np.float64)
    if len(coords)>rank:
        pred=np.tensordot(coords[rank:],J,axes=1)
        actual=arr[rank:].astype(np.float64)
        # Aggregate over held-out directions and output dimensions, keep
        # layer/anchor axis. Symmetric relative error bounded by 2.
        axes=(0,actual.ndim-1)
        err=np.sqrt(np.sum((actual-pred)**2,axis=axes))
        den=np.sqrt(np.sum(actual**2,axis=axes))+np.sqrt(np.sum(pred**2,axis=axes))
        rel=np.divide(2*err,den,out=np.full_like(err,np.nan),where=den>1e-12)
    else:
        err=np.full(J.shape[1:-1],np.nan); rel=err.copy()
    if even is not None:
        ev=np.sqrt(np.sum(even.astype(np.float64)**2,axis=(0,even.ndim-1)))
        odd=alpha*np.sqrt(np.sum(arr.astype(np.float64)**2,axis=(0,arr.ndim-1)))
        ratio=np.divide(ev,odd,out=np.full_like(ev,np.nan),where=odd>1e-12)
    else: ratio=np.full_like(err,np.nan)
    return err,rel,ratio


def summarize(out,settings,spaces):
    # Each question has equal weight, then mappings within its subset.
    # Report mean of per-prompt metrics, plus matrices of mean responses.
    # Cross-mapping prediction uses other mappings of the SAME question,
    # not a global held-out model fit.
    sums={}; mat_sums={}; consist={}; lin={}; audits=[]; completed=[]; perq=[]; reader_rows=[]; src_rows=[]
    anchors=settings['anchors']
    def add(dst,k,x):
        x=np.asarray(x,dtype=np.float64); valid=np.isfinite(x)
        if k not in dst: dst[k]=[np.zeros_like(x),np.zeros_like(x),0]
        dst[k][0]+=np.where(valid,x,0.); dst[k][1]+=valid; dst[k][2]+=1
    def avg(v):
        return np.divide(v[0],v[1],out=np.full_like(v[0],np.nan),where=v[1]>0)
    def meanlist(x):
        z=np.asarray(x,dtype=np.float64); n=np.isfinite(z).sum(0)
        return np.divide(np.nansum(z,axis=0),n,out=np.full(z.shape[1:],np.nan),where=n>0)
    for sid in tqdm(settings['sids'],desc='E11 operator summary'):
        f=out/'samples'/f'{sid}.npz'
        if not f.exists(): continue
        with np.load(f,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata'].item())); completed.append(sid)
            qm=defaultdict(list); qt=defaultdict(list); ql=defaultdict(list); mapping_cache=defaultdict(list)
            dose_cache=defaultdict(dict)
            for j,item in enumerate(meta['prompts']):
                group=meta['group']; correct=item['correct']
                pk=f'p{j}'
                clean=data[pk+'_clean_state']
                actual=LETTERS.index(item['mapping'][item['clean_pred']]); expected=LETTERS.index(item['mapping'][meta['gt']])
                for ai,anc in enumerate(anchors):
                    pred=int(np.argmax(clean[anc+1,ai]))
                    reader_rows.append(dict(sid=sid,group=group,condition_id=item['condition_id'],anchor=anc,
                                            correct=correct,actual_match=pred==actual,expected_match=pred==expected,
                                            predicted_letter=LETTERS[pred],actual_letter=LETTERS[actual],expected_letter=LETTERS[expected]))
                subs=['ALL',group,'correct' if correct else 'wrong']
                if group=='G2': subs.append('G2_correct' if correct else 'G2_wrong')
                perm=[LETTERS.index(item['mapping'][r]) for r in REL]
                for z in item['responses']:
                    k,kind,alpha,rank,tag=[z[t] for t in ('source','kind','alpha','rank','tag')]
                    space=spaces[k]; C=space['C']; target=space['target']
                    coords=data[tag+'_coords']; X=data[tag+'_actual_input'][:rank].astype(np.float64)
                    sr=data[tag+'_source_readout'].astype(np.float64)
                    # Frozen E2 cosine reader is in semantic order already.
                    # Its finite-difference operator is a source calibration,
                    # never reinterpreted as a downstream letter reader.
                    srJ=(sr[:rank,1]-sr[:rank,2])/(2*alpha)
                    srT=center(C@srJ)
                    src_rows.append(dict(sid=sid,group=group,condition_id=item['condition_id'],source=k,kind=kind,alpha=alpha,
                                         correct=correct,clean_semantic_match=int(np.argmax(sr[0,0]))==REL.index(meta['gt']),
                                         **dict(zip(METRICS,map(float,matrix_metrics(srT,C,target))))))
                    audits.append(dict(sid=sid,group=group,condition_id=item['condition_id'],
                                       correct=correct,replay_agree=item['replay_agree'],**z))
                    # Nominal coordinate derivatives. Actual BF16 edit
                    # calibration in audit; alternative calibrated state/logit
                    # matrices are saved in per-question NPZ postprocessing.
                    fields={'state':data[tag+'_state'],'logit':data[tag+'_logit']}
                    co=data[tag+'_component']
                    fields.update({name:co[:,i] for i,name in enumerate(FIELDS)
                                   if settings['qkv'] or name not in ('query','key','routing_remainder')})
                    fields['state_calibrated']=np.linalg.solve(X,fields['state'][:rank].reshape(rank,-1)).reshape(fields['state'][:rank].shape) if np.linalg.cond(X)<100 else np.full_like(fields['state'][:rank],np.nan)
                    fields['logit_calibrated']=np.linalg.solve(X,fields['logit'][:rank]) if np.linalg.cond(X)<100 else np.full_like(fields['logit'][:rank],np.nan)
                    for name,arr in fields.items():
                        if not np.isfinite(arr[:rank]).all(): continue
                        # output [layer,anchor,4 semantic,4 letters]; logits
                        # use dummy layer/anchor slots then label as final.
                        J=arr[:rank].astype(np.float64)
                        T=np.moveaxis(np.tensordot(C,J,axes=1),0,-2)
                        T=center(T)
                        if 'logit' in name: T=T[None,None]
                        aligned=T[...,perm]
                        ms=matrix_metrics(aligned,C,target)
                        base=(k,kind,alpha,name)
                        for sub in subs:
                            qm[(*base,sub)].append(ms)
                            qt[(*base,sub,'letter')].append(T)
                            qt[(*base,sub,'semantic')].append(aligned)
                        # Same prompt matrix across dose, plus cross-map
                        # consistency among independent held-out mappings.
                        mapping_cache[base].append((item['condition_id'],correct,T,aligned))
                        dose_cache[k,kind,name,item['condition_id']][alpha]=T
                        if name not in ('state_calibrated','logit_calibrated'):
                            ev=data[tag+'_even_'+name] if name in ('state','logit') else None
                            er,rel,ratio=linear_errors(arr,coords,rank,alpha,ev)
                            if name=='logit': er,rel,ratio=[np.asarray(x).reshape(1,1) for x in (er,rel,ratio)]
                            vals=np.stack([er,rel,ratio],axis=-1)
                            for sub in subs: ql[(*base,sub)].append(vals)
            for key,vs in qm.items():
                v=meanlist(vs); add(sums,key,v)
                if key[3] in ('logit','state') and key[-1] in ('ALL','correct','wrong','G2_correct','G2_wrong'):
                    k,kind,alpha,name,sub=key
                    layers=[0] if name=='logit' else [l+1 for l in (24,27,29,31,32,34,35) if l+1<v.shape[0]]
                    for i in layers:
                        for j in range(v.shape[1]):
                            perq.append(dict(sid=sid,image_id=meta['image_id'],group=meta['group'],gt=meta['gt'],
                                             source=k,kind=kind,alpha=alpha,field=name,subset=sub,layer=(-1 if name=='logit' else i-1),
                                             anchor=('logit' if name=='logit' else anchors[j]),n_mappings=len(vs),
                                             **dict(zip(METRICS,map(float,v[i,j])))))
            for key,vs in qt.items(): add(mat_sums,key,np.mean(vs,axis=0))
            for key,vs in ql.items(): add(lin,key,meanlist(vs))
            for base,items in mapping_cache.items():
                for sub in ('ALL',meta['group'],'correct','wrong',
                            *(['G2_correct','G2_wrong'] if meta['group']=='G2' else [])):
                    use=[x for x in items if sub in ('ALL',meta['group']) or x[1]==(sub in ('correct','G2_correct'))]
                    if len(use)<2: continue
                    # Leave-one-map-out: mean operator in semantic coordinates,
                    # predict held-out operator; compare raw-letter template.
                    Ts=np.stack([x[2] for x in use]); As=np.stack([x[3] for x in use]); n=len(use)
                    predA=(As.sum(0)-As)/(n-1); predT=(Ts.sum(0)-Ts)/(n-1)
                    vals=np.stack([batch_cos(As,predA),batch_cos(Ts,predT),relative_batch(As,predA),
                                   np.linalg.norm(predA,axis=(-2,-1))],axis=-1)
                    add(consist,(*base,sub),meanlist(vals))
            # Compare dose-normalized matrices at the same prompt; alpha
            # choices are not independent observations.
            for (k,kind,name,cid),vals in dose_cache.items():
                for a,b in itertools.combinations(sorted(vals),2):
                    x,y=vals[a],vals[b]
                    met=np.stack([batch_cos(x,y),relative_batch(x,y)],axis=-1)
                    # Use mapping-weighted within question for this key.
                    ql[(k,kind,a,name,f'dose:{b}')].append(met)
            for key,vs in ql.items():
                if key[-1].startswith('dose:'): add(lin,key,meanlist(vs))
    if not completed: raise RuntimeError('No completed E11 questions')
    rows=[]; cons=[]; nonlinear=[]
    def loc(name,i,j):
        return (-1,'logit') if 'logit' in name else (i-1 if name.startswith('state') else i,anchors[j])
    for (k,kind,alpha,name,sub),v in sorted(sums.items()):
        x=avg(v)
        for i,j in np.ndindex(x.shape[:2]):
            l,anchor=loc(name,i,j)
            rows.append(dict(source=k,kind=kind,alpha=alpha,field=name,subset=sub,layer=l,anchor=anchor,
                             n_questions=v[2],n_valid_alignment=int(v[1][i,j,1]),
                             **dict(zip(METRICS,map(float,x[i,j])))))
    # Stream large matrix table rather than materializing millions of dicts.
    matrix_path=out/'operator_matrix.csv'; tmp=matrix_path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['source','kind','alpha','field','subset','layer','anchor','coordinate','input','output','n_questions','mean'])
        writer.writeheader()
        for (k,kind,alpha,name,sub,coord),v in sorted(mat_sums.items()):
            x=avg(v)
            for i,j,r,c in np.ndindex(x.shape):
                l,anchor=loc(name,i,j)
                writer.writerow(dict(source=k,kind=kind,alpha=alpha,field=name,subset=sub,layer=l,anchor=anchor,
                                     coordinate=coord,input=REL[r],output=(REL if coord=='semantic' else LETTERS)[c],
                                     n_questions=v[2],mean=float(x[i,j,r,c])))
    tmp.replace(matrix_path)
    for (k,kind,alpha,name,sub),v in sorted(consist.items()):
        x=avg(v)
        for i,j in np.ndindex(x.shape[:2]):
            l,anchor=loc(name,i,j)
            cons.append(dict(source=k,kind=kind,alpha=alpha,field=name,subset=sub,layer=l,anchor=anchor,
                             n_questions=v[2],n_valid=int(v[1][i,j,0]),
                             aligned_cos=float(x[i,j,0]),raw_cos=float(x[i,j,1]),
                             loo_relative_error=float(x[i,j,2]),loo_template_norm=float(x[i,j,3])))
    for (k,kind,alpha,name,sub),v in sorted(lin.items()):
        x=avg(v)
        cols=('dose_cos','dose_relative_error') if sub.startswith('dose:') else ('mixed_abs_error','mixed_relative_error','even_to_odd_ratio')
        for i,j in np.ndindex(x.shape[:2]):
            l,anchor=loc(name,i,j)
            nonlinear.append(dict(source=k,kind=kind,alpha=alpha,field=name,subset=sub,layer=l,anchor=anchor,
                                  n_questions=v[2],**dict(zip(cols,map(float,x[i,j])))))
    for name,data in [('operator_metrics.csv',rows),('mapping_consistency.csv',cons),
                      ('operator_nonlinearity.csv',nonlinear),('operator_audit.csv',audits),('operator_question_metrics.csv',perq),('reader_validation.csv',reader_rows),('source_readout_operator.csv',src_rows)]:
        csvwrite(out/name,data)
    # Reader validation is averaged within each question before averaging
    # questions, and reported separately at each native anchor.
    read_report={}
    for anc in anchors:
        for sub in ('ALL','correct','wrong'):
            rr=[r for r in reader_rows if r['anchor']==anc and (sub=='ALL' or r['correct']==(sub=='correct'))]
            qq=defaultdict(list)
            for r in rr: qq[r['sid']].append([r['actual_match'],r['expected_match']])
            if qq:
                v=np.mean([np.mean(v,axis=0) for v in qq.values()],axis=0)
                read_report[f'{anc}/{sub}']=dict(n_questions=len(qq),actual_accuracy=float(v[0]),expected_accuracy=float(v[1]))
    rep=dict(n=len(completed),expected=len(settings['sids']),reader_validation=read_report,n_prompts=len({(x['sid'],x['condition_id']) for x in audits}),
             anchors=anchors,source_ranks={str(k):spaces[k]['rank'] for k in settings['sources']},
             replay_agreement=float(np.mean([x['replay_agree'] for x in audits])),
             max_additivity=max(x['max_additivity'] for x in audits),max_qk_l1=max(x['max_qk_l1'] for x in audits),
             max_qk_endpoint=max(x['max_qk_endpoint'] for x in audits),
             max_input_error=max(x['max_input_error'] for x in audits),max_input_leak=max(x['max_input_leak'] for x in audits),
             max_actual_input_condition=max(x['actual_input_condition'] for x in audits),
             caveats=['Finite differences of frozen object-pair subspace, not the complete nonlinear model function.',
                      'Pooled donor reader is globally fixed; train/test images and mappings disjoint, not relation-disjoint.',
                      'Four class rows reconstructed from local measured basis; mixed probes evaluate local superposition.',
                      'Random controls use orthogonal complement, same rank and scale; arbitrary class coordinate labels.',
                      'Alignment against representable centered identity; zero matrices excluded from alignment.',
                      'Local component matrices sum additively but are not path-specific causal mediation.',
                      'Last query only; fixed reader anchor geometry can change by layer.',
                      'Mapping LOO predicts within question from other held-out mappings; no cross-question generalization claim.'])
    e6.save_json(out/'operator_report.json',rep); print(json.dumps(rep,indent=2),flush=True)
    print('\n=== SOURCE READOUT OPERATOR: ALL ===')
    print('source kind alpha n strength alignment diag_gap clean_semantic_match')
    sq=defaultdict(lambda:defaultdict(list))
    for r in src_rows: sq[(r['source'],r['kind'],r['alpha'])][r['sid']].append([r[x] for x in ('strength','alignment','diag_minus_off','clean_semantic_match')])
    for key,qs in sorted(sq.items()): print(*key,len(qs),*(f'{v:+.5f}' for v in meanlist([meanlist(v) for v in qs.values()])))
    print('\n=== OPERATOR EVOLUTION: PRIMARY ANCHOR ===')
    print('source kind alpha field layer strength alignment diag_gap row_top1 eff_rank')
    for r in rows:
        if r['subset']!='ALL' or r['anchor'] not in (anchors[0],'logit'): continue
        if r['field'] not in ('state','logit','query','key','routing','value','mlp','attention'): continue
        if 'logit' not in r['field'] and (r['layer']<=r['source'] or r['layer'] not in (21,23,24,25,26,27,28,29,30,31,32,34,35)): continue
        print(*(r[x] for x in ('source','kind','alpha','field','layer')),*(f'{r[x]:+.5f}' for x in ('strength','alignment','diag_minus_off','row_top1','effective_rank')))
    print('\n=== CROSS-MAPPING CONSISTENCY: PRIMARY ANCHOR ===')
    print('source kind alpha field layer subset n aligned_cos raw_cos loo_error')
    for r in cons:
        if r['anchor'] not in (anchors[0],'logit') or r['field'] not in ('state','logit') or r['subset'] not in ('ALL','correct','wrong','G2_correct','G2_wrong'): continue
        if r['field']=='state' and (r['layer']<=r['source'] or r['layer'] not in (27,29,31,32,35)): continue
        print(*(r[x] for x in ('source','kind','alpha','field','layer','subset','n_questions')),
              *(f'{r[x]:+.5f}' for x in ('aligned_cos','raw_cos','loo_relative_error')))
    print('\n=== FULL LOGIT OPERATORS: SEMANTIC-ALIGNED MEANS ===')
    for k,kind,alpha,sub in itertools.product(settings['sources'],settings['kinds'],settings['alphas'],('ALL','G2_correct','G2_wrong')):
        v=mat_sums.get((k,kind,alpha,'logit',sub,'semantic'))
        if v is None: continue
        print(k,kind,alpha,sub,'n=',v[2]); print(np.array2string(avg(v)[0,0],precision=5,suppress_small=True))
    print('\n=== G2 PAIRED OPERATOR METRICS: CORRECT MINUS WRONG ===')
    print('source kind alpha field layer anchor n strength_gap alignment_gap diag_gap')
    pq=defaultdict(dict)
    for r in perq:
        if r['group']=='G2' and r['subset'] in ('G2_correct','G2_wrong'):
            key=tuple(r[x] for x in ('source','kind','alpha','field','layer','anchor','sid'))
            pq[key][r['subset']]=r
    gap=defaultdict(list)
    for key,ss in pq.items():
        if set(ss)=={'G2_correct','G2_wrong'}:
            gap[key[:-1]].append([ss['G2_correct'][f]-ss['G2_wrong'][f] for f in ('strength','alignment','diag_minus_off')])
    for key,vs in sorted(gap.items()):
        if key[-1] not in (anchors[0],'logit'): continue
        print(*key,len(vs),*(f'{x:+.5f}' for x in meanlist(vs)))
    print('\n=== MIXED-DIRECTION / DOSE VALIDATION ===')
    for r in nonlinear:
        if r['field'] not in ('state','logit') or r['anchor'] not in (anchors[0],'logit'): continue
        if r['subset']!='ALL' and not r['subset'].startswith('dose:'): continue
        if r['field']=='state' and r['layer'] not in (27,32,35): continue
        print(*(r[x] for x in ('source','kind','alpha','field','layer','subset')),
              *(f'{r[x]:+.5f}' for x in ('mixed_relative_error','even_to_odd_ratio','dose_cos','dose_relative_error') if x in r))
    print(f'[DONE] {out}',flush=True)


def selftest():
    rng=np.random.default_rng(7); D=12
    mu=rng.normal(size=(4,D)); M=rng.normal(size=(D,2))
    sp={'L20_centroids':mu,'L20_M':M}
    s=spatial_basis(sp,20,1e-4); assert s['rank']==3
    C=s['C'].astype(float); T=s['target'].astype(float)
    J=np.linalg.pinv(C)@T
    assert np.max(np.abs(C@J-T))<1e-6
    for perm in itertools.permutations(range(4)):
        raw=T[:,np.argsort(perm)]
        assert abs(matrix_metrics(raw[:,perm],C,T)[1]-1)<1e-6
    x=np.concatenate([np.eye(3),mixed_coords(3,2,42)],axis=0)
    arr=(x@J)[:,None,None,:]
    _,err,_=linear_errors(arr,x,3,5)
    assert float(err[0,0])<1e-6
    U=s['U']; R=control_basis(U,rng)
    assert norm(U.T@R)<1e-5 and norm(R.T@R-np.eye(3))<1e-5
    # Pooled reader recovery with missing below donor cells.
    good=REL[:3]; rels={g:[r for r in good if r!=g] for g in REL}
    centers=rng.normal(size=(3,2,4,D))
    means=np.stack([np.mean([centers[good.index(r)] for r in rels[g]],axis=0) for g in REL])
    c=means.mean(2); z=means-c[:,:,None]; sc=np.sqrt(np.mean(np.sum(z*z,axis=-1),axis=2))
    W=(z/sc[:,:,None,None]**2).transpose(0,1,3,2)
    w,cc,_=common_reader(dict(W=W,center=c,scale=sc),dict(relations_by_excluded_gt=rels))
    pooled=centers.mean(0); pc=pooled.mean(1); pm=pooled-pc[:,None]
    ps=np.mean(np.sum(pm*pm,axis=-1),axis=1)
    assert np.allclose(w,(pm/ps[:,None,None]).transpose(0,2,1),atol=1e-6)
    assert np.allclose(cc,pc,atol=1e-6)
    print('[SELFTEST] rank, permutations, mixing, random subspace and pooled reader checks passed',flush=True)


def load_spaces(path):
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f['metadata'].item()))
        spaces={int(k):dict(v,U=f[f'U{k}'],C=f[f'C{k}'],target=f[f'T{k}'],dirs=f[f'D{k}']) for k,v in meta.items()}
        return spaces,f['W'].copy(),f['center'].copy()


def main():
    a=args()
    if a.phase=='selftest': selftest(); return
    out=Path(a.output_dir); root=Path(a.e8_dir); e2root=Path(a.e2_dir)
    if out.resolve() in (root.resolve(),e2root.resolve(),Path(a.e1_dir).resolve()): raise RuntimeError('Separate output required')
    out.mkdir(parents=True,exist_ok=True); (out/'samples').mkdir(exist_ok=True)
    cp=out/'config.json'; bp=out/'operator_basis.npz'
    if a.phase=='summary':
        spaces,_,_=load_spaces(bp); summarize(out,json.loads(cp.read_text()),spaces); return
    cfg=json.loads((root/'config.json').read_text()); plan=json.loads((root/'plan.json').read_text())
    if not set(a.sources)<=set(cfg['source_layers']): raise RuntimeError('Use existing E8 source layers')
    for name,path in [('e1_sha256',Path(a.e1_dir)/'runs.jsonl'),('e2_readout_sha256',e2root/'readout.jsonl'),
                      ('e2_basis_sha256',e2root/'basis.npz'),('e2_config_sha256',e2root/'readout_config.json')]:
        if e1.sha256(path)!=cfg[name]: raise RuntimeError(f'E8 fingerprint mismatch: {name}')
    import analyze_coco_centroid_generation_step1_v4 as base
    import eval_coco_multilayer_relation_trajectory_repair_v1 as traj
    import eval_qwen_coco_randmap_late_spatial_deconfound_quick as rm
    oldcfg=json.loads((e2root/'readout_config.json').read_text())
    for k in ('model','attn_impl','seed','gray_value'): setattr(a,k,oldcfg[k])
    a.max_samples=0; two=base.import_two_object_module()
    meta,recs,by,audit=e2.data(a,out,base,traj,rm,two)
    if any(audit[k]!=oldcfg[k] for k in ('prompt_sha256','annotation_sha256')): raise RuntimeError('Data changed')
    md={m['sid']:m for m in meta}
    selected=make_plan(plan,a,by)
    if not selected or any(str(md[p['sid']]['image_id']) in set(plan['train_images']) for p in selected): raise RuntimeError('Test image split invalid')
    if any(c in plan['train_mappings'] for p in selected for c in p['conditions']): raise RuntimeError('Mapping leakage')
    with np.load(e2root/'basis.npz') as b: sp={k:b[k] for k in b.files}
    with np.load(root/'decision_basis.npz') as b: basis={k:b[k] for k in b.files}
    anchors=basis['anchors'].tolist()
    W,reader_center,ra=common_reader(basis,json.loads((root/'donor_audit.json').read_text()))
    spaces={k:spatial_basis(sp,k,a.svd_rtol) for k in a.sources}
    for k in spaces: spaces[k]['dirs']=sp[f'L{k}_dirs']
    settings=dict(version=1,e8_config_sha256=e1.sha256(root/'config.json'),e8_plan_sha256=e1.sha256(root/'plan.json'),
                  e8_basis_sha256=e1.sha256(root/'decision_basis.npz'),donor_audit_sha256=e1.sha256(root/'donor_audit.json'),
                  sids=[p['sid'] for p in selected],sources=a.sources,alphas=a.doses,kinds=a.kinds,anchors=anchors,
                  mappings=selected[0]['conditions'],svd_rtol=a.svd_rtol,mixed=a.mixed,qkv=a.qkv,heads=a.heads)
    if a.resume:
        if json.loads(cp.read_text())!=settings or not bp.exists(): raise RuntimeError('Resume config mismatch')
        spaces,W,reader_center=load_spaces(bp)
    else:
        if cp.exists() and not a.overwrite: raise RuntimeError('Use --resume or --overwrite')
        if a.overwrite:
            for f in (out/'samples').glob('*.npz'): f.unlink()
        e6.save_json(cp,settings); e6.save_json(out/'plan.json',selected); e6.save_json(out/'reader_audit.json',ra)
        z=dict(W=W,center=reader_center)
        sm={}
        for k,v in spaces.items():
            sm[k]={key:val for key,val in v.items() if key not in ('U','C','target','dirs')}
            for name,key in (('U','U'),('C','C'),('T','target'),('D','dirs')): z[f'{name}{k}']=v[key]
        z['metadata']=np.array(json.dumps(sm))
        e8.atomic_npz(bp,**z)
    a.attn_impl='eager'; run=e2.Runner(a,base,rm,traj,two)
    if max(a.sources)>=len(run.layers)-1: raise RuntimeError('Invalid receiver depth')
    n=sum(len(p['conditions']) for p in selected)
    fwd=len(selected)+n*(1+2*len(a.kinds)*len(a.doses)*sum(v['rank']+(a.mixed if v['rank']>1 else 0) for v in spaces.values()))
    print(f'[E11] questions={len(selected)} prompts={n} ranks={ {k:v["rank"] for k,v in spaces.items()} } planned_forwards={fwd}',flush=True)
    print('[READER]',json.dumps(ra),flush=True)
    for p in tqdm(selected,desc='Full operator tracing'):
        sid=p['sid']
        if (out/'samples'/f'{sid}.npz').exists(): continue
        trace_one(a,run,md[sid],recs[sid],by[sid],p,spaces,W,reader_center,anchors,cfg,out)
        print(f'[SAVED] sid={sid} group={p["group"]}',flush=True)
    if a.phase=='all': summarize(out,settings,spaces)


if __name__=='__main__':
    main()
