#!/usr/bin/env python3
"""E10: causal last-query Q/K/V and attention->MLP pathway tests.

Reuse exact E8 donors, test prompts and spatial directions. E9 motivates
receiver stages, but all query heads are included. Single-block interventions
on LAST QUERY ONLY: replace pre-o_proj head vector with mixed post-mRoPE
Q/K/V result, not raw K/V for every query. Other token states are untouched.
Block = edited forward with a selected input restored to clean.
Keep = clean forward with a selected input transplanted from edited.
MLP restore = block attention on edited run, restore edited last MLP output.
This tests local dependence under controlled interventions, not complete
natural path mediation. Central +/- responses and question-weighted G2 pairs.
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
import eval_qwen3b_coco_spatial_decision_computation_v1 as e8
import eval_qwen3b_coco_token_qkv_transformation_v1 as e9
import eval_qwen3b_coco_spatial_decision_tracking_v1 as e2
import eval_qwen3b_coco_paired_randmap_invariance_v1 as e1
import eval_qwen3b_coco_decision_geometry_tracking_v1 as e6

REL, LETTERS=e8.REL,e8.LETTERS
PARTS=('Q','K','V','ATTN','MLP')
CONDITIONS=('full','block_Q','block_K','block_V','block_ATTN','block_MLP',
            'keep_Q','keep_K','keep_V','keep_ATTN','keep_MLP',
            'block_ATTN_restore_MLP')


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','trace','summary','selftest'],default='all')
    p.add_argument('--e1-dir',default='output/di_e1_all440')
    p.add_argument('--e2-dir',default='output/di_e2_tracking')
    p.add_argument('--e8-dir',default='output/di_e8_computation')
    p.add_argument('--output-dir',default='output/di_e10_causal')
    p.add_argument('--data-root',default='data')
    p.add_argument('--prompt-jsonl',default='prompts/COCO_QA_two_obj_with_answer_four_options.jsonl')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--source-layers',default='20')
    p.add_argument('--receivers',default='24,27,29,31,34',help='Block outputs, or all downstream blocks')
    p.add_argument('--alphas',default='5')
    p.add_argument('--kinds',default='spatial,random')
    p.add_argument('--limit',type=int,default=0,help='0 = all exact E8 test questions')
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    a.sources=sorted(set(int(x) for x in a.source_layers.split(',')))
    a.doses=sorted(set(float(x) for x in a.alphas.split(',')))
    a.kinds=sorted(set(a.kinds.split(',')))
    a.receivers_requested='all' if a.receivers=='all' else sorted(set(int(x) for x in a.receivers.split(',')))
    if a.limit<0 or not a.sources or min(a.sources)<0 or not a.doses or any(not np.isfinite(x) or x<=0 for x in a.doses): p.error('Invalid settings')
    if not a.kinds or not set(a.kinds)<={'spatial','random'}: p.error('Invalid kinds')
    if a.bootstrap<0 or (a.resume and a.overwrite): p.error('Invalid bootstrap/resume settings')
    return a


def cp(x): return x.detach().cpu().clone()
def f32(x): return x.detach().float()
def norm(x): return float(torch.linalg.vector_norm(f32(x)).item())
def delta_norm(x,y): return norm(f32(x)-f32(y))
def relative(x,y): return delta_norm(x,y)/max(norm(y),1e-12)
def cpu_array(t): return t.detach().float().cpu().numpy().copy()
def write_csv(path,rows):
    if not rows: return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


class Capture:
    def __init__(self,run,W):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
        self.rope=apply_multimodal_rotary_pos_emb
        self.run=run; self.L=len(run.layers)
        self.W=torch.as_tensor(W,device=run.device,dtype=torch.float32)

    def forward(self,batch,row,gt,pos,targets=(),source=None,delta=None,patch=None):
        """Capture clean/edited target QKV or patch a SINGLE target.
        patch = {layer, z?, mlp?, expected_z, expected_mlp?}.
        z is last-query concatenated head output, before o_proj.
        Return real output logits and all projected last-token states.
        """
        run=self.run; n=batch['input_ids'].shape[1]; s,r=pos
        tmp={}; rec={}; hooks=[]; trajectory={}; observed={}
        counts=Counter()
        targets=set(targets)
        pl=patch['layer'] if patch else -1
        def save_last(x): return x.detach().float()@self.W
        def bp(l):
            def f(mod,inp,kw):
                x=kw.get('hidden_states',inp[0] if inp else None)
                if x is None or x.shape[:2]!=(1,n): raise RuntimeError('Unexpected decoder input')
                if l==0: trajectory[-1]=save_last(x[0,-1])
                if l in targets: rec.setdefault(l,{})['h']=cp(x[0,-1])
            return f
        def ap(l):
            def f(mod,inp,kw):
                rope=kw.get('position_embeddings')
                if rope is None or kw.get('past_key_value') is not None: raise RuntimeError('Missing mRoPE or unexpected KV cache')
                mask=kw.get('attention_mask')
                if mask is None:
                    mask=torch.zeros((1,1,1,n),device=run.device,dtype=self.W.dtype)
                if mask.ndim!=4: raise RuntimeError(f'Invalid mask {mask.shape}')
                tmp[l]=dict(rope=rope,mask=mask[0,:,-1,:n])
                kw=dict(kw); kw['output_attentions']=True
                return inp,kw
            return f
        def raw(l,k):
            def f(mod,inp,out): tmp[l][k]=out
            return f
        def op(l):
            def f(mod,inp):
                z=inp[0][0,-1]
                if l in targets: rec[l]['z']=cp(z)
                if l!=pl: return
                observed['replay_z_rel']=relative(z,patch['expected_z'].to(z.device))
                observed['replay_z_exact']=bool(torch.equal(z,patch['expected_z'].to(z.device)))
                if 'z' in patch:
                    x=inp[0].clone()
                    x[0,-1]=patch['z'].to(x.device,x.dtype)
                    observed['patched_z_delta']=delta_norm(x[0,-1],z)
                    counts['z']+=1
                    return (x,*inp[1:])
            return f
        def ao(l,att):
            def f(mod,inp,out):
                y=out[0][0,-1]
                if l==pl: observed['attn_projection']=cpu_array(save_last(y)).tolist()
                if l not in targets: return
                d=tmp.pop(l); H=att.num_heads; G=att.num_key_value_heads; D=att.head_dim
                q=d['q'].reshape(1,n,H,D).transpose(1,2)
                k=d['k'].reshape(1,n,G,D).transpose(1,2)
                q,k=self.rope(q,k,*d['rope'],att.rope_scaling['mrope_section'])
                v=d['v'].reshape(n,G,D).transpose(0,1)
                A=out[1][0,:,-1,:]
                if A.shape!=(H,n): raise RuntimeError('Bad attention shape')
                rec[l].update(q=cp(q[0,:,-1:,:]),k=cp(k[0]),v=cp(v),A=cp(A),
                              mask=cp(d['mask']),groups=int(att.num_key_value_groups),
                              head_dim=int(D),a=cp(y))
            return f
        def mo(l):
            def f(mod,inp,out):
                y=out[0,-1]
                if l in targets: rec[l]['m']=cp(y)
                if l!=pl: return
                if 'expected_mlp' in patch:
                    observed['replay_mlp_rel']=relative(y,patch['expected_mlp'].to(y.device))
                if 'mlp' in patch:
                    x=out.clone(); x[0,-1]=patch['mlp'].to(x.device,x.dtype)
                    observed['patched_mlp_delta']=delta_norm(x[0,-1],y)
                    counts['mlp']+=1; y=x[0,-1]
                    observed['mlp_projection']=cpu_array(save_last(y)).tolist()
                    return x
                observed['mlp_projection']=cpu_array(save_last(y)).tolist()
            return f
        def source_patch(mod,inp,out):
            x=run.traj.first_tensor(out); y=x.clone()
            v=torch.as_tensor(delta,device=x.device,dtype=torch.float32)*.5
            y[0,s]=(x[0,s].float()+v).to(x.dtype)
            y[0,r]=(x[0,r].float()-v).to(x.dtype)
            observed['source_obj']=cpu_array(y[0,s].float()-y[0,r].float())
            counts['source']+=1
            return run.traj.replace_first_tensor(out,y)
        def post(l):
            def f(mod,inp,out):
                x=run.traj.first_tensor(out)
                trajectory[l]=save_last(x[0,-1])
                if l in targets: rec[l]['out']=cp(x[0,-1])
            return f
        try:
            if source is not None: hooks.append(run.layers[source].register_forward_hook(source_patch))
            for l,b in enumerate(run.layers):
                hooks.append(b.register_forward_pre_hook(bp(l),with_kwargs=True))
                att=b.self_attn
                if l in targets:
                    hooks.extend([att.register_forward_pre_hook(ap(l),with_kwargs=True),
                                  att.q_proj.register_forward_hook(raw(l,'q')),
                                  att.k_proj.register_forward_hook(raw(l,'k')),
                                  att.v_proj.register_forward_hook(raw(l,'v'))])
                if l in targets or l==pl:
                    hooks.extend([att.o_proj.register_forward_pre_hook(op(l)),
                                  att.register_forward_hook(ao(l,att)),
                                  b.mlp.register_forward_hook(mo(l))])
                hooks.append(b.register_forward_hook(post(l)))
            with torch.inference_mode():
                out=run.model(**batch,use_cache=False,return_dict=True,output_attentions=False)
                score=e1.logit_record(cpu_array(out.logits[0,-1]),run.ids,row['mapping'],gt)
                states=cpu_array(torch.stack([trajectory[l] for l in range(-1,self.L)]))
            if set(rec)!=targets or set(trajectory)!=set(range(-1,self.L)): raise RuntimeError('Missing captures')
            if counts['source']!=int(source is not None): raise RuntimeError('Source patch count')
            if patch:
                if counts['z']!=int('z' in patch) or counts['mlp']!=int('mlp' in patch): raise RuntimeError('Receiver patch count')
                if observed['replay_z_rel']>1e-5: raise RuntimeError(f'Receiver prefix replay mismatch: {observed["replay_z_rel"]}')
                if 'expected_mlp' in patch and observed['replay_mlp_rel']>1e-5: raise RuntimeError('MLP replay mismatch')
            return dict(score=score,states=states,rec=rec,observed=observed)
        finally:
            for h in hooks: h.remove()


def pattern(q,k,mask,groups,D):
    k=k.repeat_interleave(groups,dim=0)
    z=(q@k.transpose(-1,-2)).squeeze(1)/(D**.5)+mask.to(q.dtype)
    if q.dtype==torch.float16: z=torch.where(torch.isinf(z),torch.zeros_like(z),z)
    return torch.softmax(z,dim=-1,dtype=torch.float32).to(q.dtype)


def av(A,v,groups):
    return (A.unsqueeze(1)@v.repeat_interleave(groups,dim=0)).squeeze(1).reshape(-1)


def mix(base,donor,part,device):
    """Reference states are CPU native dtype. Compute last-head vectors in
    native dtype. Use observed native A when Q,K match an endpoint, and
    an anchored delta relative to actual o_proj input to reduce rounding.
    Entire ATTN uses actual captured concatenated output, not reconstruction.
    """
    if base['groups']!=donor['groups'] or base['head_dim']!=donor['head_dim'] or not torch.equal(base['mask'],donor['mask']):
        raise RuntimeError('Mismatched attention structure')
    if part=='ATTN': return donor['z'].clone(),dict(av_rel=0.,pattern_l1=0.,patch_norm=delta_norm(donor['z'],base['z']),endpoint_z_error=0.)
    with torch.inference_mode():
        b={k:base[k].to(device) for k in ('q','k','v','A','mask','z')}
        d={k:donor[k].to(device) for k in ('q','k','v','A','mask','z')}
        groups=base['groups']; D=base['head_dim']
        native=av(b['A'],b['v'],groups)
        donor_native=av(d['A'],d['v'],groups)
        pp=pattern(b['q'],b['k'],b['mask'],groups,D)
        qq=pattern(d['q'],d['k'],d['mask'],groups,D)
        l1=max(float((pp.float()-b['A'].float()).abs().sum(-1).mean().item()),
               float((qq.float()-d['A'].float()).abs().sum(-1).mean().item()))
        avrel=max(relative(native,b['z']),relative(donor_native,d['z']))
        if l1>.12 or avrel>.03: raise RuntimeError(f'QKV endpoint reconstruction: {l1}/{avrel}')
        if part=='Q': A=pattern(d['q'],b['k'],b['mask'],groups,D); V=b['v']
        elif part=='K': A=pattern(b['q'],d['k'],b['mask'],groups,D); V=b['v']
        elif part=='V': A=b['A']; V=d['v']
        else: raise ValueError(part)
        if part in ('Q','K'):
            # Anchor reconstructed pattern difference to the native baseline.
            # Use uncorrected hybrid for actual replacement; subtract the
            # corresponding reconstructed baseline so identical inputs
            # produce exactly zero perturbation (including BF16 mismatch).
            ref=av(pp,b['v'],groups)
        else: ref=native
        hybrid=av(A,V,groups)
        edited=(b['z'].float()+(hybrid.float()-ref.float())).to(b['z'].dtype)
        return cp(edited),dict(av_rel=avrel,pattern_l1=l1,patch_norm=delta_norm(edited,b['z']),
                               endpoint_z_error=delta_norm(native,b['z']))


def mlp_factorial(run,l,b,d,W):
    """Local factorial on last-token block residual + attention output,
    with real post-attention RMSNorm and SwiGLU. Endpoints replayed
    separately and checked against native captured MLP output.
    """
    block=run.layers[l]; device=run.device
    with torch.inference_mode():
        h=[x['h'].to(device) for x in (b,d)]
        a=[x['a'].to(device) for x in (b,d)]
        f={}
        for i,j in itertools.product(range(2),repeat=2):
            z=(h[i]+a[j]).view(1,1,-1)
            f[i,j]=block.mlp(block.post_attention_layernorm(z))[0,0]
        err=max(relative(f[0,0],b['m'].to(device)),relative(f[1,1],d['m'].to(device)))
        if err>.03: raise RuntimeError(f'MLP endpoint reconstruction failed {l}: {err}')
        v={k:cpu_array(x.float()@W) for k,x in f.items()}
        residual=.5*((v[1,0]-v[0,0])+(v[1,1]-v[0,1]))
        attention=.5*((v[0,1]-v[0,0])+(v[1,1]-v[1,0]))
        inter=v[1,1]-v[1,0]-v[0,1]+v[0,0]
        actual=cpu_array((d['m'].to(device).float()-b['m'].to(device).float())@W)
        return dict(residual=residual,attention=attention,interaction=inter,
                    total=v[1,1]-v[0,0],actual=actual,remainder=actual-residual-attention,
                    endpoint_rel=err)


def make_patch(l,condition,b,d,device):
    """b clean, d source-edited; single-block local replacement."""
    if condition.startswith('keep_'): cur,donor=b,d
    else: cur,donor=d,b
    p=dict(layer=l,expected_z=cur['z'])
    part=condition.split('_')[1]
    audit=dict(av_rel=0.,pattern_l1=0.,patch_norm=0.,endpoint_z_error=0.)
    if part=='MLP':
        p['mlp']=donor['m']; p['expected_mlp']=cur['m']
        audit['patch_norm']=delta_norm(donor['m'],cur['m'])
    else: p['z'],audit=mix(cur,donor,part,device)
    if condition=='block_ATTN_restore_MLP': p['mlp']=d['m']
    return p,audit


def trace_one(a,run,m,rec,by,p,sp,basis,cfg,receivers,out):
    sid=p['sid']; gt=p['gt']; foil=p['foil']; anchors=basis['anchors'].tolist()
    W0=basis['W'][REL.index(gt)]
    info=[]; arrays={}
    with run.rm.make_real_image(rec) as image, np.load(Path(a.e8_dir)/'samples'/f'{sid}.npz',allow_pickle=False) as old:
        oldmeta=json.loads(str(old['metadata'].item()))
        if oldmeta['sid']!=sid or oldmeta['anchors']!=anchors: raise RuntimeError('E8 metadata mismatch')
        for j,pp in enumerate(p['prompts']):
            row=by[pp['condition_id']]; batch=run.batch(image,row['prompt']); pos=run.pos(batch,m)
            g=LETTERS.index(row['mapping'][gt]); f=LETTERS.index(row['mapping'][foil])
            W=(W0[:,:,g]-W0[:,:,f]).T.copy(); cap=Capture(run,W)
            olditem=oldmeta['prompts'][j]
            if olditem['condition_id']!=pp['condition_id']: raise RuntimeError('E8 condition mismatch')
            clean=cap.forward(batch,row,gt,pos,targets=receivers)
            J0=e8.margin(clean['score'],gt,foil)
            if abs(J0-olditem['clean_margin'])>.125: raise RuntimeError('E8 clean replay mismatch')
            # A no-op actual Forward must reproduce clean logits and states.
            check_layer=receivers[0]; bb=clean['rec'][check_layer]
            noop=cap.forward(batch,row,gt,pos,patch=dict(layer=check_layer,z=bb['z'],mlp=bb['m'],
                                                        expected_z=bb['z'],expected_mlp=bb['m']))
            noop_margin_error=abs(e8.margin(noop['score'],gt,foil)-J0)
            noop_state_error=float(np.max(np.abs(noop['states']-clean['states'])))
            if noop_margin_error>.125 or noop_state_error>1e-4:
                raise RuntimeError(f'No-op Forward mismatch {sid}/{j}: {noop_margin_error}/{noop_state_error}')
            pk=f'p{j}'; arrays[pk+'_clean']=clean['states']
            item=dict(side=pp['side'],correct=olditem['correct'],condition_id=pp['condition_id'],
                      clean_margin=J0,clean_pred=clean['score']['restricted_pred_relation'],
                      noop_margin_error=noop_margin_error,noop_state_error=noop_state_error,responses=[])
            for source,kind,alpha in itertools.product(a.sources,a.kinds,a.doses):
                targets=[l for l in receivers if l>source]
                if not targets: continue
                v=e2.direction(sp[f'L{source}_M'],gt).astype(np.float32)
                if kind=='random':
                    rng=np.random.default_rng(cfg['split_seed']+sid*1009+source*37)
                    v=e8.unit(rng.normal(size=v.shape)).astype(np.float32)*e8.norm(v)
                ref=next((x for x in olditem['responses'] if x['source']==source and x['kind']==kind and x['alpha']==alpha),None)
                if ref is None: raise RuntimeError('Requested E8 response missing')
                tag=ref['tag']
                # Per-sign natural full forward; capture only tested receivers.
                plus=cap.forward(batch,row,gt,pos,targets=targets,source=source,delta=alpha*v)
                minus=cap.forward(batch,row,gt,pos,targets=targets,source=source,delta=-alpha*v)
                jp=e8.margin(plus['score'],gt,foil); jm=e8.margin(minus['score'],gt,foil)
                replay=max(abs(jp-ref['margin_plus']),abs(jm-ref['margin_minus']))
                if replay>.125: raise RuntimeError(f'E8 edited replay mismatch {sid}/{tag}: {replay}')
                full=(jp-jm)/(2*alpha)
                arrays[tag+'_full']=(plus['states']-minus['states'])/(2*alpha)
                oldlast=old[tag+'_last'].reshape(-1,len(anchors),4)
                state_replay=float(np.max(np.abs(arrays[tag+'_full']-(oldlast[...,g]-oldlast[...,f]))))
                if state_replay>1e-3: raise RuntimeError(f'E8 trajectory replay mismatch {sid}/{tag}: {state_replay}')
                src_ratio=e8.norm((plus['observed']['source_obj']-minus['observed']['source_obj'])/(2*alpha))/max(e8.norm(v),1e-12)
                response=dict(source=source,kind=kind,alpha=alpha,tag=tag,full_gain=full,
                              full_plus=jp,full_minus=jm,source_ratio=src_ratio,replay_error=replay,
                              state_replay_error=state_replay,layers=[])
                for l in targets:
                    b=clean['rec'][l]; dp=plus['rec'][l]; dm=minus['rec'][l]
                    fp=mlp_factorial(run,l,b,dp,cap.W); fm=mlp_factorial(run,l,b,dm,cap.W)
                    factorial={k:((fp[k]-fm[k])/(2*alpha)).tolist() for k in
                               ('residual','attention','interaction','total','actual','remainder')}
                    result=dict(layer=l,mlp_factorial=factorial,
                                mlp_endpoint_rel=max(fp['endpoint_rel'],fm['endpoint_rel']),conditions=[])
                    for condition in CONDITIONS[1:]:
                        traces=[]; margins=[]; obs=[]; mix_audits=[]; preds=[]
                        for sign,d in ((1,dp),(-1,dm)):
                            patch,mix_audit=make_patch(l,condition,b,d,run.device)
                            if condition.startswith('keep_'):
                                x=cap.forward(batch,row,gt,pos,patch=patch)
                            else: x=cap.forward(batch,row,gt,pos,source=source,delta=sign*alpha*v,patch=patch)
                            traces.append(x['states']); margins.append(e8.margin(x['score'],gt,foil))
                            preds.append(x['score']['restricted_pred_relation'])
                            obs.append(x['observed']); mix_audits.append(mix_audit)
                        gain=(margins[0]-margins[1])/(2*alpha)
                        # Actual downstream MLP and attention response at the
                        # edited receiver under each causal intervention.
                        mp=(np.asarray(obs[0]['mlp_projection'])-obs[1]['mlp_projection'])/(2*alpha)
                        ap=(np.asarray(obs[0]['attn_projection'])-obs[1]['attn_projection'])/(2*alpha)
                        key=f'{tag}_l{l}_{condition}'
                        arrays[key]=(traces[0]-traces[1])/(2*alpha)
                        result['conditions'].append(dict(condition=condition,gain=gain,
                            margin_plus=margins[0],margin_minus=margins[1],pred_plus=preds[0],pred_minus=preds[1],
                            mlp_response=mp.tolist(),attention_response=ap.tolist(),
                            max_av_rel=max(x['av_rel'] for x in mix_audits),
                            max_pattern_l1=max(x['pattern_l1'] for x in mix_audits),
                            patch_norm_mean=float(np.mean([x['patch_norm'] for x in mix_audits])),
                            endpoint_z_error_max=max(x['endpoint_z_error'] for x in mix_audits),
                            actual_patch_norm_mean=float(np.mean([x.get('patched_z_delta',x.get('patched_mlp_delta',0.)) for x in obs])),
                            max_replay_z_rel=max(x['replay_z_rel'] for x in obs),
                            z_exact=all(x['replay_z_exact'] for x in obs)))
                    response['layers'].append(result)
                item['responses'].append(response)
            info.append(item)
    arrays['metadata']=np.array(json.dumps(dict(sid=sid,image_id=str(m['image_id']),group=p['group'],
                                              gt=gt,foil=foil,anchors=anchors,prompts=info)))
    e8.atomic_npz(out/'samples'/f'{sid}.npz',**arrays)


def ci(vals,images,nboot,seed=17):
    """Question means; resample image clusters, not prompts."""
    vals=np.asarray(vals,dtype=float); images=np.asarray(images)
    if len(vals)<2 or nboot==0: return float(vals.mean()),None,None
    unique=np.unique(images)
    sums=np.array([vals[images==im].sum() for im in unique])
    counts=np.array([(images==im).sum() for im in unique])
    if len(unique)<2: return float(vals.mean()),None,None
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(unique),size=(nboot,len(unique)))
    draws=sums[idx].sum(1)/counts[idx].sum(1)
    lo,hi=np.quantile(draws,[.025,.975])
    return float(vals.mean()),float(lo),float(hi)


def summary(out,settings,nboot):
    raw=[]; fac=[]; audit=[]; traj_sum=defaultdict(list); complete=[]
    # All scalar contrasts computed within prompt; then average within
    # question. G2_gap is correct-minus-wrong for the same question.
    agg=defaultdict(lambda:defaultdict(list)); aggf=defaultdict(lambda:defaultdict(list))
    image_ids={}
    for sid in tqdm(settings['sids'],desc='E10 CPU summary'):
        path=out/'samples'/f'{sid}.npz'
        if not path.exists(): continue
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata'].item())); complete.append(sid)
            image_ids[sid]=meta['image_id']; group=meta['group']; anchors=meta['anchors']
            paired=defaultdict(dict); pairedf=defaultdict(dict)
            local_traj=defaultdict(list); pair_traj=defaultdict(dict)
            for j,item in enumerate(meta['prompts']):
                side=item['side']; correct=item['correct']
                subsets=['ALL',group,'correct' if correct else 'wrong']
                if group=='G2': subsets.append('G2_correct' if correct else 'G2_wrong')
                for src in item['responses']:
                    k,kind,alpha,tag=[src[t] for t in ('source','kind','alpha','tag')]
                    full=src['full_gain']; full_traj=data[tag+'_full'].astype(np.float64)
                    for lrec in src['layers']:
                        l=lrec['layer']; bycond={r['condition']:r for r in lrec['conditions']}
                        for condition in CONDITIONS:
                            r=bycond.get(condition)
                            gain=full if r is None else r['gain']
                            # block loss (full - block), keep gain (keep - clean)
                            # rescue = restored MLP minus blocked attention.
                            effect=(full-gain if condition.startswith('block_') else gain)
                            if condition=='block_ATTN_restore_MLP': effect=gain-bycond['block_ATTN']['gain']
                            values=dict(gain=gain,full_gain=full,effect=effect,
                                        abs_effect=abs(effect),clean_margin=item['clean_margin'])
                            desc=dict(sid=sid,image_id=meta['image_id'],group=group,side=side,
                                      correct=correct,source=k,kind=kind,alpha=alpha,layer=l,condition=condition)
                            if r:
                                desc.update(margin_plus=r['margin_plus'],margin_minus=r['margin_minus'],
                                            correct_plus=r['pred_plus']==meta['gt'],correct_minus=r['pred_minus']==meta['gt'])
                                for ai,anc in enumerate(anchors):
                                    values[f'mlp_a{anc}']=r['mlp_response'][ai]
                                    values[f'attn_a{anc}']=r['attention_response'][ai]
                                audit.append(dict(**desc,max_av_rel=r['max_av_rel'],max_pattern_l1=r['max_pattern_l1'],
                                                  max_replay_z_rel=r['max_replay_z_rel'],z_exact=r['z_exact'],
                                                  patch_norm_mean=r['patch_norm_mean'],actual_patch_norm_mean=r['actual_patch_norm_mean'],
                                                  endpoint_z_error_max=r['endpoint_z_error_max'],source_ratio=src['source_ratio'],
                                                  state_replay_error=src['state_replay_error'],noop_margin_error=item['noop_margin_error'],
                                                  noop_state_error=item['noop_state_error'],
                                                  e8_replay_error=src['replay_error'],mlp_endpoint_rel=lrec['mlp_endpoint_rel']))
                            raw.append(dict(**desc,**values))
                            base=(k,kind,alpha,l,condition)
                            for sub in subsets:
                                for metric,val in values.items(): agg[(*base,sub,metric)][sid].append(val)
                            if group=='G2':
                                for metric,val in values.items(): paired[(*base,metric)][side]=val
                            trajectory=full_traj if r is None else data[f'{tag}_l{l}_{condition}'].astype(np.float64)
                            for sub in subsets: local_traj[(*base,sub)].append(trajectory)
                            if group=='G2': pair_traj[base][side]=trajectory
                        for ai,anc in enumerate(anchors):
                            for field,vals in lrec['mlp_factorial'].items():
                                v=vals[ai]
                                base=(k,kind,alpha,l,anc,field)
                                fac.append(dict(sid=sid,group=group,side=side,source=k,kind=kind,alpha=alpha,
                                                layer=l,anchor=anc,field=field,value=v))
                                for sub in subsets: aggf[(*base,sub)][sid].append(v)
                                if group=='G2': pairedf[base][side]=v
            for (*base,metric),ss in paired.items():
                if set(ss)=={'correct','wrong'}: agg[(*base,'G2_gap',metric)][sid].append(ss['correct']-ss['wrong'])
            for base,ss in pairedf.items():
                if set(ss)=={'correct','wrong'}: aggf[(*base,'G2_gap')][sid].append(ss['correct']-ss['wrong'])
            for key,vs in local_traj.items(): traj_sum[key].append(np.mean(vs,axis=0))
            for base,ss in pair_traj.items():
                if set(ss)=={'correct','wrong'}: traj_sum[(*base,'G2_gap')].append(ss['correct']-ss['wrong'])
    if not complete: raise RuntimeError('No completed samples')
    rows=[]; fs=[]; ts=[]
    for (k,kind,alpha,l,c,sub,metric),qs in sorted(agg.items()):
        ids=sorted(qs); vals=[np.mean(qs[i]) for i in ids]
        mean,lo,hi=ci(vals,[image_ids[i] for i in ids],nboot)
        rows.append(dict(source=k,kind=kind,alpha=alpha,layer=l,condition=c,subset=sub,metric=metric,
                         n_questions=len(ids),mean=mean,ci_low=lo,ci_high=hi))
    for (k,kind,alpha,l,anc,field,sub),qs in sorted(aggf.items()):
        ids=sorted(qs); vals=[np.mean(qs[i]) for i in ids]
        mean,lo,hi=ci(vals,[image_ids[i] for i in ids],nboot)
        fs.append(dict(source=k,kind=kind,alpha=alpha,layer=l,anchor=anc,field=field,subset=sub,
                       n_questions=len(ids),mean=mean,ci_low=lo,ci_high=hi))
    for (k,kind,alpha,l,c,sub),vs in sorted(traj_sum.items()):
        x=np.mean(vs,axis=0)
        for li,ai in np.ndindex(x.shape):
            ts.append(dict(source=k,kind=kind,alpha=alpha,receiver=l,condition=c,subset=sub,
                           layer=li-1,anchor=settings['anchors'][ai],n_questions=len(vs),mean=float(x[li,ai])))
    for name,data in [('causal_rows.csv',raw),('causal_summary.csv',rows),('mlp_factorial_rows.csv',fac),
                      ('mlp_factorial_summary.csv',fs),('causal_state_curve.csv',ts),('causal_audit.csv',audit)]:
        write_csv(out/name,data)
    report=dict(n=len(complete),expected=len(settings['sids']),n_prompts=len({(r['sid'],r['side']) for r in raw}),
                anchors=settings['anchors'],sources=settings['sources'],receivers=settings['receivers'],
                max_e8_replay_error=max(r['e8_replay_error'] for r in audit),
                max_e8_state_replay_error=max(r['state_replay_error'] for r in audit),
                max_noop_margin_error=max(r['noop_margin_error'] for r in audit),
                max_noop_state_error=max(r['noop_state_error'] for r in audit),
                max_av_relative=max(r['max_av_rel'] for r in audit),
                max_pattern_l1=max(r['max_pattern_l1'] for r in audit),
                max_mlp_endpoint_relative=max(r['mlp_endpoint_rel'] for r in audit),
                max_receiver_replay_relative=max(r['max_replay_z_rel'] for r in audit),
                receiver_exact_rate=float(np.mean([r['z_exact'] for r in audit])),
                caveats=['Single-block last-query interventions; no patch to other query positions or all-token K/V.',
                         'Q/K hybrid reconstruction uses anchored native-dtype delta; endpoint numerical error audited.',
                         'Block/keep are intervention-specific effects, not additive mediation fractions.',
                         'MLP restoration tests local serial dependence under blocked attention, not natural necessity.',
                         'Factorial is local with actual post-attention RMSNorm; reconstructed endpoint errors are recorded.',
                         'G2 compares perturbation responses of fixed GT/foil pairs, not direct natural error repair.',
                         'Same E8/E9 questions; exploratory receiver choice and unadjusted image-cluster bootstrap intervals.'])
    e6.save_json(out/'causal_report.json',report); print(json.dumps(report,indent=2),flush=True)
    look={(r['source'],r['kind'],r['alpha'],r['layer'],r['condition'],r['subset'],r['metric']):r for r in rows}
    def fm(r): return 'NA' if r is None else f"{r['mean']:+.5f}"
    print('\n=== CAUSAL BLOCK / KEEP: FINAL GT-FOIL LOGIT GAIN ===')
    print('source kind alpha layer subset n full blockQ blockK blockV blockATTN blockMLP keepQ keepK keepV keepATTN keepMLP restoreMLP')
    for k,kind,alpha,l in itertools.product(settings['sources'],settings['kinds'],settings['alphas'],settings['receivers']):
        if l<=k: continue
        for sub in ('ALL','G2_correct','G2_wrong','G2_gap'):
            ref=look.get((k,kind,alpha,l,'full',sub,'gain'))
            if ref is None: continue
            print(k,kind,alpha,l,sub,ref['n_questions'],*(fm(look.get((k,kind,alpha,l,c,sub,'gain'))) for c in CONDITIONS))
    print('\n=== MLP LOCAL FACTORIAL: PRIMARY ANCHOR ===')
    print('source kind alpha layer subset residual attention interaction total actual remainder')
    fl={(r['source'],r['kind'],r['alpha'],r['layer'],r['anchor'],r['field'],r['subset']):r for r in fs}
    anc=settings['anchors'][0]
    for k,kind,alpha,l in itertools.product(settings['sources'],settings['kinds'],settings['alphas'],settings['receivers']):
        if l<=k: continue
        for sub in ('ALL','G2_correct','G2_wrong','G2_gap'):
            if (k,kind,alpha,l,anc,'actual',sub) not in fl: continue
            print(k,kind,alpha,l,sub,*(fm(fl.get((k,kind,alpha,l,anc,f,sub))) for f in
                                          ('residual','attention','interaction','total','actual','remainder')))
    print('\n=== ATTENTION BLOCK + MLP RESCUE: EFFECT WITH 95% CLUSTER BOOTSTRAP ===')
    print('source kind alpha layer subset condition effect ci_low ci_high')
    for r in rows:
        if r['subset'] not in ('ALL','G2_gap') or r['condition'] not in ('block_ATTN','block_ATTN_restore_MLP') or r['metric']!='effect': continue
        print(*(r[k] for k in ('source','kind','alpha','layer','subset','condition')),
              fm(r),r['ci_low'],r['ci_high'])
    print(f'[DONE] {out}',flush=True)


def selftest():
    torch.manual_seed(7)
    H,G,T,D=4,2,6,8
    def state(q,k,v):
        mask=torch.zeros(1,T); mask[:,-1]=-1e9
        A=pattern(q,k,mask,2,D); z=av(A,v,2)
        return dict(q=q,k=k,v=v,A=A,z=z,mask=mask,groups=2,head_dim=D)
    q=torch.randn(H,1,D); k=torch.randn(G,T,D); v=torch.randn(G,T,D)
    b=state(q,k,v)
    for part,d in [('Q',state(q+.2,k,v)),('K',state(q,k+.1*torch.randn_like(k),v)),
                   ('V',state(q,k,v+.1))]:
        z,audit=mix(b,d,part,'cpu')
        assert torch.allclose(z,d['z'],atol=1e-6,rtol=1e-6)
        same,_=mix(b,b,part,'cpu')
        assert torch.equal(same,b['z'])
    assert torch.equal(mix(b,b,'ATTN','cpu')[0],b['z'])
    assert torch.all(b['A'][:,-1]==0)
    print('[SELFTEST] Q/K/V mixing, no-op and mask checks passed',flush=True)


def main():
    a=args()
    if a.phase=='selftest': selftest(); return
    out=Path(a.output_dir); root=Path(a.e8_dir); e2root=Path(a.e2_dir)
    if out.resolve() in (root.resolve(),e2root.resolve(),Path(a.e1_dir).resolve()): raise RuntimeError('Separate output required')
    out.mkdir(parents=True,exist_ok=True); (out/'samples').mkdir(exist_ok=True)
    config_path=out/'config.json'
    if a.phase=='summary': summary(out,json.loads(config_path.read_text()),a.bootstrap); return
    cfg=json.loads((root/'config.json').read_text()); plan=json.loads((root/'plan.json').read_text())
    rep=json.loads((root/'computation_report.json').read_text())
    if rep['n']!=rep['expected'] or rep['n']!=len(plan['test']): raise RuntimeError('Complete E8 required')
    if not set(a.sources)<=set(cfg['source_layers']) or not set(a.doses)<=set(cfg['alphas']): raise RuntimeError('Use E8 source/dose settings')
    if 'random' in a.kinds and not cfg['random_control']: raise RuntimeError('No E8 random control')
    for name,path in [('e1_sha256',Path(a.e1_dir)/'runs.jsonl'),('e2_readout_sha256',e2root/'readout.jsonl'),
                      ('e2_basis_sha256',e2root/'basis.npz'),('e2_config_sha256',e2root/'readout_config.json')]:
        if e1.sha256(path)!=cfg[name]: raise RuntimeError(f'E8 fingerprint mismatch: {name}')
    selected=e9.pick(plan,a.limit)
    import analyze_coco_centroid_generation_step1_v4 as base
    import eval_coco_multilayer_relation_trajectory_repair_v1 as traj
    import eval_qwen_coco_randmap_late_spatial_deconfound_quick as rm
    oldcfg=json.loads((e2root/'readout_config.json').read_text())
    for k in ('model','attn_impl','seed','gray_value'): setattr(a,k,oldcfg[k])
    a.max_samples=0; two=base.import_two_object_module()
    meta,recs,by,audit=e2.data(a,out,base,traj,rm,two)
    if any(audit[k]!=oldcfg[k] for k in ('prompt_sha256','annotation_sha256')): raise RuntimeError('Data changed')
    md={m['sid']:m for m in meta}
    with np.load(e2root/'basis.npz') as b: sp={k:b[k] for k in b.files}
    with np.load(root/'decision_basis.npz') as b: basis={k:b[k] for k in b.files}
    if basis['anchors'].tolist()!=cfg['anchors']: raise RuntimeError('Anchor mismatch')
    a.attn_impl='eager'; run=e2.Runner(a,base,rm,traj,two)
    L=len(run.layers)
    receivers=list(range(min(a.sources)+1,L)) if a.receivers_requested=='all' else a.receivers_requested
    if not receivers or min(receivers)<0 or max(receivers)>=L or any(not any(l>k for l in receivers) for k in a.sources):
        raise RuntimeError('Invalid receiver blocks')
    receivers=[l for l in receivers if l>min(a.sources)]
    settings=dict(version=1,e8_config_sha256=e1.sha256(root/'config.json'),e8_plan_sha256=e1.sha256(root/'plan.json'),
                  basis_sha256=e1.sha256(root/'decision_basis.npz'),sids=[p['sid'] for p in selected],
                  sources=a.sources,alphas=a.doses,kinds=a.kinds,anchors=cfg['anchors'],receivers=receivers,
                  conditions=list(CONDITIONS))
    if a.resume:
        if json.loads(config_path.read_text())!=settings: raise RuntimeError('Resume config mismatch')
    else:
        if config_path.exists() and not a.overwrite: raise RuntimeError('Use --resume or --overwrite')
        if a.overwrite:
            for f in (out/'samples').glob('*.npz'): f.unlink()
        e6.save_json(config_path,settings)
    n_prompts=sum(len(p['prompts']) for p in selected)
    n_forwards=n_prompts*(2+sum(2+2*(len(CONDITIONS)-1)*sum(l>k for l in receivers)
                                for k,_,_ in itertools.product(a.sources,a.kinds,a.doses)))
    print(f'[E10] questions={len(selected)} prompts={n_prompts} sources={a.sources} receivers={receivers} planned_forwards={n_forwards}',flush=True)
    for p in tqdm(selected,desc='Causal pathway tracing'):
        sid=p['sid']
        if (out/'samples'/f'{sid}.npz').exists(): continue
        trace_one(a,run,md[sid],recs[sid],by[sid],p,sp,basis,cfg,receivers,out)
        print(f'[SAVED] sid={sid} group={p["group"]}',flush=True)
    if a.phase=='all': summary(out,settings,a.bootstrap)


if __name__=='__main__':
    main()
