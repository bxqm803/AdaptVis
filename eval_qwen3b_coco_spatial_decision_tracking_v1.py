#!/usr/bin/env python3
"""E2: paired layerwise spatial-to-decision tracking, AdaptVis llava16.

Readout: freeze Synthetic-400 real-minus-gray object-pair centroids, then
read both representative prompts for every E1 sample. Trace: apply identical
GT-oriented dual-basis edits at a fixed source block and transplant the
induced last-token states at successive receiver blocks into clean runs.
This is an oracle mechanistic diagnostic, NOT an inference-time repair.
All layers refer to zero-based decoder block OUTPUTS (before final norm).
"""
from __future__ import annotations
import argparse
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import eval_qwen3b_coco_paired_randmap_invariance_v1 as e1

REL = e1.REL
LETTERS = e1.LETTERS
OPP = dict(left='right', right='left', above='below', below='above')


def args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--phase', choices=['readout', 'trace'], default='readout')
    p.add_argument('--model', choices=['qwen-3b', 'qwen-7b'], default='qwen-3b')
    p.add_argument('--data-root', default='data')
    p.add_argument('--prompt-jsonl', default='prompts/COCO_QA_two_obj_with_answer_four_options.jsonl')
    p.add_argument('--e1-dir', default='output/di_e1_all440')
    p.add_argument('--synthetic-root', default='synthetic_shapes_4dir_400')
    p.add_argument('--synthetic-labels', default='labels.jsonl')
    p.add_argument('--synthetic-max-samples', type=int, default=0)
    p.add_argument('--max-samples', type=int, default=0, help='0=all E1 samples; cap only for smoke test')
    p.add_argument('--readout-layers', default='20,21,22,23,24,25,26')
    p.add_argument('--source-layer', type=int, default=23)
    p.add_argument('--target-layers', default='all', help='all=every block from source to final')
    p.add_argument('--alpha', type=float, default=1.)
    p.add_argument('--gray-value', type=int, default=128)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--attn-impl', choices=['eager','sdpa','flash_attention_2','none'], default='eager')
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--groups', default='G1,G2,G3,G4', help='Trace only these readout groups; G4 is control')
    p.add_argument('--causal-max-samples', type=int, default=0, help='0=all selected groups; otherwise stratified by group and GT')
    p.add_argument('--random-control', action='store_true', help='Also trace a paired norm-matched random source direction')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--resume', action='store_true', help='Resume the selected phase with matching settings')
    p.add_argument('--overwrite', action='store_true', help='Replace outputs of selected phase only')
    a = p.parse_args()
    if a.resume and a.overwrite: p.error('--resume and --overwrite are exclusive')
    if not np.isfinite(a.alpha) or a.alpha <= 0: p.error('alpha must be finite and positive')
    if min(a.max_samples, a.causal_max_samples, a.synthetic_max_samples) < 0: p.error('caps must be nonnegative')
    if not 0 <= a.gray_value <= 255: p.error('gray-value must be in [0,255]')
    if not set(a.groups.split(',')) <= {'G1','G2','G3','G4'}: p.error('invalid groups')
    return a


def unit(x):
    n = np.linalg.norm(x)
    if not np.isfinite(n) or n < 1e-10: raise ValueError('Invalid/zero direction')
    return x/n


def cosine(x,y):
    return float(np.dot(x,y)/max(float(np.linalg.norm(x)*np.linalg.norm(y)),1e-12))


def fixed_margin(r, gt, competitor):
    return float(r['semantic_logits'][gt]-r['semantic_logits'][competitor])


def select_pair(rows, gt, seed):
    """Select BEFORE inspecting middle states. G2 prefers fixed GT and foil
    symbols, then fixed GT, then unrestricted; choose max fixed-foil gap.
    G1/G3 use seeded non-extreme pairs, with different GT symbols if possible.
    Record agreement with E1 native generation, and never hide fallback pairs.
    """
    rows = sorted(rows, key=lambda r:r['condition_id'])
    good = [r for r in rows if r['correct']]
    bad = [r for r in rows if not r['correct']]
    rng = random.Random(seed)
    if good and bad:
        cand=[]
        for c,w in itertools.product(good,bad):
            foil=w['pred_relation']
            if foil not in REL or foil==gt: continue
            strict=(c['restricted_pred_relation']==gt and w['restricted_pred_relation']==foil and
                    fixed_margin(c,gt,foil)>0 and fixed_margin(w,gt,foil)<0)
            fixed_gt=c['mapping'][gt]==w['mapping'][gt]
            fixed_foil=c['mapping'][foil]==w['mapping'][foil]
            gap=fixed_margin(c,gt,foil)-fixed_margin(w,gt,foil)
            cand.append(((int(strict),int(fixed_gt and fixed_foil),int(fixed_gt),gap),c,w,foil))
        if not cand: raise RuntimeError('No valid switching pair')
        _,x,y,foil=max(cand,key=lambda v:v[0]); group='format_sensitive'
    elif good:
        cand=[(x,y) for x,y in itertools.combinations(good,2) if x['mapping'][gt]!=y['mapping'][gt]]
        x,y=rng.choice(cand or list(itertools.combinations(good,2)))
        foil=max((r for r in REL if r!=gt),key=lambda r: x['semantic_logits'][r]+y['semantic_logits'][r]); group='stable_correct'
    else:
        cand=[(x,y) for x,y in itertools.combinations(bad,2) if x['pred_relation']==y['pred_relation'] and x['pred_relation'] in REL and x['mapping'][gt]!=y['mapping'][gt]]
        x,y=rng.choice(cand or list(itertools.combinations(bad,2)))
        foil=x['pred_relation'] if x['pred_relation'] in REL and x['pred_relation']!=gt else max((r for r in REL if r!=gt),key=lambda r:x['semantic_logits'][r]); group='stable_wrong'
    return dict(behavior_group=group,competitor=foil,condition_a=x['condition_id'],condition_b=y['condition_id'],
                fixed_gt_symbol=x['mapping'][gt]==y['mapping'][gt],fixed_competitor_symbol=x['mapping'][foil]==y['mapping'][foil],
                e1_margin_a=fixed_margin(x,gt,foil),e1_margin_b=fixed_margin(y,gt,foil),
                e1_correct_a=bool(x['correct']),e1_correct_b=bool(y['correct']),
                e1_pred_a=x['pred_relation'],e1_pred_b=y['pred_relation'],
                e1_restricted_a=x['restricted_pred_relation'],e1_restricted_b=y['restricted_pred_relation'])


def init_phase(out, phase, config, a, owned):
    marker=out/f'{phase}_config.json'
    if a.resume:
        if not marker.exists() or json.loads(marker.read_text())!=config: raise RuntimeError('Resume config mismatch')
    else:
        if any((out/n).exists() for n in owned) and not a.overwrite: raise RuntimeError(f'{phase} outputs exist; use --resume or --overwrite')
        if a.overwrite:
            for n in owned: (out/n).unlink(missing_ok=True)
        e1.json_write(marker,config)


def layer_list(text,n,lo=0):
    ls=list(range(lo,n)) if text=='all' else sorted(set(int(x) for x in text.split(',')))
    if not ls or min(ls)<lo or max(ls)>=n: raise ValueError(f'Invalid layers {ls}, expected {lo}..{n-1}')
    return ls


class Runner:
    def __init__(self,a,base,rm,traj,two):
        import transformers
        from transformers import AutoProcessor
        self.a=a; self.base=base; self.rm=rm; self.traj=traj; self.device=torch.device(a.device)
        spec=base.merged_model_specs(two)[a.model]
        kw=dict(torch_dtype=base.resolve_dtype(spec.dtype_name),low_cpu_mem_usage=True,trust_remote_code=spec.trust_remote_code,device_map={'':a.device})
        if a.attn_impl!='none': kw['attn_implementation']=a.attn_impl
        torch.manual_seed(a.seed)
        print(f'[LOAD] {spec.repo_id}',flush=True)
        self.model=getattr(transformers,spec.model_class).from_pretrained(spec.repo_id,**kw).eval()
        self.processor=AutoProcessor.from_pretrained(spec.repo_id,trust_remote_code=spec.trust_remote_code)
        base.configure_processor(self.model,self.processor)
        self.layers,self.decoder_path=base.resolve_decoder_layers(self.model)
        self.ids=e1.answer_ids(self.processor.tokenizer)
        print(f'[MODEL] {self.decoder_path} | blocks={len(self.layers)} | tokens={self.ids}',flush=True)
    def batch(self,image,prompt): return self.rm.make_batch(self.processor,self.device,image,prompt)
    def pos(self,batch,m):
        ids=batch['input_ids'][0].tolist()
        s,r=self.base.locate_object_spans(self.processor.tokenizer,ids,m['subject'],m['reference'])
        return int(s[1]),int(r[1])
    def gray(self,image): return Image.new('RGB',image.size,(self.a.gray_value,)*3)
    def forward(self,batch,mp,gt,pos,layers=(),source=None,delta=None,last_patch=None,capture_tail=False):
        """One prompt prefill. Source edit and last replacement are mutually exclusive.
        Capture after intervention at block output; store only selected carriers on CPU.
        Ordinary-text response norm covers positions after reference and before last;
        it includes option and chat-template tokens, not a proven mediation path.
        """
        states={}; handles=[]; calls=0; seq=int(batch['input_ids'].shape[1]); s,r=pos
        if source is not None and last_patch is not None: raise ValueError('Only one intervention per forward')
        def patch(mod,inp,out):
            nonlocal calls
            h=self.traj.first_tensor(out)
            if h.ndim!=3 or h.shape[:2]!=(1,seq): raise RuntimeError('Unexpected patch shape')
            y=h.clone()
            if source is not None:
                d=torch.as_tensor(delta,device=h.device,dtype=torch.float32)*.5
                y[0,s]=(h[0,s].float()+d).to(h.dtype); y[0,r]=(h[0,r].float()-d).to(h.dtype)
            else:
                y[0,-1]=torch.as_tensor(last_patch[1],device=h.device,dtype=h.dtype)
            calls+=1
            return self.traj.replace_first_tensor(out,y)
        def capture(l):
            def hook(mod,inp,out):
                h=self.traj.first_tensor(out)
                if h.ndim!=3 or h.shape[:2]!=(1,seq): raise RuntimeError('Unexpected capture shape')
                # Store both object states separately for a causal-prefix audit.
                sub=h[0,s].detach().float().cpu().numpy().copy()
                ref=h[0,r].detach().float().cpu().numpy().copy()
                states[l]=dict(sub=sub,ref=ref,obj=sub-ref,last=h[0,-1].detach().float().cpu().numpy().copy(),
                               tail=h[0,r+1:-1].detach().float().cpu().numpy().copy() if capture_tail else None)
            return hook
        try:
            if source is not None or last_patch is not None:
                l=source if source is not None else last_patch[0]
                handles.append(self.layers[l].register_forward_hook(patch))
            for l in layers: handles.append(self.layers[l].register_forward_hook(capture(l)))
            with torch.inference_mode():
                o=self.model(**batch,use_cache=False,return_dict=True)
                score=e1.logit_record(o.logits[0,-1].detach().float().cpu().numpy(),self.ids,mp,gt)
            if set(states)!=set(layers): raise RuntimeError('Missing decoder captures')
            if (source is not None or last_patch is not None) and calls!=1: raise RuntimeError(f'Patch fired {calls} times')
            return score,states
        finally:
            for h in handles: h.remove()


def assert_same_inputs(rb,gb):
    if not torch.equal(rb['input_ids'],gb['input_ids']): raise RuntimeError('Real/gray token IDs differ')
    for key in ('image_grid_thw','attention_mask'):
        if key in rb and (key not in gb or not torch.equal(rb[key],gb[key])): raise RuntimeError(f'Real/gray {key} differs')


def data(a,out,base,traj,rm,two):
    meta,records,audit=e1.audit_data(a,base,two,traj)
    if audit['label_mismatches'] or audit['missing_prompt_ids'] or audit['records_without_prompt'] or audit['prompt_rows']!=audit['annotation_rows']:
        raise RuntimeError('Dataset audit failed')
    e1.json_write(out/'data_audit.json',audit)
    root=Path(a.e1_dir); cfg=json.loads((root/'config.json').read_text())
    for k in ('prompt_sha256','annotation_sha256'):
        if cfg[k]!=audit[k]: raise RuntimeError(f'E1 dataset fingerprint mismatch: {k}')
    if cfg['model']!=a.model or cfg['attn_impl']!=a.attn_impl: raise RuntimeError('Match E1 model/attention backend')
    by=defaultdict(dict)
    for r in e1.read_rows(root/'runs.jsonl'):
        if r['layout']!='standard': continue
        sid=int(r['sid']); cid=r['condition_id']
        if cid in by[sid]: raise RuntimeError(f'Duplicate E1 row {sid}/{cid}')
        by[sid][cid]=r
    ids=set(map(int,cfg['selected_sids'])); meta=[m for m in meta if m['sid'] in ids]
    if len(meta)!=len(ids): raise RuntimeError('E1 sample IDs missing from data')
    expected={f'standard_{i:02d}' for i in range(24)}
    for m in meta:
        rs=by[m['sid']]
        if set(rs)!=expected: raise RuntimeError(f'Incomplete E1 sid {m["sid"]}')
        for r in rs.values():
            if r['gt']!=m['gt'] or str(r['image_id'])!=str(m['image_id']): raise RuntimeError('E1 metadata mismatch')
            if r['prompt']!=e1.render_prompt(rm,m,r): raise RuntimeError('E1 prompt does not match current repository')
    meta=traj.stratified_cap(meta,a.max_samples,a.seed)
    return meta,records,by,audit


def fit_basis(a,run,fig,layers,out):
    root=Path(a.synthetic_root); labels=fig.resolve_synthetic_labels(root,a.synthetic_labels)
    src=fig.load_synthetic400(root,labels); src=fig.stratified_cap(src,a.synthetic_max_samples,a.seed)
    maps=run.rm.assign_relation_balanced_mappings(src,a.seed+1001)
    acc=defaultdict(list)
    for m in tqdm(src,desc='Synthetic frozen basis'):
        mp=maps[m['sid']]; prompt=run.rm.build_randmap_prompt(m['subject'],m['reference'],mp)
        with Image.open(m['image_path']) as im0, im0.convert('RGB') as im, run.gray(im) as gray:
            rb=run.batch(im,prompt); gb=run.batch(gray,prompt); assert_same_inputs(rb,gb); pos=run.pos(rb,m)
            _,r=run.forward(rb,mp,m['gt'],pos,layers); _,g=run.forward(gb,mp,m['gt'],pos,layers)
            for l in layers: acc[l,m['gt']].append(r[l]['obj']-g[l]['obj'])
    saved={}
    for l in layers:
        if any(not acc[l,r] for r in REL): raise RuntimeError('Synthetic relation missing')
        mu={r:np.mean(acc[l,r],axis=0).astype(np.float32) for r in REL}
        info=fig.build_dual_basis(mu)
        saved[f'L{l}_M']=info['M']; saved[f'L{l}_centroids']=np.stack([mu[r] for r in REL])
        saved[f'L{l}_dirs']=np.stack([unit(mu[r]-np.mean(list(mu.values()),axis=0)) for r in REL])
    np.savez_compressed(out/'basis.npz',**saved)
    e1.json_write(out/'basis_metadata.json',dict(source=str(labels),sha256=e1.sha256(labels),counts=dict(Counter(m['gt'] for m in src)),layers=layers,gray_value=a.gray_value,model=a.model,object_state='last'))
    return saved


def readout_scores(q,dirs):
    # Paper-style cosine to centered class directions; no COCO fitting.
    return {r:cosine(q,dirs[i]) for i,r in enumerate(REL)}


def group_for(behavior,positive):
    if not positive: return 'G4'
    return {'stable_correct':'G1','format_sensitive':'G2','stable_wrong':'G3'}[behavior]


def prefix_audit(rb,bb,pos,bpos):
    if pos!=bpos: raise RuntimeError(f'Object position mismatch {pos} vs {bpos}')
    if not torch.equal(rb['input_ids'][0,:pos[1]+1],bb['input_ids'][0,:pos[1]+1]):
        raise RuntimeError('Different token prefix through reference')
    for key in ('image_grid_thw','pixel_values'):
        if key in rb and (key not in bb or not torch.equal(rb[key],bb[key])): raise RuntimeError(f'Paired prompt {key} differs')


def readout_one(run,m,rec,pair,by,basis,layers):
    gt=m['gt']; records={k:by[pair[f'condition_{k}']] for k in ('a','b')}; values={}; detail=[]
    with run.rm.make_real_image(rec) as image, run.gray(image) as gray:
        prev=None; prevpos=None
        for k,row in records.items():
            rb=run.batch(image,row['prompt']); gb=run.batch(gray,row['prompt']); assert_same_inputs(rb,gb)
            pos=run.pos(rb,m)
            if prev is not None: prefix_audit(prev,rb,prevpos,pos)
            prev=rb; prevpos=pos
            rr,r=run.forward(rb,row['mapping'],gt,pos,layers); _,g=run.forward(gb,row['mapping'],gt,pos,layers)
            ms=[]; qs={}
            for l in layers:
                q=r[l]['obj']-g[l]['obj']; qs[l]=q
                score=readout_scores(q,basis[f'L{l}_dirs']); margin=score[gt]-max(score[t] for t in REL if t!=gt); ms.append(margin)
                detail.append(dict(sid=m['sid'],gt=gt,side=k,layer=l,spatial_pred=max(score,key=score.get),spatial_margin=margin,spatial_scores=score))
            values[k]=dict(mean_margin=float(np.mean(ms)),clean_pred=rr['restricted_pred_relation'],clean_margin=fixed_margin(rr,gt,pair['competitor']),q=qs,real=r)
    a,b=values['a'],values['b']; positive=a['mean_margin']>0 and b['mean_margin']>0
    gaps=[float(np.linalg.norm(a['q'][l]-b['q'][l])/max(np.linalg.norm(a['q'][l]),1e-12)) for l in layers]
    raw_gaps=[float(np.linalg.norm(a['real'][l][t]-b['real'][l][t])/max(np.linalg.norm(a['real'][l][t]),1e-12)) for l in layers for t in ('sub','ref')]
    return dict(**m,**pair,group=group_for(pair['behavior_group'],positive),readout_correct=positive,
                spatial_margin_a=a['mean_margin'],spatial_margin_b=b['mean_margin'],max_relative_q_diff=max(gaps),max_relative_object_state_diff=max(raw_gaps),
                forward_pred_a=a['clean_pred'],forward_pred_b=b['clean_pred'],forward_margin_a=a['clean_margin'],forward_margin_b=b['clean_margin'],layers=detail)


def csv(traj,path,rows):
    traj.write_csv(path,[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows])


def mean(xs): return float(np.mean(xs)) if xs else None


def readout_summary(out,traj,rows,total):
    flat=[{k:v for k,v in r.items() if k!='layers'} for r in rows]; csv(traj,out/'readout_samples.csv',flat)
    csv(traj,out/'readout_layers.csv',[x for r in rows for x in r['layers']])
    groups=Counter(r['group'] for r in rows)
    by={b:dict(n=len(rs),spatial_correct=sum(r['readout_correct'] for r in rs),spatial_accuracy=mean([r['readout_correct'] for r in rs])) for b in ('stable_correct','format_sensitive','stable_wrong') for rs in [[r for r in rows if r['behavior_group']==b]]}
    result=dict(n=len(rows),expected=total,groups=dict(groups),by_behavior=by,
                mean_spatial_accuracy=mean([r['readout_correct'] for r in rows]),
                by_relation={g:dict(n=len(rs),groups=dict(Counter(r['group'] for r in rs)),spatial_accuracy=mean([r['readout_correct'] for r in rs])) for g in REL for rs in [[r for r in rows if r['gt']==g]]},
                max_relative_q_diff=max((r['max_relative_q_diff'] for r in rows),default=None),
                max_relative_object_state_diff=max((r['max_relative_object_state_diff'] for r in rows),default=None),
                e1_restricted_forward_agreement=mean([r[f'forward_pred_{k}']==r[f'e1_restricted_{k}'] for r in rows for k in ('a','b')]))
    e1.json_write(out/'readout_summary.json',result); print(json.dumps(result,indent=2),flush=True)


def centered_semantic_response(plus, minus, alpha):
    v=np.array([plus['semantic_logits'][r]-minus['semantic_logits'][r] for r in REL],dtype=np.float64)/(2*alpha)
    return v-v.mean()


def direction(M,gt): return M[:,0]*(1 if gt=='right' else -1) if gt in ('left','right') else M[:,1]*(1 if gt=='above' else -1)


def trace_one(a,run,m,rec,pair,by,basis,targets):
    gt=m['gt']; foil=pair['competitor']; source=a.source_layer
    # Exactly the same source vector across the two prompts, independent of final predicted symbol.
    d=direction(basis[f'L{source}_M'],gt).astype(np.float32)
    directions={'spatial':d}
    if a.random_control:
        rng=np.random.default_rng(a.seed+int(m['sid'])); directions['random']=unit(rng.normal(size=len(d)))*np.linalg.norm(d)
    rows=[]; first_side={}
    with run.rm.make_real_image(rec) as image:
        prev=None; prevpos=None
        for side in ('a','b'):
            r=by[pair[f'condition_{side}']]; mp=r['mapping']; batch=run.batch(image,r['prompt']); pos=run.pos(batch,m)
            if prev is not None: prefix_audit(prev,batch,prevpos,pos)
            prev=batch; prevpos=pos
            clean,c=run.forward(batch,mp,gt,pos); J0=fixed_margin(clean,gt,foil)
            for kind,v in directions.items():
                sp,plus=run.forward(batch,mp,gt,pos,targets,source=source,delta=a.alpha*v,capture_tail=True)
                sm,minus=run.forward(batch,mp,gt,pos,targets,source=source,delta=-a.alpha*v,capture_tail=True)
                jp=fixed_margin(sp,gt,foil); jm=fixed_margin(sm,gt,foil); full=(jp-jm)/(2*a.alpha)
                full_vector=centered_semantic_response(sp,sm,a.alpha)
                for l in targets:
                    # Transplant full edited last state (equivalent to clean + actual induced delta).
                    rp,_=run.forward(batch,mp,gt,pos,last_patch=(l,plus[l]['last']))
                    rm,_=run.forward(batch,mp,gt,pos,last_patch=(l,minus[l]['last']))
                    rjp=fixed_margin(rp,gt,foil); rjm=fixed_margin(rm,gt,foil)
                    lp=rjp-J0; lm=rjm-J0; last=(rjp-rjm)/(2*a.alpha)
                    # Replay success at final block should reproduce full edited margin, before final norm.
                    endpoint_error=max(abs(rjp-jp),abs(rjm-jm)) if l==len(run.layers)-1 else None
                    dz=lambda name: (plus[l][name]-minus[l][name])/(2*a.alpha)
                    tail=dz('tail'); last_delta=dz('last')
                    last_vector=centered_semantic_response(rp,rm,a.alpha)
                    extra={}
                    if side=='a':
                        first_side[kind,l]=(last_delta,last_vector,full_vector)
                    else:
                        x,y,z=first_side[kind,l]
                        extra=dict(paired_last_state_cosine=cosine(x,last_delta) if min(np.linalg.norm(x),np.linalg.norm(last_delta))>1e-8 else None,
                                   paired_semantic_replay_cosine=cosine(y,last_vector) if min(np.linalg.norm(y),np.linalg.norm(last_vector))>1e-8 else None,
                                   paired_semantic_full_cosine=cosine(z,full_vector) if min(np.linalg.norm(z),np.linalg.norm(full_vector))>1e-8 else None,
                                   paired_semantic_replay_distance=float(np.linalg.norm(y-last_vector)),
                                   paired_semantic_full_distance=float(np.linalg.norm(z-full_vector)))
                    rows.append(dict(sid=m['sid'],image_id=m['image_id'],gt=gt,competitor=foil,group=pair['group'],behavior_group=pair['behavior_group'],
                                     side=side,condition_id=r['condition_id'],source_layer=source,target_layer=l,direction=kind,alpha=a.alpha,
                                     fixed_gt_symbol=pair['fixed_gt_symbol'],fixed_competitor_symbol=pair['fixed_competitor_symbol'],
                                     gt_letter=mp[gt],competitor_letter=mp[foil],baseline_correct=r['correct'],clean_pred=clean['restricted_pred_relation'],
                                     e1_pred=r['pred_relation'],clean_margin=J0,source_plus_margin=jp,source_minus_margin=jm,
                                     full_gain=full,last_plus_effect=lp,last_minus_effect=lm,last_gain=last,
                                     last_fraction=last/full if abs(full)>.1 else None,
                                     object_response_norm=float(np.linalg.norm(dz('obj'))),last_response_norm=float(np.linalg.norm(dz('last'))),
                                     tail_response_rms=float(np.sqrt(np.mean(np.sum(tail**2,axis=-1)))) if len(tail) else 0.,
                                     endpoint_error=endpoint_error,source_norm=float(np.linalg.norm(v)),full_semantic_response=full_vector.tolist(),last_semantic_response=last_vector.tolist(),**extra))
    return rows


def trace_summary(out,traj,rows,total):
    flat=[x for item in rows for x in item['rows']]; csv(traj,out/'trace_rows.csv',flat)
    by=defaultdict(list); pairs=defaultdict(dict)
    for r in flat:
        by[r['group'],r['gt'],r['direction'],r['side'],r['target_layer']].append(r)
        pairs[r['sid'],r['direction'],r['target_layer']][r['side']]=r
    metrics=('clean_margin','full_gain','last_gain','last_response_norm','object_response_norm','tail_response_rms','endpoint_error')
    summary=[]
    for key,rs in sorted(by.items()):
        summary.append(dict(zip(('group','gt','direction','side','target_layer'),key),n=len(rs),**{k:mean([r[k] for r in rs if r[k] is not None]) for k in metrics}))
    csv(traj,out/'trace_summary.csv',summary)
    pr=[]
    for (sid,kind,l),p in sorted(pairs.items()):
        if set(p)!={'a','b'}: raise RuntimeError('Incomplete trace pair')
        x,y=p['a'],p['b']; pr.append(dict(sid=sid,group=x['group'],gt=x['gt'],direction=kind,target_layer=l,
                 strict_pair=x['fixed_gt_symbol'] and x['fixed_competitor_symbol'],clean_gap=x['clean_margin']-y['clean_margin'],
                 full_gain_a=x['full_gain'],full_gain_b=y['full_gain'],last_gain_a=x['last_gain'],last_gain_b=y['last_gain'],
                 full_gain_gap=x['full_gain']-y['full_gain'],last_gain_gap=x['last_gain']-y['last_gain'],
                 last_gain_abs_gap=abs(x['last_gain']-y['last_gain']),last_norm_a=x['last_response_norm'],last_norm_b=y['last_response_norm'],**{k:v for k,v in y.items() if k.startswith('paired_')}))
    csv(traj,out/'trace_pairs.csv',pr)
    pooled=defaultdict(list)
    for r in pr: pooled[r['group'],r['direction'],r['target_layer']].append(r)
    curve=[]
    for k,rs in sorted(pooled.items()):
        fields=('full_gain_a','full_gain_b','full_gain_gap','last_gain_a','last_gain_b','last_gain_gap','last_gain_abs_gap','paired_last_state_cosine','paired_semantic_replay_cosine','paired_semantic_full_cosine','paired_semantic_replay_distance','paired_semantic_full_distance')
        curve.append(dict(zip(('group','direction','target_layer'),k),n=len(rs),**{f:mean([r[f] for r in rs if r.get(f) is not None]) for f in fields}))
    csv(traj,out/'trace_curve.csv',curve)
    final=max((r['target_layer'] for r in flat),default=None)
    result=dict(n=len(rows),expected=total,groups=dict(Counter(x['group'] for x in rows)),max_endpoint_error=max((r['endpoint_error'] for r in flat if r['endpoint_error'] is not None),default=None),
                final_by_group={g:dict(n=len(rs),gain_a=mean([r['full_gain_a'] for r in rs]),gain_b=mean([r['full_gain_b'] for r in rs]),gain_gap=mean([r['full_gain_gap'] for r in rs]),
                 positive_to_negative=sum(r['full_gain_a']>0 and r['full_gain_b']<0 for r in rs)) for g in ('G1','G2','G3','G4') for rs in [[r for r in pr if r['group']==g and r['direction']=='spatial' and r['target_layer']==final]]})
    e1.json_write(out/'trace_report.json',result); print(json.dumps(result,indent=2),flush=True)


def cap_groups(rows,limit,seed):
    if not limit or limit>=len(rows): return rows
    rng=random.Random(seed); by=defaultdict(list)
    for r in rows: by[r['group'],r['gt']].append(r)
    for x in by.values(): rng.shuffle(x)
    out=[]
    while len(out)<limit:
        for k in sorted(by):
            if by[k] and len(out)<limit: out.append(by[k].pop())
    return out


def main():
    a=args(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    import analyze_coco_centroid_generation_step1_v4 as base
    import eval_coco_multilayer_relation_trajectory_repair_v1 as traj
    import eval_qwen_coco_randmap_late_spatial_deconfound_quick as rm
    import figureB_qwen3b_synthetic400_dualbasis_bothaxes_v2_standalone as fig
    two=base.import_two_object_module(); meta,recs,by,audit=data(a,out,base,traj,rm,two)
    print(f'[DATA] {len(meta)} COCO question samples',flush=True)
    config=dict(model=a.model,attn_impl=a.attn_impl,seed=a.seed,gray_value=a.gray_value,readout_layers=a.readout_layers,source_layer=a.source_layer,
                selected_sids=[m['sid'] for m in meta],e1_sha256=e1.sha256(Path(a.e1_dir)/'runs.jsonl'),prompt_sha256=audit['prompt_sha256'],annotation_sha256=audit['annotation_sha256'])
    readcfg=dict(**config,synthetic_root=str(Path(a.synthetic_root).resolve()),synthetic_labels=a.synthetic_labels,synthetic_max_samples=a.synthetic_max_samples,
                 synthetic_sha256=e1.sha256(fig.resolve_synthetic_labels(Path(a.synthetic_root),a.synthetic_labels)))
    if a.phase=='readout':
        init_phase(out,'readout',readcfg,a,('readout_config.json','basis.npz','basis_metadata.json','readout.jsonl','readout_samples.csv','readout_layers.csv','readout_summary.json'))
    else:
        if json.loads((out/'readout_config.json').read_text())!=readcfg: raise RuntimeError('Readout config mismatch; use identical readout arguments')
        allrows=e1.read_rows(out/'readout.jsonl')
        if len(allrows)!=len(meta) or {r['sid'] for r in allrows}!={m['sid'] for m in meta}: raise RuntimeError('Finish complete readout phase first')
        chosen=cap_groups([r for r in allrows if r['group'] in a.groups.split(',')],a.causal_max_samples,a.seed)
        if not chosen: raise RuntimeError('No samples in selected trace groups')
        tcfg=dict(**readcfg,target_layers=a.target_layers,alpha=a.alpha,groups=a.groups,causal_max_samples=a.causal_max_samples,random_control=a.random_control,
                  basis_sha256=e1.sha256(out/'basis.npz'),readout_sha256=e1.sha256(out/'readout.jsonl'),trace_sids=[r['sid'] for r in chosen])
        init_phase(out,'trace',tcfg,a,('trace_config.json','trace.jsonl','trace_rows.csv','trace_summary.csv','trace_pairs.csv','trace_curve.csv','trace_report.json'))
    run=Runner(a,base,rm,traj,two); layers=layer_list(a.readout_layers,len(run.layers)); basis_layers=sorted(set(layers+[a.source_layer]))
    if not 0<=a.source_layer<len(run.layers): raise ValueError('Invalid source layer')
    if a.phase=='readout':
        if a.resume and (out/'basis.npz').exists() and (out/'basis_metadata.json').exists():
            with np.load(out/'basis.npz',allow_pickle=False) as f: basis={k:f[k] for k in f.files}
        else: basis=fit_basis(a,run,fig,basis_layers,out)
        rows=e1.read_rows(out/'readout.jsonl'); done={r['sid'] for r in rows}
        if len(done)!=len(rows) or not done<=set(config['selected_sids']): raise RuntimeError('Invalid saved readout rows')
        try:
            for m in tqdm(meta,desc='COCO paired spatial readout',initial=0):
                sid=m['sid']
                if sid in done: continue
                pair=select_pair(list(by[sid].values()),m['gt'],a.seed+sid)
                r=readout_one(run,m,recs[sid],pair,by[sid],basis,layers)
                e1.append_row(out/'readout.jsonl',r); rows.append(r)
        finally: readout_summary(out,traj,rows,len(meta))
    else:
        with np.load(out/'basis.npz',allow_pickle=False) as f: basis={k:f[k] for k in f.files}
        targets=layer_list(a.target_layers,len(run.layers),a.source_layer)
        rows=e1.read_rows(out/'trace.jsonl'); done={r['sid'] for r in rows}
        if len(done)!=len(rows) or not done<={r['sid'] for r in chosen}: raise RuntimeError('Invalid saved trace rows')
        mm={m['sid']:m for m in meta}
        try:
            for p in tqdm(chosen,desc='Paired causal transformation'):
                sid=p['sid']
                if sid in done: continue
                rr=trace_one(a,run,mm[sid],recs[sid],p,by[sid],basis,targets)
                item=dict(sid=sid,group=p['group'],rows=rr); e1.append_row(out/'trace.jsonl',item); rows.append(item)
        finally: trace_summary(out,traj,rows,len(chosen))


if __name__=='__main__': main()
