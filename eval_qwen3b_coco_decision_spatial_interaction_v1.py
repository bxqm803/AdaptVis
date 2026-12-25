#!/usr/bin/env python3
"""E4: paired factorial test of decision-carrier x spatial intervention.

Reuse strict G2 pairs and frozen E2 L23 dual basis. Both GT and foil
symbols are held fixed across prompts. Add a fixed clean donor-minus-
recipient last-state delta at a receiver block, independently of the
source object-pair edit. Do NOT overwrite the already spatially edited
last state at a later cut. Real and gray donor deltas are contextual
state shifts, not isolated semantic priors. This is an oracle diagnostic.
All layer indices are zero-based decoder block outputs.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import eval_qwen3b_coco_paired_randmap_invariance_v1 as e1
import eval_qwen3b_coco_spatial_decision_tracking_v1 as e2

REL = e1.REL


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--e1-dir', default='output/di_e1_all440')
    p.add_argument('--e2-dir', default='output/di_e2_tracking')
    p.add_argument('--output-dir', default='output/di_e4_interaction')
    p.add_argument('--data-root', default='data')
    p.add_argument('--prompt-jsonl', default='prompts/COCO_QA_two_obj_with_answer_four_options.jsonl')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--decision-layers', default='20,23,26,27,28,29')
    p.add_argument('--alphas', default='1,5', help='Frozen spatial basis multiples')
    p.add_argument('--limit', type=int, default=0, help='0=all strict G2 pairs')
    p.add_argument('--random-decision', action='store_true', help='Norm-matched random real-donor shift')
    p.add_argument('--random-source', action='store_true', help='Additional norm-matched random object-pair edit')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    a=p.parse_args()
    a.alphas=sorted(set(float(x) for x in a.alphas.split(',')))
    if not a.alphas or any(x<=0 or not np.isfinite(x) for x in a.alphas):
        p.error('alphas must be finite and positive')
    if a.limit<0 or (a.resume and a.overwrite): p.error('Invalid limit/resume/overwrite')
    return a


def norm(v):
    return float(np.linalg.norm(v))


def rand_unit(rng,n):
    v=rng.standard_normal(n).astype(np.float32)
    return v/max(norm(v),1e-12)


def margin(score,gt,foil):
    return float(score['semantic_logits'][gt]-score['semantic_logits'][foil])


def forward(run,batch,mp,gt,foil,pos,source,delta=None,cut=None,shift=None):
    """Separate source and last-state interventions, including same-block case.

    At a later cut use h_last(S) + fixed clean-state delta, not donor
    replacement. This preserves the incoming source-induced difference
    up to arithmetic rounding and permits a factorial interpretation.
    """
    s,r=pos
    seq=int(batch['input_ids'].shape[1])
    if not (0<=s<r<seq-1): raise RuntimeError('Invalid carrier positions')
    if (cut is None)!=(shift is None): raise ValueError('cut/shift must be paired')
    records={}; handles=[]

    def hook(l):
        def apply(mod,inp,out):
            if l in records: raise RuntimeError('Repeated block hook')
            h=run.traj.first_tensor(out)
            if h.ndim!=3 or tuple(h.shape[:2])!=(1,seq):
                raise RuntimeError(f'Unexpected hidden shape at {l}')
            y=h
            audit={}
            if l==source:
                if delta is not None:
                    y=h.clone()
                    d=torch.as_tensor(delta,device=h.device,dtype=torch.float32)*0.5
                    y[0,s]=(h[0,s].float()+d).to(h.dtype)
                    y[0,r]=(h[0,r].float()-d).to(h.dtype)
                audit['obj']=(y[0,s].float()-y[0,r].float()).detach().cpu().numpy().copy()
            if l==cut:
                if y is h: y=h.clone()
                before=y[0,-1].float()
                v=torch.as_tensor(shift,device=h.device,dtype=torch.float32)
                y[0,-1]=(before+v).to(h.dtype)
                after=y[0,-1].float()
                audit['shift_actual']=float(torch.linalg.vector_norm(after-before).item())
                audit['last_before_norm']=float(torch.linalg.vector_norm(before).item())
                audit['shift_rounding_error']=float(torch.linalg.vector_norm(after-before-v).item())
                audit['patched_last']=after.detach().cpu().numpy().copy()
            records[l]=audit
            if y is not h: return run.traj.replace_first_tensor(out,y)
        return apply

    try:
        for l in sorted({source} | ({cut} if cut is not None else set())):
            handles.append(run.layers[l].register_forward_hook(hook(l)))
        with torch.inference_mode():
            o=run.model(**batch,use_cache=False,return_dict=True)
            score=e1.logit_record(o.logits[0,-1].detach().float().cpu().numpy(),run.ids,mp,gt)
        if source not in records or (cut is not None and cut not in records):
            raise RuntimeError('Missing intervention capture')
        return dict(margin=margin(score,gt,foil),pred=score['restricted_pred_relation'],
                    logits=score['semantic_logits'],obj=records[source]['obj'],
                    shift_actual=records[cut]['shift_actual'] if cut is not None else 0.,
                    last_before_norm=records[cut]['last_before_norm'] if cut is not None else None,
                    shift_rounding_error=records[cut]['shift_rounding_error'] if cut is not None else 0.,
                    patched_last=records[cut]['patched_last'] if cut is not None else None)
    finally:
        for h in handles: h.remove()


def eval_triplet(z,p,m,alpha):
    return dict(j0=z['margin'],jplus=p['margin'],jminus=m['margin'],
                gain=(p['margin']-m['margin'])/(2*alpha),
                even_effect=(p['margin']+m['margin'])*0.5-z['margin'],
                pred0=z['pred'],predplus=p['pred'],predminus=m['pred'],
                source_actual_norm=norm((p['obj']-m['obj'])/(2*alpha)),
                source_plus_obj_change=norm(p['obj']-z['obj']),
                source_minus_obj_change=norm(m['obj']-z['obj']),
                shift_actual_zero=z['shift_actual'],
                shift_actual_plus=p['shift_actual'],
                shift_actual_minus=m['shift_actual'],
                max_shift_rounding_error=max(z['shift_rounding_error'],p['shift_rounding_error'],m['shift_rounding_error']))


def one(a,run,m,rec,p,by,basis,cuts):
    source=a.source_layer
    gt,foil=m['gt'],p['competitor']
    d=e2.direction(basis[f'L{source}_M'],gt).astype(np.float32)
    if not np.isfinite(d).all() or norm(d)<1e-10: raise RuntimeError('Invalid source direction')
    rng=np.random.default_rng(a.seed+int(m['sid']))
    directions={'spatial':d}
    if a.random_source: directions['random']=rand_unit(rng,len(d))*norm(d)
    layers=sorted(set(cuts+[source]))
    rows=[]; batches={}; real={}; gray={}; clean={}; meta={}; positions={}
    with run.rm.make_real_image(rec) as image, run.gray(image) as g:
        for side in ('a','b'):
            r=by[p[f'condition_{side}']]
            meta[side]=r; mp=r['mapping']
            rb,gb=run.batch(image,r['prompt']),run.batch(g,r['prompt'])
            e2.assert_same_inputs(rb,gb)
            pos=run.pos(rb,m)
            if side=='b':
                e2.prefix_audit(batches['a'],rb,positions['a'],pos)
                if rb['input_ids'].shape!=batches['a']['input_ids'].shape:
                    raise RuntimeError('Paired prompt lengths differ')
                if int(rb['input_ids'][0,-1])!=int(batches['a']['input_ids'][0,-1]):
                    raise RuntimeError('Paired last-token identities differ')
            batches[side]=rb; positions[side]=pos
            clean[side],real[side]=run.forward(rb,mp,gt,pos,layers)
            _,gray[side]=run.forward(gb,mp,gt,pos,layers)
        if any(meta['a']['mapping'][r]!=meta['b']['mapping'][r] for r in (gt,foil)):
            raise RuntimeError('Not a fixed-symbol pair')
        for l in layers:
            for k in ('sub','ref'):
                if not np.array_equal(real['a'][l][k],real['b'][l][k]):
                    raise RuntimeError('Paired real object states differ at source/cut')
        random_units={l:rand_unit(rng,len(d)) for l in cuts}
        native_switch=margin(clean['a'],gt,foil)>0 and margin(clean['b'],gt,foil)<0
        for side in ('a','b'):
            other='b' if side=='a' else 'a'
            rb=batches[side]; mp=meta[side]['mapping']; pos=positions[side]
            jclean=margin(clean[side],gt,foil)
            z=forward(run,rb,mp,gt,foil,pos,source)
            if abs(z['margin']-jclean)>1e-6:
                raise RuntimeError('Native forward margin mismatch')
            native={}
            for kind,v in directions.items():
                for alpha in a.alphas:
                    plus=forward(run,rb,mp,gt,foil,pos,source,delta=alpha*v)
                    minus=forward(run,rb,mp,gt,foil,pos,source,delta=-alpha*v)
                    native[kind,alpha]=eval_triplet(z,plus,minus,alpha)
            for cut in cuts:
                real_delta=real[other][cut]['last']-real[side][cut]['last']
                gray_delta=gray[other][cut]['last']-gray[side][cut]['last']
                shifts={'real':real_delta,'gray':gray_delta}
                if a.random_decision:
                    # Same paired orientation and real-donor norm, no answer fitting.
                    shifts['random']=random_units[cut]*norm(real_delta)*(1 if side=='a' else -1)
                for donor,shift in shifts.items():
                    shifted_zero=forward(run,rb,mp,gt,foil,pos,source,cut=cut,shift=shift)
                    swap_err=norm(shifted_zero['patched_last']-real[other][cut]['last']) if donor=='real' else None
                    for kind,v in directions.items():
                        for alpha in a.alphas:
                            sp=forward(run,rb,mp,gt,foil,pos,source,delta=alpha*v,cut=cut,shift=shift)
                            sm=forward(run,rb,mp,gt,foil,pos,source,delta=-alpha*v,cut=cut,shift=shift)
                            shifted=eval_triplet(shifted_zero,sp,sm,alpha)
                            base=native[kind,alpha]
                            orient=-1 if side=='a' else 1
                            change=shifted['gain']-base['gain']
                            bchange=shifted['j0']-base['j0']
                            rows.append(dict(sid=m['sid'],image_id=m['image_id'],gt=gt,competitor=foil,side=side,
                                condition_id=meta[side]['condition_id'],source_layer=source,decision_layer=cut,
                                alpha=alpha,source_kind=kind,donor_kind=donor,native_switch=native_switch,
                                gt_letter=mp[gt],competitor_letter=mp[foil],
                                source_norm=norm(v),shift_norm=norm(shift),
                                shift_relative_norm=norm(shift)/max(shifted_zero['last_before_norm'],1e-12),
                                real_swap_state_error=swap_err,
                                native_gain=base['gain'],shifted_gain=shifted['gain'],
                                gain_change=change,aligned_interaction=orient*change,
                                baseline_change=bchange,aligned_baseline_change=orient*bchange,
                                aligned_interaction_unscaled=orient*change*2*alpha,
                                native_source_ratio=base['source_actual_norm']/max(norm(v),1e-12),
                                shifted_source_ratio=shifted['source_actual_norm']/max(norm(v),1e-12),
                                **{'native_'+k:val for k,val in base.items() if k!='gain'},
                                **{'shifted_'+k:val for k,val in shifted.items() if k!='gain'}))
    return dict(sid=m['sid'],native_switch=native_switch,rows=rows)


def mean(xs):
    return float(np.mean(xs)) if xs else None


def cluster_ci(rows,field,seed):
    # Resample image IDs, keeping both sides and all questions of an image.
    by=defaultdict(list)
    for r in rows: by[str(r['image_id'])].append(float(r[field]))
    if not by: return [None,None]
    groups=list(by.values())
    sums=np.asarray([sum(v) for v in groups]); ns=np.asarray([len(v) for v in groups])
    rng=np.random.default_rng(seed)
    ids=rng.integers(0,len(groups),size=(2000,len(groups)))
    v=sums[ids].sum(1)/ns[ids].sum(1)
    return [float(x) for x in np.quantile(v,[.025,.975])]


def summarize(out,traj,items,total,seed):
    flat=[r for i in items for r in i['rows']]
    if not flat:
        e1.json_write(out/'interaction_report.json',dict(n=0,expected=total))
        return
    e2.csv(traj,out/'interaction_rows.csv',flat)
    paired=defaultdict(dict)
    for r in flat:
        k=(r['sid'],r['decision_layer'],r['alpha'],r['source_kind'],r['donor_kind'])
        if r['side'] in paired[k]: raise RuntimeError('Duplicate side')
        paired[k][r['side']]=r
    pairs=[]
    for k,v in sorted(paired.items()):
        if set(v)!={'a','b'}: raise RuntimeError('Incomplete factorial pair')
        x,y=v['a'],v['b']
        row=dict(sid=x['sid'],image_id=x['image_id'],gt=x['gt'],competitor=x['competitor'],
                 native_switch=x['native_switch'],decision_layer=x['decision_layer'],alpha=x['alpha'],
                 source_kind=x['source_kind'],donor_kind=x['donor_kind'])
        for f in ('aligned_interaction','aligned_baseline_change','aligned_interaction_unscaled',
                  'native_gain','shifted_gain','native_source_ratio','shifted_source_ratio','shift_norm',
                  'shift_relative_norm'):
            row[f]=float((x[f]+y[f])/2)
        row['mean_abs_interaction']=(abs(x['gain_change'])+abs(y['gain_change']))/2
        row['native_gain_correct']=x['native_gain']
        row['native_gain_wrong']=y['native_gain']
        row['swapped_gain_correct_context']=y['shifted_gain']
        row['swapped_gain_wrong_context']=x['shifted_gain']
        row['wrong_to_correct']=bool(y['native_pred0']!=y['gt'] and y['shifted_pred0']==y['gt'])
        row['correct_to_wrong']=bool(x['native_pred0']==x['gt'] and x['shifted_pred0']!=x['gt'])
        row['wrong_margin_shift']=y['baseline_change']
        row['correct_margin_shift']=x['baseline_change']
        pairs.append(row)
    e2.csv(traj,out/'interaction_pairs.csv',pairs)
    buckets=defaultdict(list)
    for r in pairs:
        for rel in ('ALL',r['gt']):
            buckets[rel,'all',r['decision_layer'],r['alpha'],r['source_kind'],r['donor_kind']].append(r)
            if r['native_switch']:
                buckets[rel,'native_switch',r['decision_layer'],r['alpha'],r['source_kind'],r['donor_kind']].append(r)
    summary=[]
    for k,rs in sorted(buckets.items()):
        row=dict(zip(('gt','subset','decision_layer','alpha','source_kind','donor_kind'),k),n=len(rs),
                 n_images=len({str(r['image_id']) for r in rs}))
        for f in ('aligned_interaction','aligned_baseline_change','aligned_interaction_unscaled',
                  'native_gain','shifted_gain','mean_abs_interaction','native_gain_correct','native_gain_wrong',
                  'swapped_gain_correct_context','swapped_gain_wrong_context','wrong_to_correct','correct_to_wrong',
                  'wrong_margin_shift','correct_margin_shift','native_source_ratio','shifted_source_ratio',
                  'shift_relative_norm'):
            row[f]=mean([r[f] for r in rs])
        if k[0]=='ALL':
            row['interaction_ci95']=cluster_ci(rs,'aligned_interaction',seed)
            row['baseline_ci95']=cluster_ci(rs,'aligned_baseline_change',seed)
        else:
            row['interaction_ci95']=None; row['baseline_ci95']=None
        summary.append(row)
    e2.csv(traj,out/'interaction_summary.csv',summary)
    selected=[r for r in summary if r['gt']=='ALL' and r['subset']=='all']
    report=dict(n=len(items),expected=total,n_native_switch=sum(i['native_switch'] for i in items),
                relations=dict(Counter(r['gt'] for r in pairs if r['decision_layer']==pairs[0]['decision_layer']
                      and r['alpha']==pairs[0]['alpha'] and r['source_kind']==pairs[0]['source_kind']
                      and r['donor_kind']==pairs[0]['donor_kind'])),
                max_real_swap_state_error=max((r['real_swap_state_error'] for r in flat if r['real_swap_state_error'] is not None),default=None),
                summary=selected,
                caveat='Donor last-state shifts are contextual carrier interventions, not isolated decision priors. CIs are descriptive, not corrected for multiple layer/alpha comparisons.')
    e1.json_write(out/'interaction_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='summary'},indent=2),flush=True)
    print('\n=== FACTORIAL INTERACTION (C-state minus W-state, both recipient sides) ===')
    print('layer alpha source donor n bias_shift interaction ci95_lo ci95_hi abs_interaction W2C C2W source_ratio')
    for r in selected:
        lo,hi=r['interaction_ci95']
        print(f"{r['decision_layer']:3d} {r['alpha']:5g} {r['source_kind']:7s} {r['donor_kind']:6s} "
              f"{r['n']:3d} {r['aligned_baseline_change']:+.4f} {r['aligned_interaction']:+.4f} "
              f"{lo:+.4f} {hi:+.4f} {r['mean_abs_interaction']:.4f} "
              f"{r['wrong_to_correct']:.3f} {r['correct_to_wrong']:.3f} {r['shifted_source_ratio']:.3f}",flush=True)


def main():
    a=args()
    root=Path(a.e2_dir); out=Path(a.output_dir)
    if out.resolve() in (root.resolve(),Path(a.e1_dir).resolve()):
        raise RuntimeError('Use a separate output directory')
    out.mkdir(parents=True,exist_ok=True)
    import analyze_coco_centroid_generation_step1_v4 as base
    import eval_coco_multilayer_relation_trajectory_repair_v1 as traj
    import eval_qwen_coco_randmap_late_spatial_deconfound_quick as rm
    cfg=json.loads((root/'readout_config.json').read_text())
    for k in ('model','attn_impl','seed','gray_value','source_layer'):
        setattr(a,k,cfg[k])
    a.max_samples=0
    if e1.sha256(Path(a.e1_dir)/'runs.jsonl')!=cfg['e1_sha256']:
        raise RuntimeError('E1 runs changed since E2')
    two=base.import_two_object_module()
    meta,recs,by,audit=e2.data(a,out,base,traj,rm,two)
    for k in ('prompt_sha256','annotation_sha256'):
        if audit[k]!=cfg[k]: raise RuntimeError(f'E2 dataset mismatch {k}')
    mm={m['sid']:m for m in meta}
    read=e1.read_rows(root/'readout.jsonl')
    if len(read)!=len(mm) or {r['sid'] for r in read}!=set(mm) or set(mm)!=set(cfg['selected_sids']):
        raise RuntimeError('Require complete matching E2 readout')
    strict=[r for r in read if r['group']=='G2' and r['fixed_gt_symbol'] and r['fixed_competitor_symbol']]
    chosen=e2.cap_groups(strict,a.limit,a.seed)
    if not chosen: raise RuntimeError('No strict G2 pairs')
    cuts=sorted(set(int(x) for x in a.decision_layers.split(',')))
    settings=dict(e1_sha256=cfg['e1_sha256'],e2_readout_sha256=e1.sha256(root/'readout.jsonl'),
                  e2_config_sha256=e1.sha256(root/'readout_config.json'),basis_sha256=e1.sha256(root/'basis.npz'),
                  cuts=cuts,alphas=a.alphas,random_decision=a.random_decision,random_source=a.random_source,
                  sids=[r['sid'] for r in chosen],source_layer=a.source_layer)
    e2.init_phase(out,'interaction',settings,a,('interaction_config.json','interaction.jsonl',
                     'interaction_rows.csv','interaction_pairs.csv','interaction_summary.csv','interaction_report.json'))
    run=e2.Runner(a,base,rm,traj,two)
    if not cuts or min(cuts)<0 or max(cuts)>=len(run.layers): raise RuntimeError('Invalid decision layers')
    with np.load(root/'basis.npz',allow_pickle=False) as f: basis={k:f[k] for k in f.files}
    if f'L{a.source_layer}_M' not in basis: raise RuntimeError('Missing frozen source basis')
    print(f'[PAIRS] strict G2={len(strict)} selected={len(chosen)} relation={dict(Counter(r["gt"] for r in chosen))}',flush=True)
    print(f'[FACTORIAL] source={a.source_layer}, cuts={cuts}, alphas={a.alphas}',flush=True)
    rows=e1.read_rows(out/'interaction.jsonl'); done={r['sid'] for r in rows}
    if len(done)!=len(rows) or not done<={r['sid'] for r in chosen}: raise RuntimeError('Invalid saved rows')
    try:
        for p in tqdm(chosen,desc='Strict paired decision-spatial factorial'):
            sid=p['sid']
            if sid in done: continue
            item=one(a,run,mm[sid],recs[sid],p,by[sid],basis,cuts)
            e1.append_row(out/'interaction.jsonl',item); rows.append(item)
    finally:
        summarize(out,traj,rows,len(chosen),a.seed)


if __name__=='__main__':
    main()
