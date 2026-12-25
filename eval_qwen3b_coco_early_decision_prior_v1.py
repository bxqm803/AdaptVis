#!/usr/bin/env python3
"""E3 diagnostic: early decision prior vs visual update, paired E2 prompts.

All decoder block outputs, plus first block input (layer=-1). Use the native
final norm + LM head as a descriptive logit lens; early logits are NOT native
predictions or causal effects. Gray is a matched image control, not text-only
and not a proven prior. Real-minus-gray is an exact contrast, not an additive
causal attribution of spatial evidence. No answer-label fitting on COCO.
"""
from __future__ import annotations
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import eval_qwen3b_coco_paired_randmap_invariance_v1 as e1
import eval_qwen3b_coco_spatial_decision_tracking_v1 as e2

REL = e1.REL
LETTERS = e1.LETTERS


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--e1-dir', default='output/di_e1_all440')
    p.add_argument('--e2-dir', default='output/di_e2_tracking')
    p.add_argument('--output-dir', default='output/di_e3_early_prior')
    p.add_argument('--data-root', default='data')
    p.add_argument('--prompt-jsonl', default='prompts/COCO_QA_two_obj_with_answer_four_options.jsonl')
    p.add_argument('--synthetic-root', default=None, help='Override E2 path, same labels fingerprint required')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--groups', default='G1,G2,G3,G4')
    p.add_argument('--limit', type=int, default=0, help='0=all groups; cap after E2 sample matching')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if a.resume and a.overwrite: p.error('Choose resume or overwrite')
    if a.limit < 0 or not set(a.groups.split(',')) <= {'G1','G2','G3','G4'}: p.error('Invalid limit/groups')
    return a


class Lens:
    def __init__(self, run):
        self.run = run
        self.model = run.model
        parent = self.model
        for key in run.decoder_path.split('.')[:-1]:
            parent = getattr(parent, key)
        self.norm = getattr(parent, 'norm', None)
        self.head = self.model.get_output_embeddings()
        if self.norm is None or self.head is None:
            raise RuntimeError('Cannot resolve native final norm/LM head; inspect architecture')
        self.layers = [-1] + list(range(len(run.layers)))
        self.ids = [run.ids[a] for a in LETTERS]

    def capture(self, batch, pos, score=True):
        # Layer -1 is actual first block input, after multimodal embedding insertion.
        # Capture only two object tokens and prompt-last, not entire sequences.
        states = {}
        handles = []
        s, r = pos
        seq = int(batch['input_ids'].shape[1])

        def save(l, h):
            if h.ndim != 3 or tuple(h.shape[:2]) != (1, seq):
                raise RuntimeError(f'Unexpected decoder shape at {l}: {tuple(h.shape)}')
            if l in states: raise RuntimeError(f'Decoder hook repeated at {l}')
            states[l] = h[0, [s,r,seq-1]].detach().clone()

        def pre(mod, inp, kw):
            h = kw.get('hidden_states')
            if h is None: h = inp[0]
            save(-1, h)

        def make_hook(l):
            def hook(mod, inp, out):
                save(l, self.run.traj.first_tensor(out))
            return hook

        try:
            handles.append(self.run.layers[0].register_forward_pre_hook(pre, with_kwargs=True))
            for l, block in enumerate(self.run.layers):
                handles.append(block.register_forward_hook(make_hook(l)))
            with torch.inference_mode():
                o = self.model(**batch, use_cache=False, return_dict=True)
                if sorted(states) != self.layers:
                    raise RuntimeError('Incomplete decoder state capture')
                z = torch.stack([states[l] for l in self.layers])
                # Exact paired-state difference in FP32 before subtracting gray.
                obj = (z[:,0].float()-z[:,1].float()).cpu().numpy()
                last = z[:,2]
                actual = o.logits[0,-1,self.ids].float().cpu().numpy()
                if score:
                    logits = self.head(self.norm(last))[:,self.ids].float().cpu().numpy()
                    err = float(np.max(np.abs(logits[-1]-actual)))
                    # Keep actual final logits separate; layerwise lens is diagnostic.
                    if err > 0.5:
                        raise RuntimeError(f'Final lens mismatch {err}; check norm/head path')
                else:
                    logits, err = None, None
                return dict(obj=obj, logits=logits, actual=actual, lens_error=err,
                            last=last.float().cpu().numpy() if score else None)
        finally:
            for h in handles: h.remove()


def semantic(v, mapping):
    return {r:float(v[LETTERS.index(mapping[r])]) for r in REL}


def fixed_margin(scores, gt, foil):
    return scores[gt]-scores[foil]


def readout(q, dirs):
    if dirs is None or np.linalg.norm(q) < 1e-10: return None, None, None
    sc = {r:e2.cosine(q, dirs[i]) for i,r in enumerate(REL)}
    return sc, max(sc,key=sc.get), float(np.linalg.norm(q))


def fit_early_basis(a, run, lens, fig, old_basis, out):
    # Same Synthetic-400 sampling, mapping, gray control, carrier and class
    # centroid definition as E2. Reuse existing E2 directions where available.
    root = Path(a.synthetic_root)
    labels = fig.resolve_synthetic_labels(root, a.synthetic_labels)
    src = fig.stratified_cap(fig.load_synthetic400(root,labels),a.synthetic_max_samples,a.seed)
    maps = run.rm.assign_relation_balanced_mappings(src,a.seed+1001)
    sums, counts = {}, Counter()
    for m in tqdm(src, desc='Synthetic all-layer spatial basis'):
        mp = maps[m['sid']]
        prompt = run.rm.build_randmap_prompt(m['subject'],m['reference'],mp)
        with Image.open(m['image_path']) as im0, im0.convert('RGB') as im, run.gray(im) as gray:
            rb,gb = run.batch(im,prompt),run.batch(gray,prompt)
            e2.assert_same_inputs(rb,gb)
            pos=run.pos(rb,m)
            rr,gg=lens.capture(rb,pos,False),lens.capture(gb,pos,False)
            q=(rr['obj']-gg['obj']).astype(np.float64)
        gt=m['gt']
        if gt not in sums: sums[gt]=np.zeros_like(q)
        sums[gt]+=q
        counts[gt]+=1
    if any(counts[r]==0 for r in REL): raise RuntimeError('Missing synthetic relation')
    mu=np.stack([sums[r]/counts[r] for r in REL],axis=1)
    dirs, audit = {}, {}
    for i,l in enumerate(lens.layers):
        k=f'L{l}_dirs'
        d=mu[i]-mu[i].mean(axis=0)
        norms=np.linalg.norm(d,axis=1)
        if k in old_basis:
            dirs[k]=old_basis[k]
            audit[str(l)]='reused_E2'
        elif min(norms)>1e-10:
            dirs[k]=(d/norms[:,None]).astype(np.float32)
            audit[str(l)]='synthetic_frozen'
        else:
            audit[str(l)]='undefined_zero_centroid'
    np.savez_compressed(out/'early_basis.npz',**dirs)
    e1.json_write(out/'early_basis_metadata.json',dict(counts=dict(counts),layers=audit))
    return dirs


def one(run,lens,m,rec,p,by,dirs):
    gt,foil=m['gt'],p['competitor']
    details=[]
    with run.rm.make_real_image(rec) as im, run.gray(im) as gray:
        prev=None; prevpos=None
        for side in ('a','b'):
            r=by[p[f'condition_{side}']]
            mp=r['mapping']
            rb,gb=run.batch(im,r['prompt']),run.batch(gray,r['prompt'])
            e2.assert_same_inputs(rb,gb)
            pos=run.pos(rb,m)
            if prev is not None: e2.prefix_audit(prev,rb,prevpos,pos)
            prev,prevpos=rb,pos
            rr,gg=lens.capture(rb,pos),lens.capture(gb,pos)
            actual_real,actual_gray=semantic(rr['actual'],mp),semantic(gg['actual'],mp)
            agreement=max(actual_real,key=actual_real.get)==p[f'forward_pred_{side}']
            for i,l in enumerate(lens.layers):
                # Final row uses native forward logits, other rows use logit lens.
                sr=actual_real if l==lens.layers[-1] else semantic(rr['logits'][i],mp)
                sg=actual_gray if l==lens.layers[-1] else semantic(gg['logits'][i],mp)
                real,gray_margin=fixed_margin(sr,gt,foil),fixed_margin(sg,gt,foil)
                sc,pred,qnorm=readout(rr['obj'][i]-gg['obj'][i],dirs.get(f'L{l}_dirs'))
                sm=None if sc is None else sc[gt]-max(sc[r] for r in REL if r!=gt)
                details.append(dict(sid=m['sid'],image_id=m['image_id'],group=p['group'],
                    behavior_group=p['behavior_group'],gt=gt,competitor=foil,side=side,
                    condition_id=r['condition_id'],layer=l,strict_pair=bool(p['fixed_gt_symbol'] and p['fixed_competitor_symbol']),
                    gt_letter=mp[gt],competitor_letter=mp[foil],baseline_correct=bool(r['correct']),
                    real_margin=real,gray_margin=gray_margin,visual_delta=real-gray_margin,
                    real_pred=max(sr,key=sr.get),gray_pred=max(sg,key=sg.get),
                    real_semantic_logits=sr,gray_semantic_logits=sg,
                    spatial_pred=pred,spatial_margin=sm,spatial_q_norm=qnorm,
                    spatial_correct=None if sc is None else sm>0,
                    last_visual_norm=float(np.linalg.norm(rr['last'][i]-gg['last'][i])),
                    real_lens_error=rr['lens_error'],gray_lens_error=gg['lens_error'],
                    forward_agreement=bool(agreement),
                    real_final_margin=fixed_margin(actual_real,gt,foil),
                    gray_final_margin=fixed_margin(actual_gray,gt,foil)))
    return dict(sid=m['sid'],group=p['group'],rows=details)


def mean(xs):
    xs=[x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def stats(xs):
    xs=[x for x in xs if x is not None]
    if not xs: return dict(n=0,mean=None,median=None,positive_rate=None,negative_rate=None)
    z=np.asarray(xs,dtype=float)
    return dict(n=len(xs),mean=float(z.mean()),median=float(np.median(z)),
                positive_rate=float(np.mean(z>0)),negative_rate=float(np.mean(z<0)))


def ci(xs,seed=17):
    # Resample question IDs; descriptive intervals, not image-cluster inference.
    if not xs: return [None,None]
    z=np.array(xs,dtype=float)
    rng=np.random.default_rng(seed)
    means=z[rng.integers(0,len(z),size=(1000,len(z)))].mean(axis=1)
    return [float(x) for x in np.quantile(means,[.025,.975])]


def summarize(out,traj,items,total):
    flat=[r for item in items for r in item['rows']]
    if not flat:
        e1.json_write(out/'prior_report.json',dict(n=0,expected=total))
        return
    e2.csv(traj,out/'prior_rows.csv',flat)
    pairmap=defaultdict(dict); groups=defaultdict(list)
    for r in flat:
        pairmap[r['sid'],r['layer']][r['side']]=r
        for rel in ('ALL',r['gt']):
            groups[r['group'],rel,r['side'],r['layer']].append(r)
    pairs=[]
    for (sid,l),p in sorted(pairmap.items()):
        a,b=p['a'],p['b']
        # Fixed semantic GT vs fixed foil; in strict pairs also identical LM head rows.
        d=dict(sid=sid,image_id=a['image_id'],group=a['group'],gt=a['gt'],competitor=a['competitor'],
               layer=l,strict_pair=a['strict_pair'],behavior_group=a['behavior_group'])
        for name in ('real_margin','gray_margin','visual_delta','spatial_margin','last_visual_norm'):
            x,y=a[name],b[name]
            d[name+'_a']=x; d[name+'_b']=y
            d[name+'_gap']=None if x is None or y is None else x-y
        d['wrong_gray_negative']=b['gray_margin']<0
        d['both_visual_positive']=a['visual_delta']>0 and b['visual_delta']>0
        d['gray_gap_same_sign_as_real']=d['gray_margin_gap']*d['real_margin_gap']>0
        pairs.append(d)
    e2.csv(traj,out/'prior_pairs.csv',pairs)
    curves=[]
    for k,rs in sorted(groups.items()):
        row=dict(zip(('group','gt','side','layer'),k),n=len(rs))
        for f in ('real_margin','gray_margin','visual_delta','spatial_margin','spatial_correct','last_visual_norm'):
            row[f]=mean([r[f] for r in rs])
        row['gray_negative_rate']=mean([r['gray_margin']<0 for r in rs])
        row['gray_foil_rate']=mean([r['gray_pred']==r['competitor'] for r in rs])
        curves.append(row)
    e2.csv(traj,out/'prior_curve.csv',curves)
    buckets=defaultdict(list)
    for r in pairs:
        for rel in ('ALL',r['gt']):
            buckets[r['group'],rel,'all',r['layer']].append(r)
            if r['strict_pair']: buckets[r['group'],rel,'strict',r['layer']].append(r)
    pair_curve=[]
    for k,rs in sorted(buckets.items()):
        row=dict(zip(('group','gt','subset','layer'),k),n=len(rs))
        for f in ('real_margin_gap','gray_margin_gap','visual_delta_gap'):
            v=[r[f] for r in rs]
            row[f]=mean(v)
            if k[0]=='G2' and k[1]=='ALL':
                row[f+'_ci95']=ci(v)
        for f in ('wrong_gray_negative','both_visual_positive','gray_gap_same_sign_as_real'):
            row[f]=mean([r[f] for r in rs])
        pair_curve.append(row)
    e2.csv(traj,out/'prior_pair_curve.csv',pair_curve)
    final=max(r['layer'] for r in flat)
    chosen_layers=set([-1,0,4,8,12,16,20,23,26,29,32,final])
    g2=[r for r in pair_curve if r['group']=='G2' and r['gt']=='ALL' and r['layer'] in chosen_layers]
    report=dict(n=len(items),expected=total,groups=dict(Counter(x['group'] for x in items)),
        last_layer=final,max_final_lens_error=max(max(r['real_lens_error'],r['gray_lens_error']) for r in flat),
        forward_agreement=mean([r['forward_agreement'] for r in flat if r['layer']==final]),
        g2_selected_layers=g2,
        final_by_group_relation=[r for r in curves if r['layer']==final],
        caveats=['Early layers are descriptive native-head logit lens, not actual decisions.',
                 'Gray is a matched image control, not a pure or temporally established prior.',
                 'G2 pairs selected by E1 final outcomes; final gap is not independent evidence.'])
    e1.json_write(out/'prior_report.json',report)
    print(json.dumps(dict(n=report['n'],expected=total,groups=report['groups'],
                          max_final_lens_error=report['max_final_lens_error'],
                          forward_agreement=report['forward_agreement']),indent=2),flush=True)
    print('\n=== G2 PAIRED GAPS: A - B ===')
    print('layer subset n real_gap gray_gap visual_gap')
    for r in g2:
        print(f"{r['layer']:3d} {r['subset']:6s} {r['n']:3d} {r['real_margin_gap']:+.4f} "
              f"{r['gray_margin_gap']:+.4f} {r['visual_delta_gap']:+.4f}",flush=True)
    print('\n=== FINAL NATIVE MARGINS BY GROUP/RELATION/SIDE ===')
    for r in report['final_by_group_relation']:
        print(f"{r['group']} {r['gt']:5s} {r['side']} n={r['n']:3d} real={r['real_margin']:+.4f} "
              f"gray={r['gray_margin']:+.4f} delta={r['visual_delta']:+.4f}",flush=True)


def main():
    a=args()
    out=Path(a.output_dir); root=Path(a.e2_dir)
    if out.resolve() in (root.resolve(),Path(a.e1_dir).resolve()):
        raise RuntimeError('Use a separate E3 output directory')
    out.mkdir(parents=True,exist_ok=True)
    import analyze_coco_centroid_generation_step1_v4 as base
    import eval_coco_multilayer_relation_trajectory_repair_v1 as traj
    import eval_qwen_coco_randmap_late_spatial_deconfound_quick as rm
    import figureB_qwen3b_synthetic400_dualbasis_bothaxes_v2_standalone as fig
    cfg=json.loads((root/'readout_config.json').read_text())
    for k in ('model','attn_impl','seed','gray_value','synthetic_labels','synthetic_max_samples'):
        setattr(a,k,cfg[k])
    a.synthetic_root=a.synthetic_root or cfg['synthetic_root']
    a.max_samples=0
    if e1.sha256(Path(a.e1_dir)/'runs.jsonl')!=cfg['e1_sha256']:
        raise RuntimeError('E1 runs changed since E2')
    labels=fig.resolve_synthetic_labels(Path(a.synthetic_root),a.synthetic_labels)
    if e1.sha256(labels)!=cfg['synthetic_sha256']: raise RuntimeError('Synthetic labels fingerprint differs')
    two=base.import_two_object_module()
    meta,recs,by,audit=e2.data(a,out,base,traj,rm,two)
    for k in ('prompt_sha256','annotation_sha256'):
        if audit[k]!=cfg[k]: raise RuntimeError(f'E2 data mismatch: {k}')
    mm={m['sid']:m for m in meta}
    read=e1.read_rows(root/'readout.jsonl')
    if len(read)!=len(mm) or {r['sid'] for r in read}!=set(mm) or set(mm)!=set(cfg['selected_sids']):
        raise RuntimeError('Require full matching E2 readout')
    chosen=e2.cap_groups([r for r in read if r['group'] in a.groups.split(',')],a.limit,a.seed)
    if not chosen: raise RuntimeError('No selected samples')
    settings=dict(e2_readout_sha256=e1.sha256(root/'readout.jsonl'),
                  e2_config_sha256=e1.sha256(root/'readout_config.json'),
                  e2_basis_sha256=e1.sha256(root/'basis.npz'),
                  e1_sha256=cfg['e1_sha256'],synthetic_root=str(Path(a.synthetic_root).resolve()),
                  groups=a.groups,limit=a.limit,sids=[r['sid'] for r in chosen])
    e2.init_phase(out,'prior',settings,a,('prior_config.json','early_basis.npz','early_basis_metadata.json',
                  'prior.jsonl','prior_rows.csv','prior_pairs.csv','prior_curve.csv','prior_pair_curve.csv','prior_report.json'))
    run=e2.Runner(a,base,rm,traj,two); lens=Lens(run)
    print(f'[LAYERS] first block input=-1, block outputs=0..{lens.layers[-1]} | samples={len(chosen)}',flush=True)
    if a.resume and (out/'early_basis.npz').exists() and (out/'early_basis_metadata.json').exists():
        with np.load(out/'early_basis.npz',allow_pickle=False) as f: dirs={k:f[k] for k in f.files}
    else:
        with np.load(root/'basis.npz',allow_pickle=False) as f: old={k:f[k] for k in f.files}
        dirs=fit_early_basis(a,run,lens,fig,old,out)
    rows=e1.read_rows(out/'prior.jsonl')
    done={r['sid'] for r in rows}
    if len(done)!=len(rows) or not done<={r['sid'] for r in chosen}: raise RuntimeError('Invalid saved rows')
    try:
        for p in tqdm(chosen,desc='Paired real/gray early decision trajectory'):
            sid=p['sid']
            if sid in done: continue
            r=one(run,lens,mm[sid],recs[sid],p,by[sid],dirs)
            e1.append_row(out/'prior.jsonl',r); rows.append(r)
    finally:
        summarize(out,traj,rows,len(chosen))


if __name__=='__main__':
    main()
