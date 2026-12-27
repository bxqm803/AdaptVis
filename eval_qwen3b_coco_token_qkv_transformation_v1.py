#!/usr/bin/env python3
"""E9: token-level Q/K/V character-decision response, Qwen2.5-VL.

Reuse the exact E8 plan and full-width bases. No new fitting or image edits.
All receiver blocks and heads, final query only. Capture actual mRoPE Q/K,
GQA projected V and native attention. Four mixed softmax patterns split Q/K;
native-vs-reconstructed routing remainder is explicit. Token contributions
are signed GT-minus-foil projections, not logits or causal mediation shares.
Per-question cancellation statistics are computed BEFORE averaging prompts.
"""
from __future__ import annotations
import argparse
import csv
import itertools
import json
import re
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
import eval_qwen3b_coco_spatial_decision_computation_v1 as e8
import eval_qwen3b_coco_spatial_decision_tracking_v1 as e2
import eval_qwen3b_coco_paired_randmap_invariance_v1 as e1
import eval_qwen3b_coco_decision_geometry_tracking_v1 as e6

REL,LETTERS=e8.REL,e8.LETTERS
FIELDS=('query','key','routing_remainder','routing','value')
ROLES=('GT','FOIL','OTHER')
SUBSETS=('ALL','G1','G2','G3','G4','correct','wrong','G2_correct','G2_wrong')


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','trace','summary','selftest'],default='all')
    p.add_argument('--e1-dir',default='output/di_e1_all440')
    p.add_argument('--e2-dir',default='output/di_e2_tracking')
    p.add_argument('--e8-dir',default='output/di_e8_computation')
    p.add_argument('--output-dir',default='output/di_e9_qkv')
    p.add_argument('--data-root',default='data')
    p.add_argument('--prompt-jsonl',default='prompts/COCO_QA_two_obj_with_answer_four_options.jsonl')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--source-layers',default='20,23,26')
    p.add_argument('--alphas',default='5')
    p.add_argument('--kinds',default='spatial,random')
    p.add_argument('--limit',type=int,default=0,help='0=all exact E8 questions; otherwise balanced smoke subset')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    a.sources=sorted(set(int(x) for x in a.source_layers.split(',')))
    a.doses=sorted(set(float(x) for x in a.alphas.split(',')))
    a.kinds=sorted(set(a.kinds.split(',')))
    if a.limit<0 or not a.sources or not a.doses or any(x<=0 or not np.isfinite(x) for x in a.doses): p.error('Invalid settings')
    if not set(a.kinds)<={'spatial','random'} or not a.kinds: p.error('Invalid kind')
    if a.resume and a.overwrite: p.error('Choose resume or overwrite')
    return a


def token_meta(run,batch,m,row,foil):
    ids=batch['input_ids'][0].tolist(); tok=run.processor.tokenizer
    (s,r),region=e8.positions(run,batch,m,row['mapping'])
    pieces=[tok.decode([int(t)],skip_special_tokens=False,clean_up_tokenization_spaces=False) for t in ids]
    suffix=''.join(pieces[r+1:]); edges=np.r_[0,np.cumsum([len(t) for t in pieces[r+1:]])]
    # Same row audit as E8; group boundaries now separate symbol, equals,
    # relation, row-end newline, whitespace. A merged token is NOT split
    # fractionally: retain its combined tag and exact original token ID.
    spans=list(re.finditer(r'(?m)^[ \t]*([ABCD])[ \t]*(=)[ \t]*(left|right|above|below)[ \t]*(?=\r?$)',suffix))
    if len(spans)!=4 or {x.group(3):x.group(1) for x in spans}!=row['mapping']: raise RuntimeError('Mapping token audit')
    tags=[]
    for match in spans:
        o=match.group(1); role='GT' if o==row['mapping'][m['gt']] else 'FOIL' if o==row['mapping'][foil] else 'OTHER'
        for i,name in ((1,'letter'),(2,'equals'),(3,'relation')):
            tags.append((match.start(i),match.end(i),role,name,o))
        # Include whitespace within row and immediately trailing newline(s).
        for lo,hi in ((match.start(),match.start(1)),(match.end(1),match.start(2)),
                      (match.end(2),match.start(3)),(match.end(3),match.end())):
            if hi>lo: tags.append((lo,hi,role,'row_space',o))
        nl=re.match(r'\r?\n+',suffix[match.end():])
        if nl: tags.append((match.end(),match.end()+nl.end(),role,'row_end',o))
    answer=list(re.finditer(r'(?i)answer[ \t]*:',suffix))
    last_answer=answer[-1] if answer else None
    if last_answer:
        tags.append((last_answer.start(),last_answer.end(),'NONE','answer_prefix',''))
    result=[]
    special=set(tok.all_special_ids)
    for i,(tid,piece) in enumerate(zip(ids,pieces)):
        role='NONE'; letter=''; typ='other'
        if i==len(ids)-1: typ='last'
        elif region[i]==0: typ='visual'
        elif i==s: typ='subject_anchor'
        elif i==r: typ='reference_anchor'
        elif i<=r: typ='template' if tid in special else 'question_or_prefix'
        else:
            lo,hi=edges[i-r-1:i-r+1]
            hits=[v for v in tags if v[0]<hi and v[1]>lo]
            if hits:
                roles={v[2] for v in hits}; letters={v[4] for v in hits}
                role=next(iter(roles)) if len(roles)==1 else 'MIXED'
                letter=next(iter(letters)) if len(letters)==1 else ''
                types=sorted({v[3] for v in hits if v[3]!='row_space'})
                if not types: types=['row_space']
                typ='+'.join(types)
            elif tid in special: typ='template'
            elif hi<=spans[0].start(): typ='instruction'
            elif last_answer and lo>=last_answer.end(): typ='answer_suffix'
            elif piece.strip()=='' : typ='separator'
            else: typ='other_text'
        result.append(dict(index=i,token_id=int(tid),piece=piece,region=e8.REGIONS[int(region[i])],
                           type=typ,role=role,letter=letter))
    return (s,r),result


class Capture:
    def __init__(self,run,W):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
        self.rope=apply_multimodal_rotary_pos_emb
        self.run=run; self.L=len(run.layers); self.H=run.layers[0].self_attn.num_heads
        self.W=torch.as_tensor(W,device=run.device,dtype=torch.float32)
        self.proj=[]
        for b in run.layers:
            att=b.self_attn
            self.proj.append((att.o_proj.weight.detach().float().T@self.W).reshape(self.H,att.head_dim,-1))

    def forward(self,batch,row,gt,pos,source,delta):
        run=self.run; n=batch['input_ids'].shape[1]; s,r=pos
        tmp={}; rec={}; handles=[]; patch_count=0
        def pre(l):
            def hook(mod,inp,kw):
                if kw.get('position_embeddings') is None: raise RuntimeError('Missing shared mRoPE embeddings')
                if kw.get('past_key_value') is not None: raise RuntimeError('Expected no KV cache')
                mask=kw.get('attention_mask')
                if mask is None:
                    mask=torch.zeros((1,1,1,n),device=run.device,dtype=self.W.dtype)
                if mask.ndim!=4: raise RuntimeError(f'Unexpected mask {mask.shape}')
                tmp[l]=dict(rope=kw['position_embeddings'],mask=mask[0,:,-1,:n])
                kw=dict(kw); kw['output_attentions']=True
                return inp,kw
            return hook
        def raw(l,key):
            def hook(mod,inp,out): tmp[l][key]=out
            return hook
        def output(l,att):
            def hook(mod,inp,out):
                d=tmp.pop(l)
                q=d['q'].reshape(1,n,self.H,att.head_dim).transpose(1,2)
                k=d['k'].reshape(1,n,att.num_key_value_heads,att.head_dim).transpose(1,2)
                q,k=self.rope(q,k,*d['rope'],att.rope_scaling['mrope_section'])
                v=d['v'].reshape(n,att.num_key_value_heads,att.head_dim).transpose(0,1)
                v=v.repeat_interleave(att.num_key_value_groups,dim=0)
                V=torch.einsum('htd,hdk->htk',v.float(),self.proj[l])
                A=out[1][0,:,-1,:]
                if A.shape!=(self.H,n): raise RuntimeError('Invalid attention capture')
                # Keep compact GQA keys, final query and projected value only.
                # CPU float32 exactly represents native BF16 Q/K.
                rec[l]=dict(q=e8.cpu(q[0,:,-1:,:]),k=e8.cpu(k[0]),V=e8.cpu(V),
                            A=e8.cpu(A),mask=e8.cpu(d['mask']),dtype=str(q.dtype),
                            groups=int(att.num_key_value_groups),head_dim=int(att.head_dim))
            return hook
        def patch(mod,inp,out):
            nonlocal patch_count
            h=run.traj.first_tensor(out); y=h.clone()
            v=torch.as_tensor(delta,device=h.device,dtype=torch.float32)*.5
            y[0,s]=(h[0,s].float()+v).to(h.dtype); y[0,r]=(h[0,r].float()-v).to(h.dtype)
            patch_count+=1
            return run.traj.replace_first_tensor(out,y)
        try:
            handles.append(run.layers[source].register_forward_hook(patch))
            for l in range(source+1,self.L):
                att=run.layers[l].self_attn
                handles.extend([att.register_forward_pre_hook(pre(l),with_kwargs=True),
                                att.q_proj.register_forward_hook(raw(l,'q')),
                                att.k_proj.register_forward_hook(raw(l,'k')),
                                att.v_proj.register_forward_hook(raw(l,'v')),
                                att.register_forward_hook(output(l,att))])
            with torch.inference_mode():
                o=run.model(**batch,use_cache=False,return_dict=True,output_attentions=False)
                score=e1.logit_record(e8.cpu(o.logits[0,-1]),run.ids,row['mapping'],gt)
            if patch_count!=1 or set(rec)!=set(range(source+1,self.L)): raise RuntimeError('Incomplete QKV capture')
            return rec,score
        finally:
            for h in handles: h.remove()


def mix_patterns(p,m,device):
    # Exact architecture operations in native dtype, with the actual final
    # row of the decoder mask. Compute reconstructed ++/-- as audit, never
    # silently replace them by native endpoints.
    if p['dtype']!=m['dtype'] or p['groups']!=m['groups'] or not np.array_equal(p['mask'],m['mask']):
        raise RuntimeError('Paired attention structure mismatch')
    dtype={'torch.bfloat16':torch.bfloat16,'torch.float16':torch.float16,'torch.float32':torch.float32}[p['dtype']]
    def tensor(x): return torch.as_tensor(x,device=device,dtype=dtype)
    qp,qm=tensor(p['q']),tensor(m['q'])
    kp,km=[tensor(t['k']).repeat_interleave(p['groups'],dim=0) for t in (p,m)]
    mask=tensor(p['mask'])
    def f(q,k):
        z=(q@k.transpose(-1,-2)).squeeze(1)/(p['head_dim']**.5)+mask
        if dtype==torch.float16: z=torch.where(torch.isinf(z),torch.zeros_like(z),z)
        return e8.cpu(torch.softmax(z,dim=-1,dtype=torch.float32).to(dtype)).astype(np.float64)
    with torch.inference_mode():
        pp,pm,mp,mm=f(qp,kp),f(qp,km),f(qm,kp),f(qm,km)
    q=.5*((pm-mm)+(pp-mp))
    k=.5*((mp-mm)+(pp-pm))
    actual=p['A'].astype(np.float64)-m['A']
    rem=actual-q-k
    audit=dict(endpoint_max_abs=float(max(np.max(np.abs(pp-p['A'])),np.max(np.abs(mm-m['A'])))),
               endpoint_mean_l1=float(max(np.mean(np.sum(np.abs(pp-p['A']),axis=1)),np.mean(np.sum(np.abs(mm-m['A']),axis=1)))),
               qk_additivity=float(np.max(np.abs(q+k-(pp-mm)))))
    return q,k,rem,actual,audit


def decompose(plus,minus,L,H,n,K,alpha,device):
    # [field, layer, head, source-token, anchor]. Values already projected
    # onto GT-minus-foil contrasts, one coordinate per E8 anchor.
    score=np.zeros((len(FIELDS),L,H,n,K),dtype=np.float32)
    mass=np.zeros((4,L,H,n),dtype=np.float32)
    audits=[]
    for l,p in plus.items():
        m=minus[l]
        q,k,rem,da,audit=mix_patterns(p,m,device); audit['layer']=l
        den=2*alpha
        vb=(p['V'].astype(np.float64)+m['V'])/2
        ab=(p['A'].astype(np.float64)+m['A'])/2
        dv=p['V'].astype(np.float64)-m['V']
        for i,d in enumerate((q,k,rem,da)):
            score[i,l]=d[...,None]*vb/den
            mass[i,l]=d/den
        score[4,l]=ab[...,None]*dv/den
        audit['routing_score_additivity']=float(np.max(np.abs(score[0,l]+score[1,l]+score[2,l]-score[3,l])))
        audits.append(audit)
    return score,mass,audits


def pick(plan,limit):
    if not limit: return plan['test']
    groups=defaultdict(list)
    for p in plan['test']: groups[p['group']].append(p)
    chosen=[]
    while len(chosen)<limit:
        changed=False
        for g in sorted(groups):
            if groups[g]: chosen.append(groups[g].pop(0)); changed=True
            if len(chosen)==limit: break
        if not changed: break
    return sorted(chosen,key=lambda p:p['sid'])


def trace_one(a,run,m,rec,by,p,sp,basis,cfg,out):
    gt,foil=p['gt'],p['foil']; anchors=basis['anchors'].tolist(); sid=p['sid']
    W0=basis['W'][REL.index(gt)]
    arrays={}; infos=[]
    with run.rm.make_real_image(rec) as image, np.load(Path(a.e8_dir)/'samples'/f'{sid}.npz',allow_pickle=False) as old:
        oldmeta=json.loads(str(old['metadata'].item()))
        if oldmeta['sid']!=sid or oldmeta['anchors']!=anchors or oldmeta['group']!=p['group']: raise RuntimeError('E8 sample mismatch')
        for j,pp in enumerate(p['prompts']):
            row=by[pp['condition_id']]; batch=run.batch(image,row['prompt'])
            pos,tokens=token_meta(run,batch,m,row,foil)
            g=LETTERS.index(row['mapping'][gt]); f=LETTERS.index(row['mapping'][foil])
            W=(W0[:,:,g]-W0[:,:,f]).T.copy()
            cap=Capture(run,W)
            item=oldmeta['prompts'][j]
            if item['condition_id']!=pp['condition_id']: raise RuntimeError('E8 condition mismatch')
            info=dict(side=pp['side'],correct=item['correct'],condition_id=pp['condition_id'],
                      gt_letter=item['gt_letter'],foil_letter=item['foil_letter'],tokens=tokens,responses=[])
            for k,kind,alpha in itertools.product(a.sources,a.kinds,a.doses):
                ref=next((x for x in item['responses'] if x['source']==k and x['kind']==kind and x['alpha']==alpha),None)
                if ref is None: raise RuntimeError('Requested E8 response missing')
                d=e2.direction(sp[f'L{k}_M'],gt).astype(np.float32)
                if kind=='random':
                    rng=np.random.default_rng(cfg['split_seed']+sid*1009+k*37)
                    d=e8.unit(rng.normal(size=d.shape)).astype(np.float32)*e8.norm(d)
                plus,ps=cap.forward(batch,row,gt,pos,k,alpha*d)
                minus,ms=cap.forward(batch,row,gt,pos,k,-alpha*d)
                score,mass,audits=decompose(plus,minus,cap.L,cap.H,len(tokens),len(anchors),alpha,run.device)
                del plus,minus
                tag=ref['tag']
                # Compare E9 token sums to E8 region sums in identical
                # GT-vs-foil coordinates; differences only rounding/replay.
                region=np.array([e8.REGIONS.index(t['region']) for t in tokens])
                checks={}
                for idx,name in ((3,'routing'),(4,'value')):
                    prev=old[tag+'_'+name]
                    prev=prev.reshape(*prev.shape[:-1],len(anchors),4)
                    prev=prev[...,g]-prev[...,f]
                    curr=np.stack([score[idx][:,:,region==ri,:].sum(2,dtype=np.float64)
                                   for ri in range(len(e8.REGIONS))],axis=2)
                    checks[name+'_e8_max_abs']=float(np.max(np.abs(curr-prev)))
                    checks[name+'_e8_relative']=e8.norm(curr-prev)/max(e8.norm(prev),1e-12)
                checks['plus_margin_error']=abs(e8.margin(ps,gt,foil)-ref['margin_plus'])
                checks['minus_margin_error']=abs(e8.margin(ms,gt,foil)-ref['margin_minus'])
                checks['max_endpoint_abs']=max(x['endpoint_max_abs'] for x in audits)
                checks['max_endpoint_mean_l1']=max(x['endpoint_mean_l1'] for x in audits)
                checks['max_qk_additivity']=max(x['qk_additivity'] for x in audits)
                checks['max_routing_additivity']=max(x['routing_score_additivity'] for x in audits)
                if max(checks['plus_margin_error'],checks['minus_margin_error'])>0.125:
                    raise RuntimeError(f'E8 replay mismatch {sid}/{tag}: {checks}')
                if checks['max_endpoint_abs']>.08 or checks['max_endpoint_mean_l1']>.12:
                    raise RuntimeError(f'QK reconstruction mismatch {sid}/{tag}: {checks}')
                # Store every token, every head, both anchors. Compressed
                # float32 preserves signs and enables later regrouping.
                arrays[tag+'_score']=score
                arrays[tag+'_mass']=mass
                info['responses'].append(dict(tag=tag,source=k,kind=kind,alpha=alpha,**checks))
            infos.append(info)
    arrays['metadata']=np.array(json.dumps(dict(sid=sid,group=p['group'],gt=gt,foil=foil,anchors=anchors,prompts=infos)))
    e8.atomic_npz(out/'samples'/f'{sid}.npz',**arrays)


def summary(out,settings):
    # Accumulate per question first. Absolute metrics computed per prompt
    # BEFORE averaging, so cancellation across the two G2 prompts does not
    # masquerade as low response. All sums are signed GT-foil coordinates.
    totals={}; types={}; heads={}; masses={}; audits=[]; top=[]; completed=[]
    anchors=settings['anchors']
    def add(dst,key,value):
        v=np.asarray(value,dtype=np.float64)
        if key not in dst: dst[key]=[np.zeros_like(v),0]
        dst[key][0]+=v; dst[key][1]+=1
    for sid in tqdm(settings['sids'],desc='E9 CPU summary'):
        f=out/'samples'/f'{sid}.npz'
        if not f.exists(): continue
        with np.load(f,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata'].item())); completed.append(sid)
            qtot=defaultdict(list); qtypes=defaultdict(list); qheads=defaultdict(list); qmass=defaultdict(list)
            for item in meta['prompts']:
                tokens=item['tokens']; group=meta['group']
                subs=['ALL',group,'correct' if item['correct'] else 'wrong']
                if group=='G2': subs.append('G2_correct' if item['correct'] else 'G2_wrong')
                # Type and semantic-role tags are separate from E8 regions.
                categories={cat:np.array([t['role']+'/'+t['type']==cat for t in tokens])
                            for cat in sorted({t['role']+'/'+t['type'] for t in tokens})}
                categories.update({'ROLE/'+role:np.array([t['role']==role for t in tokens])
                                   for role in ('GT','FOIL','OTHER','NONE','MIXED')})
                # Absent category contributes zero for a prompt/question,
                # not exclusion: aggregate below with common denominator.
                for z in item['responses']:
                    tag=z['tag']; score=data[tag+'_score'].astype(np.float64)
                    audits.append(dict(sid=sid,group=group,side=item['side'],**z))
                    mass=data[tag+'_mass'].astype(np.float64)
                    # Raw probability-mass changes independent of V/output
                    # projection. GT/foil roles and token types use the same
                    # masks as projected contributions.
                    for fi,field in enumerate(FIELDS[:4]):
                        for cat,ix in categories.items():
                            v=mass[fi][:,:,ix]
                            h=v.sum(2); l=h.sum(1)
                            met=np.stack([l,np.abs(l),np.abs(h).sum(1),np.abs(v).sum((1,2))],axis=-1)
                            for sub in subs:
                                qmass[(z['source'],z['kind'],z['alpha'],field,sub,cat)].append(met)
                    for ai,anchor in enumerate(anchors):
                        for fi,field in enumerate(FIELDS):
                            v=score[fi,...,ai] # [L,H,T]
                            hv=v.sum(2); lv=hv.sum(1)
                            # signed mean, E|sum_h R|, E sum_h|R_h|,
                            # E sum_{h,t}|R_ht|; exact cancellation ladder.
                            metrics=np.stack([lv,np.abs(lv),np.abs(hv).sum(1),np.abs(v).sum((1,2))],axis=-1)
                            hm=np.stack([hv,np.abs(hv),np.abs(v).sum(2)],axis=-1)
                            base=(anchor,z['source'],z['kind'],z['alpha'],field)
                            for sub in subs:
                                key=(*base,sub)
                                qtot[key].append(metrics); qheads[key].append(hm)
                            # For each type: signed and absolute token mass.
                            for cat,ix in categories.items():
                                a=v[:,:,ix]; h=a.sum(2); u=h.sum(1)
                                met=np.stack([u,np.abs(u),np.abs(h).sum(1),np.abs(a).sum((1,2))],axis=-1)
                                for sub in subs: qtypes[(*base,sub,cat)].append(met)
                            # Save top actual token examples (not just averaged
                            # over prompts); full arrays are in each NPZ.
                            if fi in (0,1,3,4) and ai==0 and z['kind']=='spatial':
                                for l in range(z['source']+1,v.shape[0]):
                                    if l not in (27,29,31,32,34,35): continue
                                    for h,t in [np.unravel_index(np.argmax(np.abs(v[l])),v[l].shape)]:
                                        tok=tokens[t]
                                        top.append(dict(sid=sid,side=item['side'],group=group,anchor=anchor,source=z['source'],
                                                        alpha=z['alpha'],field=field,layer=l,head=int(h),score=float(v[l,h,t]),**tok))
            for k,vs in qtot.items(): add(totals,k,np.mean(vs,axis=0))
            for k,vs in qheads.items(): add(heads,k,np.mean(vs,axis=0))
            for k,vs in qtypes.items():
                # qtot includes all prompts for this key, even those not
                # containing this category. Missing categories are zero.
                add(types,k,np.sum(vs,axis=0)/len(qtot[k[:-1]]))
            for k,vs in qmass.items():
                add(masses,k,np.sum(vs,axis=0)/len(qtot[(anchors[0],*k[:-1])]))
    if not completed: raise RuntimeError('No E9 samples')
    prefix=['anchor','source','kind','alpha','field','subset']
    def stream(path,fields,iterator):
        tmp=path.with_suffix('.csv.tmp')
        with tmp.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(iterator)
        tmp.replace(path)
    cols=['signed','abs_sample','abs_head','abs_token']
    def layer_rows():
        for k,(sumv,n) in sorted(totals.items()):
            for l,v in enumerate(sumv/n):
                yield dict(zip(prefix,k),layer=l,n_questions=n,**dict(zip(cols,map(float,v))))
    def head_rows():
        for k,(sumv,n) in sorted(heads.items()):
            for l,h in np.ndindex(sumv.shape[:2]):
                yield dict(zip(prefix,k),layer=l,head=h,n_questions=n,
                           **dict(zip(['signed','abs_sample','abs_token'],map(float,sumv[l,h]/n))))
    def type_rows():
        for k,(sumv,observed) in sorted(types.items()):
            n=totals[k[:-1]][1]
            for l,v in enumerate(sumv/n):
                yield dict(zip(prefix,k[:-1]),category=k[-1],layer=l,n_questions=n,n_with_category=observed,
                           **dict(zip(cols,map(float,v))))
    def mass_rows():
        for k,(sumv,observed) in sorted(masses.items()):
            n=totals[(anchors[0],*k[:-1])][1]
            for l,v in enumerate(sumv/n):
                yield dict(zip(['source','kind','alpha','field','subset','category'],k),layer=l,
                           n_questions=n,n_with_category=observed,**dict(zip(cols,map(float,v))))
    stream(out/'attention_mass_curve.csv',['source','kind','alpha','field','subset','category','layer','n_questions','n_with_category']+cols,mass_rows())
    stream(out/'layer_cancellation.csv',prefix+['layer','n_questions']+cols,layer_rows())
    stream(out/'head_cancellation.csv',prefix+['layer','head','n_questions','signed','abs_sample','abs_token'],head_rows())
    stream(out/'token_type_curve.csv',prefix+['category','layer','n_questions','n_with_category']+cols,type_rows())
    e6.write_csv(out/'qkv_audit.csv',audits); e6.write_csv(out/'top_token_examples.csv',top)
    report=dict(n=len(completed),expected=len(settings['sids']),anchors=anchors,
                max_endpoint_abs=max(r['max_endpoint_abs'] for r in audits),
                max_endpoint_mean_l1=max(r['max_endpoint_mean_l1'] for r in audits),
                max_routing_additivity=max(r['max_routing_additivity'] for r in audits),
                max_routing_e8_abs=max(r['routing_e8_max_abs'] for r in audits),
                max_value_e8_abs=max(r['value_e8_max_abs'] for r in audits),
                max_replay_margin_error=max(max(r['plus_margin_error'],r['minus_margin_error']) for r in audits),
                caveats=['Q/K split is symmetric mixed-softmax algebra, not causal mediation.',
                         'Native attention vs reconstructed softmax remainder explicitly retained.',
                         'GT-foil projected scores not logit margins; abs measures magnitude not causal importance.',
                         'Merged tokens retain multiple type tags, not artificially split.',
                         'Missing category contributes zero; all questions equal weight within subset.',
                         'Only final query captured; upstream token-to-token paths remain unresolved.'])
    e6.save_json(out/'qkv_report.json',report); print(json.dumps(report,indent=2),flush=True)
    ls=(21,23,24,25,26,27,28,29,30,31,32,33,34,35)
    print('\n=== QKV CANCELLATION: ALL, PRIMARY ANCHOR ===')
    print('source kind alpha layer field signed abs_sample abs_head abs_token')
    for k,(s,n) in sorted(totals.items()):
        anchor,source,kind,alpha,field,sub=k
        if anchor!=anchors[0] or sub!='ALL': continue
        for l in ls:
            if l<=source or l>=len(s): continue
            print(source,kind,alpha,l,field,*(f'{x:+.6f}' for x in s[l]/n))
    print('\n=== TOP TOKEN TYPES: SPATIAL, PRIMARY ANCHOR ===')
    print('source alpha layer field category signed abs_token')
    for source,alpha,l,field in itertools.product(settings['sources'],settings['alphas'],(27,29,31,32,34),('query','key','routing','value')):
        if l<=source: continue
        key=(anchors[0],source,'spatial',alpha,field,'ALL')
        if key not in totals: continue
        n=totals[key][1]
        cand=[(k[-1],s[l]/n) for k,(s,_) in types.items() if k[:-1]==key and l<len(s) and not k[-1].startswith('ROLE/')]
        for cat,v in sorted(cand,key=lambda a:a[1][3],reverse=True)[:5]:
            print(source,alpha,l,field,cat,f'{v[0]:+.6f}',f'{v[3]:.6f}')
    print('\n=== GT/FOIL ALIGNED ATTENTION MASS: SPATIAL ===')
    print('source alpha layer field gt foil other (sum across heads)')
    for source,alpha,l,field in itertools.product(settings['sources'],settings['alphas'],(27,29,31,32,34),('query','key','routing')):
        key=(anchors[0],source,'spatial',alpha,field,'ALL')
        if key not in totals or l<=source: continue
        n=totals[key][1]
        vals=[]
        for role in ROLES:
            item=masses.get((source,'spatial',alpha,field,'ALL','ROLE/'+role))
            vals.append(float(item[0][l,0]/n) if item is not None else 0.)
        print(source,alpha,l,field,*(f'{v:+.6f}' for v in vals))
    print(f'[DONE] {out}',flush=True)


def selftest():
    # CPU checks of actual implementation, no model download.
    rng=np.random.default_rng(4)
    H,T,D,K=4,7,8,2
    q=rng.normal(size=(H,1,D)).astype(np.float32)
    k=rng.normal(size=(2,T,D)).astype(np.float32)
    v=rng.normal(size=(H,T,K)).astype(np.float32)
    mask=np.zeros((1,T),dtype=np.float32); mask[:,-1]=-1e9
    def make(q,k,v):
        z=(q@np.repeat(k,2,axis=0).transpose(0,2,1)).squeeze(1)/np.sqrt(D)+mask
        a=np.exp(z-z.max(1,keepdims=True)); a=a/a.sum(1,keepdims=True)
        return dict(q=q,k=k,V=v,A=a.astype(np.float32),mask=mask,dtype='torch.float32',groups=2,head_dim=D)
    m=make(q,k,v)
    for p,zero in ((make(q+.3,k,v),1),(make(q,k+.2*rng.normal(size=k.shape).astype(np.float32),v),0),
                   (make(q,k,v+.4),3)):
        scores,mass,audits=decompose({1:p},{1:m},2,H,T,K,2.,'cpu')
        assert np.max(np.abs(scores[zero]))<1e-6
        assert np.max(np.abs(scores[0]+scores[1]+scores[2]-scores[3]))<1e-6
        assert np.max(np.abs(scores[:,:,:, -1,:]))<1e-6
        actual=(p['A'][...,None]*p['V']-m['A'][...,None]*m['V'])/4
        assert np.max(np.abs(scores[3,1]+scores[4,1]-actual))<1e-6
        assert audits[0]['endpoint_max_abs']<1e-6
        region=np.arange(T)%2
        assert scores[3][:,:,region==0,:].sum(2).shape==(2,H,K)
    print('[SELFTEST] Q-only, K-only, V-only, masking and additive identities passed',flush=True)


def main():
    a=args()
    if a.phase=='selftest': selftest(); return
    out=Path(a.output_dir); root=Path(a.e8_dir); e2root=Path(a.e2_dir)
    if out.resolve() in (root.resolve(),e2root.resolve(),Path(a.e1_dir).resolve()): raise RuntimeError('Separate output required')
    out.mkdir(parents=True,exist_ok=True); (out/'samples').mkdir(exist_ok=True)
    config_path=out/'config.json'
    if a.phase=='summary': summary(out,json.loads(config_path.read_text())); return
    cfg=json.loads((root/'config.json').read_text()); plan=json.loads((root/'plan.json').read_text())
    rep=json.loads((root/'computation_report.json').read_text())
    if rep['n']!=rep['expected'] or rep['n']!=len(plan['test']): raise RuntimeError('Complete E8 required')
    if not set(a.sources)<=set(cfg['source_layers']) or not set(a.doses)<=set(cfg['alphas']): raise RuntimeError('Use E8 source/dose settings')
    if 'random' in a.kinds and not cfg['random_control']: raise RuntimeError('E8 random control unavailable')
    for name,path in [('e1_sha256',Path(a.e1_dir)/'runs.jsonl'),('e2_readout_sha256',e2root/'readout.jsonl'),
                      ('e2_basis_sha256',e2root/'basis.npz'),('e2_config_sha256',e2root/'readout_config.json')]:
        if e1.sha256(path)!=cfg[name]: raise RuntimeError(f'E8 fingerprint mismatch: {name}')
    selected=pick(plan,a.limit)
    settings=dict(version=1,e8_config_sha256=e1.sha256(root/'config.json'),e8_plan_sha256=e1.sha256(root/'plan.json'),
                  basis_sha256=e1.sha256(root/'decision_basis.npz'),sids=[p['sid'] for p in selected],
                  sources=a.sources,alphas=a.doses,kinds=a.kinds,anchors=cfg['anchors'])
    if a.resume:
        if json.loads(config_path.read_text())!=settings: raise RuntimeError('Resume settings mismatch')
    else:
        if config_path.exists() and not a.overwrite: raise RuntimeError('Use --resume or --overwrite')
        if a.overwrite:
            for f in (out/'samples').glob('*.npz'): f.unlink()
        e6.save_json(config_path,settings)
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
    if basis['anchors'].tolist()!=settings['anchors']: raise RuntimeError('Anchor mismatch')
    a.attn_impl='eager'; run=e2.Runner(a,base,rm,traj,two)
    print(f'[E9] exact E8 subset={len(selected)} sources={a.sources} doses={a.doses} kinds={a.kinds}',flush=True)
    for p in tqdm(selected,desc='QKV token tracing'):
        sid=p['sid']; f=out/'samples'/f'{sid}.npz'
        if f.exists(): continue
        trace_one(a,run,md[sid],recs[sid],by[sid],p,sp,basis,cfg,out)
        print(f'[SAVED] sid={sid}',flush=True)
    if a.phase=='all': summary(out,settings)


if __name__=='__main__':
    main()
