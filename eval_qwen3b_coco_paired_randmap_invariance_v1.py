#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E1: paired answer-mapping sensitivity, using AdaptVis llava16 interfaces.

Place this file in the repository root. No changes to existing files required.
Default: all 24 relation-to-letter permutations per COCO-two example.
The canonical prompt is rm.build_randmap_prompt (fixed A,B,C,D row order).
Optional layouts separate symbol assignment from the order of displayed rows.
Actual greedy generation and restricted first-token logits are reported separately.
No training, steering, or oracle intervention. GT is used only for audits/statistics
and stratified sampling. This is a behavioral diagnostic, not causal evidence.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import random
import re
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REL = ("left", "right", "above", "below")
LETTERS = ("A", "B", "C", "D")
PERMS = list(itertools.permutations(LETTERS))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data-root', default='data')
    p.add_argument('--prompt-jsonl', default='prompts/COCO_QA_two_obj_with_answer_four_options.jsonl')
    p.add_argument('--model', default='qwen-3b', choices=['qwen-3b', 'qwen-7b'])
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--attn-impl', default='eager', choices=['eager', 'sdpa', 'flash_attention_2', 'none'])
    p.add_argument('--max-samples', type=int, default=80, help='0 = all usable samples, otherwise relation-stratified')
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--max-new-tokens', type=int, default=4)
    p.add_argument('--layouts', default='standard', help='Comma-separated: standard,label_only,order_only')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--audit-only', action='store_true', help='Validate data without loading model weights')
    p.add_argument('--allow-incomplete-data', action='store_true', help='Allow missing records; label mismatches always fail')
    p.add_argument('--resume', action='store_true', help='Resume matching run from saved per-input JSONL')
    p.add_argument('--overwrite', action='store_true', help='Replace only this script\'s known output files')
    a = p.parse_args()
    if a.max_samples < 0 or a.max_new_tokens < 1:
        p.error('max-samples must be >=0; max-new-tokens must be >=1')
    if a.resume and a.overwrite:
        p.error('--resume and --overwrite are mutually exclusive')
    a.layouts = list(dict.fromkeys(x.strip() for x in a.layouts.split(',') if x.strip()))
    if not a.layouts or set(a.layouts) - {'standard','label_only','order_only'}:
        p.error('invalid --layouts')
    return a


def json_write(path, x):
    path.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def append_row(path, row):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise RuntimeError(f'{path}:{i}: incomplete/corrupt row; inspect before resuming') from e
    return rows


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_data(a, base, two, traj):
    prompt_path = Path(a.prompt_jsonl)
    root = Path(a.data_root)
    ann_path = root / 'coco_qa_two_obj.json'
    prompts = base.load_standard_prompts(prompt_path)
    records, loader_audit = two.load_records('coco_two', root, None)
    rec_by_sid = {int(r.sid): r for r in records}
    if len(rec_by_sid) != len(records):
        raise RuntimeError('Duplicate dataset record sid')
    meta, mismatches, object_warnings = [], [], []
    for sid in sorted(set(prompts) & set(rec_by_sid)):
        p, r = prompts[sid], rec_by_sid[sid]
        gt = traj.normalize_relation(base, p['answer_raw'])
        ann_gt = traj.normalize_relation(base, r.relation)
        if gt not in REL or gt != ann_gt:
            mismatches.append(dict(sid=sid, prompt_gt=gt, annotation_gt=ann_gt, caption=r.caption))
            continue
        ps, pr = str(p['subject']), str(p['reference'])
        canon = two.canonical_phrase
        if (canon(ps), canon(pr)) != (canon(r.subject), canon(r.reference)):
            object_warnings.append(dict(sid=sid, prompt_subject=ps, prompt_reference=pr,
                                        annotation_subject=r.subject, annotation_reference=r.reference))
        meta.append(dict(sid=sid, image_id=str(r.image_id), gt=gt, subject=ps, reference=pr,
                         image_path=str(r.image_path)))
    missing = sorted(set(prompts)-set(rec_by_sid))
    extra = sorted(set(rec_by_sid)-set(prompts))
    ann = json.loads(ann_path.read_text(encoding='utf-8'))
    audit = dict(prompt_rows=len(prompts), annotation_rows=len(ann), valid_records=len(records),
                 joined_rows=len(meta), unique_images=len({m['image_id'] for m in meta}),
                 relation_counts=dict(Counter(m['gt'] for m in meta)),
                 missing_prompt_ids=missing, records_without_prompt=extra,
                 label_mismatches=mismatches, object_name_warnings=object_warnings,
                 loader_audit=loader_audit, prompt_sha256=sha256(prompt_path), annotation_sha256=sha256(ann_path),
                 data_root=str(root.resolve()), prompt_jsonl=str(prompt_path.resolve()))
    return meta, rec_by_sid, audit


def build_conditions(layouts):
    """Mapping is relation -> symbol. Rows are relations in displayed order.
    standard: fixed letter order, varying both relation position and binding.
    label_only: fixed relation order, varying symbol assignment.
    order_only: fixed relation->symbol binding, varying row order.
    """
    out = []
    for layout in layouts:
        for i, perm in enumerate(PERMS):
            mapping = dict(zip(REL, perm))
            if layout == 'standard':
                rows = tuple(next(r for r in REL if mapping[r] == a) for a in LETTERS)
            elif layout == 'label_only':
                rows = REL
            else:
                # perm is only a permutation index; fix semantic binding.
                rows = tuple(REL[LETTERS.index(a)] for a in perm)
                mapping = dict(zip(REL, LETTERS))
            out.append(dict(condition_id=f'{layout}_{i:02d}', layout=layout,
                            permutation_id=i, mapping=mapping, row_order=list(rows)))
    return out


def render_prompt(rm, m, c):
    mp = c['mapping']
    standard = rm.build_randmap_prompt(m['subject'], m['reference'], mp)
    if c['layout'] == 'standard':
        return standard
    lines = standard.splitlines()
    # Preserve the exact original prompt header and footer, change only mapping rows.
    expected = [f'{a} = {next(r for r in REL if mp[r] == a)}' for a in LETTERS]
    if lines[2:-1] != expected or lines[-1] != 'Answer:':
        raise RuntimeError('Existing build_randmap_prompt format changed; inspect before running')
    return '\n'.join(lines[:2] + [f'{mp[r]} = {r}' for r in c['row_order']] + lines[-1:])


def strict_letter(text):
    match = re.fullmatch(r'\s*([ABCD])\s*[.)]?\s*', text, flags=re.I)
    return match.group(1).upper() if match else None


def answer_ids(tokenizer):
    out = {}
    for a in LETTERS:
        ids = tokenizer.encode(a, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f'Bare letter {a} is not one token: {ids}')
        out[a] = int(ids[0])
    if len(set(out.values())) != 4:
        raise RuntimeError(f'Non-distinct letter IDs: {out}')
    return out


def margin(scores, gt):
    return float(scores[gt] - max(scores[r] for r in REL if r != gt))


def logit_record(raw_logits, ids, mapping, gt):
    # Same bare-letter convention as lm_head_decision_dirs_and_basis in repository.
    opt = {a: float(raw_logits[ids[a]]) for a in LETTERS}
    sem = {r: opt[mapping[r]] for r in REL}
    if not all(math.isfinite(v) for v in sem.values()):
        raise RuntimeError('Nonfinite answer logits')
    center = float(np.mean(list(sem.values())))
    pred = max(REL, key=lambda r: sem[r])
    return dict(option_logits=opt, semantic_logits=sem,
                centered_semantic_logits={r: sem[r]-center for r in REL},
                restricted_pred_relation=pred, restricted_correct=(pred==gt),
                semantic_margin=margin(sem, gt))


def pair_consistency(predictions):
    # All unordered pairs. Invalid predictions never count as agreement.
    n = len(predictions)
    if n < 2:
        return None
    ct = Counter(x for x in predictions if x is not None)
    return sum(v*(v-1) for v in ct.values()) / (n*(n-1))


def summarize(rows, meta, conditions):
    by = defaultdict(list)
    for row in rows:
        by[(row['sid'], row['layout'])].append(row)
    layouts = list(dict.fromkeys(c['layout'] for c in conditions))
    per, summary = [], []
    for layout in layouts:
        expected = sum(c['layout']==layout for c in conditions)
        layout_rows = [r for r in rows if r['layout']==layout]
        for m in meta:
            rs = by[(m['sid'], layout)]
            valid = [r for r in rs if r['pred_relation'] is not None]
            n = len(rs); k = sum(r['correct'] for r in rs)
            complete = n==expected
            group = ('incomplete' if not complete else 'unparsed' if len(valid)!=n else
                     'stable_correct' if k==n else 'stable_wrong' if k==0 else 'format_sensitive')
            # Separately retain correctness-switch flag even if other permutations unparsed.
            pair = dict(sid=m['sid'], image_id=m['image_id'], gt=m['gt'], layout=layout,
                        n_done=n, n_expected=expected, n_valid=len(valid), n_correct=k,
                        complete=complete, group=group,
                        accuracy=k/n if n else None,
                        has_correct_wrong_switch=any(r['correct'] for r in valid) and any(not r['correct'] for r in valid),
                        distinct_semantic_predictions=len({r['pred_relation'] for r in valid}),
                        semantic_pair_consistency=pair_consistency([r['pred_relation'] for r in rs]),
                        valid_only_pair_consistency=pair_consistency([r['pred_relation'] for r in valid]),
                        symbol_pair_consistency=pair_consistency([r['pred_letter'] for r in rs]),
                        margin_mean=float(np.mean([r['semantic_margin'] for r in rs])) if n else None,
                        margin_std=float(np.std([r['semantic_margin'] for r in rs])) if n else None,
                        margin_min=min((r['semantic_margin'] for r in rs),default=None),
                        margin_max=max((r['semantic_margin'] for r in rs),default=None))
            per.append(pair)
        lp = [r for r in per if r['layout']==layout and r['complete']]
        groups = Counter(r['group'] for r in lp)
        n = len(layout_rows)
        stat = dict(layout=layout, n_samples_requested=len(meta), n_complete_samples=len(lp),
                    n_runs=n, n_expected_runs=expected*len(meta), groups=dict(groups),
                    accuracy=sum(r['correct'] for r in layout_rows)/n if n else None,
                    strict_letter_accuracy=sum(r['strict_correct'] for r in layout_rows)/n if n else None,
                    strict_letter_rate=sum(r['strict_letter'] is not None for r in layout_rows)/n if n else None,
                    parse_mode_counts=dict(Counter(r['parse_mode'] for r in layout_rows)),
                    restricted_accuracy=sum(r['restricted_correct'] for r in layout_rows)/n if n else None,
                    all_correct_accuracy=groups['stable_correct']/len(lp) if lp else None,
                    format_sensitive_fraction=groups['format_sensitive']/len(lp) if lp else None,
                    observed_correct_wrong_switch_fraction=sum(r['has_correct_wrong_switch'] for r in lp)/len(lp) if lp else None,
                    semantic_pair_consistency=float(np.mean([r['semantic_pair_consistency'] for r in lp])) if lp else None,
                    symbol_pair_consistency=float(np.mean([r['symbol_pair_consistency'] for r in lp])) if lp else None)
        summary.append(stat)
    # Per-permutation accuracy, conditional symbol & position diagnostics.
    diag = []
    for c in conditions:
        rs=[r for r in rows if r['condition_id']==c['condition_id']]
        n=len(rs)
        diag.append(dict(condition_id=c['condition_id'], layout=c['layout'], permutation_id=c['permutation_id'],
                         mapping=json.dumps(c['mapping']), row_order='|'.join(c['row_order']), n=n,
                         accuracy=sum(r['correct'] for r in rs)/n if n else None,
                         restricted_accuracy=sum(r['restricted_correct'] for r in rs)/n if n else None))
    return per, summary, diag


def main():
    a=parse_args()
    # Repository-native imports; loaded only when invoking the executable.
    import torch
    import transformers
    from transformers import AutoProcessor
    from tqdm import tqdm
    import analyze_coco_centroid_generation_step1_v4 as base
    import eval_coco_multilayer_relation_trajectory_repair_v1 as traj
    import eval_qwen_coco_randmap_late_spatial_deconfound_quick as rm
    two=base.import_two_object_module()
    if tuple(rm.REL)!=REL or tuple(rm.LETTERS)!=LETTERS:
        raise RuntimeError('Repository relation/letter convention differs from E1')
    out=Path(a.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    known=('config.json','data_audit.json','selected_samples.csv','conditions.json','runs.jsonl','errors.jsonl',
           'runs.csv','sample_summary.csv','permutation_summary.csv','summary.json','token_audit.json')
    if a.overwrite:
        for name in known:
            (out/name).unlink(missing_ok=True)
    elif not a.resume and any((out/name).exists() for name in known):
        # Audit-only may be followed by actual run in a separate directory.
        raise RuntimeError('Existing E1 outputs: use a new output-dir, --resume, or --overwrite')
    meta, rec_by_sid, audit=audit_data(a,base,two,traj)
    json_write(out/'data_audit.json',audit)
    print(json.dumps({k:audit[k] for k in ('prompt_rows','annotation_rows','valid_records','joined_rows','unique_images','relation_counts')},indent=2),flush=True)
    print(f"Object name warnings={len(audit['object_name_warnings'])}; see data_audit.json",flush=True)
    if audit['label_mismatches']:
        raise RuntimeError('GT mismatch between prompt and annotation: see data_audit.json')
    if not a.allow_incomplete_data and (audit['missing_prompt_ids'] or audit['records_without_prompt'] or audit['prompt_rows']!=audit['annotation_rows']):
        raise RuntimeError('Incomplete data join: see data_audit.json; do not silently drop rows')
    if not meta:
        raise RuntimeError('No usable samples')
    if a.audit_only:
        print('Data audit passed. Model weights not loaded.',flush=True)
        return
    meta=traj.stratified_cap(meta,a.max_samples,a.seed)
    conditions=build_conditions(a.layouts)
    specs=base.merged_model_specs(two); spec=specs[a.model]
    cfg=dict(model=a.model,repo_id=spec.repo_id,device=a.device,attn_impl=a.attn_impl,
             max_samples=a.max_samples,seed=a.seed,max_new_tokens=a.max_new_tokens,layouts=a.layouts,
             selected_sids=[m['sid'] for m in meta],prompt_sha256=audit['prompt_sha256'],
             annotation_sha256=audit['annotation_sha256'],data_root=audit['data_root'],
             transformers_version=transformers.__version__,torch_version=str(torch.__version__))
    if a.resume:
        if not (out/'config.json').exists() or json.loads((out/'config.json').read_text())!=cfg:
            raise RuntimeError('Resume configuration mismatch; use a new output directory')
    else:
        json_write(out/'config.json',cfg)
        traj.write_csv(out/'selected_samples.csv',meta)
        json_write(out/'conditions.json',conditions)
    runs_path=out/'runs.jsonl'; errors_path=out/'errors.jsonl'
    rows=read_rows(runs_path)
    done={(int(r['sid']),r['condition_id']) for r in rows}
    allowed={(m['sid'],c['condition_id']) for m in meta for c in conditions}
    if len(done)!=len(rows) or not done<=allowed:
        raise RuntimeError('Duplicate/unexpected saved rows')
    cls=getattr(transformers,spec.model_class)
    # torch_dtype works with Transformers 4.49; newer releases accept it as alias.
    kw=dict(torch_dtype=base.resolve_dtype(spec.dtype_name),low_cpu_mem_usage=True,
            trust_remote_code=spec.trust_remote_code,device_map={'':a.device})
    if a.attn_impl!='none': kw['attn_implementation']=a.attn_impl
    print(f'Loading {spec.repo_id}; {len(meta)} samples x {len(conditions)} conditions',flush=True)
    torch.manual_seed(a.seed); random.seed(a.seed)
    model=cls.from_pretrained(spec.repo_id,**kw).eval()
    processor=AutoProcessor.from_pretrained(spec.repo_id,trust_remote_code=spec.trust_remote_code)
    base.configure_processor(model,processor)
    device=torch.device(a.device)
    _, decoder_path=base.resolve_decoder_layers(model)
    ids=answer_ids(processor.tokenizer)
    json_write(out/'token_audit.json',dict(bare_letter_ids=ids,
                space_prefixed_ids={a:processor.tokenizer.encode(' '+a,add_special_tokens=False) for a in LETTERS},
                decoder_path=decoder_path,logit_definition='raw first generation step, bare letter IDs'))
    print(f'Decoder={decoder_path} | token IDs={ids}',flush=True)
    progress=tqdm(total=len(allowed),initial=len(done),desc='Paired mappings')
    try:
        for m in meta:
            pending=[c for c in conditions if (m['sid'],c['condition_id']) not in done]
            if not pending: continue
            image=None
            try:
                image=rm.make_real_image(rec_by_sid[m['sid']])
                for c in pending:
                    batch=output=None
                    try:
                        prompt=render_prompt(rm,m,c); mp=c['mapping']
                        batch=rm.make_batch(processor,device,image,prompt)
                        with torch.inference_mode():
                            # Same greedy/cache settings as base.generate_text; capture RAW logits in same run.
                            output=model.generate(**batch,max_new_tokens=a.max_new_tokens,do_sample=False,
                                                  use_cache=True,return_dict_in_generate=True,output_logits=True)
                        raw=getattr(output,'logits',None)
                        if raw is None or len(raw)==0:
                            raise RuntimeError('generate did not return raw logits; check Transformers version')
                        input_len=int(batch['input_ids'].shape[1])
                        pred_text=base.decode_new_tokens(processor,output.sequences,input_len)
                        pred_letter,mode=rm.parse_answer_letter(pred_text,mp)
                        inv={v:k for k,v in mp.items()}
                        pred_relation=inv.get(pred_letter)
                        strict=strict_letter(pred_text)
                        metrics=logit_record(raw[0][0].detach().float().cpu().numpy(),ids,mp,m['gt'])
                        row=dict(**m,**c,prompt=prompt,correct_letter=mp[m['gt']],
                                 correct_row_position=c['row_order'].index(m['gt'])+1,
                                 pred_text=pred_text,pred_letter=pred_letter,pred_relation=pred_relation,
                                 parse_mode=mode,strict_letter=strict,strict_correct=(strict==mp[m['gt']]),
                                 correct=(pred_relation==m['gt']),
                                 first_generated_token_id=int(output.sequences[0,input_len].item()),
                                 input_tokens=input_len,**metrics)
                        append_row(runs_path,row); rows.append(row); done.add((m['sid'],c['condition_id']))
                    except Exception as exc:
                        append_row(errors_path,dict(sid=m['sid'],condition_id=c['condition_id'],error=str(exc),traceback=traceback.format_exc()))
                        # Fail fast for a shared backend/schema problem; resume after correcting it.
                        raise
                    finally:
                        del batch,output
                        progress.update(1)
            finally:
                if image is not None:
                    with contextlib.suppress(Exception): image.close()
    finally:
        progress.close()
        per,summary,diag=summarize(rows,meta,conditions)
        csv_rows=[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows]
        traj.write_csv(out/'runs.csv',csv_rows)
        traj.write_csv(out/'sample_summary.csv',per)
        traj.write_csv(out/'permutation_summary.csv',diag)
        json_write(out/'summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
