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
