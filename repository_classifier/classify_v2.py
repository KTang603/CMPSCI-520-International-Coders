#!/usr/bin/env python3
"""GitSkills repository classifier v2: audit → enrich → annotate → train → run → evaluate.

Python 3.9+ (stdlib except supervised ML commands); Ollama is optional and local.
"""
from __future__ import annotations
import argparse
import csv
import sys
from v2_data import audit, inspect_db, enrich_local, enrich_github, sample, annotations, deduplicate
from v2_train import train
from v2_runtime import run,export,status,evaluate,active_sample,compare


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('audit',help='Profile missing data, duplicates, and baseline prediction coverage')
    a.add_argument('--input',required=True);a.add_argument('--output');a.set_defaults(handler=audit)
    dd=sub.add_parser('dedupe',help='Merge case-insensitive duplicate repo names, retaining richer metadata')
    dd.add_argument('--input',required=True);dd.add_argument('--output',required=True);dd.add_argument('--report');dd.set_defaults(handler=deduplicate)
    d=sub.add_parser('inspect-db',help='Inspect GitSkills SQLite table names and column schema')
    d.add_argument('--db',required=True);d.add_argument('--output');d.add_argument('--counts',action='store_true');d.set_defaults(handler=inspect_db)
    e=sub.add_parser('enrich-local',help='Attach actual SKILL paths/occurrences from local GitSkills SQLite')
    e.add_argument('--input',required=True);e.add_argument('--db',required=True);e.add_argument('--output',required=True)
    e.add_argument('--rebuild-cache',action='store_true')
    e.add_argument('--include-content',action='store_true',help='Extract actual text only if artifacts has a content column; rebuild cache when changed')
    e.set_defaults(handler=enrich_local)
    g=sub.add_parser('enrich-github',help='Bounded, cached GitHub topics/README/root-file enrichment')
    g.add_argument('--input',required=True);g.add_argument('--output',required=True)
    g.add_argument('--cache-dir',required=True);g.add_argument('--max-repos',type=int,default=100)
    g.add_argument('--pause-seconds',type=float,default=0.2);g.add_argument('--include-complete',action='store_true')
    g.add_argument('--retry-failed',action='store_true',help='Re-query previously cached request failures (bounded by --max-repos)')
    g.set_defaults(handler=enrich_github)
    s=sub.add_parser('sample',help='Uniform random, deduplicated, blind human-annotation sheet')
    s.add_argument('--input',required=True);s.add_argument('--output',required=True)
    s.add_argument('--size',type=int,default=1000);s.add_argument('--seed',type=int,default=42);s.set_defaults(handler=sample)
    al=sub.add_parser('annotations',help='Check human label counts, agreement and ambiguous cases')
    al.add_argument('--input',required=True);al.add_argument('--output');al.set_defaults(handler=annotations)
    ac=sub.add_parser('active-sample',help='Targeted blind human review for uncertain model cases')
    ac.add_argument('--input',required=True);ac.add_argument('--store',required=True);ac.add_argument('--output',required=True)
    ac.add_argument('--size',type=int,default=300);ac.add_argument('--seed',type=int,default=42);ac.set_defaults(handler=active_sample)
    t=sub.add_parser('train',help='Group-aware 70/15/15 benchmark: calibrated logistic regression versus SVM')
    t.add_argument('--input',required=True);t.add_argument('--output-dir',required=True)
    t.add_argument('--label-column',default='adjudicated_label');t.add_argument('--seed',type=int,default=42)
    t.add_argument('--min-precision',type=float,default=0.9);t.set_defaults(handler=train)
    r=sub.add_parser('run',help='Resumable v2 cascade; predictions are versioned and checkpointed to SQLite')
    r.add_argument('--input',required=True);r.add_argument('--output-store',required=True)
    r.add_argument('--model',help='Output from train: classifier_v2.joblib')
    r.add_argument('--baseline-only',action='store_true',help='Unvalidated baseline; no saved ML model required')
    r.add_argument('--retry-failed',action='store_true',help='Retry only previously failed rows while preserving successful predictions')
    r.add_argument('--allow-unvalidated-rules',action='store_true',help='Keep rule predictions as review-required suggestions only')
    r.add_argument('--ollama-model',help='Optional local LLM, e.g. gpt-oss:20b')
    r.add_argument('--max-llm-calls',type=int,default=0,help='Explicit cap for expensive local inference')
    r.add_argument('--checkpoint-every',type=int,default=10)
    r.add_argument('--batch-size',type=int,default=256,help='Vectorized supervised ML inference batch size')
    r.add_argument('--progress-every',type=int,default=1000)
    r.add_argument('--limit',type=int);r.set_defaults(handler=run)
    x=sub.add_parser('export',help='Export completed SQLite predictions as CSV')
    x.add_argument('--store',required=True);x.add_argument('--output',required=True);x.set_defaults(handler=export)
    st=sub.add_parser('status',help='See counts and methods in a live checkpoint store')
    st.add_argument('--store',required=True);st.set_defaults(handler=status)
    v=sub.add_parser('evaluate',help='Evaluate against adjudicated human labels, optionally test split only')
    v.add_argument('--store',required=True);v.add_argument('--ground-truth',required=True)
    v.add_argument('--label-column',default='adjudicated_label')
    v.add_argument('--split-assignments',help='Train output: split_assignments.csv')
    v.add_argument('--subset',default='test',choices=['train','validation','test'])
    v.add_argument('--output',required=True);v.set_defaults(handler=evaluate)
    c=sub.add_parser('compare',help='Paired human-labeled comparison of existing v1 CSV and v2 predictions')
    c.add_argument('--baseline',required=True);c.add_argument('--store',required=True)
    c.add_argument('--ground-truth',required=True);c.add_argument('--label-column',default='adjudicated_label')
    c.add_argument('--split-assignments',help='Restrict paired comparison to untouched test split')
    c.add_argument('--subset',default='test',choices=['train','validation','test'])
    c.add_argument('--output',required=True);c.set_defaults(handler=compare)
    args=p.parse_args(argv)
    if getattr(args,'progress_every',1)<1:p.error('--progress-every must be positive')
    if getattr(args,'limit',None) is not None and args.limit<=0:p.error('--limit must be positive')
    try:args.handler(args)
    except (ValueError,OSError,RuntimeError,csv.Error) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
