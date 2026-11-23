#!/usr/bin/env python3
"""GitSkills V3: fully resumable metadata enrichment and staged repository classification.

Processes ALL repositories; deliberately abstains when no defensible category exists.
No human-label accuracy claims without independently adjudicated ground truth.
"""
from __future__ import annotations
import argparse
import sys

from v3_github import fetch, join, stats as github_stats
from v3_infer import seed, resolve, status, export
from v3_required_llm import run_required_llm


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=p.add_subparsers(dest='command',required=True)
    gh=sub.add_parser('github-fetch',help='Incrementally enrich public repositories; cache all results to SQLite')
    gh.add_argument('--input',required=True);gh.add_argument('--cache',required=True)
    gh.add_argument('--max-repos',type=int,default=250)
    gh.add_argument('--priority',choices=['missing','random','input'],default='missing')
    gh.add_argument('--seed',type=int,default=42);gh.add_argument('--workers',type=int,default=3)
    gh.add_argument('--pause-seconds',type=float,default=0.1)
    gh.add_argument('--max-rate-wait',type=int,default=90)
    gh.add_argument('--retry-failed',action='store_true')
    gh.add_argument('--include-complete',action='store_true')
    gh.add_argument('--skip-readme',action='store_true')
    gh.add_argument('--skip-root',action='store_true')
    gh.add_argument('--progress-every',type=int,default=100)
    gh.set_defaults(handler=fetch)
    j=sub.add_parser('github-join',help='Losslessly combine local metadata with cached public GitHub evidence')
    j.add_argument('--input',required=True);j.add_argument('--cache',required=True);j.add_argument('--output',required=True)
    j.set_defaults(handler=join)
    s=sub.add_parser('github-status',help='Inspect cached GitHub repository coverage')
    s.add_argument('--cache',required=True);s.set_defaults(handler=github_stats)
    seed_p=sub.add_parser('seed',help='Run batched rules/validated-ML stage and persist all predictions')
    seed_p.add_argument('--input',required=True);seed_p.add_argument('--store',required=True)
    seed_p.add_argument('--model',help='v2-trained classifier_v2.joblib; requires independent human labels')
    seed_p.add_argument('--batch-size',type=int,default=512)
    seed_p.add_argument('--checkpoint-every',type=int,default=200)
    seed_p.add_argument('--progress-every',type=int,default=5000)
    seed_p.add_argument('--limit',type=int)
    seed_p.set_defaults(handler=seed)
    llm=sub.add_parser('llm',help='Spend a bounded LOCAL Ollama budget on unresolved repositories; resumable')
    llm.add_argument('--input',required=True);llm.add_argument('--store',required=True)
    llm.add_argument('--model',default='gpt-oss:20b')
    llm.add_argument('--max-calls',type=int,default=500)
    llm.add_argument('--timeout',type=int,default=180)
    llm.add_argument('--checkpoint-every',type=int,default=1)
    llm.add_argument('--progress-every',type=int,default=25)
    llm.add_argument('--retry-failed',action='store_true')
    llm.add_argument('--skip-preflight',action='store_true',help='Only for tests; do not recommend for full runs')
    llm.add_argument('--allow-name-only',action='store_true',help='EXPENSIVE: speculative name-only predictions (always review)')
    llm.add_argument('--review-auto',action='store_true',help='Review even validated automatic predictions')
    llm.set_defaults(handler=resolve)
    mandatory=sub.add_parser('run-with-llm',help='MANDATORY real Ollama: preflight, seed, and run inference; fails if no successful responses')
    mandatory.add_argument('--input',required=True,help='Deduplicated repository CSV; can be enriched')
    mandatory.add_argument('--store',required=True,help='Unique SQLite checkpoint store (never your old v2 store)')
    mandatory.add_argument('--ollama-model',default='gpt-oss:20b',help='Installed Ollama model name')
    mandatory.add_argument('--trained-model',help='Optional human-trained v2 joblib; otherwise seed unvalidated rules')
    mandatory.add_argument('--scope',choices=['all','unresolved'],default='all',
                           help='all = send every repo including name-only to the LLM (may answer unknown); unresolved = only cases not already auto-labeled and with evidence')
    mandatory.add_argument('--max-calls',type=int,default=100,
                           help='Maximum real requests THIS invocation; repeat with larger budget to finish whole dataset')
    mandatory.add_argument('--batch-size',type=int,default=512)
    mandatory.add_argument('--timeout',type=int,default=180)
    mandatory.add_argument('--checkpoint-every',type=int,default=1)
    mandatory.add_argument('--progress-every',type=int,default=10000)
    mandatory.add_argument('--llm-progress-every',type=int,default=10)
    mandatory.add_argument('--retry-failed',action='store_true')
    mandatory.set_defaults(handler=run_required_llm)
    st=sub.add_parser('status',help='Classification coverage, statuses, method breakdown, LLM attempts')
    st.add_argument('--store',required=True);st.set_defaults(handler=status)
    ex=sub.add_parser('export',help='Export versioned and flagged prediction CSV')
    ex.add_argument('--store',required=True);ex.add_argument('--output',required=True);ex.set_defaults(handler=export)
    args=p.parse_args(argv)
    if getattr(args,'progress_every',1)<1:p.error('--progress-every must be positive')
    if getattr(args,'limit',None) is not None and args.limit<=0:p.error('--limit must be positive')
    try:
        args.handler(args)
    except (ValueError,OSError,RuntimeError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
