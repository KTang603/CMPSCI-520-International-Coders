"""Explicit mandatory Ollama execution for the GitSkills v3 staged classifier.

This is the safe entry point for a user who requires actual LLM inference rather
than a silent rules-only baseline. No automated classifications are treated as
verified human labels.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

from v3_infer import check_ollama, resolve, seed


def _summary(store):
    con = sqlite3.connect(str(store), timeout=30)
    try:
        all_rows = con.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
        complete = con.execute("SELECT COUNT(*) FROM llm_attempts WHERE status='completed'").fetchone()[0]
        failed = con.execute("SELECT COUNT(*) FROM llm_attempts WHERE status='failed'").fetchone()[0]
        all_attempted = con.execute('SELECT COUNT(*) FROM llm_attempts').fetchone()[0]
        models = [r[0] for r in con.execute('SELECT DISTINCT method FROM llm_attempts')]
        return {'prediction_records': all_rows, 'ollama_completed': complete,
                'ollama_failed': failed, 'ollama_attempted': all_attempted,
                'ollama_models': models}
    finally:
        con.close()


def run_required_llm(args):
    """Preflight => seed all => actually call Ollama => assert completed requests.

    The first call uses a capped budget (default 100). For a full long run,
    rerun with a larger --max-calls using the same input+store; prior LLM
    responses are never repeated.
    """
    if args.max_calls < 1:
        raise ValueError('Must allow at least one real Ollama request; --max-calls must be positive.')
    if args.checkpoint_every < 1 or args.batch_size < 1:
        raise ValueError('--checkpoint-every and --batch-size must be positive.')

    # Fail before creating a rules-only store if the requested model is missing.
    print(f'[REQUIRED LLM 1/3] Checking local Ollama model {args.ollama_model!r} ...',
          file=sys.stderr, flush=True)
    check_ollama(args.ollama_model)
    print('[REQUIRED LLM] Ollama model found. This command WILL run real inference, not just rules.',
          file=sys.stderr, flush=True)

    print('[REQUIRED LLM 2/3] Saving initial records (rules / optional trained ML) ...',
          file=sys.stderr, flush=True)
    seed(SimpleNamespace(input=args.input, store=args.store, model=args.trained_model,
                         batch_size=args.batch_size, checkpoint_every=max(200,args.checkpoint_every),
                         progress_every=args.progress_every, limit=None))

    before = _summary(args.store)
    print(f'[REQUIRED LLM 3/3] Making up to {args.max_calls:,} REAL Ollama calls ' 
          f'(scope={args.scope}; previously completed={before["ollama_completed"]:,}) ...',
          file=sys.stderr, flush=True)
    resolve(SimpleNamespace(input=args.input,store=args.store,model=args.ollama_model,
                            max_calls=args.max_calls,timeout=args.timeout,
                            checkpoint_every=args.checkpoint_every,
                            progress_every=args.llm_progress_every,
                            retry_failed=args.retry_failed,skip_preflight=False,
                            allow_name_only=(args.scope=='all'),
                            review_auto=(args.scope=='all')))
    after = _summary(args.store)
    delta_completed = after['ollama_completed']-before['ollama_completed']
    delta_attempted = after['ollama_attempted']-before['ollama_attempted']
    report = dict(after, scope=args.scope, ollama_model=args.ollama_model,
                  newly_completed_this_command=delta_completed,
                  newly_attempted_this_command=delta_attempted,
                  all_repositories_llm_processed=(after['ollama_attempted']==after['prediction_records'] and
                                                  after['prediction_records']>0))
    print(json.dumps({'required_llm_verification':report},indent=2))
    if after['ollama_completed'] == 0:
        raise RuntimeError('ZERO successful Ollama responses recorded! Inference did NOT succeed. '
                           'Check model/service and errors, then rerun with --retry-failed. '
                           'No accuracy or LLM completion claims are justified.')
    if delta_completed==0:
        print('[REQUIRED LLM] No new successful inference this invocation. '
              'Existing successful calls are preserved. Check whether all rows were already attempted '
              'or use --retry-failed for failures.', file=sys.stderr)
    else:
        print(f'[REQUIRED LLM] VERIFIED: {delta_completed:,} new successful real Ollama '
              f'responses; {after["ollama_completed"]:,} total. '
              'These are unverified CATEGORY SUGGESTIONS, not accuracy measurements.',
              file=sys.stderr,flush=True)
    return report
