"""Research-safe, checkpointed seed + Ollama-resolution stages for 282K repositories.

No pseudo-labels are ever used as ground truth. Labels from rules without
held-out validation and all LLM labels are flagged needs_review.
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

from classify import TAXONOMY, rule_classify
from v2_common import (VERSION, check_input, features, identity, load_csv,
                       make_store, source_signature, print_json, write_csv,
                       metadata_level, normalize_id, PREDICTION_FIELDS)
from v2_runtime import predict_row, ollama_propose, _load_model

V3_VERSION='3.0.0'


def _open_run_store(store, source, model=None):
    info={'input':source_signature(source), 'model':source_signature(model) if model else None,
          'version':V3_VERSION, 'taxonomy':sorted(TAXONOMY)}
    con=make_store(store,run_info=info)
    con.execute('''CREATE TABLE IF NOT EXISTS llm_attempts (
        repo TEXT PRIMARY KEY COLLATE NOCASE,
        status TEXT NOT NULL,
        method TEXT NOT NULL,
        error TEXT NOT NULL DEFAULT '',
        attempted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )''')
    con.commit()
    return con


def _open_checked_store(store, source):
    if not Path(store).exists():
        raise ValueError('Missing classification store. Run seed first.')
    con=sqlite3.connect(store,timeout=30)
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA busy_timeout=30000')
    raw=con.execute("SELECT value FROM meta WHERE name='run_info'").fetchone()
    if not raw:
        con.close();raise ValueError('No v3 run metadata. Run seed first.')
    info=json.loads(raw[0]);expected=source_signature(source)
    if info.get('input')!=expected or info.get('version')!=V3_VERSION:
        con.close();raise ValueError('Input changed since seed; use original input or new store')
    return con


def seed(args):
    """Runs unvalidated rules and optional validated ML; fully resumable."""
    check_input(args.input)
    if args.batch_size<1 or args.checkpoint_every<1: raise ValueError('batch/checkpoint must be positive')
    saved=_load_model(args.model) if args.model else None
    con=_open_run_store(args.store,args.input,args.model)
    inserted=0;skipped=0;counts=Counter();seen=set();pending_commit=0
    try:
        iterator=enumerate(load_csv(args.input),1)
        for chunk in iter(lambda:list(itertools.islice(iterator,args.batch_size)),[]):
            pending=[]
            for idx,row in chunk:
                if args.limit and idx>args.limit:break
                name=identity(row).strip()
                if not name:raise ValueError(f'Empty repo ID at row {idx}')
                key=name.lower()
                if key in seen:raise ValueError(f'Duplicate {name}; run dedupe before seed')
                seen.add(key)
                if con.execute('SELECT 1 FROM predictions WHERE repo_full_name=?',(name,)).fetchone():
                    skipped+=1
                    continue
                pending.append((name,row))
            probabilities={}
            if saved and pending:
                # Vectorized across a batch; rule-approved categories are allowed to skip ML.
                approve=set(saved.get('approved_rule_categories',[]))
                targets=[(n,r) for n,r in pending if rule_classify(r)['predicted_category'] not in approve]
                if targets:
                    result=saved['model'].predict_proba([features(r) for n,r in targets])
                    probabilities={n:p for (n,r),p in zip(targets,result)}
            for name,row in pending:
                # ML gets priority over unverified rules; do not skip ML for rule suggestions.
                p,_=predict_row(row,saved,allow_unvalidated_rules=False,
                                 ml_proba=probabilities.get(name))
                if p['primary_category']=='unknown' and p['rule_category']!='unknown':
                    p['primary_category']=p['rule_category']
                    p['method']='rules_unvalidated'
                    p['processing_status']='needs_review'
                    p['review_required']='true'
                p['classifier_version']=V3_VERSION
                con.execute('INSERT INTO predictions(repo_full_name,payload) VALUES (?,?)',
                            (name,json.dumps(p,ensure_ascii=False,sort_keys=True)))
                inserted+=1;pending_commit+=1
                counts[p['processing_status']]+=1
                if pending_commit>=args.checkpoint_every:
                    con.commit();pending_commit=0
                if inserted%args.progress_every==0:
                    print(f'Seeded {inserted:,} new, {skipped:,} existing',file=sys.stderr,flush=True)
            if args.limit and chunk[-1][0]>=args.limit:break
        con.commit()
        total=con.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
        print_json({'seeded_new':inserted,'skipped_existing':skipped,
                    'total_saved':total,'new_statuses':dict(counts),'store':args.store,
                    'warning':'Rules without validation are suggestions, NOT verified categories.'})
    finally:con.close()


def check_ollama(model):
    """Fail fast instead of recording thousands of avoidable inference errors."""
    try:
        with urlopen('http://127.0.0.1:11434/api/tags',timeout=8) as rsp:
            payload=json.load(rsp)
    except (OSError,URLError,ValueError) as exc:
        raise RuntimeError('Ollama not reachable at localhost:11434. Start it and check `ollama list`.') from exc
    names={x.get('name','') for x in payload.get('models',[])}
    if model not in names:
        raise RuntimeError(f'Model {model!r} not installed. Run `ollama pull {model}` or select a name from `ollama list`.')


def resolve(args):
    """Use Ollama only for unresolved rows; records attempts and resumes by repo ID."""
    check_input(args.input)
    if args.max_calls<1 or args.checkpoint_every<1: raise ValueError('--max-calls and --checkpoint-every must be positive')
    if not args.model:raise ValueError('--model required, e.g. gpt-oss:20b')
    if not getattr(args,'skip_preflight',False):check_ollama(args.model)
    con=_open_checked_store(args.store,args.input)
    calls=0;failed=0;unknown=0;classified=0;seen=set();skipped=Counter();recent=0
    try:
        prior_models = {r[0] for r in con.execute('SELECT DISTINCT method FROM llm_attempts')}
        if prior_models and prior_models != {args.model}:
            raise ValueError('Checkpoint contains LLM calls with model(s) '
                             f'{sorted(prior_models)}; requested {args.model!r}. '
                             'Use the same Ollama model or a new --store to avoid mixed experiments.')
        for idx,row in enumerate(load_csv(args.input),1):
            name=identity(row).strip()
            if not name:raise ValueError(f'Missing repository ID at row {idx}')
            key=name.lower()
            if key in seen:raise ValueError(f'Duplicate {name}; run dedupe first')
            seen.add(key)
            entry=con.execute('SELECT payload FROM predictions WHERE repo_full_name=?',(name,)).fetchone()
            if not entry:
                raise ValueError(f'Missing seeded prediction for {name}; rerun seed to finish before LLM')
            p=json.loads(entry[0])
            if p.get('processing_status')=='automatically_classified' and not args.review_auto:
                skipped['validated']+=1;continue
            old=con.execute('SELECT status FROM llm_attempts WHERE repo=?',(name,)).fetchone()
            if old and not (args.retry_failed and old[0]=='failed'):
                skipped['already_attempted']+=1;continue
            if not args.allow_name_only and metadata_level(row)=='name_only' and not any(row.get(k) for k in ('skill_excerpt','skill_paths','evidence_text')):
                skipped['no_evidence']+=1
                continue
            if calls>=args.max_calls:break
            calls+=1
            try:
                answer=ollama_propose(row,args.model,timeout=args.timeout)
                label=answer['category']
                p.update(primary_category=label,
                         llm_category=label,llm_confidence_reported=answer.get('confidence',''),
                         method='llm_unvalidated',reason=answer.get('reason',''),
                         evidence=answer.get('evidence',''),review_required='true')
                if label!='unknown':
                    p['processing_status']='needs_review';classified+=1
                else:
                    # An explicit LLM abstention must not silently promote a weak rule suggestion.
                    p['processing_status']='insufficient_evidence'
                    unknown+=1
                p['classifier_version']=V3_VERSION
                outcome='completed';error=''
            except Exception as exc:
                failed+=1;outcome='failed';error=str(exc)[:280]
                # Preserve the previous prediction, rather than silently replacing it on API error.
            con.execute('INSERT OR REPLACE INTO llm_attempts(repo,status,method,error) VALUES (?,?,?,?)',
                        (name,outcome,args.model,error))
            if outcome=='completed':
                con.execute('UPDATE predictions SET payload=? WHERE repo_full_name=?',
                            (json.dumps(p,ensure_ascii=False,sort_keys=True),name))
            recent+=1
            if recent>=args.checkpoint_every:
                con.commit();recent=0
            if calls%args.progress_every==0:
                print(f'Ollama attempted {calls:,}/{args.max_calls:,}; new labeled suggestions {classified:,}; '
                      f'errors {failed:,}',file=sys.stderr,flush=True)
        con.commit()
        print_json({'this_run_llm_attempts':calls,'llm_category_suggestions':classified,
                    'llm_unknown_responses':unknown,'llm_failures':failed,
                    'skipped':dict(skipped),'store':args.store,
                    'note':'Re-run the SAME command to continue. Budget is per invocation; no completed LLM response is repeated.'})
    finally:con.close()


def status(args):
    if not Path(args.store).exists():raise FileNotFoundError(args.store)
    con=sqlite3.connect(args.store)
    try:
        counts=Counter();methods=Counter();labels=Counter();attempts=Counter()
        for (payload,) in con.execute('SELECT payload FROM predictions'):
            p=json.loads(payload)
            counts[p.get('processing_status','unknown')]+=1
            methods[p.get('method','unknown')]+=1
            labels[p.get('primary_category','unknown')]+=1
        try:attempts.update(dict(con.execute('SELECT status,COUNT(*) FROM llm_attempts GROUP BY status')))
        except sqlite3.OperationalError:pass
        print_json({'stored_predictions':sum(counts.values()),'statuses':dict(counts),
                    'methods':dict(methods),'categories':dict(labels),
                    'llm_attempts_by_status':dict(attempts),
                    'warning':'Assigned categories are not necessarily validated accuracy.'})
    finally:con.close()


def export(args):
    if Path(args.output).resolve()==Path(args.store).resolve():raise ValueError('Output and store must differ')
    con=sqlite3.connect(args.store)
    try:
        fields=list(PREDICTION_FIELDS)+['metadata_level']
        def records():
            for (payload,) in con.execute('SELECT payload FROM predictions ORDER BY lower(repo_full_name)'):
                yield json.loads(payload)
        write_csv(args.output, fields, records())
        print_json({'exported':con.execute('SELECT COUNT(*) FROM predictions').fetchone()[0],
                    'output':args.output})
    finally:con.close()
