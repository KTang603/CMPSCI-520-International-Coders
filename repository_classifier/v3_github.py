"""Research-grade, resumable and rate-limit-aware GitHub metadata enrichment.

Only caches facts actually returned by GitHub. No token is ever written to disk.
Output CSV is atomically replaced; the SQLite cache survives interruption.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from classify import normalize_name
from v2_common import check_input, csv_columns, identity, load_csv, text_field, write_csv, print_json

USER_AGENT = 'GitSkills-repository-classifier-research-v3'


def open_cache(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA busy_timeout=30000')
    con.execute('''CREATE TABLE IF NOT EXISTS github_evidence (
        repo TEXT PRIMARY KEY COLLATE NOCASE,
        status TEXT NOT NULL,
        payload TEXT NOT NULL,
        fetched_at TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 1
    )''')
    con.commit()
    return con


class GitHubRateLimited(RuntimeError):
    def __init__(self, message, wait_seconds=0):
        super().__init__(message)
        self.wait_seconds = wait_seconds


def api_get(path, token, *, timeout=25, retries=3, max_rate_wait=90):
    url = 'https://api.github.com' + path
    headers = {'Accept': 'application/vnd.github+json', 'User-Agent': USER_AGENT,
               'X-GitHub-Api-Version': '2022-11-28'}
    if token: headers['Authorization'] = f'Bearer {token}'
    for attempt in range(retries):
        try:
            with urlopen(Request(url, headers=headers), timeout=timeout) as rsp:
                return json.load(rsp)
        except HTTPError as exc:
            if exc.code in (404, 410, 451):
                return None
            # Distinguish rate limits from ordinary 403 permissions failures.
            remaining = exc.headers.get('X-RateLimit-Remaining', '')
            retry_after = exc.headers.get('Retry-After', '')
            is_limit = exc.code == 429 or (exc.code == 403 and (remaining == '0' or bool(retry_after)))
            if is_limit:
                try:
                    wait = max(float(retry_after or 0),
                               float(exc.headers.get('X-RateLimit-Reset', '0')) - time.time() + 2)
                except ValueError:
                    wait = 90
                if wait > max_rate_wait:
                    raise GitHubRateLimited('GitHub API quota reached; run again after reset', wait)
                if attempt == retries-1:
                    raise GitHubRateLimited('GitHub API quota reached; restart to resume', wait)
                time.sleep(max(1, wait))
                continue
            if exc.code in (500,502,503,504) and attempt < retries-1:
                time.sleep(min(2**attempt, 8))
                continue
            raise RuntimeError(f'GitHub HTTP {exc.code} at {path}') from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt == retries-1:
                raise RuntimeError(f'GitHub connectivity/JSON error: {type(exc).__name__}') from exc
            time.sleep(min(2**attempt, 8))
    raise RuntimeError('GitHub request exhausted retries')


def fetch_one(repo, token, *, fetch_readme=True, fetch_root=True, max_rate_wait=90):
    """Return facts, independently indicating unavailable README/root; no invented values."""
    base = '/repos/' + quote(repo, safe='/')
    info = api_get(base, token, max_rate_wait=max_rate_wait)
    if info is None:
        return {'status': 'not_found', 'description': '', 'topics': '', 'readme': '', 'root_files': ''}
    data = {'status':'ok', 'description': info.get('description') or '',
            'language':info.get('language') or '',
            'topics':' | '.join(str(x) for x in (info.get('topics') or [])[:50]),
            'readme':'', 'root_files':'', 'readme_status':'not_requested',
            'root_status':'not_requested', 'archived':bool(info.get('archived', False)),
            'is_fork':bool(info.get('fork', False))}
    if fetch_readme:
        try:
            content = api_get(base+'/readme', token, max_rate_wait=max_rate_wait)
            if content is None:
                data['readme_status'] = 'not_found'
            elif content.get('encoding') == 'base64' and content.get('content'):
                data['readme'] = base64.b64decode(content['content']).decode('utf-8', 'replace')[:12000]
                data['readme_status'] = 'ok'
            else: data['readme_status'] = 'unsupported_encoding'
        except GitHubRateLimited:
            raise
        except (Exception,) as exc:
            data['readme_status'] = 'failed:'+type(exc).__name__
    if fetch_root:
        try:
            contents = api_get(base+'/contents', token, max_rate_wait=max_rate_wait)
            if isinstance(contents, list):
                data['root_files'] = ' | '.join(str(c.get('name','')) for c in contents[:100] if isinstance(c,dict))
                data['root_status'] = 'ok'
            elif contents is None: data['root_status'] = 'not_found'
            else: data['root_status'] = 'unexpected_response'
        except GitHubRateLimited:
            raise
        except (Exception,) as exc:
            data['root_status'] = 'failed:'+type(exc).__name__
    return data


def _priority(rows, mode, seed):
    rng = random.Random(seed)
    if mode == 'random':
        rng.shuffle(rows)
        return rows
    if mode == 'input':
        return rows
    # Favor missing descriptions and missing enriched fields; stable tie-breaks.
    rows.sort(key=lambda r: (-int(not text_field(r,'description')),
                             -sum(not text_field(r,k) for k in ('topics','readme','root_files')),
                             hashlib.sha256((identity(r).lower()+str(seed)).encode()).digest()))
    return rows


def fetch(args):
    check_input(args.input)
    if args.max_repos <= 0: raise ValueError('--max-repos must be positive')
    if not 1 <= args.workers <= 12: raise ValueError('--workers must be 1..12')
    if args.pause_seconds < 0: raise ValueError('--pause-seconds must be >= 0')
    con = open_cache(args.cache)
    token = os.environ.get('GITHUB_TOKEN', '')
    cached = {r[0].lower():r[1] for r in con.execute('SELECT repo,status FROM github_evidence')}
    rows = []
    seen = set()
    for row in load_csv(args.input):
        repo = identity(row).strip()
        try: normalized = normalize_name(repo)
        except ValueError: continue
        key = normalized.lower()
        if key in seen: continue
        seen.add(key)
        if not args.retry_failed and key in cached: continue
        if args.retry_failed and cached.get(key) in ('ok','not_found'): continue
        if not args.include_complete and text_field(row,'topics') and text_field(row,'readme') and text_field(row,'root_files'):
            continue
        rows.append(row)
    selected = _priority(rows, args.priority, args.seed)[:args.max_repos]
    names = [normalize_name(identity(row)) for row in selected]
    print(f'Enriching {len(names):,} new repositories (cached {len(cached):,}); '
          f'GitHub API quota and network required', file=sys.stderr, flush=True)
    completed=0; failures={}; stopped=False
    def task(repo):
        try:
            evidence=fetch_one(repo,token,fetch_readme=not args.skip_readme,
                               fetch_root=not args.skip_root,max_rate_wait=args.max_rate_wait)
            return repo,evidence,None
        except GitHubRateLimited as exc:
            return repo,None,exc
        except Exception as exc:
            return repo,{'status':'request_failed','error':str(exc)[:180]},None

    # Keep bounded in-flight requests and only write SQLite on main thread.
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            cursor=iter(names)
            inflight={}
            def queue():
                try:
                    name=next(cursor)
                    inflight[pool.submit(task,name)] = name
                    return True
                except StopIteration: return False
            for _ in range(min(args.workers,len(names))):queue()
            while inflight:
                future = next(as_completed(inflight))
                repo=inflight.pop(future)
                try: _,data,limiter=future.result()
                except Exception as exc: data={'status':'request_failed','error':str(exc)[:180]}; limiter=None
                if limiter:
                    print(f'RATE LIMIT: {limiter}. Cached {completed} new repositories. Resume later.',file=sys.stderr)
                    stopped=True
                    # Flush in-flight requests before leaving; none lost.
                else:
                    old=con.execute('SELECT attempts FROM github_evidence WHERE repo=?',(repo,)).fetchone()
                    con.execute('''INSERT OR REPLACE INTO github_evidence(repo,status,payload,fetched_at,attempts)
                         VALUES(?,?,?,?,?)''', (repo,data['status'],json.dumps(data,ensure_ascii=False),
                         datetime.now(timezone.utc).isoformat(),(old[0]+1 if old else 1)))
                    con.commit()
                    completed+=1
                    failures[data['status']]=failures.get(data['status'],0)+1
                    if completed%args.progress_every==0:
                        print(f'Cached {completed:,}/{len(names):,} repos: {failures}',file=sys.stderr,flush=True)
                if not stopped:
                    if args.pause_seconds:time.sleep(args.pause_seconds)
                    queue()
            if stopped:print('No additional requests scheduled after API limit.',file=sys.stderr)
        print_json({'requested_in_this_run':len(names),'newly_cached':completed,
                    'status_counts':failures,'cache':args.cache,'rate_limit_stopped':stopped,
                    'note':'Repeated invocation uses cache; incomplete or unavailable repos are not guessed.'})
    finally:con.close()


def join(args):
    check_input(args.input)
    if Path(args.output).resolve() == Path(args.input).resolve():
        raise ValueError('Input/output must differ')
    con=open_cache(args.cache)
    fields=csv_columns(args.input)
    extras=['topics','readme','root_files','github_status','github_fetched_at','archived']
    fields += [x for x in extras if x not in fields]
    stats={}
    def records():
        for row in load_csv(args.input):
            repo=identity(row)
            rec=con.execute('SELECT payload,status,fetched_at FROM github_evidence WHERE repo=?',(repo,)).fetchone()
            if rec:
                data=json.loads(rec[0]);row['github_status']=rec[1];row['github_fetched_at']=rec[2]
                for k in ('description','language','topics','readme','root_files','archived'):
                    if not text_field(row,k) and data.get(k) is not None:
                        row[k]=str(data[k]) if k=='archived' else data[k]
                stats[rec[1]]=stats.get(rec[1],0)+1
            else:
                row['github_status']='not_requested'
                stats['not_requested']=stats.get('not_requested',0)+1
            yield row
    try:
        write_csv(args.output,fields,records())
        print_json({'output':args.output,'github_status':stats})
    finally:con.close()


def stats(args):
    con=open_cache(args.cache)
    try:
        rows=con.execute('SELECT status,COUNT(*) FROM github_evidence GROUP BY status').fetchall()
        print_json({'cached_total':sum(c for _,c in rows),'by_status':dict(rows),'cache':args.cache})
    finally:con.close()
