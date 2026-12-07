"""Dataset audits and evidence enrichment; never fabricate missing README text."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import heapq
import json
import os
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import quote
from urllib.error import HTTPError, URLError
from classify import normalize_name
from v2_common import (check_input, csv_columns, load_csv, normalize_id, identity,
                       metadata_level, text_field, write_csv, write_json, print_json, source_signature)

RELEVANT = ['repo_full_name','description','language','topics','readme','readme_text',
            'root_files','files','skill_paths','skill_count','metadata_fetched']


def audit(args):
    check_input(args.input)
    observed, missing, levels, duplicates, labels = Counter(), Counter(), Counter(), [], Counter()
    ids = set(); count = 0
    for row in load_csv(args.input):
        count += 1
        rid = normalize_id(row)
        if not rid: missing['repo_full_name'] += 1
        elif rid in ids:
            if len(duplicates) < 30: duplicates.append(identity(row))
            missing['duplicate_repository_rows'] += 1
        else: ids.add(rid)
        for field in RELEVANT[1:]:
            if not text_field(row, field): missing[field] += 1
            else: observed[field] += 1
        levels[metadata_level(row)] += 1
        label = row.get('predicted_category','').strip()
        if label: labels[label] += 1
    report = {'input': source_signature(args.input), 'rows': count, 'unique_nonempty_repositories': len(ids),
              'duplicate_rows': missing['duplicate_repository_rows'], 'duplicate_examples': duplicates,
              'missing_fields': dict(missing), 'populated_fields': dict(observed),
              'metadata_levels': dict(levels), 'baseline_predictions': dict(labels),
              'warning': 'Baseline predictions are not verified accuracy; unknown is an abstention.'}
    if args.output: write_json(args.output, report)
    print_json(report)


def inspect_db(args):
    uri = Path(args.db).resolve().as_uri() + '?mode=ro'
    con = sqlite3.connect(uri, uri=True)
    try:
        tables = [row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        result = {'tables': {}}
        for name in tables:
            if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name): continue
            result['tables'][name] = [r[1] for r in con.execute(f'PRAGMA table_info({name})')]
        if args.counts:
            result['row_counts'] = {name: con.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0] for name in result['tables']}
        if args.output: write_json(args.output, result)
        print_json(result)
    finally: con.close()


def _flush_group(con, name, paths, filenames, count, readme="", skill_excerpt=""):
    if not name:return
    useful_paths = [p for p in paths if p]
    con.execute('''INSERT INTO skill_evidence(repo_full_name, skill_count, skill_paths, files,readme,skill_excerpt)
                   VALUES(?,?,?,?,?,?)
                   ON CONFLICT(repo_full_name) DO UPDATE SET
                      skill_count=skill_evidence.skill_count + excluded.skill_count,
                      skill_paths=substr(skill_evidence.skill_paths || ' | ' || excluded.skill_paths,1,4000),
                      files=substr(skill_evidence.files || ' | ' || excluded.files,1,2000),
                      readme=CASE WHEN length(skill_evidence.readme)>0 THEN skill_evidence.readme ELSE excluded.readme END,
                      skill_excerpt=CASE WHEN length(skill_evidence.skill_excerpt)>0 THEN skill_evidence.skill_excerpt ELSE excluded.skill_excerpt END
                ''', (name, count, ' | '.join(useful_paths[:20]), ' | '.join(filenames[:40]),readme,skill_excerpt))


def enrich_local(args):
    """Extract only evidence actually held by GitSkills SQLite artifacts: SKILL paths, not invented READMEs."""
    check_input(args.input)
    db = Path(args.db)
    if not db.is_file(): raise FileNotFoundError(str(db))
    if Path(args.output).resolve() == Path(args.input).resolve():
        raise ValueError('Refusing to overwrite input file')
    con = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)
    con.execute('PRAGMA query_only=ON')
    try:
        columns = {row[1] for row in con.execute('PRAGMA table_info(artifacts)')}
        required = {'repo_full_name','path','filename'}
        content_candidates = ['content', 'file_content', 'raw_content', 'text_content', 'body']
        content_col = next((x for x in content_candidates if x in columns), None) if args.include_content else None
        if args.include_content and not content_col:
            print('No recognized text-content column in artifacts; only paths are available locally.', file=sys.stderr)
        if not required.issubset(columns):
            raise ValueError(f'Expected artifacts {sorted(required)}, found {sorted(columns)}; run inspect-db')
        # A local SQLite scratch DB stores grouped evidence without holding 3.8M records in RAM.
        dest = Path(args.output); dest.parent.mkdir(parents=True, exist_ok=True)
        cache = dest.with_suffix('.evidence.sqlite')
        db_stat = db.stat()
        cache_info = json.dumps({'db':str(db.resolve()),'size':db_stat.st_size,
                                  'mtime_ns':db_stat.st_mtime_ns,'content_column':content_col},sort_keys=True)
        if cache.exists() and not args.rebuild_cache:
            st = sqlite3.connect(str(cache))
            matched = st.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='skill_evidence'").fetchone()
            info = st.execute("SELECT value FROM cache_meta WHERE name='source'").fetchone() if matched else None
            complete = st.execute("SELECT value FROM cache_meta WHERE name='completed'").fetchone() if matched else None
            if not matched or not info or info[0] != cache_info or not complete or complete[0] != '1':
                st.close()
                raise ValueError('Evidence cache is incomplete or from a different database/schema; rerun with --rebuild-cache')
        else:
            if cache.exists(): cache.unlink()
            st = sqlite3.connect(str(cache))
            st.execute('PRAGMA journal_mode=WAL')
            st.execute('CREATE TABLE cache_meta (name TEXT PRIMARY KEY,value TEXT NOT NULL)')
            st.execute('INSERT INTO cache_meta VALUES (?,?)', ('source',cache_info))
            st.execute('INSERT INTO cache_meta VALUES (?,?)', ('completed','0'))
            st.execute('''CREATE TABLE skill_evidence(repo_full_name TEXT PRIMARY KEY COLLATE NOCASE,
                          skill_count INTEGER,skill_paths TEXT,files TEXT,readme TEXT,skill_excerpt TEXT)''')
            current, n, paths, filenames, repos, items = None, 0, [], [], 0, 0
            readme_sample, skill_excerpt = '', ''
            select = "repo_full_name,path,filename" + (f",substr({content_col},1,2500)" if content_col else ",' '")
            query = (f"SELECT {select} FROM artifacts WHERE repo_full_name IS NOT NULL "
                     "AND trim(repo_full_name) <> '' ORDER BY repo_full_name")
            # ORDER BY may use temporary disk storage on large input DB.
            for repo, path, filename, contents in con.execute(query):
                if repo != current and current is not None:
                    _flush_group(st, current, paths, filenames, n, readme_sample,skill_excerpt)
                    repos += 1
                    if repos % 1000 == 0: st.commit()
                    n, paths, filenames = 0, [], []
                    readme_sample,skill_excerpt='', '' 
                current = repo
                n += int(str(filename or '').lower() == 'skill.md' or str(path or '').lower().endswith('/skill.md')); items += 1
                if path and len(paths) < 20 and str(path) not in paths: paths.append(str(path)[:160])
                if filename and len(filenames) < 40 and str(filename) not in filenames: filenames.append(str(filename)[:100])
                text=contents.decode('utf-8','replace') if isinstance(contents,bytes) else str(contents or '')
                lower=str(filename or '').lower()
                if text and lower.startswith('readme') and not readme_sample: readme_sample=text[:2400]
                if text and lower=='skill.md' and not skill_excerpt: skill_excerpt=text[:1000]
            _flush_group(st, current, paths, filenames, n, readme_sample,skill_excerpt)
            st.execute("UPDATE cache_meta SET value='1' WHERE name='completed'")
            st.commit()
            print(f'Grouped {items:,} artifact occurrences; {repos + bool(current):,} repositories', file=sys.stderr)
        cols = csv_columns(args.input)
        additions = ['skill_count', 'skill_paths', 'files', 'readme', 'skill_excerpt']
        fields = list(cols) + [x for x in additions if x not in cols]
        def rows():
            for row in load_csv(args.input):
                rec = st.execute('SELECT skill_count, skill_paths,files,readme,skill_excerpt FROM skill_evidence WHERE repo_full_name=?', (identity(row),)).fetchone()
                if rec:
                    for k, v in zip(additions, rec):
                        if not text_field(row,k):row[k] = str(v) if v is not None else ''
                yield row
        write_csv(dest, fields, rows())
        st.close()
        print_json({'output':str(dest), 'evidence_cache':str(cache),
                    'content_column':content_col, 'limitation':'Only genuine text-column content can provide README/skill excerpts; paths alone cannot reconstruct README.'})
    finally: con.close()


def sample(args):
    """Population random annotation sample, without showing prior model predictions to reviewers."""
    check_input(args.input)
    if args.size < 1: raise ValueError('--size must be positive')
    rng = random.Random(args.seed)
    sampled, n, ids = [], 0, set()
    for row in load_csv(args.input):
        repo = normalize_id(row)
        if not repo or repo in ids: continue
        # Dedup streaming for stable sample frame.
        ids.add(repo); n += 1
        row = {k: row.get(k, '') for k in ['repo_full_name','description','topics','readme','readme_text','language','files','root_files','skill_paths']}
        row['metadata_level'] = metadata_level(row)
        if len(sampled) < args.size: sampled.append(row)
        else:
            k = rng.randrange(n)
            if k < args.size: sampled[k] = row
    fields = ['repo_full_name','github_url','description','topics','readme','readme_text','language','files','root_files','skill_paths',
              'metadata_level','reviewer_1_label','reviewer_2_label','adjudicated_label','reviewer_notes','evidence_sufficient','ambiguity_flag']
    def exported():
        for row in sorted(sampled, key=lambda r: r['repo_full_name'].lower()):
            yield {**row,'github_url':'https://github.com/'+identity(row), **{k:'' for k in fields if k.startswith('reviewer_') or k in {'adjudicated_label','evidence_sufficient','ambiguity_flag'}}}
    write_csv(args.output, fields, exported())
    print_json({'population':n,'sampled':len(sampled),'sampling':'uniform without replacement, deduplicated repo IDs',
                'seed':args.seed,'output':args.output,
                'instruction':'Have independent reviewers label from evidence; adjudicated_label is the gold standard, leave unknown if insufficient.'})


def annotations(args):
    """Validate annotation quality and inter-annotator agreement before training."""
    valid = set(__import__('classify').TAXONOMY)
    labeled, disagreements, cross, inconsistent = [], [], 0, []
    for row in load_csv(args.input):
        gold = (row.get('adjudicated_label') or '').strip()
        a = (row.get('reviewer_1_label') or '').strip()
        b = (row.get('reviewer_2_label') or '').strip()
        for lab in [gold,a,b]:
            if lab and lab not in valid: raise ValueError(f'Invalid annotation {lab} for {identity(row)}')
        if a and b:
            cross += 1
            if a != b: disagreements.append(identity(row))
        if gold and a and b and gold not in {a,b}: inconsistent.append(identity(row))
        if gold: labeled.append(gold)
    report = {'adjudicated':len(labeled),'label_counts':dict(Counter(labeled)),
              'double_annotated':cross,'agreement_rate':(cross-len(disagreements))/cross if cross else None,
              'disagreements':len(disagreements),'first_disagreement_examples':disagreements[:25],
              'gold_outside_both_annotators':inconsistent[:25],
              'warning':'Pairwise raw agreement is not chance-corrected; do not treat model predictions as gold labels.'}
    if args.output:write_json(args.output,report)
    print_json(report)


def _api_get(url, token, retries=4):
    headers={'Accept':'application/vnd.github+json','User-Agent':'GitSkills-research-v2',
             'X-GitHub-Api-Version':'2022-11-28'}
    if token:headers['Authorization']='Bearer '+token
    for attempt in range(retries):
        try:
            with urlopen(Request(url,headers=headers),timeout=25) as resp:
                return json.load(resp)
        except HTTPError as err:
            if err.code == 404:return None
            if err.code not in (403,429,500,502,503,504): raise
            if err.code in (403,429) and err.headers.get('X-RateLimit-Remaining') == '0':
                until = float(err.headers.get('X-RateLimit-Reset','0'))
                delay = max(1, min(until-time.time()+2, 900))
            else:
                delay = min(2 ** attempt * 2, 60)
            if attempt == retries-1:raise RuntimeError(f'GitHub API exhausted retries: HTTP {err.code}')
            time.sleep(delay)
        except (URLError,TimeoutError) as err:
            if attempt == retries-1:raise RuntimeError(f'GitHub API unavailable: {err}')
            time.sleep(2 ** attempt)
    return None


def enrich_github(args):
    """Explicit, capped, cached public GitHub enrichment; prioritize evidence-poor repos."""
    check_input(args.input)
    if args.max_repos < 1: raise ValueError('--max-repos must be positive; do not enrich 282K without planning quota')
    if args.pause_seconds < 0:raise ValueError('--pause-seconds must be >=0')
    output = Path(args.output)
    if output.resolve() == Path(args.input).resolve():raise ValueError('Input and output must differ')
    cache = Path(args.cache_dir);cache.mkdir(parents=True,exist_ok=True)
    token=os.environ.get('GITHUB_TOKEN')
    fields = csv_columns(args.input)
    for f in ['topics','readme','root_files','github_enrichment_status']:
        if f not in fields:fields.append(f)
    # First pass: select new requests before writing, favoring missing descriptions.
    # Already cached responses will be reused and will not consume the request budget.
    candidates=[]
    for row in load_csv(args.input):
        if not args.include_complete and text_field(row,'readme') and text_field(row,'topics'):
            continue
        try: repo=normalize_name(identity(row))
        except ValueError:continue
        target=cache/(hashlib.sha256(repo.lower().encode()).hexdigest()+'.json')
        if target.exists():
            if not args.retry_failed:continue
            try:
                prior=json.loads(target.read_text(encoding='utf-8'))
                if prior.get('status') not in {'request_failed','not_found'}:continue
            except (ValueError,OSError):pass
        score = (2 if not text_field(row,'description') else 1,
                 1 if not text_field(row,'topics') else 0,
                 1 if not text_field(row,'readme') else 0)
        candidates.append((score, repo.lower()))
    candidates.sort(key=lambda x:(-x[0][0],-x[0][1],-x[0][2],x[1]))
    selected={name for _,name in candidates[:args.max_repos]}
    fetched=0; failures=Counter()
    def transformed():
        nonlocal fetched
        for row in load_csv(args.input):
            try:repo=normalize_name(identity(row))
            except ValueError:
                row['github_enrichment_status']='invalid_repository';yield row;continue
            target=cache/(hashlib.sha256(repo.lower().encode()).hexdigest()+'.json')
            data=None
            if target.is_file() and repo.lower() not in selected:
                data=json.loads(target.read_text(encoding='utf-8'))
            elif repo.lower() in selected:
                api='https://api.github.com/repos/'+quote(repo,safe='/')
                try:
                    info=_api_get(api,token)
                    if info is None:
                        data={'status':'not_found'}
                    else:
                        topics=info.get('topics') or []
                        try:readme_info=_api_get(api+'/readme',token)
                        except Exception:readme_info=None
                        readme=''
                        if readme_info and readme_info.get('encoding')=='base64':
                            readme=base64.b64decode(readme_info.get('content','')).decode('utf-8','replace')[:8000]
                        try:contents=_api_get(api+'/contents',token)
                        except Exception:contents=None
                        files=[r.get('name','') for r in contents if isinstance(r,dict)][:100] if isinstance(contents,list) else []
                        data={'status':'ok','topics':topics,'readme':readme,'root_files':files,'description':info.get('description') or ''}
                except Exception as err:
                    data={'status':'request_failed','error':str(err)[:180]}
                tmp=target.with_suffix('.tmp')
                tmp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
                os.replace(tmp,target)
                fetched+=1
                if args.pause_seconds:time.sleep(args.pause_seconds)
            if data is None:
                row['github_enrichment_status']='not_requested'
                yield row;continue
            status=data.get('status','failed');row['github_enrichment_status']=status
            if status=='ok':
                for key in ['readme','topics','root_files','description']:
                    if not text_field(row,key):
                        val=data.get(key,'')
                        row[key]=' | '.join(map(str,val)) if isinstance(val,list) else val
            else:failures[status]+=1
            yield row
    write_csv(output,fields,transformed())
    print_json({'output':str(output),'new_repository_requests':fetched,'failure_rows':dict(failures),
                'total_cached_responses':len(list(cache.glob('*.json'))),
                'priority':'repositories missing descriptions before those with descriptions',
                'warning':'GitHub requests are explicit, bounded, and cached. Cache errors remain visible.'})

def deduplicate(args):
    """Case-insensitive identity merge, keeping richest complementary metadata and a conflict audit."""
    columns=check_input(args.input)
    if Path(args.input).resolve()==Path(args.output).resolve():raise ValueError('Input and output must differ')
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    cache=output.with_suffix('.dedup_temp.sqlite')
    if cache.exists():cache.unlink()
    conn=sqlite3.connect(str(cache))
    conn.execute('CREATE TABLE entries (repo TEXT PRIMARY KEY COLLATE NOCASE, data TEXT NOT NULL)')
    duplicates=0;conflicts=Counter();conflict_examples=[]
    try:
        for index,row in enumerate(load_csv(args.input),1):
            repo=identity(row).strip()
            if not repo:raise ValueError(f'Missing repository name on line {index+1}')
            found=conn.execute('SELECT data FROM entries WHERE repo=?',(repo,)).fetchone()
            if found:
                duplicates+=1
                previous=json.loads(found[0])
                for col in columns:
                    a=(previous.get(col) or '').strip();b=(row.get(col) or '').strip()
                    if a and b and a!=b and col not in ('repo_full_name','full_name','name','repository'):
                        conflicts[col]+=1
                        if len(conflict_examples)<20:conflict_examples.append({'repository':repo,'field':col,'previous':a[:80],'other':b[:80]})
                    if not a and b:previous[col]=b
                    elif a and b and len(b)>len(a):previous[col]=b
                conn.execute('UPDATE entries SET data=? WHERE repo=?',(json.dumps(previous,ensure_ascii=False),repo))
            else:
                conn.execute('INSERT INTO entries (repo,data) VALUES (?,?)',(repo,json.dumps(row,ensure_ascii=False)))
            if index%10000==0:conn.commit()
        conn.commit()
        def records():
            for (raw,) in conn.execute('SELECT data FROM entries ORDER BY lower(repo)'):
                yield json.loads(raw)
        write_csv(output,columns,records())
        result={'input_rows':index,'unique_repositories':index-duplicates,'duplicates_merged':duplicates,
                'metadata_conflicts':dict(conflicts),'conflict_examples':conflict_examples,
                'output':str(output),'policy':'case-insensitive name; fill missing fields; keep longer nonempty value on conflicts'}
        if args.report:write_json(args.report,result)
        print_json(result)
    finally:
        conn.close()
        cache.unlink(missing_ok=True)
