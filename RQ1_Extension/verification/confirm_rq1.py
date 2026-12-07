#!/usr/bin/env python3
import argparse,csv,gzip,json,math,sqlite3,subprocess,sys,tempfile,re
from pathlib import Path
from collections import defaultdict
from contextlib import closing
HERE=Path(__file__).resolve().parent
ART='repo_full_name,file_sha,path,filename,location_class,dedup_primary'
REP='full_name,description,language,stars,forks,is_fork,license,metadata_fetched'
KEEP={'summary.json','reuse_by_content.csv','top_reused.csv','reuse_distribution.csv','reuse_ccdf.csv','concentration.csv','repository_reuse.csv','category_summary.csv','cross_category_shared_contents.csv','reuse_distribution.png','lorenz_curve.png'}
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f: yield from csv.DictReader(f)
def ancillary(c):
    for t in ('artifact_siblings','mining_runs'): c.execute(f'CREATE TABLE {t}(unused INTEGER)')
def validate(c,names):
    names=set(names); r=dict(c.execute('SELECT full_name,COUNT(*) FROM repos GROUP BY full_name')); a={x[0] for x in c.execute('SELECT DISTINCT repo_full_name FROM artifacts')}
    if set(r)!=names or a!=names or any(v!=1 for v in r.values()): raise ValueError(f'Unmatched or duplicate repositories: metadata missing={sorted(names-set(r))[:10]}, artifacts missing={sorted(names-a)[:10]}')
    if c.execute("SELECT COUNT(*) FROM artifacts WHERE file_sha IS NULL OR trim(file_sha)='' ").fetchone()[0]: raise ValueError('Missing hashes')
def subset(src,dest,names):
    if not src.is_file(): raise FileNotFoundError(src)
    with closing(sqlite3.connect(dest,uri=True)) as c, c:
        c.execute('ATTACH DATABASE ? AS source',(src.resolve().as_uri()+'?mode=ro&immutable=1',))
        c.execute('CREATE TABLE selected(name TEXT PRIMARY KEY)'); c.executemany('INSERT INTO selected VALUES (?)',((n,) for n in names))
        for t,cols,key in [('artifacts',ART,'repo_full_name'),('repos',REP,'full_name')]:
            projection=','.join('s.'+x for x in cols.split(','))
            c.execute(f'CREATE TABLE {t} AS SELECT {projection} FROM source.{t} s JOIN selected x ON s.{key}=x.name COLLATE BINARY')
        ancillary(c); c.execute('DROP TABLE selected'); validate(c,names)
def from_export(placements,metadata,dest,names):
    # Rehydrate only actual hash/repository multiplicities; unknown fields remain NULL.
    names=set(names)
    with closing(sqlite3.connect(dest)) as c,c:
        c.execute('CREATE TABLE artifacts(repo_full_name TEXT,file_sha TEXT,path TEXT,filename TEXT,location_class TEXT,dedup_primary INTEGER)'); c.execute('CREATE TABLE repos(full_name TEXT,description TEXT,language TEXT,stars INTEGER,forks INTEGER,is_fork INTEGER,license TEXT,metadata_fetched INTEGER)'); ancillary(c)
        for r in rows(metadata):
            if r['repo_full_name'] in names: c.execute('INSERT INTO repos VALUES (?,?,?,?,?,?,?,?)',(r['repo_full_name'],*(r[k] or None for k in REP.split(',')[1:])))
        seen=set()
        with gzip.open(placements,'rt',encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['repo_full_name'] not in names: continue
                key=(r['repo_full_name'],r['file_sha']); n=int(r['files_in_repository'])
                if key in seen or n<1: raise ValueError(f'Invalid placement {key}')
                seen.add(key); c.executemany('INSERT INTO artifacts VALUES (?,?,NULL,NULL,NULL,NULL)',[key]*n)
        validate(c,names)
def main():
    p=argparse.ArgumentParser(description='Run unchanged original RQ1 on the annotated sample and categories.')
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--db',type=Path); g.add_argument('--placements',type=Path)
    p.add_argument('--metadata',type=Path); p.add_argument('--annotations',type=Path,default=HERE/'human_annotation_master.csv'); p.add_argument('--expected',type=Path,default=HERE/'expected_metrics.csv'); p.add_argument('--rq1-script',type=Path,default=HERE/'original_full_rq1.py'); p.add_argument('--output',type=Path,required=True); p.add_argument('--sample-only',action='store_true'); p.add_argument('--no-figures',action='store_true',help='Use stdlib-only Python for fast metric verification'); a=p.parse_args()
    if a.placements and not a.metadata: p.error('--metadata required for export mode')
    labels={}; seen=set(); groups=defaultdict(list)
    for r in rows(a.annotations):
        n,k=r['repo_full_name'].strip(),r['human_label'].strip()
        if not n or n.casefold() in seen or not re.fullmatch(r'[a-z0-9_]+',k) or k in {'unknown','unclassified','sample'}: raise ValueError(f'Invalid or duplicate annotation: {n}, {k}')
        seen.add(n.casefold()); labels[n]=k; groups[k].append(n)
    if len(labels)!=1100: raise ValueError(f'Expected 1100 repositories; found {len(labels)}')
    expected={r['scope']:r for r in rows(a.expected)}; scopes={'sample':list(labels)}
    if not a.sample_only: scopes.update(sorted(groups.items()))
    a.output.mkdir(parents=True,exist_ok=False); comparison=[]
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td); sample=tmp/'sample.sqlite'; print('Extracting sample...',flush=True)
        if a.db: subset(a.db,sample,labels)
        else: from_export(a.placements,a.metadata,sample,labels)
        for scope,names in scopes.items():
            db=sample if scope=='sample' else tmp/(scope+'.sqlite')
            if scope!='sample': subset(sample,db,names)
            out=a.output/scope; cmd=[sys.executable]+(['-S'] if a.no_figures else [])+[str(a.rq1_script.resolve()),'--db',str(db),'--output-dir',str(out)]
            if scope=='sample':
                lc=tmp/'labels.csv'
                with lc.open('w',newline='',encoding='utf-8') as f:
                    w=csv.writer(f); w.writerow(['repo_full_name','category']); w.writerows(labels.items())
                cmd+=['--labels',str(lc)]
            print(f'Original RQ1: {scope} ({len(names)} repositories)',flush=True)
            with (a.output/(scope+'.log')).open('w') as f: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
            report=json.loads((out/'summary.json').read_text()); metrics=dict(report['metrics'],repositories=report['input']['table_counts']['repos'])
            for k,v in metrics.items():
                raw=expected[scope][k]
                if raw=='' and k in {'gini_extra_placements','top_1pct_share_of_extra_placements'} and metrics['extra_placements']==0 and v==0:
                    comparison.append((scope,k,v,'undefined','convention'))
                else:
                    e=float(raw); comparison.append((scope,k,v,e,math.isclose(v,e,rel_tol=1e-10,abs_tol=1e-12)))
            for f in out.iterdir():
                if f.name not in KEEP: f.unlink()
            report['scope']='Sample-restricted RQ1; '+('raw SQLite' if a.db else 'grouped export reconstruction (not raw SQLite)'); report['input']['db_path']='temporary subset removed after execution'
            for k in ('artifact_siblings','mining_runs'): report['input']['table_counts'].pop(k,None)
            for k in ('dedup_primary_rows','dedup_representatives_match_unique_hashes'): report['input'].pop(k,None)
            report['limitations'].append('Ancillary table counts and path-level validation excluded; temporary schema contains empty ancillary tables.')
            (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
            if scope!='sample': db.unlink()
    with (a.output/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['scope','metric','original_rq1','extension','match']); w.writerows(comparison)
    n=sum(r[-1] is True for r in comparison); conventions=sum(r[-1]=='convention' for r in comparison); result={'source':'raw_sqlite' if a.db else 'grouped_export_only','scopes':len(scopes),'metrics_matched':n,'undefined_metric_conventions':conventions,'metrics_checked':len(comparison),'all_match':n+conventions==len(comparison)}
    (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
    if not result['all_match']: sys.exit(1)
if __name__=='__main__': main()
