#!/usr/bin/env python3
"""Exact-content RQ1 extension from the original grouped placement export."""
import argparse, csv, gzip, json, math, random, hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev, NormalDist


def read_csv(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def metrics(hist, files):
    n = sum(hist.values()); p = sum(k*v for k,v in hist.items()); e = p-n
    multi = n-hist.get(1,0)
    def gini(extra):
        total = e if extra else p
        if not total or not n: return None
        rank = weighted = 0
        for k,v in sorted(hist.items()):
            weighted += (k-int(extra))*v*(2*rank+v-n); rank += v
        return weighted/(n*total)
    take = math.ceil(n*.01); top = 0
    for k,v in sorted(hist.items(),reverse=True):
        q = min(take,v); top += q*(k-1); take -= q
        if take == 0: break
    return dict(file_occurrences=files,unique_hashes=n,placements=p,extra_placements=e,
                multi_repo_hashes=multi,maximum_repo_count=max(hist,default=0),
                fraction_reused_across_repositories=multi/n if n else None,
                duplicate_occurrences_beyond_first=files-n,duplicate_file_fraction=(files-n)/files if files else None,
                gini_extra_placements=gini(True),gini_repo_placements=gini(False),
                top_1pct_share_of_extra_placements=top/e if e else None,
                fraction_extra_placements=e/p if p else None)


CI_FIELDS = ['fraction_reused_across_repositories','fraction_extra_placements','duplicate_file_fraction','gini_extra_placements','top_1pct_share_of_extra_placements']

def jackknife_interval(point, values, n):
    # Approximate normal delete-one repository jackknife; conditional on this sample's scope.
    if point is None or n<2 or len(values)!=n or any(v is None for v in values):
        return None,None,None,'undefined'
    avg=mean(values); se=math.sqrt((n-1)/n*sum((x-avg)**2 for x in values))
    if se == 0: return None,None,0.0,'degenerate_no_interval'
    # Student-t for smaller groups where scipy available; normal fallback documented.
    try:
        from scipy.stats import t
        crit=float(t.ppf(.975,n-1)); method='delete_one_repo_jackknife_t'
    except ImportError:
        crit=NormalDist().inv_cdf(.975); method='delete_one_repo_jackknife_normal'
    return max(0,point-crit*se),min(1,point+crit*se),se,method


def analyze_group(name, names, repo_hashes, global_degrees):
    names=sorted(names); counts=Counter(); files=0
    for repo in names:
        counts.update(repo_hashes[repo].keys()); files += sum(repo_hashes[repo].values())
    hist=Counter(counts.values()); point=metrics(hist,files)
    global_per_repo=[sum(global_degrees[h]>1 for h in repo_hashes[r])/len(repo_hashes[r]) for r in names]
    point['mean_repo_global_shared_hash_fraction']=mean(global_per_repo)
    point['fraction_group_hashes_globally_shared']=sum(global_degrees[h]>1 for h in counts)/len(counts)
    point['fraction_group_hashes_shared_outside_group']=sum(global_degrees[h]>k for h,k in counts.items())/len(counts)
    point={'scope':name,'repositories':len(names),**point}
    loo={k:[] for k in CI_FIELDS+['mean_repo_global_shared_hash_fraction','fraction_group_hashes_globally_shared','fraction_group_hashes_shared_outside_group']}
    globally_shared=sum(global_degrees[h]>1 for h in counts)
    outside=sum(global_degrees[h]>k for h,k in counts.items())
    global_sum=sum(global_per_repo)
    for i,repo in enumerate(names):
        h2=hist.copy(); lost_shared=0; outside_delta=0
        for h in repo_hashes[repo]:
            k=counts[h]; h2[k]-=1
            if k>1:
                h2[k-1]+=1
                outside_delta+=int(global_degrees[h]==k)
            else:
                lost_shared+=int(global_degrees[h]>1)
                outside_delta-=int(global_degrees[h]>1)
        h2=+h2
        p2=metrics(h2, files-sum(repo_hashes[repo].values()))
        for k in CI_FIELDS: loo[k].append(p2[k])
        loo['mean_repo_global_shared_hash_fraction'].append((global_sum-global_per_repo[i])/(len(names)-1) if len(names)>1 else None)
        n=p2['unique_hashes']
        loo['fraction_group_hashes_globally_shared'].append((globally_shared-lost_shared)/n if n else None)
        loo['fraction_group_hashes_shared_outside_group'].append((outside+outside_delta)/n if n else None)
    intervals=[]
    for k,v in loo.items():
        lo,hi,se,method=jackknife_interval(point[k],v,len(names))
        intervals.append(dict(scope=name,repositories=len(names),metric=k,estimate=point[k],ci95_low=lo,ci95_high=hi,standard_error=se,method=method))
    dist=[dict(scope=name,distinct_repositories=k,unique_contents=v,fraction_contents=v/point['unique_hashes']) for k,v in sorted(hist.items())]
    per_content=[dict(scope=name,file_sha=h,distinct_repositories=k,full_dataset_distinct_repositories=global_degrees[h]) for h,k in sorted(counts.items())]
    return point,intervals,dist,per_content


def rarefaction(groups, repo_hashes, size, repeats, seed):
    rng=random.Random(seed); results=[]
    for name,names in sorted(groups.items()):
        if len(names)<size: continue
        values=[]
        for _ in range(repeats):
            c=Counter()
            for r in rng.sample(sorted(names),size): c.update(repo_hashes[r].keys())
            values.append(sum(v>1 for v in c.values())/len(c))
        values.sort()
        results.append(dict(scope=name,repositories=len(names),subsample_size=size,draws=repeats,mean_fraction_reused=mean(values),p025=values[int(.025*(repeats-1))],p975=values[math.ceil(.975*(repeats-1))]))
    return results


def plots(out, points, intervals, distributions, full_dist, rare):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    cats=sorted([p for p in points if p['scope'] not in ('sample','full_dataset','sample_excluding_insufficient_evidence') and not p['scope'].startswith('sensitivity:')],key=lambda p:p['fraction_reused_across_repositories'])
    fig,ax=plt.subplots(figsize=(10,7)); y=range(len(cats)); vals=[p['fraction_reused_across_repositories'] for p in cats]
    ax.barh(list(y),vals,color='#3578a8'); lookup={(i['scope'],i['metric']):i for i in intervals}
    for j,p in enumerate(cats):
        i=lookup[p['scope'],'fraction_reused_across_repositories']; lo=i['ci95_low'];hi=i['ci95_high'];v=vals[j]
        if lo is not None: ax.errorbar(v,j,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt='none',ecolor='black',capsize=3)
    ax.set_yticks(list(y),[p['scope'].replace('_',' ')+f" (n={p['repositories']})" for p in cats]);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Share of distinct hashes in ≥2 repositories within category');ax.set_title('Category-wise exact-content reuse (approximate 95% intervals)');fig.tight_layout();fig.savefig(out/'category_reuse.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));
    for label,dist in [('Full dataset',full_dist),('1,100-repository sample',[(r['distinct_repositories'],r['unique_contents']) for r in distributions if r['scope']=='sample'])]:
        n=sum(v for _,v in dist); ax.scatter([k for k,v in dist],[v/n for k,v in dist],s=12,label=label)
    ax.set(xscale='log',yscale='log',xlabel='Distinct repositories per hash',ylabel='Fraction of unique hashes',title='Exact-content reuse frequency');ax.legend();fig.tight_layout();fig.savefig(out/'sample_vs_full_distribution.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));
    for label,dist in [('Full dataset',full_dist),('Sample',[(r['distinct_repositories'],r['unique_contents']) for r in distributions if r['scope']=='sample'])]:
        n=sum(v for k,v in dist); extra=sum((k-1)*v for k,v in dist); xs=[0];ys=[0];
        if extra:
            for k,v in sorted(dist):xs.append(xs[-1]+v/n);ys.append(ys[-1]+(k-1)*v/extra)
            ax.plot(xs,ys,label=label)
    ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='Cumulative fraction of distinct hashes',ylabel='Cumulative fraction of extra placements',title='Reuse concentration: Lorenz curves');ax.legend();fig.tight_layout();fig.savefig(out/'sample_vs_full_lorenz.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,7));cats2=sorted(cats,key=lambda p:p['mean_repo_global_shared_hash_fraction']);y=list(range(len(cats2)));ax.barh(y,[p['mean_repo_global_shared_hash_fraction'] for p in cats2],color='#337e68')
    for j,p in enumerate(cats2):
        i=lookup[p['scope'],'mean_repo_global_shared_hash_fraction'];v=i['estimate'];lo=i['ci95_low'];hi=i['ci95_high']
        if lo is not None:ax.errorbar(v,j,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt='none',ecolor='black',capsize=3)
    ax.set_yticks(y,[p['scope'].replace('_',' ')+f" (n={p['repositories']})" for p in cats2]);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Mean per-repository fraction of hashes shared anywhere in full dataset');ax.set_title('Category comparison against fixed full-dataset reference');fig.tight_layout();fig.savefig(out/'category_global_reuse.png',dpi=180);plt.close(fig)
    if rare:
        fig,ax=plt.subplots(figsize=(9,5));r=sorted(rare,key=lambda x:x['mean_fraction_reused']); y=list(range(len(r))); ax.barh(y,[x['mean_fraction_reused'] for x in r]);
        for j,x in enumerate(r):ax.plot([x['p025'],x['p975']],[j,j],color='black');
        ax.set_yticks(y,[x['scope'].replace('_',' ') for x in r]);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Within-category reuse in equally sized draws');ax.set_title(f"Size-matched descriptive comparison ({r[0]['subsample_size']} repositories per draw)");fig.tight_layout();fig.savefig(out/'category_size_matched.png',dpi=180);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--annotations',type=Path,required=True);ap.add_argument('--placements',type=Path,required=True);ap.add_argument('--repository-reuse',type=Path,required=True);ap.add_argument('--full-summary',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--expected-sample',type=int,default=1100);ap.add_argument('--rarefaction-size',type=int,default=50);ap.add_argument('--draws',type=int,default=500);ap.add_argument('--seed',type=int,default=42);a=ap.parse_args()
    if a.rarefaction_size<2 or a.draws<40: raise ValueError('Require rarefaction size >=2 and at least 40 draws')
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    labels={}; ids=set(); excluded=set();groups=defaultdict(list)
    for r in read_csv(a.annotations):
        name=r['repo_full_name'].strip();cat=r['human_label'].strip(); sid=r['sample_id'].strip()
        if not name or not cat or not sid or sid in ids or name.casefold() in ids:raise ValueError('Missing/duplicate sample ID, repository or category')
        ids.add(sid);ids.add(name.casefold()); labels[name]=cat;groups[cat].append(name)
        if r.get('evidence_sufficient','').lower()!='yes' or r.get('confidence','').lower()=='low' or r.get('ambiguity_flag','').lower()=='yes' or r.get('annotation_status','').lower()!='classified':excluded.add(name)
    if len(labels)!=a.expected_sample:raise ValueError(f'Expected {a.expected_sample}, got {len(labels)}')
    full_repos={r['repo_full_name']:(int(r['file_occurrences']),int(r['unique_hashes'])) for r in read_csv(a.repository_reuse)}
    missing=set(labels)-set(full_repos)
    if missing:raise ValueError(f'Unmatched repository names: {sorted(missing)[:20]}')
    repo_hashes=defaultdict(dict);degrees={};fullhist=Counter();full_shared=Counter();total_files=total_placements=0;prev=None;degree=0;selected=[];current_repos=[];sample_placement_rows=[]
    def flush():
        if prev is not None:
            fullhist[degree]+=1
            if degree>1: full_shared.update(current_repos)
            if selected:degrees[prev]=degree
    for r in read_csv(a.placements):
        h=r['file_sha'];repo=r['repo_full_name'];f=int(r['files_in_repository'])
        if f<1 or not h or not repo:raise ValueError('Invalid placement row')
        if h!=prev:
            if prev is not None and h<prev:raise ValueError('Placement export must be sorted by file_sha')
            flush();prev=h;degree=0;selected=[];current_repos=[];last_repo=None
        if last_repo is not None and repo<=last_repo:raise ValueError(f'Duplicate or unsorted repository within hash: {h} {repo}')
        last_repo=repo; degree+=1;total_placements+=1;total_files+=f;current_repos.append(repo)
        if repo in labels:
            repo_hashes[repo][h]=f;selected.append(repo);sample_placement_rows.append((h,repo,f))
    flush()
    baseline=json.loads(a.full_summary.read_text())['metrics'];full=metrics(fullhist,total_files)
    for k,v in full.items():
        if k in baseline and not math.isclose(v,baseline[k],rel_tol=1e-10,abs_tol=1e-12):raise ValueError(f'Full baseline mismatch {k}: {v} vs {baseline[k]}')
    for r in labels:
        if (sum(repo_hashes[r].values()),len(repo_hashes[r]))!=full_repos[r] or not repo_hashes[r]:raise ValueError(f'Repository aggregate mismatch: {r}')
    assert sum(fullhist.values())==baseline['unique_hashes'] and total_placements==baseline['placements']
    points=[{'scope':'full_dataset','repositories':len(full_repos),**full,'mean_repo_global_shared_hash_fraction':mean(full_shared[r]/n for r,(_,n) in full_repos.items() if n),'fraction_group_hashes_globally_shared':full['fraction_reused_across_repositories'],'fraction_group_hashes_shared_outside_group':0.0}];cis=[];dists=[];contents=[]
    scopes={'sample':list(labels),**groups}
    if excluded:
        scopes['sample_excluding_insufficient_evidence']=[r for r in labels if r not in excluded]
        for cat,names in groups.items():
            if set(names)&excluded and len(set(names)-excluded)>1: scopes['sensitivity:'+cat]=[r for r in names if r not in excluded]
    for name,names in scopes.items():
        p,c,d,h=analyze_group(name,names,repo_hashes,degrees);points.append(p);cis.extend(c);dists.extend(d);contents.extend(h)
    rare=rarefaction(groups,repo_hashes,a.rarefaction_size,a.draws,a.seed)
    write_csv(out/'rq1_metrics.csv',points);write_csv(out/'confidence_intervals.csv',cis);write_csv(out/'reuse_distribution.csv',dists);write_csv(out/'content_reuse_by_scope.csv',contents)
    write_csv(out/'sample_placements.csv',[dict(file_sha=h,repo_full_name=r,files_in_repository=f,category=labels[r],full_dataset_distinct_repositories=degrees[h]) for h,r,f in sample_placement_rows]);
    write_csv(out/'repository_metrics.csv',[dict(repo_full_name=r,category=labels[r],file_occurrences=sum(repo_hashes[r].values()),unique_hashes=len(repo_hashes[r]),globally_shared_hashes=sum(degrees[h]>1 for h in repo_hashes[r]),excluded_in_sensitivity=r in excluded) for r in sorted(labels)])
    if rare:write_csv(out/'category_size_matched.csv',rare)
    plots(out,points,cis,dists,sorted(fullhist.items()),rare)
    audit=dict(sample_repositories=len(labels),matched_exactly=len(labels),category_counts={k:len(v) for k,v in groups.items()},sensitivity_excluded=sorted(excluded),full_repository_names=len(full_repos),full_placements=total_placements,full_artifacts=total_files,full_metrics_reproduced=True,all_sample_repo_aggregates_match=True,seed=a.seed,rarefaction_size=a.rarefaction_size,rarefaction_draws=a.draws,annotation_sha256=hashlib.sha256(a.annotations.read_bytes()).hexdigest(),interval_note='Approximate repository delete-one jackknife; t critical value if scipy installed; not design-valid for a selected/nonrandom sample. Zero-variance or undefined intervals left blank.')
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
