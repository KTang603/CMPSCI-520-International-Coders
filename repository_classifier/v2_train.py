"""Leakage-aware supervised benchmark and model training. No predictions become gold labels."""
from __future__ import annotations
import hashlib
import json
import math
import random
import re
from collections import Counter,defaultdict
from pathlib import Path
from classify import TAXONOMY, rule_classify
from v2_common import (load_csv, identity, features, write_json, metadata_level, print_json,
                       VERSION, TAXONOMY_VERSION, source_signature)


def require_ml():
    try:
        import joblib
        import numpy as np
        import sklearn
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC
        from sklearn.pipeline import Pipeline
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix,
                                     f1_score,precision_score)
        return locals()
    except ImportError as exc:
        raise RuntimeError('Install ML dependencies: python3 -m pip install -r repository_classifier/requirements-v2.txt') from exc


class UnionFind:
    def __init__(self, n):self.parent=list(range(n))
    def find(self,x):
        while self.parent[x] != x:
            self.parent[x]=self.parent[self.parent[x]]
            x=self.parent[x]
        return x
    def union(self,x,y):
        x=self.find(x);y=self.find(y)
        if x!=y:self.parent[y]=x


def assign_groups(rows):
    """Keep same owner and exact duplicate feature texts in the same data split."""
    uf=UnionFind(len(rows));owners={};texts={};similar={}
    for i,row in enumerate(rows):
        repo=identity(row).strip().lower()
        owner=repo.split('/')[0]
        text_hash=hashlib.sha256(re.sub(r'\s+',' ',features(row).lower()).strip().encode()).hexdigest()
        # Long near-identical README/description summaries are grouped without owner/name.
        body=(row.get('readme') or row.get('readme_text') or row.get('description') or '').lower()
        body=re.sub(r'[^a-z\s]','',body)
        body=re.sub(r'\s+',' ',body).strip()
        entries=[(owners,owner),(texts,text_hash)]
        if len(body)>=120:entries.append((similar,hashlib.sha256(body[:2000].encode()).hexdigest()))
        for d,k in entries:
            if k in d:uf.union(i,d[k])
            else:d[k]=i
    return [uf.find(i) for i in range(len(rows))]


def group_split(rows, y, seed):
    """70/15/15 grouped split, retrying for train/validation/test label coverage."""
    from sklearn.model_selection import GroupShuffleSplit
    groups=assign_groups(rows)
    distinct_groups={lab:{g for lab2,g in zip(y,groups) if lab2==lab} for lab in set(y)}
    sparse={lab:len(g) for lab,g in distinct_groups.items() if len(g)<6}
    if sparse:
        raise ValueError(f'Too few independent owner/content groups per label for 70/15/15 split: {sparse}. Add manually adjudicated labels.')
    labels=set(y)
    for attempt in range(250):
        split=GroupShuffleSplit(n_splits=1,test_size=.30,random_state=seed+attempt*3)
        train_idx,rest_idx=next(split.split(rows,y,groups=groups))
        rest_indices=list(rest_idx)
        rest_groups=[groups[i] for i in rest_indices]
        inner=GroupShuffleSplit(n_splits=1,test_size=.50,random_state=seed+attempt*3+1)
        a,b=next(inner.split(rest_indices,[y[i] for i in rest_indices],groups=rest_groups))
        val_idx=[rest_indices[k] for k in a]
        test_idx=[rest_indices[k] for k in b]
        distributions=[Counter(y[i] for i in idx) for idx in (train_idx,val_idx,test_idx)]
        if all(labels.issubset(dist) and min(dist.values())>=1 for dist in distributions):
            return list(train_idx), val_idx, test_idx, groups
    raise ValueError('Could not produce nonleaking 70/15/15 splits covering all labels; collect more diverse labels per category.')


def measurements(y_true, y_pred, labels):
    from sklearn.metrics import classification_report,accuracy_score,confusion_matrix
    if not y_true:return {'n':0}
    report=classification_report(y_true,y_pred,labels=labels,output_dict=True,zero_division=0)
    return {'n':len(y_true),'accuracy':float(accuracy_score(y_true,y_pred)),
            'macro_f1':float(report['macro avg']['f1-score']),
            'per_class':{lab:{k:float(v) for k,v in report[lab].items()} for lab in labels},
            'confusion_matrix_labels':labels,
            'confusion_matrix':confusion_matrix(y_true,y_pred,labels=labels).tolist()}


def select_threshold(y, predictions, probabilities, goal):
    """Maximize validation coverage subject to observed accepted-prediction precision >= goal."""
    import numpy as np
    candidates=sorted(set([0.,1.0000001]+[round(float(x),6) for x in probabilities]))
    chosen=1.0000001
    for threshold in candidates:
        accept=probabilities>=threshold
        n=int(accept.sum())
        if n<max(10,min(30,len(y)//10)):continue
        precision=float(np.mean(predictions[accept]==np.array(y,dtype=object)[accept]))
        if precision>=goal:
            chosen=float(threshold)
            break
    accepted=probabilities>=chosen
    return {'threshold':chosen,'validation_accepted':int(accepted.sum()),
            'validation_coverage':float(accepted.mean()),
            'validation_accepted_accuracy':(float(np.mean(predictions[accepted]==np.array(y,dtype=object)[accepted]))
                                            if accepted.any() else None)}


def evaluate_rule_categories(rows,y,goal):
    per=defaultdict(lambda:Counter({'total':0,'correct':0}))
    for row,truth in zip(rows,y):
        rule=rule_classify(row)
        label=rule['predicted_category']
        if label=='unknown':continue
        per[label]['total']+=1
        per[label]['correct']+=int(label==truth)
    stats={k:{'n':v['total'],'correct':v['correct'],
              'observed_precision':v['correct']/v['total']} for k,v in sorted(per.items())}
    approved=[k for k,v in stats.items() if v['n']>=5 and v['observed_precision']>=goal]
    return stats,approved


def train(args):
    libs=require_ml();import joblib;import numpy as np
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import StratifiedGroupKFold
    if not 0.5<=args.min_precision<=1:raise ValueError('--min-precision must be in [0.5,1]')
    if args.seed<0:raise ValueError('--seed must be >=0')
    rows=[];ys=[];seen={};unknown=0
    for row in load_csv(args.input):
        label=(row.get(args.label_column) or '').strip()
        if not label:continue
        if label not in TAXONOMY:raise ValueError(f'Invalid gold label {label!r} for {identity(row)}')
        if label=='unknown':unknown+=1;continue
        repo=identity(row).strip().lower()
        if not repo:continue
        if repo in seen:
            if seen[repo]!=label:raise ValueError(f'Conflicting adjudicated labels for {repo}')
            continue
        if not features(row):continue
        seen[repo]=label;rows.append(row);ys.append(label)
    label_counts=Counter(ys)
    if len(ys)<50 or len(label_counts)<2:
        raise ValueError('Need at least 50 independently adjudicated repositories covering at least 2 categories')
    tr,va,te,groups=group_split(rows,ys,args.seed)
    xtrain=[features(rows[i]) for i in tr];ytrain=[ys[i] for i in tr]
    xval=[features(rows[i]) for i in va];yval=[ys[i] for i in va]
    xtest=[features(rows[i]) for i in te];ytest=[ys[i] for i in te]
    gtrain=[groups[i] for i in tr]
    if any(Counter(ytrain)[lab]<3 for lab in label_counts):
        raise ValueError('Training split needs >=3 samples per label for grouped calibration')
    # Explicit group-aware calibration folds avoid duplicate owner/content leakage in CV.
    cv=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=args.seed).split(xtrain,ytrain,gtrain))
    for ti,vi in cv:
        if set(ytrain)!={ytrain[i] for i in ti} or set(ytrain)!={ytrain[i] for i in vi}:
            raise ValueError('Grouped calibration folds have missing labels; add more labeled independent repositories')
    def pipe(clf):
        return Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=85000,
                     sublinear_tf=True,strip_accents='unicode')),
                     ('classifier',clf)])
    candidates={
      'tfidf_logreg':pipe(LogisticRegression(max_iter=1500,class_weight='balanced',random_state=args.seed)),
      'tfidf_linearsvc':pipe(LinearSVC(class_weight='balanced',random_state=args.seed,max_iter=5000))}
    result={};models={};val_objectives={}
    for name,baseline in candidates.items():
        model=CalibratedClassifierCV(estimator=baseline,method='sigmoid',cv=cv)
        model.fit(xtrain,ytrain)
        preds=model.predict(xval)
        probs=model.predict_proba(xval).max(axis=1)
        raw=measurements(yval,list(preds),sorted(label_counts))
        threshold=select_threshold(yval,np.asarray(preds,dtype=object),probs,args.min_precision)
        result[name]={'raw_validation':raw,'selection':threshold}
        models[name]=model
        val_objectives[name]=(raw['macro_f1'],threshold['validation_coverage'])
    chosen=max(candidates,key=lambda k:val_objectives[k]);model=models[chosen]
    cutoff=result[chosen]['selection']['threshold']
    ptest=model.predict(xtest);ctest=model.predict_proba(xtest).max(axis=1)
    accepted=ctest>=cutoff
    output_predictions=[str(p) if accept else 'unknown' for p,accept in zip(ptest,accepted)]
    # Test is evaluated ONCE after selecting model/threshold from validation.
    test_metrics=measurements(ytest,output_predictions,sorted(set(ytest)|set(output_predictions)))
    accepted_accuracy=(float(np.mean(np.asarray(ptest)[accepted]==np.asarray(ytest)[accepted]))
                       if accepted.any() else None)
    rule_stats,rule_allowed=evaluate_rule_categories([rows[i] for i in va],yval,args.min_precision)
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    package={'model':model,'threshold':float(cutoff),'classifier':chosen,'taxonomy':sorted(TAXONOMY),
             'taxonomy_version':TAXONOMY_VERSION,'version':VERSION,
             'approved_rule_categories':rule_allowed, 'min_precision_target':args.min_precision,
             'input_fingerprint':source_signature(args.input)}
    joblib.dump(package,out/'classifier_v2.joblib')
    result_json={'training_source':source_signature(args.input),'labels':dict(label_counts),
                 'unknown_gold_excluded_from_training':unknown,'split_sizes':{'train':len(tr),'validation':len(va),'test':len(te)},
                 'split_strategy':'owner + exact normalized feature grouping, disjoint across splits',
                 'candidates':result,'selected_model':chosen,'validation_selected_threshold':cutoff,
                 'rule_validation_by_category':rule_stats,'approved_rules':rule_allowed,
                 'test':{'selective_accuracy':accepted_accuracy,'coverage':float(accepted.mean()),
                         'accepted':int(accepted.sum()),'metrics_with_abstention':test_metrics},
                 'warnings':['A target precision is not a guarantee; independent test metrics take priority.',
                             'Gold unknown labels are excluded from supervised training and must be counted in downstream evaluations.',
                             'Small per-category samples yield uncertain performance.']}
    write_json(out/'benchmark.json',result_json)
    with (out/'split_assignments.csv').open('w',newline='',encoding='utf-8') as fh:
        import csv
        writer=csv.writer(fh);writer.writerow(['repo_full_name','split','gold_label','group_id'])
        for idx,split in [(i,'train') for i in tr]+[(i,'validation') for i in va]+[(i,'test') for i in te]:
            writer.writerow([identity(rows[idx]),split,ys[idx],groups[idx]])
    print_json({'model':str(out/'classifier_v2.joblib'),'benchmark':str(out/'benchmark.json'),
                'chosen':chosen,'validation_threshold':cutoff,'test_accepted':int(accepted.sum()),
                'test_selective_accuracy':accepted_accuracy,'test_coverage':float(accepted.mean())})
