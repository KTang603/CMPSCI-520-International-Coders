"""Shared, dependency-free utilities for the GitSkills v2 research workflow."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from collections import Counter
from typing import Iterator
from classify import TAXONOMY, identity, text_field, rule_classify

VERSION = '2.0.0'
CATEGORIES = sorted(set(TAXONOMY) - {'unknown'})
PREDICTION_FIELDS = [
    'repo_full_name', 'primary_category', 'secondary_categories',
    'ml_category', 'ml_probability_calibrated', 'rule_category', 'rule_score', 'rule_margin',
    'llm_category', 'llm_confidence_reported', 'method', 'evidence', 'reason',
    'review_required', 'processing_status', 'classifier_version', 'taxonomy_version',
]
TAXONOMY_VERSION = 'v2-2026-11'


def load_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f'Missing CSV header: {path}')
        for row in reader:
            yield row


def csv_columns(path):
    with open(path, newline='', encoding='utf-8-sig') as fh:
        reader = csv.reader(fh)
        try:
            return next(reader)
        except StopIteration:
            raise ValueError(f'Empty input CSV: {path}')


def check_input(path):
    columns = csv_columns(path)
    if 'repo_full_name' not in columns and not ({'full_name', 'repository', 'name'} & set(columns)):
        raise ValueError('Input CSV requires repo_full_name/full_name/repository/name')
    return columns


def write_json(path, obj):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)


def source_signature(path):
    path = Path(path)
    st = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk: break
            digest.update(chunk)
    return {'name': str(path.resolve()), 'bytes': st.st_size, 'sha256': digest.hexdigest()}


def normalize_id(row):
    return identity(row).strip().lower()


def metadata_level(row):
    desc = bool(text_field(row, 'description'))
    enriched = bool(text_field(row, 'readme', 'readme_text', 'topics', 'root_files', 'files'))
    if desc and enriched: return 'description_plus_enrichment'
    if enriched: return 'enrichment_only'
    if desc: return 'description_only'
    return 'name_only'


def features(row):
    """Repository purpose features; avoid using author identity as a predictive shortcut."""
    name = identity(row).split('/')[-1].replace('-', ' ').replace('_', ' ')
    desc = text_field(row, 'description')[:2500]
    topics = text_field(row, 'topics')[:1000]
    readme = text_field(row, 'readme', 'readme_text')[:6500]
    files = text_field(row, 'root_files', 'files')[:1500]
    skillpath = text_field(row, 'skill_paths')[:1200]
    skill_excerpt = text_field(row, 'skill_excerpt')[:1600]
    return ' '.join([name, name, desc, desc, topics, topics, readme, files, skillpath, skill_excerpt]).strip()


def evidence_count(row):
    return sum(bool(text_field(row, f)) for f in ('description', 'topics', 'readme', 'readme_text', 'root_files', 'files'))



def make_store(path, *, run_info=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=45)

    try:
        con.execute('PRAGMA journal_mode=WAL')
        con.execute('PRAGMA busy_timeout=45000')
        con.execute('CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
        con.execute('''CREATE TABLE IF NOT EXISTS predictions (
            repo_full_name TEXT PRIMARY KEY COLLATE NOCASE, payload TEXT NOT NULL,
            inserted_at TEXT DEFAULT CURRENT_TIMESTAMP)''')

        if run_info is not None:
            existing = con.execute(
                "SELECT value FROM meta WHERE name='run_info'"
            ).fetchone()
            encoded = json.dumps(run_info, sort_keys=True)

            if existing and existing[0] != encoded:
                raise ValueError(
                    'Checkpoint belongs to a different input/model/configuration; '
                    'choose another --store'
                )

            if not existing:
                con.execute(
                    'INSERT INTO meta (name,value) VALUES (?,?)',
                    ('run_info', encoded)
                )

        con.commit()
        return con

    except Exception:
        con.close()
        raise


def count_predictions(con):
    return con.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]


def checkpoint_file(path):
    return str(Path(path).with_suffix('.sqlite'))


def write_csv(path, fields, rows):
    dest = Path(path); dest.parent.mkdir(parents=True, exist_ok=True)
    if str(dest).endswith('.tmp'): raise ValueError('Output filename cannot end in .tmp')
    tmp = dest.with_name(dest.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction='ignore')
        writer.writeheader()
        for row in rows: writer.writerow(row)
    os.replace(tmp, dest)


def print_json(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False))
