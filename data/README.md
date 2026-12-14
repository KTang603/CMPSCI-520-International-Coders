# GitSkills dataset

The project uses the July 2026 GitSkills **v1.0.0** SQLite release. The authors publish SQLite on Zenodo and a Parquet mirror on Hugging Face. [Zenodo release](https://zenodo.org/records/21875637) · [Hugging Face dataset card](https://huggingface.co/datasets/mvaccargiu/gitskills)

## Original SQLite snapshot

From the repository root, run `python data/scripts/acquire_gitskills.py` to download and verify the database, or `python data/scripts/acquire_gitskills.py --verify-only` to verify an existing copy. The default destination is `data/raw/agent_skills_release.db`. `curl` is required for download. A partial download is saved with a `.part` suffix. If the server will not resume an incomplete transfer, download a new copy to a separate destination with `--output`.

| Property | Value |
| --- | --- |
| Filename | `agent_skills_release.db` |
| Bytes | 44,388,249,600 |
| Publisher MD5 | `b058631fb1926efac6e82a4706646742` |
| SHA-256 independently computed from the MD5-matching local release | `062d14bdbd00befde4b26451de43745e8d911bfc6f2a0b67b94e16da469b7d09` |

The verified database uses four research tables. SQLite also maintains an internal `sqlite_sequence` table.

| Table | Rows | Relevant fields |
| --- | ---: | --- |
| `artifacts` | 3,797,117 | `(repo_full_name, path)` primary key, `filename`, `file_sha`, `location_class`, `dedup_primary`, representative content and enrichment |
| `repos` | 282,200 | `full_name` primary key, `description`, `language`, `stars`, `forks`, `is_fork`, `license`, `metadata_fetched` |
| `artifact_siblings` | 7,264,865 | `repo_full_name`, `artifact_path`, `entry_name`, `entry_type`, size and available content |
| `mining_runs` | 7 | `run_id`, `artifact_type`, `query`, timestamps and discovery count |

For the complete local schema of the verified snapshot, run `sqlite3 'file:data/raw/agent_skills_release.db?mode=ro&immutable=1' .schema`.

## Hugging Face Parquet mirror

The verified published mirror revision is `ebab17454a7c236f8f26b183567f1a126f42e3f8`. Install the optional Hugging Face CLI in your environment and download the pinned shards. Approximate transfer size is 13.4 GB. The Hugging Face file views expose per-shard object hashes. The SQLite file and its checksum are published separately on Zenodo. [Pinned file tree](https://huggingface.co/datasets/mvaccargiu/gitskills/tree/ebab17454a7c236f8f26b183567f1a126f42e3f8/data) · [Hugging Face CLI documentation](https://huggingface.co/docs/huggingface_hub/guides/cli)

```bash
python -m pip install huggingface_hub
hf download mvaccargiu/gitskills --repo-type dataset \
  --revision ebab17454a7c236f8f26b183567f1a126f42e3f8 \
  --include "data/**/*.parquet" --local-dir data/raw/hf-gitskills
```

The four configurations are `artifacts`, `repos`, `artifact_siblings`, and `mining_runs`. Earlier DuckDB validation of Parquet aggregates is recorded in [RQ1/results/verification](../RQ1/results/verification); the full reproduction commands use SQLite. The acquisition script verifies the exact release used for the project, and the raw data directory is Git-ignored.

GitSkills authors. Giuseppe Destefanis, Daniel Graziotin, Matteo Vaccargiu, and Marco Ortu. The dataset metadata are CC BY 4.0. GitHub file text keeps its source repository's licensing. [Paper](https://arxiv.org/abs/2608.10906)
