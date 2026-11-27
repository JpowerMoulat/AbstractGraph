"""Downloads every benchmark dataset from its original publisher into experiments/data, then checks each file against data_manifest.json.

    python experiments/fetch_data.py               # fetches the sources with missing files, then checks everything
    python experiments/fetch_data.py bird          # only one source: bird, fm or simpleqa
    python experiments/fetch_data.py --check       # only checks, downloads nothing
    python experiments/fetch_data.py --force fm    # downloads again even if the files are there

Sources, and what each benchmark reads from them:
- bird: BIRD (Li et al., NeurIPS 2023). dev.zip gives the 11 SQLite databases, the schemas (dev_tables.json) and BIRD-dev (dev.json, 1534 questions, the held-out set). minidev.json is BIRD mini-dev (500 questions), as archived by the BIRD team on 2025-07-04; it is the file SCOPE searches on, apart from one corrected gold query (question 879). Used by din_sql.
- fm: the data of "Can Foundation Models Wrangle Your Data?" (Narayan et al., VLDB 2023), which UniDM and SCOPE use: Restaurant for imputation and the TDE benchmarks for transformation. Used by unidm_di and unidm_dt.
- simpleqa: OpenAI's SimpleQA test set. Used by simpleqa.

Downloaded archives are untrusted, so only the members named below are written, each to a path this script builds itself."""
import argparse
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MANIFEST = HERE / "data_manifest.json"
DOWNLOADS = DATA / "_downloads"

BIRD_DEV_ZIP = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
BIRD_MINIDEV = "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/archive/bird_mini_dev_2025-07-04/data/mini_dev_sqlite-00000-of-00001.json"
FM_TARBALL = "https://fm-data-tasks.s3.us-west-1.amazonaws.com/datasets.tar.gz"
SIMPLEQA_CSV = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"
SOURCES = ("bird", "fm", "simpleqa")


def download(url, name):  # Into data/_downloads, with a line of progress
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    path = DOWNLOADS / name
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as response, open(path, "wb") as out:
        total, done = int(response.headers.get("Content-Length") or 0), 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} of {total / 1e6:.1f} MB", end="", flush=True)
    print()
    return path


def write(relative, data):  # Writes bytes to a path under data/ that this script chose
    path = DATA / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def fetch_bird():
    archive = download(BIRD_DEV_ZIP, "bird_dev.zip")
    with zipfile.ZipFile(archive) as z:
        for name in ("dev.json", "dev_tables.json"):
            write(f"bird/{name}", z.read(f"dev_20240627/{name}"))
        inner = DOWNLOADS / "bird_dev_databases.zip"
        with z.open("dev_20240627/dev_databases.zip") as src, open(inner, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)
    with zipfile.ZipFile(inner) as z:
        for info in z.infolist():
            found = re.fullmatch(r"dev_databases/(\w+)/((?:database_description/)?[\w.\- ]+\.(?:sqlite|csv))", info.filename)
            if found and not info.is_dir():
                write(f"bird/databases/{found.group(1)}/{found.group(2)}", z.read(info))
    with urllib.request.urlopen(BIRD_MINIDEV) as response:
        write("bird/minidev.json", response.read())


def fetch_fm():
    archive = download(FM_TARBALL, "fm_datasets.tar.gz")
    with tarfile.open(archive) as tar:
        for member in tar:
            found = re.fullmatch(r"datasets/(data_imputation/Restaurant/(?:train|valid|test)\.csv|data_transformation/benchmark-(?:bing-query-logs|stackoverflow)/[\w\-]+\.txt)", member.name)
            if found and member.isfile():
                write(f"fm/{found.group(1)}", tar.extractfile(member).read())


def fetch_simpleqa():
    with urllib.request.urlopen(SIMPLEQA_CSV) as response:
        write("simpleqa/simple_qa_test_set.csv", response.read())


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def source_files(source):  # Every file of a source now on disk, relative to data/
    root = DATA / source
    return sorted(str(p.relative_to(DATA)) for p in root.rglob("*") if p.is_file()) if root.exists() else []


def check(manifest, sources):  # Names each missing or changed file; True if none
    bad = []
    for relative, digest in manifest.items():
        if relative.split("/")[0] in sources:
            path = DATA / relative
            if not path.exists():
                bad.append(f"missing  {relative}")
            elif sha256(path) != digest:
                bad.append(f"changed  {relative}")
    for line in bad:
        print("  " + line)
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sources", nargs="*", help=f"any of {', '.join(SOURCES)}; default: all")
    ap.add_argument("--check", action="store_true", help="only check the files, download nothing")
    ap.add_argument("--force", action="store_true", help="download again even if every file is there")
    ap.add_argument("--keep-downloads", action="store_true", help="keep the archives in data/_downloads")
    ap.add_argument("--write-manifest", action="store_true", help="record the files now on disk as the expected ones; only after checking them by hand")
    args = ap.parse_args()
    sources = args.sources or list(SOURCES)
    unknown = sorted(set(sources) - set(SOURCES))
    if unknown:
        ap.error(f"unknown source {', '.join(unknown)}; choose from {', '.join(SOURCES)}")

    if args.write_manifest:
        old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
        new = {k: v for k, v in old.items() if k.split("/")[0] not in sources}
        for source in sources:
            new.update({f: sha256(DATA / f) for f in source_files(source)})
        MANIFEST.write_text(json.dumps(dict(sorted(new.items())), indent=1) + "\n")
        print(f"wrote {MANIFEST.name}: {len(new)} files")
        return
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}

    if not args.check:
        for source in sources:
            expected = [f for f in manifest if f.startswith(source + "/")]
            if args.force or not expected or any(not (DATA / f).exists() for f in expected):
                print(f"{source}: fetching")
                {"bird": fetch_bird, "fm": fetch_fm, "simpleqa": fetch_simpleqa}[source]()
            else:
                print(f"{source}: all files present")
        if DOWNLOADS.exists() and not args.keep_downloads:
            shutil.rmtree(DOWNLOADS)

    if not manifest:
        sys.exit("no data_manifest.json to check against; after checking the files by hand, record them with --write-manifest")
    print("checking files against data_manifest.json")
    if not check(manifest, sources):
        sys.exit("some files are missing or differ from the manifest")
    print(f"ok: {sum(f.split('/')[0] in sources for f in manifest)} files match")


if __name__ == "__main__":
    main()
