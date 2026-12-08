#!/usr/bin/env python3
"""Download per-chromosome haploblock boundary TSVs from data.haploblocks.org
and combine them into a single BED file (chrom, start, end).

Each input TSV has a header ``START<TAB>END`` followed by one block per line.
Adjacent blocks share their boundary position (END of block i == START of
block i+1), so the values are written unchanged as half-open BED intervals.
"""

import argparse
import http.client
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request

BASE_URL = "https://data.haploblocks.org/haploblock_hashes"
DEFAULT_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]


def tsv_url(chrom, dataset="1000G", base_url=BASE_URL):
    """Return the URL of the boundaries TSV for ``chrom``."""
    return f"{base_url}/{dataset}/{chrom}/{chrom}_haploblock_boundaries_{chrom}.tsv"


def download(url, timeout=60, retries=3):
    """Return the body of ``url`` as text, retrying transient failures.

    HTTP 4xx errors are raised immediately; 5xx, timeouts, connection and
    truncated-read errors are retried and the last one is raised.
    """
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read().decode("utf-8-sig")
        except urllib.error.HTTPError as e:
            e.close()
            if e.code < 500 or attempt == retries:
                raise
        except (OSError, http.client.HTTPException):
            if attempt == retries:
                raise
        time.sleep(2 * attempt)


def parse_boundaries(text, chrom):
    """Parse a boundaries TSV and return (chrom, start, end) sorted by start.

    Raises ValueError on a bad header, malformed or invalid lines,
    overlapping blocks, or a file without data rows.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or [f.strip() for f in lines[0].split("\t")[:2]] != ["START", "END"]:
        raise ValueError(f"{chrom}: unexpected header (expected 'START\\tEND')")
    records = []
    for lineno, line in enumerate(lines[1:], start=2):
        fields = line.split("\t")
        try:
            start, end = int(fields[0]), int(fields[1])
        except (IndexError, ValueError):
            raise ValueError(f"{chrom}: malformed line {lineno}: {line!r}") from None
        if start < 0 or end <= start:
            raise ValueError(f"{chrom}: invalid interval on line {lineno}: {start}-{end}")
        records.append((chrom, start, end))
    if not records:
        raise ValueError(f"{chrom}: no data rows")
    records.sort(key=lambda r: r[1])
    for (_, s1, e1), (_, s2, e2) in zip(records, records[1:]):
        if s2 < e1:
            raise ValueError(f"{chrom}: overlapping blocks {s1}-{e1} and {s2}-{e2}")
    return records


def write_bed(records, path):
    """Write records to ``path`` atomically (temp file + rename)."""
    out_dir = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            for chrom, start, end in records:
                fh.write(f"{chrom}\t{start}\t{end}\n")
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)  # mkstemp creates files as 0600
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Combine data.haploblocks.org haploblock boundaries into one BED file.")
    p.add_argument("-o", "--output", default="haploblock_boundaries.bed",
                   help="output BED file (default: %(default)s)")
    p.add_argument("-c", "--chromosomes", nargs="+", default=DEFAULT_CHROMS,
                   help="chromosomes to fetch (default: chr1-22 chrX)")
    p.add_argument("-d", "--dataset", default="1000G",
                   help="dataset directory on the server (default: %(default)s)")
    args = p.parse_args(argv)

    chroms = list(dict.fromkeys(args.chromosomes))  # drop duplicates, keep order
    for name in chroms + [args.dataset]:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
            p.error(f"invalid name: {name!r}")

    records = []
    for chrom in chroms:
        url = tsv_url(chrom, args.dataset)
        print(f"Downloading {url}", file=sys.stderr)
        try:
            text = download(url)
        except (OSError, http.client.HTTPException) as e:
            sys.exit(f"Error: failed to download {url}: {e}")
        except UnicodeDecodeError:
            sys.exit(f"Error: {url} is not UTF-8 text")
        try:
            chrom_records = parse_boundaries(text, chrom)
        except ValueError as e:
            sys.exit(f"Error: {e}")
        records.extend(chrom_records)
        print(f"  {chrom}: {len(chrom_records)} blocks", file=sys.stderr)

    write_bed(records, args.output)
    print(f"Wrote {len(records)} blocks to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
