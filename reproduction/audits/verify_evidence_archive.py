#!/usr/bin/env python3
"""Verify every archived byte against a remote read-only source manifest."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def safe_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe archive path: ' + name)
    return str(path)


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    if not __debug__:
        raise RuntimeError('Verification requires assertions; run with python3 -I, without -O.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    expected = {safe_name(x['path']): x for x in manifest['files']}
    links = {safe_name(x['path']): x['target'] for x in manifest.get('symlinks', [])}
    assert len(expected) == len(manifest['files']) and not (set(expected) & set(links))
    seen, seen_links = set(), set()
    with gzip.open(args.archive, 'rb') as source:
        with tarfile.open(fileobj=source, mode='r|') as archive:
            for member in archive:
                name = safe_name(member.name)
                if member.isdir():
                    continue
                if member.issym():
                    assert name in links and name not in seen_links and member.linkname == links[name]
                    seen_links.add(name)
                    continue
                assert name in expected and name not in seen, name
                row = expected[name]
                if member.islnk():
                    target = safe_name(member.linkname)
                    assert target in seen and expected[target]['sha256'] == row['sha256']
                    assert expected[target]['bytes'] == row['bytes']
                else:
                    assert member.isfile() and member.size == row['bytes'], name
                    h = hashlib.sha256()
                    payload = archive.extractfile(member)
                    assert payload is not None
                    for chunk in iter(lambda: payload.read(4 * 1024 * 1024), b''):
                        h.update(chunk)
                    assert h.hexdigest() == row['sha256'], name
                seen.add(name)
        # Reach the gzip footer to validate CRC/size, even after tar EOF padding.
        while source.read(4 * 1024 * 1024):
            pass
    assert seen == set(expected) and seen_links == set(links)
    report = {'status': 'passed', 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'archive': str(args.archive.resolve()), 'archive_bytes': args.archive.stat().st_size,
              'archive_sha256': file_sha(args.archive), 'source_manifest_sha256': file_sha(args.manifest),
              'verified_regular_files': len(seen), 'verified_symlinks': len(seen_links),
              'source_bytes': sum(x['bytes'] for x in expected.values()),
              'all_file_SHA256_and_sizes_match': True, 'gzip_integrity_verified': True,
              'model_requests_sent': 0, 'remote_writes': 0}
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
