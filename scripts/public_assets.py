"""Verify local model files against the actual pinned experiment snapshots."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()

def validate_model(path,role):
    path=Path(path).expanduser().resolve()
    lock=json.loads((ROOT/'provenance/model-files.lock.json').read_text())[role]
    for name,expected in lock['file_sha256'].items():
        member=path/name
        if not member.is_file() or digest(member)!=expected:
            raise ValueError('Model snapshot checksum mismatch: '+role+'/'+name)
    return {'path':str(path),'repo_id':lock['repo_id'],'revision':lock['revision'],
            'file_sha256':lock['file_sha256']}
