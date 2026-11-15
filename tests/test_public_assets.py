"""No network/model calls: pinning, file safety and portable LightMem launch."""
from argparse import Namespace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import public_assets
import prepare
import run_lightmem

class Tests(unittest.TestCase):
    def test_model_bytes_checked_against_independent_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'provenance').mkdir(); model=root/'model';model.mkdir()
            (model/'config.json').write_bytes(b'good')
            lock={'embedder':{'repo_id':'pinned','revision':'commit',
                'file_sha256':{'config.json':hashlib.sha256(b'good').hexdigest()}}}
            (root/'provenance/model-files.lock.json').write_text(json.dumps(lock))
            with patch.object(public_assets,'ROOT',root):
                self.assertEqual(public_assets.validate_model(model,'embedder')['revision'],'commit')
                (model/'config.json').write_bytes(b'wrong')
                with self.assertRaises(ValueError):public_assets.validate_model(model,'embedder')

    def test_existing_dataset_reused_only_on_exact_hash_without_network(self):
        with tempfile.TemporaryDirectory() as d, patch('urllib.request.urlopen',side_effect=AssertionError('network')):
            target=Path(d)/'data.json';target.write_bytes(b'good')
            self.assertEqual(prepare.fetch('https://invalid',target,hashlib.sha256(b'good').hexdigest()),target)
            with self.assertRaises(ValueError):prepare.fetch('https://invalid',target,'wrong')

    def test_partial_dataset_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d, patch('urllib.request.urlopen',side_effect=AssertionError('network')):
            target=Path(d)/'data.json';target.with_suffix('.json.part').write_bytes(b'evidence')
            with self.assertRaises(ValueError):prepare.fetch('https://invalid',target,'hash')
            self.assertEqual(target.with_suffix('.json.part').read_bytes(),b'evidence')

    def args(self,root,**kw):
        values=dict(r=.5,th=256,limit=1,data=root/'data.json',embedder=str(root/'embedder'),
            compressor=str(root/'compressor'),output=root/'fresh',benchmark='lme',execute=False,
            max_usd=None,deadline_utc=None)
        values.update(kw);return Namespace(**values)

    def test_exact_shim_and_inspect_default(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'data.json').write_text('[]')
            with patch.object(run_lightmem,'validate_model',side_effect=lambda p,role:{'path':str(p)}):
                command=run_lightmem.command(self.args(root))
            self.assertIn('run_official_compatible_adapter.py',command[1]);self.assertEqual(command[-1],'inspect')
            self.assertNotIn('--execute',command);self.assertFalse((root/'fresh').exists())

    def test_deadline_cap_and_fresh_output_enforced(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'OPENAI_API_KEY':'offline'},clear=True):
            root=Path(d);(root/'data.json').write_text('[]')
            with patch.object(run_lightmem,'validate_model',side_effect=lambda p,role:{'path':str(p)}):
                for changes in ({'max_usd':'0'},{'max_usd':'NaN'},
                                {'max_usd':'1','deadline_utc':'2000-01-01T00:00:00Z'}):
                    with self.assertRaises(ValueError):run_lightmem.command(self.args(root,execute=True,**changes))
                (root/'fresh').symlink_to(root/'absent',target_is_directory=True)
                with self.assertRaises(ValueError):run_lightmem.command(self.args(root))

    def test_fresh_global_ledger_overrides_inherited_campaign(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{
                'OPENAI_API_KEY':'offline','HW3_GLOBAL_API_LEDGER':'old.sqlite',
                'HW3_GLOBAL_API_CAP_USD':'999'},clear=True):
            root=Path(d);(root/'data.json').write_text('[]')
            with patch.object(run_lightmem,'validate_model',side_effect=lambda p,role:{'path':str(p)}), \
                 patch.object(run_lightmem.subprocess,'run') as run:
                run.return_value.returncode=0
                self.assertEqual(run_lightmem.main(['--benchmark','lme','--data',str(root/'data.json'),
                    '--embedder',str(root/'embedder'),'--compressor',str(root/'compressor'),
                    '--r','.5','--th','256','--output',str(root/'fresh'),
                    '--execute','--max-usd','1','--deadline-utc','2099-01-01T00:00:00Z']),0)
                env=run.call_args.kwargs['env']
                self.assertEqual(env['HW3_GLOBAL_API_LEDGER'],str(root/'fresh/global_api_budget.sqlite'))
                self.assertEqual(env['HW3_GLOBAL_API_CAP_USD'],'1')
                self.assertEqual(env['USE_GPT4O_CAPTION'],'0')

if __name__=='__main__':unittest.main()
