"""Build the standalone C++ consumer and check actual reuse across processes."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'tests' / 'test_metal_proj'


@unittest.skipUnless(sys.platform == 'darwin', 'requires Metal on macOS')
class TestMetal(unittest.TestCase):
    def test_metal(self):
        headers = os.environ.get('METAL_CPP_DIR')
        if not headers:
            self.skipTest('set METAL_CPP_DIR to the directory containing Metal/Metal.hpp')
        with tempfile.TemporaryDirectory(prefix="metal's test ") as temp:
            work = Path(temp)
            include = work / 'include'
            header = include / 'test_metal' / 'offset.h'
            header.parent.mkdir(parents=True)
            header.write_text('#define OFFSET 1\n')
            exe = work / 'test'
            subprocess.run([
                os.environ.get('CXX', 'clang++'), '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
                '-mmacosx-version-min=14.0', '-fblocks', '-DDJ_DISABLE_GIL=1', '-I', ROOT / 'include',
                '-isystem', headers, PROJECT / 'main.cpp', '-framework', 'Metal', '-framework', 'Foundation',
                '-o', exe,
            ], check=True, timeout=120)

            env = {k: v for k, v in os.environ.items() if not k.startswith(('DJ_', 'TEST_JIT_'))}
            env.update(TEST_JIT_PRINT_COMPILER_COMMAND='1', TEST_JIT_PRINT_LOAD_TIME='1',
                       DJ_JIT_CACHE_DIR=str(work / 'unused'), TEST_JIT_COMPILE_THREADS='2')

            def run(mode, cache, offset=1):
                child = subprocess.run(
                    [exe, mode, include, str(offset)], cwd=PROJECT, text=True, capture_output=True,
                    env=dict(env, TEST_JIT_CACHE_DIR=str(cache), TEST_JIT_DRY_RUN=str(int(mode == 'dry'))),
                    timeout=120)
                self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                if mode != 'dry':
                    self.assertIn(f'Metal {mode} OK', child.stdout)
                return child.stdout

            cache = work / 'primary'
            run('full', cache)
            self.assertFalse((work / 'unused').exists())
            self.assertFalse(list((cache / 'cache_v2' / 'broken').glob('*/*/.committed')))
            libraries = list((cache / 'cache_v2' / 'scale').glob('*/*/kernel.metallib'))
            self.assertEqual(len(libraries), 2)
            for library in libraries:
                self.assertEqual(library.read_bytes()[:4], b'MTLB')
                self.assertTrue((library.parent / '.committed').is_file())
                meta = json.loads((library.parent / 'meta.json').read_text())
                self.assertIn('version', meta['compiler_info'])
                if not meta['compiler_options']['fast_math']:
                    self.assertEqual(meta['extra'], 'first')
            self.assertNotIn('Running command:', run('hit', cache))

            # A damaged first root must not poison the loaded-kernel cache.
            for library in libraries:
                library.write_bytes(b'broken library')
            roots = os.pathsep.join(map(str, (cache, work / 'secondary')))
            self.assertEqual(run('fallback', roots).count('Running command:'), 1)
            self.assertNotIn('Running command:', run('hit', roots))

            # Compilers race to publish one cache entry. Both consumers execute
            # against the same source and include tree, then a third hits disk.
            shared = work / 'shared'
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: run('shared', shared), range(2)))
            self.assertTrue(any('Running command:' in output for output in results))
            self.assertEqual(len(list((shared / 'cache_v2' / 'scale').glob('*/*/.committed'))), 1)
            self.assertNotIn('Running command:', run('hit', shared))

            dry = work / 'dry'
            precompile = run('dry', dry)
            self.assertEqual(precompile.count('Running command:'), 1)
            self.assertNotIn('Load time (', precompile)
            self.assertNotIn('Running command:', run('hit', dry))
            header.write_text('#define OFFSET 9\n')
            self.assertEqual(run('changed', dry, 9).count('Running command:'), 1)


if __name__ == '__main__':
    unittest.main()
