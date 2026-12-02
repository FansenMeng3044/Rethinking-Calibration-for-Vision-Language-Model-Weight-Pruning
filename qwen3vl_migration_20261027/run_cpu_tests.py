"""CPU-only tests with JSON-serializable complete failure diagnostics."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import time
import unittest
import hashlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--science-source', required=True)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU tests must hide CUDA')
    os.environ['QWEN3_SCIENCE_SOURCE'] = args.science_source
    def inventory():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    before = inventory()
    args.output.mkdir(parents=True, exist_ok=False)
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent), pattern='test_*.py')
    with (args.output/'stdout.log').open('x') as stdout, (args.output/'tests.log').open('x') as log:
        with contextlib.redirect_stdout(stdout):
            result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    report = dict(run=result.testsRun, failures=[dict(test=str(t), traceback=e) for t,e in result.failures],
        errors=[dict(test=str(t), traceback=e) for t,e in result.errors], skipped=[(str(t),e) for t,e in result.skipped],
        passed=result.wasSuccessful() and not result.skipped and inventory() == before,
        source_sha256=before, time=time.time())
    with (args.output/'results.json').open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report), flush=True)
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
