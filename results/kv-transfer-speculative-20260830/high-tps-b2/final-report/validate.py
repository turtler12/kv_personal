#!/usr/bin/env python3
"""Validate either the intentional blocked state or complete generated report."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
H=Path(__file__).resolve().parent
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--expect-incomplete',action='store_true'); a=ap.parse_args()
 required=[H/'summary.json',H/'figures',H/'RESULTS.md']
 if a.expect_incomplete:
  p=subprocess.run([sys.executable,str(H/'analyze.py')],capture_output=True,text=True)
  assert p.returncode==2 and 'FINAL REPORT BLOCKED' in p.stderr
  print('PASS: analyzer fails closed while mandatory artifacts are absent'); return
 assert all(p.exists() for p in required), 'generated outputs absent'
 d=json.loads((H/'summary.json').read_text()); assert d['analysis']['bootstrap_unit']=='prompt_cluster'; assert not d['dataset_separation']['pooled']
 for rel,want in d['provenance']['sha256'].items():
  p=H.parent/rel; assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==want, f'provenance mismatch: {rel}'
 expected={'01_task_accuracy.svg','02_operating_point.svg','03_latency_speedup.svg'}
 files={p.name for p in (H/'figures').iterdir() if p.is_file()}; assert files==expected, f'unexpected figure files: {sorted(files)}'
 svgs=sorted((H/'figures').glob('*.svg'))
 for p in svgs:
  t=p.read_text(); assert 'width="900" height="520"' in t and ('fill="#fff"' in t or 'fill="white"' in t)
 report=(H/'RESULTS.md').read_text()
 for phrase in ('Requirement-to-check matrix','Negative results','Scale-up','Limitations','separate datasets','approximate mapped-verifier agreement'):
  assert phrase.lower() in report.lower(),f'missing report section/phrase: {phrase}'
 print('PASS: provenance, semantics, report, and exactly three SVGs validated')
if __name__=='__main__':main()
