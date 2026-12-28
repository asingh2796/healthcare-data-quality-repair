#!/usr/bin/env python3
"""Reproduce the healthcare data quality simulation or rebuild exhibits from its archived aggregate outputs."""
import argparse
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def run(script,*args):
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-only',action='store_true',help='Rebuild tables and figures from archived author outputs; no downloads or model fitting.')
    p.add_argument('--offline',action='store_true',help='Use already downloaded public source data.')
    p.add_argument('--prepare-only',action='store_true',help='Download, hash and check inputs/cohort sizes only.')
    a=p.parse_args()
    if a.reference_only and (a.offline or a.prepare_only):
        p.error('--reference-only cannot be combined with --offline or --prepare-only')
    if a.reference_only:
        result=ROOT/'reference_results'
    else:
        flags=[]
        if a.offline:flags.append('--offline')
        if a.prepare_only:flags.append('--prepare-only')
        run('DQ_V6_Run.py',*flags)
        if a.prepare_only:return
        run('DQ_V6_Followup.py','--output',ROOT/'v6_followup')
        run('summarize_followup.py','--output',ROOT/'v6_followup','--reference',ROOT)
        result=ROOT
    out=ROOT/'generated_exhibits'
    run('build_aggregate_results.py','--results',result,'--reference',ROOT/'reference_results','--hashes',ROOT/'source_hashes_tested.json','--out',out/'aggregate')
    run('build_manuscript_tables.py','--results',result,'--aggregate',out/'aggregate'/'tables','--out',out/'tables')
    run('build_manuscript_figures.py','--results',result,'--aggregate',out/'aggregate'/'figures','--out',out/'figures')
    print('Study exhibits saved under',out)
if __name__=='__main__':main()
