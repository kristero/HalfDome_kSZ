"""Run reviewed postprocessing for any requested saved snapshot(s).

Run inside guarded_run.py on the cluster. The active pilot already schedules
these stages; do not launch a second writer in its output directory. No
particle extraction is repeated by this entry point.
"""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent/'overlap_covariance_L1_m9_0077_20261012/AH_review_fixes_20261020'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--production', type=Path, default=HERE,
                        help='Frozen production source matching the existing extraction identity')
    parser.add_argument('--snap', type=int, nargs='+', required=True)
    parser.add_argument('--stages', nargs='+', default=['prepare', 'analyse', 'verify'],
                        choices=['merge', 'prepare', 'analyse', 'verify'])
    parser.add_argument('--workers', type=int, choices=[1,4], default=4,
                        help='Merge/independent-verification workers; fits retain one numerical thread')
    args = parser.parse_args()
    for snapshot in args.snap:
        for stage in args.stages:
            subprocess.run([sys.executable, '-u', '-B', str(REVIEW/'stage.py'),
                '--production', str(args.production.resolve()), '--config', str(args.config.resolve()),
                '--snap', str(snapshot), '--stage', stage, '--workers', str(args.workers)], check=True)


if __name__ == '__main__':
    main()
