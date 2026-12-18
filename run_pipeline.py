"""Usage: python run_pipeline.py  (or --quick for a small smoke test)."""
import argparse
from buglens.pipeline import run

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Train/evaluate BugLens AI")
    parser.add_argument("--stage",choices=["all","prepare","representations","pairs","train","evaluate"],default="all")
    parser.add_argument("--quick",action="store_true",help="Small smoke experiment; not final metrics")
    args=parser.parse_args()
    if args.quick and args.stage not in ("all","prepare"):
        parser.error("--quick applies only to all or prepare")
    run(stage=args.stage,quick=args.quick)
