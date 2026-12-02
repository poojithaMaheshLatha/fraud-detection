"""Command line.

    fraud demo                    full pipeline on synthetic IEEE-CIS-shaped data (no Kaggle needed)
    fraud download                fetch IEEE-CIS from Kaggle (needs a Kaggle API token)
    fraud train                   full pipeline on the real data
    fraud train --quick           25% of cards, fewer tuning trials: a first real run in minutes
    fraud serve                   start the API + demo page at http://localhost:8000
    fraud predict                 score an example transaction from the command line
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from fraud.config import Costs, get_paths


def _costs(args) -> Costs:
    return Costs(review_fee=args.review_fee, chargeback_fee=args.chargeback_fee)


def cmd_demo(args):
    from fraud.pipeline import run

    if args.workdir:
        os.environ["FRAUD_WORKDIR"] = str(Path(args.workdir).resolve())
    run("synthetic", n_synthetic=args.n, trials=args.trials, costs=_costs(args), engines=args.engines)


def cmd_download(args):
    from fraud.data import download_kaggle

    download_kaggle(get_paths().raw)


def cmd_train(args):
    from fraud.pipeline import run

    frac, trials = (0.25, min(args.trials, 4)) if args.quick else (args.sample_frac, args.trials)
    run("ieee", sample_frac=frac, trials=trials, costs=_costs(args), engines=args.engines)


def cmd_serve(args):
    import uvicorn

    print(f"Demo page: http://localhost:{args.port}   API docs: http://localhost:{args.port}/docs")
    uvicorn.run("fraud.api:app", host=args.host, port=args.port, reload=False)


def cmd_predict(args):
    from fraud.serving import Predictor, Transaction

    pred = Predictor.load(get_paths().model)
    tx = json.loads(args.json) if args.json else Transaction.model_config["json_schema_extra"]["example"]
    print(json.dumps(pred.predict([Transaction(**tx)])[0].model_dump(), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fraud", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def cost_args(sp):
        sp.add_argument("--review-fee", type=float, default=10.0, help="cost of reviewing one flagged transaction ($)")
        sp.add_argument("--chargeback-fee", type=float, default=15.0, help="extra cost of a missed fraud ($)")
        sp.add_argument("--engines", nargs="*", default=None,
                        help="subset of: logistic hist_gb lightgbm xgboost catboost (default: all installed)")

    sp = sub.add_parser("demo", help="run everything on synthetic data")
    sp.add_argument("--n", type=int, default=80_000, help="synthetic transactions")
    sp.add_argument("--trials", type=int, default=6)
    sp.add_argument("--workdir", default=None, help="write outputs somewhere other than the repo")
    cost_args(sp)
    sp.set_defaults(func=cmd_demo)

    sp = sub.add_parser("download", help="download IEEE-CIS from Kaggle")
    sp.set_defaults(func=cmd_download)

    sp = sub.add_parser("train", help="run everything on IEEE-CIS")
    sp.add_argument("--sample-frac", type=float, default=1.0, help="share of cards to use (whole cards are kept)")
    sp.add_argument("--trials", type=int, default=12)
    sp.add_argument("--quick", action="store_true", help="25%% of cards, 4 tuning trials")
    cost_args(sp)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("serve", help="start the API")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("predict", help="score one transaction (JSON) with the saved model")
    sp.add_argument("--json", default=None, help='e.g. \'{"TransactionAmt": 500, "ProductCD": "C"}\'')
    sp.set_defaults(func=cmd_predict)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
