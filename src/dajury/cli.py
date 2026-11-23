from __future__ import annotations

import argparse
import json
import sys

from dajury.config import load_env
from dajury.data.edos import prepare_dataset
from dajury.data.sampling import build_pilot_set
from dajury.eval.export import export_all
from dajury.openrouter.batch_runner import BatchRunner
from dajury.runner import (
    ExperimentRunner,
    choose_self_consistency_model,
    write_pilot_report,
)


def cmd_data_prepare(args: argparse.Namespace) -> None:
    counts = prepare_dataset(args.dataset)
    print(f"Prepared {args.dataset}: {counts}")


def cmd_data_pilot(args: argparse.Namespace) -> None:
    meta = build_pilot_set()
    print(f"Built pilot set: {meta}")


def cmd_run_stage(args: argparse.Namespace) -> None:
    runner = ExperimentRunner(split=args.split, mode=getattr(args, "mode", "sync"))
    stage = args.stage
    datasets = [args.dataset] if args.dataset else ["edos_a", "tweeteval_irony"]
    for dataset in datasets:
        if stage == "augment":
            runner.run_augment(dataset)
        elif stage == "validate":
            runner.run_validate(dataset)
        elif stage == "jurors":
            runner.run_jurors(dataset)
        elif stage == "baselines":
            runner.run_baselines(dataset)
        elif stage == "aggregate":
            runner.aggregate_da_jury(dataset)
        elif stage == "chair":
            runner.run_chair(dataset)
        elif stage == "ablations":
            runner.derive_ablations(dataset)
        elif stage == "selfconsistency":
            model = args.model or choose_self_consistency_model()
            runner.run_self_consistency(dataset, model)
        else:
            raise ValueError(f"Unknown stage: {stage}")
        print(f"Completed {stage} for {dataset}", flush=True)


def cmd_validate_freeze(args: argparse.Namespace) -> None:
    runner = ExperimentRunner(split="pilot", mode=getattr(args, "mode", "sync"))
    freeze = runner.freeze_validator_on_pilot()
    print(json.dumps({k: freeze[k] for k in ("selected", "thresholds", "rubber_stamp_warning")}, indent=2))


def cmd_run_all(args: argparse.Namespace) -> None:
    runner = ExperimentRunner(split=args.split, mode=args.mode)
    datasets = ["edos_a", "tweeteval_irony"]
    for dataset in datasets:
        runner.run_augment(dataset)
        runner.run_validate(dataset)
        runner.run_jurors(dataset)
        runner.run_baselines(dataset)
        runner.aggregate_da_jury(dataset)
        runner.run_chair(dataset)
        runner.derive_ablations(dataset)
    if args.split == "pilot":
        sc_model = choose_self_consistency_model()
        for dataset in datasets:
            runner.run_self_consistency(dataset, sc_model)
        write_pilot_report()
    else:
        sc_model = choose_self_consistency_model()
        for dataset in datasets:
            runner.run_self_consistency(dataset, sc_model)
    export_all()
    print("Completed full pipeline")


def cmd_batches_poll(args: argparse.Namespace) -> None:
    import json
    from pathlib import Path

    runner = BatchRunner()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    from dajury.types import BatchManifest

    bm = BatchManifest.model_validate(manifest)
    runner.poll(bm)
    results = runner.collect(bm)
    print(f"Collected {len(results)} results; status={bm.status}")


def cmd_eval(args: argparse.Namespace) -> None:
    from dajury.eval.edos_task_bc import export_edos_task_bc

    export_all()
    write_pilot_report()
    export_edos_task_bc()
    print("Evaluation exported to Experiment Results/")


def cmd_paper_assets(args: argparse.Namespace) -> None:
    export_all()
    print("Paper assets exported")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dajury")
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("data")
    data_sub = p_data.add_subparsers(dest="data_cmd", required=True)
    prep = data_sub.add_parser("prepare")
    prep.add_argument("--dataset", choices=["edos_a", "tweeteval_irony"], required=True)
    prep.set_defaults(func=cmd_data_prepare)
    pilot = data_sub.add_parser("pilot")
    pilot.set_defaults(func=cmd_data_pilot)

    p_run = sub.add_parser("run")
    run_sub = p_run.add_subparsers(dest="run_cmd", required=True)
    stage = run_sub.add_parser("stage")
    stage.add_argument("--stage", required=True)
    stage.add_argument("--dataset")
    stage.add_argument("--split", default="test", choices=["test", "pilot"])
    stage.add_argument("--mode", default="sync", choices=["auto", "sync", "batch"])
    stage.add_argument("--model")
    stage.set_defaults(func=cmd_run_stage)
    all_cmd = run_sub.add_parser("all")
    all_cmd.add_argument("--split", default="test", choices=["test", "pilot"])
    all_cmd.add_argument("--mode", default="auto", choices=["auto", "sync", "batch"])
    all_cmd.set_defaults(func=cmd_run_all)

    v_freeze = run_sub.add_parser("validate-freeze")
    v_freeze.add_argument("--mode", default="sync", choices=["auto", "sync", "batch"])
    v_freeze.set_defaults(func=cmd_validate_freeze)

    poll = sub.add_parser("batches")
    poll_sub = poll.add_subparsers(dest="batch_cmd", required=True)
    poll_cmd = poll_sub.add_parser("poll")
    poll_cmd.add_argument("manifest")
    poll_cmd.set_defaults(func=cmd_batches_poll)

    eval_cmd = sub.add_parser("eval")
    eval_sub = eval_cmd.add_subparsers(dest="eval_cmd", required=True)
    all_eval = eval_sub.add_parser("all")
    all_eval.set_defaults(func=cmd_eval)

    assets = sub.add_parser("paper-assets")
    assets.set_defaults(func=cmd_paper_assets)
    return parser


def main(argv: list[str] | None = None) -> None:
    load_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
