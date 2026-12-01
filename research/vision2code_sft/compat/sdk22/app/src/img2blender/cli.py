"""One CLI for data, service, evaluation, export and native NeMo training."""

import argparse
import asyncio
import json
from pathlib import Path

from img2blender.app import build_manager
from img2blender.config import load_config
from img2blender.errors import InfrastructureError
from img2blender.storage import read_json, write_json
from img2blender.tasks import load_tasks


def main():
    parser = argparse.ArgumentParser(prog="img2blender")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "serve"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--tasks", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--config", type=Path, required=True)
    evaluate.add_argument("--episode", required=True)
    evaluate.add_argument("--candidate", required=True)
    export = commands.add_parser("export")
    export.add_argument("--root", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--decisions", type=Path)
    importer = commands.add_parser("import-legacy")
    importer.add_argument("--source", type=Path, required=True)
    importer.add_argument("--output", type=Path, required=True)
    train = commands.add_parser("train")
    train.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "import-legacy":
        from img2blender.data.import_legacy import import_manifest

        print(json.dumps({"tasks": import_manifest(args.source, args.output)}))
        return
    if args.command == "export":
        from img2blender.data.export import export as export_data

        print(json.dumps(export_data(args.root, args.output, args.decisions)))
        return
    if args.command == "train":
        from img2blender.rl.train import main as train_main

        train_main(args.args[1:] if args.args[:1] == ["--"] else args.args)
        return
    config = load_config(args.config)
    config.output.mkdir(parents=True, exist_ok=True)
    manager = build_manager(config)
    identity_file = config.output / "runtime_identity.json"
    if identity_file.exists() and read_json(identity_file)["identity"] != manager.identity:
        raise InfrastructureError("Run directory belongs to another code/config release")
    write_json(
        identity_file, {"config": config.model_dump(mode="json"), "identity": manager.identity}
    )
    if args.command == "serve":
        import uvicorn

        from img2blender.harness.service import create_app

        uvicorn.run(create_app(manager, load_tasks(args.tasks)), host=config.host, port=config.port)
        return
    try:
        if args.command == "generate":
            from img2blender.data.batch import generate

            results = asyncio.run(generate(manager, load_tasks(args.tasks)))
            print(json.dumps(results, ensure_ascii=False))
            if any(row["status"] == "infrastructure_pending" for row in results):
                raise SystemExit(2)
        elif args.command == "evaluate":
            value = asyncio.run(manager.evaluate(args.episode, args.candidate))
            print(json.dumps(value, ensure_ascii=False))
    finally:
        if hasattr(manager.evaluator, "close"):
            manager.evaluator.close()


if __name__ == "__main__":
    main()
