import argparse
import csv
import json
from pathlib import Path

from .common import read_json, write_json
from .data import annotation_agreement, prepare_pdf, read_labels
from .evaluation import compare_runs, evaluate
from .pipeline import build_index, reopen_index


def main():
    parser = argparse.ArgumentParser(prog="b1")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index")
    build.add_argument("pdf", type=Path)
    build.add_argument("--document-id", default="document")
    build.add_argument("--method", choices=["bm25", "e5", "colsmol"], default="bm25")
    build.add_argument("--language", choices=["eng", "vie", "eng+vie"], default="vie")
    build.add_argument("--device", default="cpu")
    build.add_argument("--revision", help="Hugging Face model revision")
    build.add_argument("--dpi", type=int, default=144)
    build.add_argument("--root", type=Path, default=Path(".b1"))
    search = commands.add_parser("search")
    search.add_argument("index_id")
    search.add_argument("query")
    search.add_argument("--root", type=Path, default=Path(".b1"))
    score = commands.add_parser("evaluate")
    score.add_argument("index_id")
    score.add_argument("labels", type=Path)
    score.add_argument("--dataset", required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--root", type=Path, default=Path(".b1"))
    compare = commands.add_parser("compare")
    compare.add_argument("results", nargs="+", type=Path)
    compare.add_argument("--out", type=Path, required=True)
    agreement = commands.add_parser("agreement")
    agreement.add_argument("tram", type=Path)
    agreement.add_argument("loc", type=Path)
    agreement.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "index":
        if not 36 <= args.dpi <= 300:
            parser.error("DPI phải từ 36 đến 300.")
        manifest = prepare_pdf(args.pdf.read_bytes(), args.root, args.document_id, args.dpi)
        _, info = build_index(manifest, args.root, args.method, args.language, args.device, args.revision)
        print(json.dumps(info, ensure_ascii=False, indent=2))
    elif args.command == "search":
        from dataclasses import asdict
        retriever, _ = reopen_index(args.root, args.index_id)
        print(json.dumps([asdict(h) for h in retriever.search(args.query)], ensure_ascii=False, indent=2))
    elif args.command == "evaluate":
        if args.out.exists():
            parser.error("File đầu ra đã có. Chọn tên mới để giữ số liệu cũ.")
        retriever, info = reopen_index(args.root, args.index_id)
        queries, qrels = read_labels(args.labels.read_bytes())
        result = evaluate(retriever, queries, qrels, args.dataset, info["method"],
                          info["settings"]["device"])
        result["run_config"] = info
        write_json(args.out, result)
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    elif args.command == "compare":
        if args.out.exists():
            parser.error("File đầu ra đã có. Chọn tên mới.")
        table = compare_runs([read_json(p) for p in args.results])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(json.dumps(table, ensure_ascii=False, indent=2))
    else:
        if args.out.exists():
            parser.error("File đầu ra đã có. Chọn tên mới.")
        result = annotation_agreement(args.tram.read_bytes(), args.loc.read_bytes())
        write_json(args.out, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
