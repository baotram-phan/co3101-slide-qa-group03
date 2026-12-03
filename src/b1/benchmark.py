"""Internal DocVQA evaluation. This command is not the official ViDoRe CLI."""
import argparse
import hashlib
import json
from pathlib import Path

from .common import fingerprint, write_json
from .evaluation import evaluate
from .pipeline import build_index


def main():
    from datasets import load_dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".b1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-revision", required=True, help="Hugging Face dataset commit SHA")
    parser.add_argument("--model-revision")
    parser.add_argument("--method", choices=["bm25", "e5", "colsmol"], required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Chọn tên file kết quả mới.")
    dataset_name = "vidore/docvqa_test_subsampled"
    rows = load_dataset(dataset_name, split="test", revision=args.dataset_revision)
    document_key = fingerprint({"dataset": dataset_name, "revision": args.dataset_revision})
    folder = args.root / "documents" / document_key
    folder.mkdir(parents=True, exist_ok=True)
    pages, queries, qrels, image_hashes = {}, {}, {}, {}
    for row in rows:
        pid, qid = str(row["image_filename"]), str(row["questionId"])
        image = row["image"].convert("RGB")
        digest = hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()
        if pid in image_hashes and image_hashes[pid] != digest:
            raise ValueError(f"Mã trang {pid} có nhiều ảnh khác nhau.")
        if pid not in pages:
            path = folder / f"{len(pages):05d}.png"
            image.save(path)
            pages[pid] = {"page_id": pid, "pdf_page": None, "image": str(path.resolve())}
            image_hashes[pid] = digest
        if qid in queries and queries[qid] != row["query"]:
            raise ValueError(f"Mã câu {qid} có nhiều câu hỏi.")
        queries[qid] = row["query"]
        qrels.setdefault(qid, set()).add(pid)
    manifest = {"document_key": document_key, "pages": list(pages.values()),
                "dataset": dataset_name, "revision": args.dataset_revision}
    write_json(folder / "manifest.json", manifest)
    retriever, config = build_index(manifest, args.root, args.method, "eng", args.device, args.model_revision)
    result = evaluate(retriever, queries, qrels, dataset_name, args.method, args.device)
    result["evaluation_protocol"] = "internal_question_id_binary_page_relevance"
    result["dataset_revision"] = args.dataset_revision
    result["run_config"] = config
    write_json(args.out, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
