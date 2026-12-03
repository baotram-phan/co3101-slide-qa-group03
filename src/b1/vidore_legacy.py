"""Optional adapters for the official ViDoRe v5 QA evaluator."""
import argparse
from importlib.metadata import version
from pathlib import Path

from .common import fingerprint, write_json
from .data import ocr_image
from .retrievers import tokenize


def main():
    import torch
    from datasets import load_dataset
    from rank_bm25 import BM25Okapi
    from vidore_benchmark.evaluation.vidore_evaluators import ViDoReEvaluatorQA
    from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever
    from vidore_benchmark.retrievers.bm25_retriever import BM25Retriever
    from vidore_benchmark.retrievers.colidefics3_retriever import ColIdefics3Retriever

    if version("vidore-benchmark") != "5.0.0":
        raise ValueError("Adapter này viết cho vidore-benchmark==5.0.0.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["bm25", "e5", "colsmol"], required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--root", type=Path, default=Path(".b1"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Chọn file đầu ra mới.")

    class GroupBM25(BM25Retriever):
        def __init__(self):
            BaseVisionRetriever.__init__(self, use_visual_embedding=False)

        def get_scores_bm25(self, queries, passages):
            index = BM25Okapi([tokenize(text) for text in passages], k1=1.5, b=.75)
            import numpy as np
            return torch.from_numpy(np.stack([index.get_scores(tokenize(q)) for q in queries]))

    class GroupE5(BaseVisionRetriever):
        def __init__(self):
            super().__init__(use_visual_embedding=False)
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("intfloat/multilingual-e5-small",
                                            device=args.device, revision=args.model_revision)

        def forward_queries(self, queries, batch_size, **kwargs):
            return list(self.model.encode(["query: " + q for q in queries],
                        batch_size=batch_size, normalize_embeddings=True, convert_to_tensor=True).cpu())

        def forward_passages(self, passages, batch_size, **kwargs):
            return list(self.model.encode(["passage: " + p for p in passages],
                        batch_size=batch_size, normalize_embeddings=True, convert_to_tensor=True).cpu())

        def get_scores(self, query_embeddings, passage_embeddings, batch_size=None):
            return torch.stack(list(query_embeddings)) @ torch.stack(list(passage_embeddings)).T

    class GroupColSmol(ColIdefics3Retriever):
        def __init__(self):
            BaseVisionRetriever.__init__(self, use_visual_embedding=True)
            from colpali_engine.models import ColIdefics3, ColIdefics3Processor
            self.device, self.num_workers = args.device, 0
            self.processor = ColIdefics3Processor.from_pretrained(
                "vidore/colSmol-500M", revision=args.model_revision)
            self.model = ColIdefics3.from_pretrained(
                "vidore/colSmol-500M", revision=args.model_revision,
                torch_dtype=torch.float16 if args.device.startswith("cuda") else torch.float32,
                attn_implementation="eager",
            ).to(args.device).eval()

    dataset_name = "vidore/docvqa_test_subsampled"
    dataset = load_dataset(dataset_name, split="test", revision=args.dataset_revision)
    if args.method != "colsmol":
        folder = args.root / "legacy_ocr" / fingerprint({"dataset": dataset_name, "revision": args.dataset_revision})
        folder.mkdir(parents=True, exist_ok=True)
        texts = []
        for row in dataset:
            # The cache uses image content, avoiding collisions across filenames.
            image = row["image"].convert("RGB")
            import hashlib
            key = hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()
            text_path = folder / f"{key}.txt"
            if not text_path.exists():
                image_path = folder / f"{key}.png"
                image.save(image_path)
                text = ocr_image(image_path, "eng")
                temporary = text_path.with_suffix(".tmp")
                temporary.write_text(text, encoding="utf-8")
                temporary.replace(text_path)
            texts.append(text_path.read_text(encoding="utf-8"))
        if "text_description" in dataset.column_names:
            dataset = dataset.remove_columns("text_description")
        dataset = dataset.add_column("text_description", texts)
    retriever = {"bm25": GroupBM25, "e5": GroupE5, "colsmol": GroupColSmol}[args.method]()
    scores = ViDoReEvaluatorQA(retriever).evaluate_dataset(
        ds=dataset, batch_query=1, batch_passage=1, batch_score=8,
    )
    write_json(args.out, {"protocol": "official_vidore_v5_QA_evaluator",
                         "package_version": version("vidore-benchmark"),
                         "dataset": dataset_name, "dataset_revision": args.dataset_revision,
                         "method": args.method, "model_revision": args.model_revision,
                         "device": args.device, "metrics": scores})
    print(scores)


if __name__ == "__main__":
    main()
