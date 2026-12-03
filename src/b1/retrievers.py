import re
import unicodedata

import numpy as np

from .common import rank


def tokenize(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


class BM25:
    def __init__(self, pages):
        from rank_bm25 import BM25Okapi
        self.page_ids = list(pages)
        corpus = [tokenize(text) for text in pages.values()]
        if not any(corpus):
            raise ValueError("OCR không có văn bản để tạo BM25.")
        self.index = BM25Okapi(corpus, k1=1.5, b=0.75)

    def search(self, query, k=5):
        return rank(self.page_ids, self.index.get_scores(tokenize(query)), k)


class E5:
    model_id = "intfloat/multilingual-e5-small"

    def __init__(self, pages, directory, device="cpu", revision=None):
        from sentence_transformers import SentenceTransformer
        self.page_ids = list(pages)
        self.model = SentenceTransformer(self.model_id, device=device, revision=revision)
        self.directory = directory
        path = directory / "vectors.npy"
        if path.exists():
            self.index = np.load(path, allow_pickle=False)
        else:
            self.index = self.model.encode(
                ["passage: " + text for text in pages.values()], batch_size=16,
                normalize_embeddings=True, show_progress_bar=False,
            )
            temporary = directory / "vectors.tmp"
            with temporary.open("wb") as stream:
                np.save(stream, self.index, allow_pickle=False)
            temporary.replace(path)
        if self.index.shape[0] != len(self.page_ids):
            raise ValueError("Số vector E5 không khớp số trang.")

    def search(self, query, k=5):
        vector = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        return rank(self.page_ids, self.index @ vector, k)


class ColSmol:
    model_id = "vidore/colSmol-500M"

    def __init__(self, images, directory, device="cuda:0", revision=None):
        import torch
        from PIL import Image
        from colpali_engine.models import ColIdefics3, ColIdefics3Processor

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("Chưa có GPU CUDA. Dùng --device cpu nếu chấp nhận chạy chậm.")
        self.torch, self.device = torch, device
        self.page_ids = list(images)
        self.processor = ColIdefics3Processor.from_pretrained(self.model_id, revision=revision)
        self.model = ColIdefics3.from_pretrained(
            self.model_id, revision=revision,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            attn_implementation="eager",
        ).to(device).eval()
        self.index = []
        for number, path in enumerate(images.values()):
            cache_path = directory / f"{number:05d}.pt"
            if cache_path.exists():
                vector = torch.load(cache_path, map_location="cpu", weights_only=True)
            else:
                with Image.open(path) as image:
                    vector = self._encode(self.processor.process_images, image.convert("RGB"))
                temporary = cache_path.with_suffix(".tmp")
                torch.save(vector, temporary)
                temporary.replace(cache_path)
            if vector.ndim != 2:
                raise ValueError("Embedding colSmol phải có dạng số token × số chiều.")
            self.index.append(vector)

    def _encode(self, process, value):
        inputs = process([value]).to(self.device)
        with self.torch.inference_mode():
            return self.model(**inputs)[0].detach().cpu()

    def search(self, query, k=5):
        vector = self._encode(self.processor.process_queries, query)
        with self.torch.inference_mode():
            scores = self.processor.score_multi_vector(
                [vector], self.index, batch_size=8, device=self.device,
            )[0].float().tolist()
        return rank(self.page_ids, scores, k)
