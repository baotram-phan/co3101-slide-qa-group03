from pathlib import Path
from typing import Literal, Union, List
import faiss
import numpy as np
import json
import torch

def save_index(output_embmat: Union[torch.Tensor, List[torch.Tensor]], output_dir: str, image_paths: list, deck_name: Literal["lec4", "lec8", "lec10"]):
    if isinstance(output_embmat, list):
        embmat = torch.cat(output_embmat, dim = 0)
    else:
        embmat = output_embmat

    if embmat.ndim == 3:
        embmat = embmat.mean(dim = 1)
    
    embmat_np = embmat.detach().cpu().numpy().astype(np.float32)
    embed_dim = embmat_np.shape[1]

    faiss.normalize_L2(embmat_np)
    index = faiss.IndexFlatIP(embed_dim)
    index.add(embmat_np)

    output_path = Path(output_dir) / deck_name
    output_path.mkdir(parents = True, exist_ok = True)
    index_file = output_path / f"{deck_name}.index"
    metadata_file = output_path / f"{deck_name}_metadata.json"
    metadata = {"deck_name":  deck_name, "total_slides": len(embmat_np), "image_paths": image_paths}

    faiss.write_index(index, str(index_file))
    with open(metadata_file, "w", encoding = "utf-8") as meta:
        json.dump(metadata, meta)

    return str(index_file), str(metadata_file)

def search_index(embed_query: torch.Tensor, index_dir: str, deck_name: Literal["lec4", "lec8", "lec10"], top_k: int = 3) -> list[dict]:
    deck_path = Path(index_dir) / deck_name
    index_file = deck_path / f"{deck_name}.index"
    json_file = deck_path / f"{deck_name}_metadata.json"

    index = faiss.read_index(str(index_file))
    with open(json_file, "r", encoding = "utf8") as meta:
        metadata = json.load(meta)

    if embed_query.ndim == 3:
        embed_query = embed_query.mean(dim = 1)
    elif embed_query.ndim == 1:
        embed_query = embed_query.unsqueeze(0)

    query_np = np.ascontiguousarray(embed_query.detach().cpu().numpy().astype(np.float32))
    faiss.normalize_L2(query_np)
    scores, indices = index.search(query_np, top_k)
    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start = 1):
        if idx == -1: 
            continue
        results.append({"rank": rank, "image_path": metadata["image_paths"][idx], "slide_index": int(idx), "score": float(score)})

    return results
    
