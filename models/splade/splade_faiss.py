
from splade_baseline import faiss_index, retrieve_with_preembedded_queries, data_loading
from pathlib import Path
import pickle
from collections import defaultdict

from pathlib import Path
import pandas as pd
import numpy as np
import pickle
import torch
import os
from _utils.utils import parse_date
import torch
import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm




def load_corpus_query_emb(cache_dir="./splade_cache", splits=["test"]):
    """
    Args:
        cache_dir: cache folder
    """


    def load_chunk(all_chunks, emb_cache_path):
        print(f"📦 Loading cached embeddings: {emb_cache_path.name}")
        return np.load(emb_cache_path)



    corpus_chunk_path = cache_dir / "corpus_chunks.pickle"
    corpus_map_path   = cache_dir / "corpus_chunk_to_doc.pickle"
    corpus_emb_path   = cache_dir / "corpus_chunk_emb.npy"
    print("📦 Loading cached corpus chunks...")
    all_corpus_chunks = pickle.load(open(corpus_chunk_path, "rb"))
    corpus_chunk_to_doc = pickle.load(open(corpus_map_path, "rb"))
        
    corpus_chunk_embeddings = load_chunk(
        all_chunks=all_corpus_chunks,
        emb_cache_path=corpus_emb_path,
    )

    # ========================== TRAIN Queries ==========================
    query_chunk_embeddings = {}
    query_chunk_to_query = {}
    for queries_split in splits:

        query_chunk_path = cache_dir / f"{queries_split}_chunks.pickle"
        query_map_path   = cache_dir / f"{queries_split}_chunk_to_query.pickle"
        query_emb_path   = cache_dir / f"{queries_split}_chunk_emb.npy"

        print("📦 Loading cached query chunks...")
        all_query_chunks = pickle.load(open(query_chunk_path, "rb"))
        query_chunk_to_query[queries_split] = pickle.load(open(query_map_path, "rb"))
        
        query_chunk_embeddings[queries_split] = load_chunk(
            all_chunks=all_query_chunks,
            emb_cache_path=query_emb_path,
        )


    # ========================== RETURN ==========================

    return {
        "corpus_chunk_embeddings": corpus_chunk_embeddings,
        "corpus_chunk_to_doc": corpus_chunk_to_doc,
        "query_chunk_embeddings": query_chunk_embeddings,
        "query_chunk_to_query": query_chunk_to_query
    }


def aggregate_chunk_embeddings(chunk_embeddings, chunk_to_doc, strategy="mean"):
    """
    Aggregate chunk embeddings into document-level embeddings.

    Args:
        candidate_embeddings: np.array of shape (num_chunks, embedding_dim)
        chunk_to_doc: dict mapping chunk index -> document idx
        strategy: str, one of ["mean", "sum", "max"]

    Returns:
        doc_embeddings_matrix: np.ndarray of shape (num_docs, embedding_dim)
        doc_ids: list of document ids in the same order
    """

    # Group chunk embeddings by document
    doc_to_chunks = defaultdict(list)
    for chunk_idx, doc_id in chunk_to_doc.items():
        doc_to_chunks[doc_id].append(chunk_embeddings[chunk_idx])

    doc_embeddings = {}
    print("strategy chosen : ", strategy)
    for doc_id, chunks in doc_to_chunks.items():
        chunks_array = np.vstack(chunks)  # shape (num_chunks, emb_dim)

        

        if strategy == "mean":
            doc_embeddings[doc_id] = np.mean(chunks_array, axis=0)
        elif strategy == "sum" or strategy == "additive":
            doc_embeddings[doc_id] = np.sum(chunks_array, axis=0)
        elif strategy == "max":
            doc_embeddings[doc_id] = np.max(chunks_array, axis=0)
        else:
            raise ValueError(f"Unknown aggregation strategy: {strategy}")

    # Convert to matrix and ordered list of doc_ids
    doc_ids = list(doc_embeddings.keys())
    doc_embeddings_matrix = np.vstack([doc_embeddings[doc_id] for doc_id in doc_ids])

    return doc_embeddings_matrix, doc_ids


def load_cached_embeddings(name: str, cache_dir: Path):
    path = cache_dir / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    print(f"🔄 Loaded cached embeddings: {path}")
    
    # Load to CPU to avoid FAISS CUDA/Numpy issue
    tensor = torch.load(path, map_location="cpu")
    
    # Ensure it is a CPU tensor
    return tensor.cpu()

def main():
    # Set up argument parser

    
    cache_dir = Path("./splade_cache/exp_train_classifier")
    strategy = "mean"
    k = 1000

    data, candidate_pool = data_loading()

    ### LOADING TIME ###

    out = load_corpus_query_emb(
        cache_dir=cache_dir,
        splits = ["test"]
    )

   

    candidate_embeddings = load_cached_embeddings(
        "candidate_emb_metric_88",
        cache_dir
    )


    ### AGREAGATION ###
    query_embeddings, train_queries_doc_ids = aggregate_chunk_embeddings(
        out["query_chunk_embeddings"]["test"], 
        out["query_chunk_to_query"]["test"], 
        strategy=strategy
    )
    

    index = faiss_index(candidate_embeddings)

    top_k_results = retrieve_with_preembedded_queries(
        query_embeddings=query_embeddings,
        index=index,
        candidate_pool=candidate_pool,
        split=data["test"],
        k=k,
        filter_by_date=True,
        output_path=f"{cache_dir}/prediction_{strategy}_88_1000.csv"
    )

if __name__ == "__main__":
    main()

