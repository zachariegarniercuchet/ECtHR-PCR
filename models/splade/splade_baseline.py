from pathlib import Path
import pandas as pd
import numpy as np
import pickle
import faiss
from transformers import AutoModelForMaskedLM, AutoTokenizer
import torch
import os
from _utils.utils import parse_date
from tqdm import tqdm

from _utils.encoding_helper import corpus_and_query_encoding_chunked_splade, aggregate_chunk_embeddings

import argparse


#---------------------------------------------------------------------
#--------               Data loading                          --------
#---------------------------------------------------------------------
def data_loading():
    splits = ["train", "val", "test"]
    dataset = {
        split : pd.read_csv(f"data/{split}.csv") for split in splits
    }

    candidate_pool = pd.read_csv("data/candidate_pool.csv")

    print("-"*150)
    print("Dataset Test Head :")
    print(dataset["test"].head())
    print("-"*150)
    print("Dataset Candidate Pool Head :")
    print(candidate_pool.head())
    print("-"*150)
    return dataset, candidate_pool


#---------------------------------------------------------------------
#--------                MODEL loading                        --------
#---------------------------------------------------------------------
def model_loading():
    

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    # ═══════════════════════════════════════════════════════
    # LOAD SPLADE FROM CORRECT SNAPSHOT
    # ═══════════════════════════════════════════════════════

    print("=" * 70)
    print("LOADING SPLADE MODEL FROM CACHE")
    print("=" * 70)

    # Use the COMPLETE snapshot (the one with config.json)
    model_path = '/home/zagar/.cache/huggingface/hub/models--naver--splade-cocondenser-ensembledistil/snapshots/49cf4c7b0db5b870a401ddf5e2669993ef3699c7'

    print(f"\n📁 Loading from: {model_path}\n")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True
    )

    model = AutoModelForMaskedLM.from_pretrained(
        model_path,
        local_files_only=True
    ).to(device)

    print("✅ SPLADE model loaded successfully!\n")

    return model, tokenizer


#---------------------------------------------------------------------
#--------                CORPUS Preparation                   --------
#---------------------------------------------------------------------

def normalize_text_field(field):
    """
    Normalize a field that can be:
      - None
      - a plain string
      - a list of strings
      - a string representation of a list (e.g. "['text1', 'text2']")
    and returns a clean concatenated text string.
    """

    if field is None:
        return ""

    # Case 1 — already a string
    if isinstance(field, str):
        # Detect stringified list like "['a','b']"
        if field.startswith("[") and field.endswith("]"):
            try:
                import ast
                parsed = ast.literal_eval(field)  # safely evaluate into list
                if isinstance(parsed, list):
                    return " ".join(str(x) for x in parsed)
            except Exception:
                pass
        return field.strip()

    # Case 2 — list of strings
    if isinstance(field, list):
        return " ".join(str(x) for x in field if x).strip()

    # Fallback
    return str(field).strip()



def corpus_preparation(candidate_pool, content="full"):
    candidate_corpus = []

    for _, row in candidate_pool.iterrows():
        facts = normalize_text_field(row.get("facts"))
        law   = normalize_text_field(row.get("law"))

        if content == "full":
            text = f"{facts} {law}".strip()
        elif content == "facts":
            text = facts
        elif content == "law":
            text = law
        else:
            raise ValueError("content must be fuill, facts or law")
        
        candidate_corpus.append(text)

    print(f"Prepared {len(candidate_corpus)} documents for the candidate corpus with {content} content.")
    return candidate_corpus

#---------------------------------------------------------------------
#--------                QUERIES Preparation                   --------
#---------------------------------------------------------------------

def queries_preparation(split):
    queries = []

    for _, row in split.iterrows():
        facts = normalize_text_field(row.get("facts"))
        queries.append(facts)

    print(f"Prepared {len(queries)} documents for the queries corpus.")
    return queries




def faiss_index(candidate_embeddings):

    print("Embeddings shape before FAISS:", candidate_embeddings.shape)
    assert len(candidate_embeddings.shape) == 2, "Embeddings must be 2D (num_docs, dim)"

    # Ensure embeddings are numpy array and handle different input types
    if hasattr(candidate_embeddings, 'numpy'):
        candidate_dense = candidate_embeddings.numpy()
    else:
        candidate_dense = np.array(candidate_embeddings)
        
    print(f"Candidate embeddings shape (dense): {candidate_dense.shape}")

    # Optional: normalize embeddings for cosine similarity search
    faiss.normalize_L2(candidate_dense)

    # Build FAISS index for inner product (cosine similarity after normalization)
    embedding_dim = candidate_dense.shape[1]
    index = faiss.IndexFlatIP(embedding_dim)  # inner product
    print(f"✅ FAISS index created: {index.is_trained=}")

    # Add candidate embeddings to index
    index.add(candidate_dense)
    print(f"✅ {index.ntotal} documents added to FAISS index")

    return index



def retrieve_with_preembedded_queries(
    query_embeddings,
    index,
    candidate_pool,
    split, 
    k=1000,
    filter_by_date=False,
    output_path = "test_with_predictions.csv"
):
    """
    Retrieve top-k candidates for *already embedded* queries.
    
    Args:
        query_embeddings: np.ndarray (num_queries, dim)
        index: FAISS index (already built with candidate embeddings)
        candidate_pool: df with columns ["appno", "date"]
        k: number of results to keep
        query_dates: list of datetime64 (same length as query_embeddings)
        filter_by_date: bool
        
    Returns:
        A list[list[str]] = retrieved appnos for each query
    """

    print("🔍 Running FAISS retrieval...")
    assert len(query_embeddings.shape) == 2, "query_embeddings must be 2D"

    # Normalize queries for cosine similarity (FAISS IP index)
    query_dense = np.array(query_embeddings, dtype=np.float32)
    faiss.normalize_L2(query_dense)

    num_cands = len(candidate_pool)
    print(f"➡️ Candidate count: {num_cands}")

    # Run FAISS search
    D, I = index.search(query_dense, num_cands)   # retrieve all, filter later

    # Map candidates → appno
    candidate_appnos = candidate_pool["appno"].values

    # Optional date parsing
    if filter_by_date:
        print("📅 Applying date filtering...")
        cand_dates_np = np.array(
            candidate_pool["date"].apply(lambda x: parse_date(x) or np.datetime64("1900-01-01")),
            dtype="datetime64[ns]"
        )
        query_dates_np = np.array(
            split["date"].apply(lambda x: parse_date(x) or np.datetime64("1900-01-01")), dtype="datetime64[ns]")

    all_results = []

    for qi in range(len(query_dense)):
        if filter_by_date:
            q_date = query_dates_np[qi]
            retrieved_dates = cand_dates_np[I[qi]]

            # Filter strictly before query date
            valid_mask = retrieved_dates < q_date
            valid_indices = I[qi][valid_mask]
        else:
            valid_indices = I[qi]

        # Keep top-k
        top_k = valid_indices[:k]
        retrieved_appnos = candidate_appnos[top_k]
        all_results.append(retrieved_appnos.tolist())

    print(f"✅ Retrieval complete for {len(all_results)} queries")

    # Add predictions to dataframe
    split["prediction"] = all_results
    
    # Save results
    split.to_csv(output_path, index=False)
    print(f"✅ Extended test set saved to {output_path}")
    print(f"📊 Processed {len(split)} queries with top-{k} retrievals (date-filtered)")


    return all_results



def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Run SPLADE retrieval with different aggregation strategies')
    parser.add_argument('--strategy', type=str, default='sum', 
                        choices=['sum', 'max', 'mean'],
                        help='Aggregation strategy for chunk embeddings (default: sum)')
    parser.add_argument('--cache_dir', type=str, default='./splade_cache/test',
                        help='Directory for caching results (default: ./splade_cache/test)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for encoding (default: 64)')
    parser.add_argument('--max_tokens', type=int, default=512,
                        help='Maximum tokens per chunk (default: 512)')
    parser.add_argument('--k', type=int, default=1000,
                        help='Number of top results to retrieve (default: 1000)')
    parser.add_argument('--content', type=str, default="full",
                        help='Content for the corpus encoding (default: full)')
    
    args = parser.parse_args()
    
    cache_dir = args.cache_dir

    dataset, candidate_pool = data_loading()
    model, tokenizer = model_loading()
    candidate_corpus = corpus_preparation(candidate_pool, content = args.content)
    test_query_texts = queries_preparation(dataset["test"])

    ### ENCODING TIME ###
    out = corpus_and_query_encoding_chunked_splade(
        model=model, 
        tokenizer=tokenizer,
        candidate_corpus=candidate_corpus,
        queries=test_query_texts,
        candidate_pool=candidate_pool,
        max_tokens=args.max_tokens, 
        batch_size=args.batch_size,
        cache_dir=cache_dir
    )
    
    candidate_embeddings, candidate_doc_ids = aggregate_chunk_embeddings(
        out["corpus_chunk_embeddings"], 
        out["corpus_chunk_to_doc"], 
        strategy=args.strategy
    )
    query_embeddings, queries_doc_ids = aggregate_chunk_embeddings(
        out["query_chunk_embeddings"], 
        out["query_chunk_to_query"], 
        strategy=args.strategy
    )

    index = faiss_index(candidate_embeddings)

    top_k_results = retrieve_with_preembedded_queries(
        query_embeddings=query_embeddings,
        index=index,
        candidate_pool=candidate_pool,
        split=dataset["test"],
        k=args.k,
        filter_by_date=True,
        output_path=f"{cache_dir}/prediction_{args.strategy}.csv"
    )

if __name__ == "__main__":
    main()



