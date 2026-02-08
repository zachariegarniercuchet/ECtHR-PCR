from datetime import datetime
import numpy as np
import pandas as pd
from collections import defaultdict

import pickle

def parse_date(date_str):
    """Parse date string to datetime object for comparison."""
    if date_str is None:
        return None
    
    # If it's already a datetime
    if isinstance(date_str, datetime):
        return date_str
    
    # Convert to string and try various formats
    s = str(date_str)
    
    # Try common formats
    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y%m%d",
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt)
        except:
            continue
    
    # If just a year, assume Jan 1st
    if len(s) == 4 and s.isdigit():
        return datetime(int(s), 1, 1)
    
    # Extract first date-like pattern (YYYY-MM-DD or similar)
    import re
    match = re.search(r'(\d{4})[/-](\d{1,2})[/-](\d{1,2})', s)
    if match:
        try:
            year, month, day = map(int, match.groups())
            return datetime(year, month, day)
        except:
            pass
    
    return None


#---------------------------------------------------------------------
#--------               Data loading                          --------
#---------------------------------------------------------------------
def data_loading(splits=["train", "val", "test"]):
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
    import faiss

    print("Embeddings shape before FAISS:", candidate_embeddings.shape)
    assert len(candidate_embeddings.shape) == 2, "Embeddings must be 2D (num_docs, dim)"

    # Ensure embeddings are numpy array and handle different input types
    if hasattr(candidate_embeddings, 'numpy'):
        candidate_dense = candidate_embeddings.numpy()
    else:
        candidate_dense = np.array(candidate_embeddings)

    if candidate_dense.dtype != np.float32:
        print(f"🔄 Casting embeddings from {candidate_dense.dtype} to float32 for FAISS...")
        candidate_dense = candidate_dense.astype(np.float32)

    print(f"Candidate embeddings dtype: {candidate_dense.dtype}")
        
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
    output_path = "test_with_predictions.csv",
    appno_to_id = None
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
    import faiss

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

        if appno_to_id:
            all_results.append([appno_to_id[appno] for appno in retrieved_appnos.tolist()])
        else:
            all_results.append(retrieved_appnos.tolist())

    print(f"✅ Retrieval complete for {len(all_results)} queries")

    # Add predictions to dataframe
    split["prediction"] = all_results
    
    # Save results
    split.to_csv(output_path, index=False)
    print(f"✅ Extended test set saved to {output_path}")
    print(f"📊 Processed {len(split)} queries with top-{k} retrievals (date-filtered)")


    return all_results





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




def load_corpus_query_emb(cache_dir, splits=["test"]):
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