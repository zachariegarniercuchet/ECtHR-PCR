import pandas as pd
import numpy as np
import faiss
from _utils.utils import parse_date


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


    print(f"📦 FAISS index size: {index.ntotal} embeddings")
    print(f"📐 Embedding dimension: {embedding_dim}")
    print(f"💾 Estimated memory: ~{index.ntotal * embedding_dim * 4 / 1e6:.2f} MB")
    return index

def load_embeddings(path):
    data = np.load(path)
    emb = data["doc_embeddings"].astype(np.float32)
    print(f"✅ Loaded {emb.shape[0]} embeddings of dimension {emb.shape[1]} from {path}")
    return emb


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


    # ------------------------------------------------------------------
    # Diagnostics: embeddings vs dataset sizes
    # ------------------------------------------------------------------
    print("📏 Diagnostic — Shapes and Dataset Sizes")
    print(f"  • #Queries in embeddings:        {query_dense.shape[0]}")
    print(f"  • #Queries in test split:        {len(split)}")
    print(f"  • Candidate embeddings:          {index.ntotal}")
    print(f"  • Candidate pool rows:           {len(candidate_pool)}")

    if query_dense.shape[0] != len(split):
        print("❌ ERROR: query_embeddings count != test split row count")
        print("❌ This will misalign `query_dates_np[qi]`")
        raise ValueError("Mismatch between number of query embeddings and test split rows.")

    if index.ntotal != len(candidate_pool):
        print("❌ ERROR: #candidate embeddings != #rows in candidate_pool")
        raise ValueError("Mismatch between candidate embeddings and candidate pool.")

    # ------------------------------------------------------------------
    # Diagnostics: date fields
    # ------------------------------------------------------------------
    if filter_by_date:
        print("\n📅 Diagnostic — Checking date columns")

        # Check candidate_pool
        if "date" not in candidate_pool.columns:
            raise KeyError("candidate_pool has no 'date' column")
        if "date" not in split.columns:
            raise KeyError("split (queries) has no 'date' column")

        print("  • Example candidate date:", candidate_pool["date"].iloc[0])
        print("  • Example query date:", split["date"].iloc[0])

        # Count missing or unparsable dates
        bad_cand_dates = candidate_pool["date"].apply(lambda x: parse_date(x) is None).sum()
        bad_query_dates = split["date"].apply(lambda x: parse_date(x) is None).sum()

        print(f"  • Unparsable candidate dates: {bad_cand_dates}")
        print(f"  • Unparsable query dates:     {bad_query_dates}")

        if bad_query_dates > 0:
            print("⚠️ Warning: Some query dates cannot be parsed. They will default to 1900-01-01")
        if bad_cand_dates > 0:
            print("⚠️ Warning: Some candidate dates cannot be parsed. They will default to 1900-01-01")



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
    cache_dir = "./fasttext_cache/"
    strategy = "mean"

    # -----------------------------------------------------------
    # Load dataset + candidate pool
    # -----------------------------------------------------------
    dataset, candidate_pool = data_loading()

    # -----------------------------------------------------------
    # Load precomputed SIF embeddings
    # -----------------------------------------------------------
    candidate_embeddings = load_embeddings(f"{cache_dir}/doc_embeddings_mean.npz")
    query_embeddings     = load_embeddings(f"{cache_dir}/query_embeddings_mean.npz")

    # -----------------------------------------------------------
    # Build FAISS index for candidate pool
    # -----------------------------------------------------------
    index = faiss_index(candidate_embeddings)

    # -----------------------------------------------------------
    # Run retrieval
    # -----------------------------------------------------------
    print("🔎 candidate_embeddings:", candidate_embeddings.shape)
    print("🔎 query_embeddings:", query_embeddings.shape)
    top_k_results = retrieve_with_preembedded_queries(
        query_embeddings=query_embeddings,
        index=index,
        candidate_pool=candidate_pool,
        split=dataset["test"],
        k=1000,
        filter_by_date=True,
        output_path=f"{cache_dir}/prediction_{strategy}.csv"
    )

    print("🎉 Pipeline completed successfully!")


if __name__ == "__main__":
    main()