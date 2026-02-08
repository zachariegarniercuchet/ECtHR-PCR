import torch
from _utils.utils import aggregate_chunk_embeddings, faiss_index, retrieve_with_preembedded_queries, load_corpus_query_emb, data_loading
import json 

import argparse
from pathlib import Path





def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Run SPLADE retrieval with different aggregation strategies')
    parser.add_argument('--strategy', type=str, default='sum', 
                        choices=['sum', 'max', 'mean'],
                        help='Aggregation strategy for chunk embeddings (default: sum)')
    parser.add_argument('--cache_dir', type=str, default='./legalbert_cache/test',
                        help='Directory for caching results (default: ./legalbert_cache/test)')

    parser.add_argument('--k', type=int, default=1000,
                        help='Number of top results to retrieve (default: 1000)')

    
    args = parser.parse_args()
    
    cache_dir = Path(args.cache_dir)

    # ---------------- LOADING DATA ----------------------
    dataset, candidate_pool = data_loading()

    # ----------------------------------------------------




    #---------------- LOADING EMBEDDINGS ------------------
    out = load_corpus_query_emb(
        cache_dir=cache_dir,
        splits = ["test"]
    )
    # ----------------------------------------------------




    # ---------------- AGREAGTE THEM ---------------------
    candidate_embeddings, candidate_doc_ids = aggregate_chunk_embeddings(
        out["corpus_chunk_embeddings"], 
        out["corpus_chunk_to_doc"], 
        strategy=args.strategy
    )
    query_embeddings, queries_doc_ids = aggregate_chunk_embeddings(
        out["query_chunk_embeddings"]["test"], 
        out["query_chunk_to_query"]["test"], 
        strategy=args.strategy
    )
    # ----------------------------------------------------





    index = faiss_index(candidate_embeddings)


    with open("./data/appno_to_id.json", "r", encoding="utf-8") as f:
        appno_to_id = json.load(f)



    top_k_results = retrieve_with_preembedded_queries(
        query_embeddings=query_embeddings,
        index=index,
        candidate_pool=candidate_pool,
        split=dataset["test"],
        k=args.k,
        filter_by_date=True,
        output_path=f"{cache_dir}/prediction_{args.strategy}_{args.k}.csv",
        appno_to_id = None
    )

if __name__ == "__main__":
    main()