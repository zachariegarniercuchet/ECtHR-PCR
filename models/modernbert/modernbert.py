from _utils.utils import parse_date, data_loading, normalize_text_field, corpus_preparation, queries_preparation, faiss_index, retrieve_with_preembedded_queries, aggregate_chunk_embeddings
from _utils.encoding_helper import corpus_and_query_encoding_chunked
import argparse

from pathlib import Path
import pandas as pd
import numpy as np
import pickle
from transformers import AutoModel, AutoTokenizer
import torch



#---------------------------------------------------------------------
#--------                MODEL loading                        --------
#---------------------------------------------------------------------
def model_loading():
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    # ═══════════════════════════════════════════════════════
    # LOAD MODERNBERT FROM CACHE
    # ═══════════════════════════════════════════════════════

    print("=" * 70)
    print("LOADING MODERNBERT MODEL FROM CACHE")
    print("=" * 70)

    # ModernBERT model name
    model_name = 'answerdotai/ModernBERT-large'  # or 'answerdotai/ModernBERT-base'
    
    print(f"\n📁 Loading {model_name} from cache\n")

    # Load tokenizer and model from cache
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=True  # Only use cached files, no internet access
    )

    model = AutoModel.from_pretrained(  # Note: AutoModel, not AutoModelForMaskedLM
        model_name,
        local_files_only=True
    ).to(device)

    print("✅ ModernBERT model loaded successfully!\n")

    return model, tokenizer


def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Run SPLADE retrieval with different aggregation strategies')
    parser.add_argument('--strategy', type=str, default='sum', 
                        choices=['sum', 'max', 'mean'],
                        help='Aggregation strategy for chunk embeddings (default: sum)')
    parser.add_argument('--cache_dir', type=str, default='./modernbert_cache/test',
                        help='Directory for caching results (default: ./modernbert_cache/test)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for encoding (default: 64)')
    parser.add_argument('--max_tokens', type=int, default=8192,
                        help='Maximum tokens per chunk (default: 8192)')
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
    out = corpus_and_query_encoding_chunked(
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


