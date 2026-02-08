import os
from transformers import AutoModel, AutoTokenizer
import torch

from _utils.encoding_helper import corpus_and_query_encoding_chunked_qwen
from _utils.utils import aggregate_chunk_embeddings, data_loading, corpus_preparation, queries_preparation, faiss_index, retrieve_with_preembedded_queries

import argparse



def model_loading():
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    # ═══════════════════════════════════════════════════════
    # LOAD QWEN3-EMBEDDING-8B FROM GIT CLONE
    # ═══════════════════════════════════════════════════════

    print("=" * 70)
    print("LOADING QWEN3-EMBEDDING-8B MODEL")
    print("=" * 70)

    # Direct path to your git clone
    model_path = "/home/zagar/scratch/models/Qwen3-Embedding-8B"
    print(f"\n📁 Loading from: {model_path}\n")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    
    model = AutoModel.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.float16).to(device)

    print("✅ Qwen3-Embedding-8B loaded successfully in FP16!\n")

    return model, tokenizer



def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Run Qwen retrieval with different aggregation strategies')
    parser.add_argument('--strategy', type=str, default='sum', 
                        choices=['sum', 'max', 'mean'],
                        help='Aggregation strategy for chunk embeddings (default: sum)')
    parser.add_argument('--cache_dir', type=str, default='./qwen_cache',
                        help='Directory for caching results (default: ./qwen_cache)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for encoding (default: 8)')
    parser.add_argument('--max_tokens', type=int, default=32000,
                        help='Maximum tokens per chunk (default: 32000)')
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
    out = corpus_and_query_encoding_chunked_qwen(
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