import os
from transformers import AutoModel, AutoTokenizer
import torch

from _utils.encoding_helper import corpus_and_query_encoding_chunked
from _utils.utils import aggregate_chunk_embeddings, data_loading, corpus_preparation, queries_preparation, faiss_index, retrieve_with_preembedded_queries

import argparse



def model_loading():
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    print("=" * 70)
    print("LOADING DELTA_EN MODEL")
    print("=" * 70)

    model_path = "/home/zagar/scratch/models/DELTA_EN"
    print(f"\n📁 Loading from: {model_path}\n")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device)

    print("✅ DELTA_EN loaded successfully\n")

    # ═══════════════════════════════════════════════════════
    # EXTRA DEBUG INFO
    # ═══════════════════════════════════════════════════════

    print("\n📊 Model Specifications")
    print("-" * 70)

    # Embedding dimension
    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size:
        print(f"• Hidden size (embedding dim): {hidden_size}")

    # Max input length
    max_length = getattr(model.config, "max_position_embeddings", None)
    if max_length:
        print(f"• Max sequence length: {max_length}")

    # Model type
    model_type = getattr(model.config, "model_type", None)
    if model_type:
        print(f"• Model type: {model_type}")

    # Number of parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"• Total parameters: {total_params:,}")
    print(f"• Trainable parameters: {trainable_params:,}")

    # Tokenizer vocab size
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size:
        print(f"• Tokenizer vocab size: {vocab_size}")

    # Dtype
    first_param = next(model.parameters())
    print(f"• Model dtype: {first_param.dtype}")

    print("-" * 70 + "\n")

    return model, tokenizer




def main():

    """
    📊 Model Specifications
    ----------------------------------------------------------------------
    • Hidden size (embedding dim): 768
    • Max sequence length: 512
    • Model type: bert
    • Total parameters: 109,482,240
    • Trainable parameters: 109,482,240
    • Tokenizer vocab size: 30522
    • Model dtype: torch.float32
    ----------------------------------------------------------------------
    """

    # Set up argument parser
    parser = argparse.ArgumentParser(description='Run DELTA retrieval with different aggregation strategies')
    parser.add_argument('--strategy', type=str, default='sum', 
                        choices=['sum', 'max', 'mean'],
                        help='Aggregation strategy for chunk embeddings (default: sum)')
    parser.add_argument('--cache_dir', type=str, default='./delta_cache',
                        help='Directory for caching results (default: ./delta_cache)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for encoding (default: 64)')
    parser.add_argument('--max_tokens', type=int, default=512,
                        help='Maximum tokens per chunk (default: 512)')
    parser.add_argument('--k', type=int, default=1000,
                        help='Number of top results to retrieve (default: 1000)')
    parser.add_argument('--content', type=str, default="full",
                        help='Content for the corpus encoding (default: full)')
    parser.add_argument('--pool_method', type=str, default="cls",
                        help='Content for the corpus encoding (default: cls)')
    
    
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
        cache_dir=cache_dir,
        pool_method=args.pool_method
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