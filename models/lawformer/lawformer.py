import os
from transformers import LongformerModel, LongformerTokenizer
import torch

from _utils.encoding_helper import corpus_and_query_encoding_chunked
from _utils.utils import aggregate_chunk_embeddings, data_loading, corpus_preparation, queries_preparation, faiss_index, retrieve_with_preembedded_queries

import argparse

def model_loading():
    """
    Load Lawformer model for Chinese legal long documents.
    Lawformer is based on Longformer architecture with Chinese legal pre-training.
    """
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    # ═══════════════════════════════════════════════════════
    # LOAD LAWFORMER (LONGFORMER) FROM GIT CLONE
    # ═══════════════════════════════════════════════════════

    print("=" * 70)
    print("LOADING LAWFORMER MODEL")
    print("=" * 70)

    # Direct path to your git clone
    model_path = "/home/zagar/scratch/models/Lawformer"
    print(f"\n📁 Loading from: {model_path}\n")

    # Check if path exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")

    # Load tokenizer and model - Lawformer is a Longformer model
    print("Loading LongformerTokenizer...")
    tokenizer = LongformerTokenizer.from_pretrained(
        model_path, 
        local_files_only=True
    )
    
    print("Loading LongformerModel...")
    model = LongformerModel.from_pretrained(
        model_path, 
        local_files_only=True,
        dtype=torch.float16  # Updated syntax (not torch_dtype)
    ).to(device)
    
    print("✅ Lawformer loaded successfully in FP16!\n")

    # ═══════════════════════════════════════════════════════
    # MODEL INFORMATION
    # ═══════════════════════════════════════════════════════
    
    print("=" * 70)
    print("MODEL SPECIFICATIONS")
    print("=" * 70)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📊 Total Parameters: {total_params:,}")
    print(f"   └─ Trainable: {trainable_params:,}")
    print(f"   └─ Non-trainable: {total_params - trainable_params:,}")
    print(f"   └─ Size: ~{total_params * 2 / 1e9:.2f} GB (FP16)")
    
    # Model configuration
    config = model.config
    
    print(f"\n🔧 Model Configuration:")
    print(f"   ├─ Model Type: {config.model_type}")
    print(f"   ├─ Vocabulary Size: {config.vocab_size:,}")
    print(f"   ├─ Hidden Size (Embedding Dim): {config.hidden_size}")
    print(f"   ├─ Number of Layers: {config.num_hidden_layers}")
    print(f"   ├─ Number of Attention Heads: {config.num_attention_heads}")
    print(f"   ├─ Intermediate Size: {config.intermediate_size:,}")
    print(f"   ├─ Max Position Embeddings: {config.max_position_embeddings:,}")
    print(f"   └─ Attention Window: {config.attention_window}")
    
    # Tokenizer info
    print(f"\n📝 Tokenizer Information:")
    print(f"   ├─ Model Max Length: {tokenizer.model_max_length:,}")
    print(f"   ├─ Vocab Size: {len(tokenizer):,}")
    print(f"   ├─ Special Tokens: {tokenizer.all_special_tokens}")
    print(f"   └─ Padding Side: {tokenizer.padding_side}")
    
    # Memory info
    if device == 'cuda':
        print(f"\n💾 GPU Memory:")
        print(f"   ├─ Allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
        print(f"   └─ Cached: {torch.cuda.memory_reserved(0) / 1e9:.2f} GB")
    
    print("\n" + "=" * 70)
    print("MODEL STATUS: ✅ PRE-TRAINED WEIGHTS LOADED")
    print("=" * 70)
    print("\nℹ️  Lawformer is pre-trained on Chinese legal documents.")
    print("   You can use it directly for embeddings without fine-tuning.")
    print("   It supports long documents up to 4096 tokens.\n")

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
    parser = argparse.ArgumentParser(description='Run lawformer retrieval with different aggregation strategies')
    parser.add_argument('--strategy', type=str, default='sum', 
                        choices=['sum', 'max', 'mean'],
                        help='Aggregation strategy for chunk embeddings (default: sum)')
    parser.add_argument('--cache_dir', type=str, default='./lawformer_cache',
                        help='Directory for caching results (default: ./lawformer_cache)')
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

    return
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