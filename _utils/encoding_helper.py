from pathlib import Path
import numpy as np
import pickle
from tqdm import tqdm
from collections import defaultdict
import torch
import numpy as np
import torch.nn.functional as F


#---------------------------------------------------------------------
#--------  CORPUS ENCODING with BGE m3 - truncated method     --------
#---------------------------------------------------------------------
def corpus_encoding(model, candidate_corpus, candidate_pool):
    # Cache directory
    bge_cache_dir = Path("./bge_cache")
    bge_cache_dir.mkdir(exist_ok=True)

    # Define the path for the cached embeddings file
    candidate_embeddings_path = bge_cache_dir / "candidate_embeddings.npy"
    candidate_appnos_path = bge_cache_dir / "candidate_appnos.pickle"

    # Check if we have cached embeddings
    if candidate_embeddings_path.exists() and candidate_appnos_path.exists():
        print("📦 Loading cached BGE embeddings and appnos...")
        candidate_embeddings = np.load(candidate_embeddings_path)
        with open(candidate_appnos_path, "rb") as f:
            candidate_appnos_array = pickle.load(f)
        print(f"✅ Loaded embeddings with shape: {candidate_embeddings.shape}")
    else:
        print("🔨 Encoding candidate corpus and building cache...")

        # Encode the candidate corpus in batches
        batch_size = 32
        candidate_embeddings = model.encode(candidate_corpus, batch_size=batch_size, show_progress_bar=True)

        # Convert to NumPy array (ensure it's numpy)
        candidate_embeddings = np.array(candidate_embeddings)

        # Save to cache
        print("💾 Saving BGE embeddings and appnos to cache...")
        np.save(candidate_embeddings_path, candidate_embeddings)
        with open(candidate_appnos_path, "wb") as f:
            pickle.dump(candidate_pool["appno"].values, f)

        print(f"✅ Embeddings encoded and cached with shape: {candidate_embeddings.shape}")
    
    return candidate_embeddings



#---------------------------------------------------------------------
#--------  CORPUS ENCODING with BGE m3 - chuncking method     --------
#---------------------------------------------------------------------


def chunk_text_tokenizer(text, tokenizer, max_tokens=8000):
    tokens = tokenizer.encode(text, add_special_tokens=False)  # get token IDs
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk_ids = tokens[i:i+max_tokens]
        chunk_text = tokenizer.decode(chunk_ids)  # convert back to string for encoding
        chunks.append(chunk_text)
    return chunks


def corpus_and_query_encoding_chunked_bge(
    model,
    tokenizer,
    candidate_corpus,
    candidate_pool,
    queries=None,
    max_tokens=8192,                 # BGE-M3 limit
    batch_size=8,                    # BGE-M3 is heavy, reduce batch size
    cache_dir="./bge_cache",
    force_recompute=False,
):
    """
    Chunk and encode a corpus + optionally a list of queries using BGE-M3.
    Saves and loads embeddings from cache.

    Args:
        model: BGE-M3 model (sentence-transformers or HuggingFace)
        tokenizer: its tokenizer
        candidate_corpus: list[str]
        candidate_pool: DataFrame with 'appno'
        queries: list[str] or None
        max_tokens: token limit per chunk (8192 for BGE-M3)
        batch_size: forward batch size
        cache_dir: directory for saving cache
        force_recompute: ignore cache and recompute
    """

    from pathlib import Path
    import numpy as np
    import pickle
    from tqdm import tqdm

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True)

    # --------------------- BGE FORWARD FN ---------------------
    def bge_forward_fn(texts):
        """
        Encode texts → dense embeddings
        Works with both:
            - sentence-transformers models
            - HuggingFace models with .encode()
        """
        embs = model.encode(
            texts,
            batch_size=len(texts),
            show_progress_bar=False,
            normalize_embeddings=False   # FAISS normalize later
        )
        return np.array(embs)

    # ======================= HELPERS ==========================
    def chunk_text(text):
        """
        Tokenize then split into 8192 token chunks.
        """
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        for i in range(0, len(token_ids), max_tokens):
            ids = token_ids[i:i + max_tokens]
            chunks.append(tokenizer.decode(ids))
        return chunks

    def encode_chunks(all_chunks, emb_cache_path, force):
        """Encode list of chunks using BGE, with caching."""
        if not force and emb_cache_path.exists():
            print(f"📦 Loading cached embeddings: {emb_cache_path.name}")
            return np.load(emb_cache_path)

        print("⚙️ Encoding chunks with BGE-M3...")
        all_embs = []

        for i in tqdm(range(0, len(all_chunks), batch_size)):
            batch = all_chunks[i:i+batch_size]
            emb = bge_forward_fn(batch)
            all_embs.append(emb)

        emb_matrix = np.vstack(all_embs)
        np.save(emb_cache_path, emb_matrix)

        return emb_matrix

    # ========================== CORPUS ===========================
    print("\n====================== CORPUS PROCESSING ======================")

    corpus_chunk_path = cache_dir / "corpus_chunks.pickle"
    corpus_map_path   = cache_dir / "corpus_chunk_to_doc.pickle"
    corpus_emb_path   = cache_dir / "corpus_chunk_emb.npy"

    if (
        not force_recompute
        and corpus_chunk_path.exists()
        and corpus_map_path.exists()
    ):
        print("📦 Loading cached corpus chunks...")
        all_corpus_chunks = pickle.load(open(corpus_chunk_path, "rb"))
        corpus_chunk_to_doc = pickle.load(open(corpus_map_path, "rb"))
    else:
        print("🔨 Chunking corpus...")
        all_corpus_chunks = []
        corpus_chunk_to_doc = {}
        idx = 0

        for doc_id, text in tqdm(
            zip(candidate_pool["appno"], candidate_corpus),
            total=len(candidate_corpus)
        ):
            chunks = chunk_text(text)
            all_corpus_chunks.extend(chunks)

            for _ in chunks:
                corpus_chunk_to_doc[idx] = doc_id
                idx += 1

        pickle.dump(all_corpus_chunks, open(corpus_chunk_path, "wb"))
        pickle.dump(corpus_chunk_to_doc, open(corpus_map_path, "wb"))

    print(f"📊 Corpus chunks: {len(all_corpus_chunks)}")

    corpus_chunk_embeddings = encode_chunks(
        all_chunks=all_corpus_chunks,
        emb_cache_path=corpus_emb_path,
        force=force_recompute
    )

    # ========================== QUERIES ==========================

    if queries is None:
        print("\n⚠️ No queries provided — returning only corpus.")
        return {
            "corpus_chunk_embeddings": corpus_chunk_embeddings,
            "corpus_chunk_to_doc": corpus_chunk_to_doc,
            "query_chunk_embeddings": None,
            "query_chunk_to_query": None
        }

    print("\n====================== QUERY PROCESSING ======================")

    query_chunk_path = cache_dir / "query_chunks.pickle"
    query_map_path   = cache_dir / "query_chunk_to_query.pickle"
    query_emb_path   = cache_dir / "query_chunk_emb.npy"

    if (
        not force_recompute
        and query_chunk_path.exists()
        and query_map_path.exists()
    ):
        print("📦 Loading cached query chunks...")
        all_query_chunks = pickle.load(open(query_chunk_path, "rb"))
        query_chunk_to_query = pickle.load(open(query_map_path, "rb"))
    else:
        print("🔨 Chunking queries...")
        all_query_chunks = []
        query_chunk_to_query = {}
        idx = 0

        for qid, text in tqdm(list(enumerate(queries))):
            chunks = chunk_text(text)
            all_query_chunks.extend(chunks)

            for _ in chunks:
                query_chunk_to_query[idx] = qid
                idx += 1

        pickle.dump(all_query_chunks, open(query_chunk_path, "wb"))
        pickle.dump(query_chunk_to_query, open(query_map_path, "wb"))

    print(f"📊 Query chunks: {len(all_query_chunks)}")

    query_chunk_embeddings = encode_chunks(
        all_chunks=all_query_chunks,
        emb_cache_path=query_emb_path,
        force=force_recompute
    )

    return {
        "corpus_chunk_embeddings": corpus_chunk_embeddings,
        "corpus_chunk_to_doc": corpus_chunk_to_doc,
        "query_chunk_embeddings": query_chunk_embeddings,
        "query_chunk_to_query": query_chunk_to_query,
    }




import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle
from collections import defaultdict
import torch
import torch.nn.functional as F


def corpus_and_query_encoding_chunked_splade(
    model,
    tokenizer,
    candidate_corpus,
    candidate_pool,
    queries=None,                        # NEW : list[str] or None
    max_tokens=512,                      # SPLADE hard limit
    batch_size=16,
    cache_dir="./splade_cache",
    force_recompute=False,
):
    """
    Chunk and encode a corpus + optionally a list of queries using SPLADE.
    Returns chunk-level SPLADE embeddings for corpus and queries.

    Args:
        model: HuggingFace SPLADE model (BertForMaskedLM)
        tokenizer: tokenizer for SPLADE
        candidate_corpus: list[str] (documents)
        candidate_pool: DataFrame (must contain 'appno')
        queries: list[str] or None
        max_tokens: max tokens per chunk (512!)
        batch_size: batch size for SPLADE forward
        cache_dir: cache folder
        force_recompute: ignore cache and recompute
    """

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True)

    # --------------------- SPLADE FORWARD FN ---------------------
    def splade_forward_fn(texts):
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            logits = model(**inputs).logits     # (B, L, vocab)

        relu_log = F.relu(torch.log1p(torch.exp(logits)))
        sparse_vec = torch.max(relu_log, dim=1).values   # (B, vocab)

        return sparse_vec.cpu().numpy()

    # ========================== HELPERS ==========================

    def chunk_text(text):
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        for i in range(0, len(token_ids), max_tokens):
            ids = token_ids[i:i+max_tokens]
            chunks.append(tokenizer.decode(ids))
        return chunks

    def encode_chunks(all_chunks, emb_cache_path, force):
        """Encode list of chunks using SPLADE, with caching."""
        if not force and emb_cache_path.exists():
            print(f"📦 Loading cached embeddings: {emb_cache_path.name}")
            return np.load(emb_cache_path)

        print("⚙️ Encoding with SPLADE...")
        all_embs = []
        for i in tqdm(range(0, len(all_chunks), batch_size)):
            batch_texts = all_chunks[i:i+batch_size]
            emb = splade_forward_fn(batch_texts)
            all_embs.append(emb)

        emb_matrix = np.vstack(all_embs)
        np.save(emb_cache_path, emb_matrix)
        return emb_matrix

    # ========================== CORPUS ===========================

    print("\n====================== CORPUS PROCESSING ======================")

    corpus_chunk_path = cache_dir / "corpus_chunks.pickle"
    corpus_map_path   = cache_dir / "corpus_chunk_to_doc.pickle"
    corpus_emb_path   = cache_dir / "corpus_chunk_emb.npy"

    # --- Load cached corpus chunks ---
    if not force_recompute and corpus_chunk_path.exists() and corpus_map_path.exists():
        print("📦 Loading cached corpus chunks...")
        all_corpus_chunks = pickle.load(open(corpus_chunk_path, "rb"))
        corpus_chunk_to_doc = pickle.load(open(corpus_map_path, "rb"))
    else:
        print("🔨 Chunking corpus...")
        all_corpus_chunks = []
        corpus_chunk_to_doc = {}
        idx = 0

        for doc_id, text in tqdm(zip(candidate_pool["appno"], candidate_corpus),
                                 total=len(candidate_corpus)):

            chunks = chunk_text(text)
            all_corpus_chunks.extend(chunks)

            for _ in chunks:
                corpus_chunk_to_doc[idx] = doc_id
                idx += 1

        # Save
        pickle.dump(all_corpus_chunks, open(corpus_chunk_path, "wb"))
        pickle.dump(corpus_chunk_to_doc, open(corpus_map_path, "wb"))

    print(f"📊 Corpus chunks: {len(all_corpus_chunks)}")

    # --- Encode corpus ---
    corpus_chunk_embeddings = encode_chunks(
        all_chunks=all_corpus_chunks,
        emb_cache_path=corpus_emb_path,
        force=force_recompute
    )

    # ========================== QUERIES ==========================

    if queries is None:
        print("\n⚠️ No queries provided — returning only corpus.")
        return {
            "corpus_chunk_embeddings": corpus_chunk_embeddings,
            "corpus_chunk_to_doc": corpus_chunk_to_doc,
            "query_chunk_embeddings": None,
            "query_chunk_to_query": None
        }

    print("\n====================== QUERY PROCESSING ======================")

    query_chunk_path = cache_dir / "query_chunks.pickle"
    query_map_path   = cache_dir / "query_chunk_to_query.pickle"
    query_emb_path   = cache_dir / "query_chunk_emb.npy"

    # --- Load cached queries ---
    if not force_recompute and query_chunk_path.exists() and query_map_path.exists():
        print("📦 Loading cached query chunks...")
        all_query_chunks = pickle.load(open(query_chunk_path, "rb"))
        query_chunk_to_query = pickle.load(open(query_map_path, "rb"))
    else:
        print("🔨 Chunking queries...")
        all_query_chunks = []
        query_chunk_to_query = {}
        idx = 0

        for qid, text in tqdm(list(enumerate(queries))):
            chunks = chunk_text(text)
            all_query_chunks.extend(chunks)

            for _ in chunks:
                query_chunk_to_query[idx] = qid
                idx += 1

        pickle.dump(all_query_chunks, open(query_chunk_path, "wb"))
        pickle.dump(query_chunk_to_query, open(query_map_path, "wb"))

    print(f"📊 Query chunks: {len(all_query_chunks)}")

    # --- Encode queries ---
    query_chunk_embeddings = encode_chunks(
        all_chunks=all_query_chunks,
        emb_cache_path=query_emb_path,
        force=force_recompute
    )

    # ========================== RETURN ==========================

    return {
        "corpus_chunk_embeddings": corpus_chunk_embeddings,
        "corpus_chunk_to_doc": corpus_chunk_to_doc,
        "query_chunk_embeddings": query_chunk_embeddings,
        "query_chunk_to_query": query_chunk_to_query,
    }


def corpus_and_query_encoding_chunked(
    model,
    tokenizer,
    candidate_corpus,
    candidate_pool,
    queries=None,
    max_tokens=512,                  # Legal-BERT limit (BERT standard), 8192 for modernBert
    batch_size=16,                   # Legal-BERT is lighter than BGE-M3. 8 for modernBert, since longer input
    cache_dir="./nert_test_cache",  
    force_recompute=False,
    pool_method="mean"
):
    """
    Chunk and encode a corpus + optionally a list of queries using X-BERT.
    Saves and loads embeddings from cache.

    Args:
        model: X-BERT model (HuggingFace AutoModel)
        tokenizer: X-BERT tokenizer
        candidate_corpus: list[str]
        candidate_pool: DataFrame with 'appno'
        queries: list[str] or None
        max_tokens: token limit per chunk (512 for BERT models, 8192 for Moderbert)
        batch_size: forward batch size
        cache_dir: directory for saving cache
        force_recompute: ignore cache and recompute
    """

    from pathlib import Path
    import numpy as np
    import pickle
    from tqdm import tqdm
    import torch

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # --------------------- X-BERT FORWARD FN ---------------------
    def forward_fn(texts, pool_method = "mean"):
        """
        Encode texts → dense embeddings using Legal-BERT
        Uses mean pooling over token embeddings
        """
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        
        # CLS pooling 
        if pool_method == "cls":
            cls_embeddings = outputs.last_hidden_state[:, 0, :]  
            return cls_embeddings.cpu().numpy()
        
        # Mean pooling
        elif pool_method == "mean":
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state
            
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embeddings = (sum_embeddings / sum_mask).cpu().numpy()

        else:
            raise ValueError("Pooling method not implemented. Must be cls or mean.")
        
        return embeddings

        

    # ======================= HELPERS ==========================
    def chunk_text(text):
        """
        Tokenize then split into 512/ 8192 token chunks.
        """
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        for i in range(0, len(token_ids), max_tokens):
            ids = token_ids[i:i + max_tokens]
            chunks.append(tokenizer.decode(ids))
        return chunks

    def encode_chunks(all_chunks, emb_cache_path, force, pool_method = "mean"):
        """Encode list of chunks using X-BERT, with caching."""
        if not force and emb_cache_path.exists():
            print(f"📦 Loading cached embeddings: {emb_cache_path.name}")
            return np.load(emb_cache_path)

        print("⚙️ Encoding chunks with X-BERT...")
        all_embs = []

        for i in tqdm(range(0, len(all_chunks), batch_size)):
            batch = all_chunks[i:i+batch_size]
            emb = forward_fn(batch, pool_method)
            all_embs.append(emb)

        emb_matrix = np.vstack(all_embs)
        np.save(emb_cache_path, emb_matrix)

        return emb_matrix

    # ========================== CORPUS ===========================
    print("\n====================== CORPUS PROCESSING ======================")

    corpus_chunk_path = cache_dir / "corpus_chunks.pickle"
    corpus_map_path   = cache_dir / "corpus_chunk_to_doc.pickle"
    corpus_emb_path   = cache_dir / "corpus_chunk_emb.npy"

    if (
        not force_recompute
        and corpus_chunk_path.exists()
        and corpus_map_path.exists()
    ):
        print("📦 Loading cached corpus chunks...")
        all_corpus_chunks = pickle.load(open(corpus_chunk_path, "rb"))
        corpus_chunk_to_doc = pickle.load(open(corpus_map_path, "rb"))
    else:
        print("🔨 Chunking corpus...")
        all_corpus_chunks = []
        corpus_chunk_to_doc = {}
        idx = 0

        for doc_id, text in tqdm(
            zip(candidate_pool["appno"], candidate_corpus),
            total=len(candidate_corpus)
        ):
            chunks = chunk_text(text)
            all_corpus_chunks.extend(chunks)

            for _ in chunks:
                corpus_chunk_to_doc[idx] = doc_id
                idx += 1

        pickle.dump(all_corpus_chunks, open(corpus_chunk_path, "wb"))
        pickle.dump(corpus_chunk_to_doc, open(corpus_map_path, "wb"))

    print(f"📊 Corpus chunks: {len(all_corpus_chunks)}")

    corpus_chunk_embeddings = encode_chunks(
        all_chunks=all_corpus_chunks,
        emb_cache_path=corpus_emb_path,
        force=force_recompute,
        pool_method=pool_method
    )

    # ========================== QUERIES ==========================

    if queries is None:
        print("\n⚠️ No queries provided — returning only corpus.")
        return {
            "corpus_chunk_embeddings": corpus_chunk_embeddings,
            "corpus_chunk_to_doc": corpus_chunk_to_doc,
            "query_chunk_embeddings": None,
            "query_chunk_to_query": None
        }

    print("\n====================== QUERY PROCESSING ======================")

    query_chunk_path = cache_dir / "query_chunks.pickle"
    query_map_path   = cache_dir / "query_chunk_to_query.pickle"
    query_emb_path   = cache_dir / "query_chunk_emb.npy"

    if (
        not force_recompute
        and query_chunk_path.exists()
        and query_map_path.exists()
    ):
        print("📦 Loading cached query chunks...")
        all_query_chunks = pickle.load(open(query_chunk_path, "rb"))
        query_chunk_to_query = pickle.load(open(query_map_path, "rb"))
    else:
        print("🔨 Chunking queries...")
        all_query_chunks = []
        query_chunk_to_query = {}
        idx = 0

        for qid, text in tqdm(list(enumerate(queries))):
            chunks = chunk_text(text)
            all_query_chunks.extend(chunks)

            for _ in chunks:
                query_chunk_to_query[idx] = qid
                idx += 1

        pickle.dump(all_query_chunks, open(query_chunk_path, "wb"))
        pickle.dump(query_chunk_to_query, open(query_map_path, "wb"))

    print(f"📊 Query chunks: {len(all_query_chunks)}")

    query_chunk_embeddings = encode_chunks(
        all_chunks=all_query_chunks,
        emb_cache_path=query_emb_path,
        force=force_recompute
    )

    return {
        "corpus_chunk_embeddings": corpus_chunk_embeddings,
        "corpus_chunk_to_doc": corpus_chunk_to_doc,
        "query_chunk_embeddings": query_chunk_embeddings,
        "query_chunk_to_query": query_chunk_to_query,
    }


def corpus_and_query_encoding_chunked_qwen(
    model,
    tokenizer,
    candidate_corpus,
    candidate_pool,
    queries=None,
    max_tokens=8192,                 # Qwen3-Embedding-8B supports up to 8192 tokens
    batch_size=8,                    # Smaller batch for larger model
    cache_dir="./qwen_test_cache",  
    force_recompute=False,
):
    """
    Chunk and encode a corpus + optionally a list of queries using Qwen3-Embedding-8B.
    Saves and loads embeddings from cache.

    Args:
        model: Qwen3-Embedding-8B model (HuggingFace AutoModel)
        tokenizer: Qwen3-Embedding-8B tokenizer
        candidate_corpus: list[str]
        candidate_pool: DataFrame with 'appno'
        queries: list[str] or None
        max_tokens: token limit per chunk (8192 for Qwen3-Embedding-8B)
        batch_size: forward batch size (smaller for 8B model)
        cache_dir: directory for saving cache
        force_recompute: ignore cache and recompute
    """

    from pathlib import Path
    import numpy as np
    import pickle
    from tqdm import tqdm
    import torch
    import torch.nn.functional as F

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # --------------------- QWEN3-EMBEDDING FORWARD FN ---------------------
    def forward_fn(texts):
        """
        Encode texts → dense embeddings using Qwen3-Embedding-8B
        Uses last token pooling (EOS token) and L2 normalization
        """
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Last token pooling (Qwen uses EOS token for embeddings)
        attention_mask = inputs['attention_mask']
        last_hidden_state = outputs.last_hidden_state
        
        # Get the last token position for each sequence
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_state.shape[0]
        
        # Extract embeddings at last token position
        embeddings = last_hidden_state[
            torch.arange(batch_size, device=last_hidden_state.device),
            sequence_lengths
        ]
        
        # L2 normalization (critical for Qwen embeddings)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        return embeddings.cpu().numpy()

    # ======================= HELPERS ==========================
    def chunk_text(text):
        """
        Tokenize then split into 8192 token chunks.
        """
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        for i in range(0, len(token_ids), max_tokens):
            ids = token_ids[i:i + max_tokens]
            chunks.append(tokenizer.decode(ids))
        return chunks

    def encode_chunks(all_chunks, emb_cache_path, force):
        """Encode list of chunks using Qwen3-Embedding-8B, with caching."""
        if not force and emb_cache_path.exists():
            print(f"📦 Loading cached embeddings: {emb_cache_path.name}")
            return np.load(emb_cache_path)

        print("⚙️ Encoding chunks with Qwen3-Embedding-8B...")
        all_embs = []

        for i in tqdm(range(0, len(all_chunks), batch_size)):
            batch = all_chunks[i:i+batch_size]
            emb = forward_fn(batch)
            all_embs.append(emb)

        emb_matrix = np.vstack(all_embs)
        np.save(emb_cache_path, emb_matrix)

        return emb_matrix

    # ========================== CORPUS ===========================
    print("\n====================== CORPUS PROCESSING ======================")

    corpus_chunk_path = cache_dir / "corpus_chunks.pickle"
    corpus_map_path   = cache_dir / "corpus_chunk_to_doc.pickle"
    corpus_emb_path   = cache_dir / "corpus_chunk_emb.npy"

    if (
        not force_recompute
        and corpus_chunk_path.exists()
        and corpus_map_path.exists()
    ):
        print("📦 Loading cached corpus chunks...")
        all_corpus_chunks = pickle.load(open(corpus_chunk_path, "rb"))
        corpus_chunk_to_doc = pickle.load(open(corpus_map_path, "rb"))
    else:
        print("🔨 Chunking corpus...")
        all_corpus_chunks = []
        corpus_chunk_to_doc = {}
        idx = 0

        for doc_id, text in tqdm(
            zip(candidate_pool["appno"], candidate_corpus),
            total=len(candidate_corpus)
        ):
            chunks = chunk_text(text)
            all_corpus_chunks.extend(chunks)

            for _ in chunks:
                corpus_chunk_to_doc[idx] = doc_id
                idx += 1

        pickle.dump(all_corpus_chunks, open(corpus_chunk_path, "wb"))
        pickle.dump(corpus_chunk_to_doc, open(corpus_map_path, "wb"))

    print(f"📊 Corpus chunks: {len(all_corpus_chunks)}")

    corpus_chunk_embeddings = encode_chunks(
        all_chunks=all_corpus_chunks,
        emb_cache_path=corpus_emb_path,
        force=force_recompute
    )

    # ========================== QUERIES ==========================

    if queries is None:
        print("\n⚠️ No queries provided — returning only corpus.")
        return {
            "corpus_chunk_embeddings": corpus_chunk_embeddings,
            "corpus_chunk_to_doc": corpus_chunk_to_doc,
            "query_chunk_embeddings": None,
            "query_chunk_to_query": None
        }

    print("\n====================== QUERY PROCESSING ======================")

    query_chunk_path = cache_dir / "query_chunks.pickle"
    query_map_path   = cache_dir / "query_chunk_to_query.pickle"
    query_emb_path   = cache_dir / "query_chunk_emb.npy"

    if (
        not force_recompute
        and query_chunk_path.exists()
        and query_map_path.exists()
    ):
        print("📦 Loading cached query chunks...")
        all_query_chunks = pickle.load(open(query_chunk_path, "rb"))
        query_chunk_to_query = pickle.load(open(query_map_path, "rb"))
    else:
        print("🔨 Chunking queries...")
        all_query_chunks = []
        query_chunk_to_query = {}
        idx = 0

        for qid, text in tqdm(list(enumerate(queries))):
            chunks = chunk_text(text)
            all_query_chunks.extend(chunks)

            for _ in chunks:
                query_chunk_to_query[idx] = qid
                idx += 1

        pickle.dump(all_query_chunks, open(query_chunk_path, "wb"))
        pickle.dump(query_chunk_to_query, open(query_map_path, "wb"))

    print(f"📊 Query chunks: {len(all_query_chunks)}")

    query_chunk_embeddings = encode_chunks(
        all_chunks=all_query_chunks,
        emb_cache_path=query_emb_path,
        force=force_recompute
    )

    return {
        "corpus_chunk_embeddings": corpus_chunk_embeddings,
        "corpus_chunk_to_doc": corpus_chunk_to_doc,
        "query_chunk_embeddings": query_chunk_embeddings,
        "query_chunk_to_query": query_chunk_to_query,
    }


def aggregate_chunk_embeddings(chunk_embeddings, chunk_to_doc, strategy="mean"):
    """
    Aggregate chunk embeddings into document-level embeddings.

    Args:
        candidate_embeddings: np.array of shape (num_chunks, embedding_dim)
        chunk_to_doc: dict mapping chunk index -> document id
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
