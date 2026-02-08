import json 

from pathlib import Path
import pickle
from _utils.utils import load_corpus_query_emb, faiss_index
from tqdm import tqdm




def get_topk_for_all_query_chunks(
    faiss_index,
    query_chunk_embeddings,
    corpus_chunk_to_doc,
    K=1000
):
    query_embeddings = query_chunk_embeddings.astype("float32")

    # faiss wants (n, dim)
    distances, indices = faiss_index.search(query_embeddings, K)

    all_results = []
    for q_idx in tqdm(len(query_embeddings)):
        chunk_ids = indices[q_idx]
        scores = distances[q_idx]

        docs = [corpus_chunk_to_doc[c_id] for c_id in chunk_ids]

        all_results.append({
            "query_chunk_id": q_idx,
            "corpus_chunk_ids": chunk_ids.tolist(),
            "scores": scores.tolist(),
            "docs": docs,
        })

    return all_results


def main ():

    cache_dir = Path("./splade_cache")


    out = load_corpus_query_emb(
        cache_dir=cache_dir,
        splits = ["test"]
    )
    # ----------------------------------------------------
    corpus_chunk_embeddings = out["corpus_chunk_embeddings"]
    corpus_chunk_to_doc = out["corpus_chunk_to_doc"]

    query_chunk_embeddings = out["query_chunk_embeddings"]["test"]
    query_chunk_to_query = out["query_chunk_to_query"]["test"]

    idx_to_appno = pickle.load(open(cache_dir / "test_idx_to_appno.pickle", "rb"))

    index = faiss_index(corpus_chunk_embeddings)

    print("✅ Faiss index built.")
    all_results = get_topk_for_all_query_chunks(
        faiss_index=index,
        query_chunk_embeddings=query_chunk_embeddings,
        corpus_chunk_to_doc=corpus_chunk_to_doc,
        K=5000
    )

    pickle.dump(all_results, open(cache_dir / Path("exp4") / "chunk_level_rankings.pickle", "wb"))
    print("✅ Saved chunk-level rankings.", cache_dir / Path("exp4") / "chunk_level_rankings.pickle")






if __name__ == "__main__":
    main()