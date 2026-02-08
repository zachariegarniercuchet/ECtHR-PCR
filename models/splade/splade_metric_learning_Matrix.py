from pathlib import Path
import pandas as pd
import numpy as np
import pickle
from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch
from _utils.utils import parse_date
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple
import random
import ast
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict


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





def load_corpus_train_val_emb(cache_dir="./splade_cache"):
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
    for queries_split in ["train", "val"]:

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
        "train_chunk_embeddings": query_chunk_embeddings["train"],
        "train_chunk_to_query": query_chunk_to_query["train"],
        "val_chunk_embeddings": query_chunk_embeddings["val"],
        "val_chunk_to_query": query_chunk_to_query["val"],
    }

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




def safe_eval_list(x):
    """Convert stringified list to list safely."""
    if isinstance(x, list):
        return x
    if pd.isna(x) or x == "":
        return []
    try:
        return ast.literal_eval(x)
    except Exception:
        return [x]  # fallback: single value as list
    

# ==================== DATASET ====================
class RelevancePairDataset(Dataset):
    """
    Dataset that generates positive and negative query-document pairs.
    """
    def __init__(
        self,
        query_to_pos: Dict[str, List[str]],
        query_emb: Dict[str, np.ndarray],
        doc_emb: Dict[str, np.ndarray],
        negative_ratio: int = 3,
        seed: int = 42
    ):
        """
        Args:
            query_to_pos: Mapping from query_id to list of positive doc_ids
            query_emb: Mapping from query_id to embeddings
            doc_emb: Mapping from doc_id to embeddings
            negative_ratio: Number of negative samples per positive sample
            seed: Random seed for reproducibility
        """
        self.query_to_pos = query_to_pos
        self.query_emb = query_emb
        self.doc_emb = doc_emb
        self.negative_ratio = negative_ratio
        self.all_doc_ids = list(doc_emb.keys())
        
        random.seed(seed)
        np.random.seed(seed)
        
        # Generate all pairs
        self.pairs = self._generate_pairs()
        
    def _generate_pairs(self) -> List[Tuple[str, str, int]]:
        """Generate positive and negative pairs."""
        pairs = []
        
        for query_id, pos_doc_ids in self.query_to_pos.items():
            # Skip if query not in embeddings
            if query_id not in self.query_emb:
                continue
            
            # Add positive pairs
            for pos_doc_id in pos_doc_ids:
                if pos_doc_id in self.doc_emb:
                    pairs.append((query_id, pos_doc_id, 1))  # label=1 for relevant
            
            # Add negative pairs
            num_negatives = len(pos_doc_ids) * self.negative_ratio
            neg_candidates = [d for d in self.all_doc_ids if d not in pos_doc_ids]
            
            if len(neg_candidates) > 0:
                neg_samples = random.sample(
                    neg_candidates, 
                    min(num_negatives, len(neg_candidates))
                )
                for neg_doc_id in neg_samples:
                    pairs.append((query_id, neg_doc_id, 0))  # label=0 for not relevant
        
        # Shuffle pairs
        random.shuffle(pairs)
        return pairs
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query_id, doc_id, label = self.pairs[idx]
        
        query_embedding = torch.tensor(self.query_emb[query_id], dtype=torch.float32)
        doc_embedding = torch.tensor(self.doc_emb[doc_id], dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.float32)
        
        return query_embedding, doc_embedding, label_tensor




# ==================== METRIC LEARNING MODEL ====================
class MetricLearningMatrix(nn.Module):
    """
    Learns a matrix A (vocab_size x vocab_size) to compute:
    similarity = query_emb @ A @ doc_emb.T
    
    Initialized as identity matrix and regularized to stay close to it.
    """
    def __init__(self, vocab_size: int = 30522):
        super(MetricLearningMatrix, self).__init__()
        
        # Initialize as identity matrix
        self.A = nn.Parameter(torch.eye(vocab_size, dtype=torch.float32))
        
        # Store identity for regularization
        self.register_buffer('identity', torch.eye(vocab_size, dtype=torch.float32))
    
    def forward(self, query_emb: torch.Tensor, doc_emb: torch.Tensor) -> torch.Tensor:
        """
        Compute similarity: query_emb @ A @ doc_emb.T
        
        Args:
            query_emb: (batch_size, vocab_size)
            doc_emb: (batch_size, vocab_size)
        Returns:
            similarity: (batch_size,) - similarity scores
        """
        # query_emb: (batch, vocab_size)
        # A: (vocab_size, vocab_size)
        # doc_emb: (batch, vocab_size)
        
        # Compute query @ A
        query_transformed = torch.matmul(query_emb, self.A)  # (batch, vocab_size)
        
        # Compute (query @ A) @ doc.T (element-wise for each pair)
        similarity = (query_transformed * doc_emb).sum(dim=1)  # (batch,)
        
        return similarity
    
    def regularization_loss(self, lambda_reg: float = 0.01) -> torch.Tensor:
        """
        Regularization term to keep A close to identity matrix.
        
        Loss = lambda_reg * ||A - I||_F^2 (Frobenius norm)
        """
        diff = self.A - self.identity
        reg_loss = lambda_reg * torch.sum(diff ** 2)
        return reg_loss
    

# ==================== TRAINING ====================
def train_metric_learning(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 10,
    lr: float = 1e-3,
    lambda_reg: float = 0.01,
    margin: float = 0.5,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    checkpoint_dir: str = './splade_cache/checkpoints'
):
    import os
    os.makedirs(checkpoint_dir, exist_ok=True)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MarginRankingLoss(margin=margin)

    history = {
        'train_loss': [], 'train_acc': [], 'train_reg_loss': [],
        'val_loss': [], 'val_acc': [], 'val_reg_loss': []
    }

    # ===============================================
    #  CHECKPOINT LOADING (RESUME FROM LAST EPOCH)
    # ===============================================
    start_epoch = 0
    best_val_acc = 0.0

    ckpts = [f for f in os.listdir(checkpoint_dir) if f.startswith("metric_checkpoint_epoch_")]
    if ckpts:
        # sort by epoch number
        ckpts.sort(key=lambda x: int(x.split("_")[-1].replace(".pth", "")))
        last_ckpt_path = os.path.join(checkpoint_dir, ckpts[-1])

        print(f"🔄 Found checkpoint: {last_ckpt_path}")
        checkpoint = torch.load(last_ckpt_path, map_location=device)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        history = checkpoint['history']
        start_epoch = checkpoint['epoch']      # resume from next epoch
        best_val_acc = checkpoint.get('val_acc', 0.0)

        print(f"➡️ Resuming from epoch {start_epoch} (best val acc = {best_val_acc:.4f})")
    else:
        print("⏳ No checkpoint found — starting from scratch.")

    # ===================================================
    # TRAINING LOOP (start from start_epoch)
    # ===================================================
    for epoch in range(start_epoch, epochs):
        # ===== Training =====
        model.train()
        train_loss = 0.0
        train_reg_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for query_emb, doc_emb, labels in pbar:
            query_emb = query_emb.to(device)
            doc_emb = doc_emb.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            scores = model(query_emb, doc_emb)

            pos_mask = labels == 1
            neg_mask = labels == 0

            if pos_mask.sum() > 0 and neg_mask.sum() > 0:
                pos_scores_batch = scores[pos_mask]
                neg_scores_batch = scores[neg_mask]

                n_pairs = min(len(pos_scores_batch), len(neg_scores_batch))
                if n_pairs > 0:
                    pos_scores_paired = pos_scores_batch[:n_pairs]
                    neg_scores_paired = neg_scores_batch[:n_pairs]
                    target = torch.ones(n_pairs, device=device)

                    ranking_loss = criterion(pos_scores_paired, neg_scores_paired, target)
                    reg_loss = model.regularization_loss(lambda_reg)
                    loss = ranking_loss + reg_loss

                    loss.backward()
                    optimizer.step()

                    train_loss += ranking_loss.item()
                    train_reg_loss += reg_loss.item()

                    preds = (scores > 0).float()
                    train_correct += (preds == labels).sum().item()
                    train_total += labels.size(0)

                    pbar.set_postfix({
                        'loss': ranking_loss.item(),
                        'reg': reg_loss.item(),
                        'acc': train_correct/train_total if train_total > 0 else 0
                    })

        train_loss /= len(train_loader)
        train_reg_loss /= len(train_loader)
        train_acc = train_correct / train_total if train_total > 0 else 0

        # ===== Validation =====
        model.eval()
        val_loss = 0.0
        val_reg_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for query_emb, doc_emb, labels in val_loader:
                query_emb = query_emb.to(device)
                doc_emb = doc_emb.to(device)
                labels = labels.to(device)

                scores = model(query_emb, doc_emb)

                pos_mask = labels == 1
                neg_mask = labels == 0

                if pos_mask.sum() > 0 and neg_mask.sum() > 0:
                    pos_scores = scores[pos_mask]
                    neg_scores = scores[neg_mask]
                    n_pairs = min(len(pos_scores), len(neg_scores))

                    if n_pairs > 0:
                        ranking_loss = criterion(pos_scores[:n_pairs], neg_scores[:n_pairs],
                                                 torch.ones(n_pairs, device=device))
                        reg_loss = model.regularization_loss(lambda_reg)

                        val_loss += ranking_loss.item()
                        val_reg_loss += reg_loss.item()

                preds = (scores > 0).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_reg_loss /= len(val_loader)
        val_acc = val_correct / val_total if val_total > 0 else 0

        # ===== History =====
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_reg_loss'].append(train_reg_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_reg_loss'].append(val_reg_loss)

        print(f"\nEpoch {epoch+1}/{epochs}:")
        print(f"  Train Loss: {train_loss:.4f}, Reg: {train_reg_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f}, Reg: {val_reg_loss:.4f}, Acc: {val_acc:.4f}")

        # ===== Save checkpoint =====
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'history': history
        }

        ckpt_path = os.path.join(checkpoint_dir, f"metric_checkpoint_epoch_{epoch+1}.pth")
        torch.save(checkpoint, ckpt_path)
        print(f"  💾 Saved: {ckpt_path}")

        # ===== Update best model =====
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(checkpoint_dir, "best_metric_learning.pth")
            torch.save(checkpoint, best_path)
            print("  ⭐ New best model saved!")

    return history



def main():
    cache_dir = Path("./splade_cache/exp_train_classifier")
    strategy = "mean"


    data, candidate_pool = data_loading()




    ### LOADING TIME ###

    out = load_corpus_train_val_emb(
        cache_dir=cache_dir
    )


    ### AGREAGATION ###
    candidate_embeddings, candidate_doc_ids = aggregate_chunk_embeddings(
            out["corpus_chunk_embeddings"], 
            out["corpus_chunk_to_doc"], 
            strategy=strategy
    )
    train_query_embeddings, train_queries_doc_ids = aggregate_chunk_embeddings(
        out["train_chunk_embeddings"], 
        out["train_chunk_to_query"], 
        strategy=strategy
    )

    val_query_embeddings, val_queries_doc_ids = aggregate_chunk_embeddings(
        out["val_chunk_embeddings"], 
        out["val_chunk_to_query"], 
        strategy=strategy
    )


    ### DATASET CREATION ###

    list_columns = ["citations", "prediction"]
    for col in list_columns:
        if col in data["train"].columns:
            data["train"][col] = data["train"][col].apply(safe_eval_list)
        if col in data["val"].columns:
            data["val"][col] = data["val"][col].apply(safe_eval_list)
        
        
            
    print("✅ Columns successfully converted back to lists.")


    train_query_to_pos = {
        qid: pos_id
        for qid, pos_id in zip(data["train"]["appno"],
                            data["train"]["citations"])
    }

    val_query_to_pos = {
        qid: pos_id
        for qid, pos_id in zip(data["val"]["appno"],
                            data["val"]["citations"])
    }


    doc_emb = {
        doc_id: emb for doc_id, emb in zip(candidate_doc_ids, candidate_embeddings)
    }

    train_query_emb = {
        q_id: emb for q_id, emb in zip(train_queries_doc_ids, train_query_embeddings)
    }

    val_query_emb = {
        q_id: emb for q_id, emb in zip(val_queries_doc_ids, val_query_embeddings)
    }



    # 1. Create dataset
    print("Creating train dataset...")
    train_dataset = RelevancePairDataset(
        query_to_pos=train_query_to_pos,
        query_emb=train_query_emb,  # Only train queries
        doc_emb=doc_emb
    )

    print("Creating validation dataset...")
    val_dataset = RelevancePairDataset(
        query_to_pos=val_query_to_pos,
        query_emb=val_query_emb,  # Only val queries
        doc_emb=doc_emb
    )

    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")


    # 2. Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=256, 
        shuffle=True, 
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=256, 
        shuffle=False, 
        num_workers=4
    )

    print("\nInitializing metric learning model...")
    model = MetricLearningMatrix(vocab_size=30522)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    print(f"Matrix size: 30522 x 30522 = {30522*30522:,} parameters")


    print("\nStarting training...")
    history = train_metric_learning(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=90,
        lr=1e-3,
        lambda_reg=0.01,  # Regularization strength
        margin=0.5,       # Margin for ranking loss
        checkpoint_dir='./splade_cache/checkpoints_metric_learning'
    )





if __name__ == "__main__":
    main()