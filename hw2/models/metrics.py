import numpy as np
def ndcg_at_k(ranked, targets, k=10):
    if not targets: return None
    d = sum(1 / np.log2(i + 2) for i, x in enumerate(ranked[:k]) if x in targets)
    return d / sum(1 / np.log2(i + 2) for i in range(min(k, len(targets))))
def recall_at_k(ranked, targets, k=10):
    return len(set(ranked[:k]) & targets) / len(targets) if targets else None
def evaluate(recs, targets, k=10):
    """recs: uid->list, targets: uid->set (все допустимые цели, в т.ч. не попавшие в списки)."""
    n = [ndcg_at_k(recs.get(u, []), t, k) for u, t in targets.items() if t]
    r = [recall_at_k(recs.get(u, []), t, k) for u, t in targets.items() if t]
    return {'NDCG@10': float(np.mean(n)), 'Recall@10': float(np.mean(r)), 'users': len(n)}
def group_ndcg(df, group_cols, score_col, label_col='y', k=10):
    v = []
    for _, g in df.groupby(group_cols):
        if g[label_col].sum() == 0 or len(g) < 2: continue
        v.append(ndcg_at_k(list(g.sort_values(score_col, ascending=False).index), set(g.index[g[label_col] > 0]), k))
    return float(np.mean(v)) if v else float('nan'), len(v)
