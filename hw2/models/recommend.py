"""i2i-кандидаты: co-occurrence + ALS (вторая часть курса), признаки пар."""
import numpy as np, scipy.sparse as sp
from sklearn.preprocessing import normalize
def als(X, dim, iters, seed, reg=0.1, alpha=20.0):
    """Implicit ALS (Hu et al.) на бинарной матрице user x item, плотные решения по блокам."""
    rng = np.random.RandomState(seed); nu, ni = X.shape
    U = rng.normal(0, .1, (nu, dim)); V = rng.normal(0, .1, (ni, dim)); I = reg * np.eye(dim)
    def step(Xm, F):
        G = F.T @ F; out = np.zeros((Xm.shape[0], dim)); Xm = Xm.tocsr()
        for u in range(Xm.shape[0]):
            s, e = Xm.indptr[u], Xm.indptr[u + 1]; idx = Xm.indices[s:e]
            if len(idx) == 0: continue
            Fi = F[idx]; A = G + alpha * Fi.T @ Fi + I
            out[u] = np.linalg.solve(A, (1 + alpha) * Fi.sum(0))
        return out
    XT = X.T.tocsr()
    for _ in range(iters): U = step(X, V); V = step(XT, U)
    return V
def build_i2i(hist_pos, n_items, cfg):
    """hist_pos: список списков индексов объектов. Возвращает таблицу пар (a, c, rank, cooc, als, pop_a, pop_c)."""
    rows = np.repeat(np.arange(len(hist_pos)), [len(h) for h in hist_pos]); cols = np.concatenate(hist_pos)
    X = sp.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(hist_pos), n_items))
    pop = np.asarray(X.sum(0)).ravel()
    C = (X.T @ X).tocsr(); C.setdiag(0); C.eliminate_zeros()
    d = np.sqrt(np.maximum(pop, 1)); V = normalize(als(X, cfg['als_dim'], cfg['als_iters'], cfg['seed']))
    recs = []
    for a in range(n_items):
        s, e = C.indptr[a], C.indptr[a + 1]; cand = C.indices[s:e]
        if len(cand) == 0: continue
        co = C.data[s:e] / (d[a] * d[cand]); al = V[cand] @ V[a]
        sc = co + 0.5 * al; o = np.argsort(-sc)[:cfg['i2i_k']]
        for r, j in enumerate(o): recs.append((a, cand[j], r, co[j], al[j], pop[a], pop[cand[j]]))
    import pandas as pd
    return pd.DataFrame(recs, columns=['a', 'c', 'rank', 'cooc', 'als', 'pop_a', 'pop_c']), pop
