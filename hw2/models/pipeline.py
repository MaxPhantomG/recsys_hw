import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as GB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from .data import split_user
from .recommend import build_i2i
from .metrics import evaluate, group_ndcg
PF = ['rank', 'cooc', 'als', 'pop_a', 'pop_c']
def prepare(users, texts, cfg):
    items = sorted({i for _, tr, _ in users for i in tr}); ix = {i: k for k, i in enumerate(items)}
    sp_ = {u: split_user(tr, cfg, u) for u, tr, _ in users}
    return items, ix, sp_
def text_emb(items, texts, cfg):
    tf = TfidfVectorizer(max_features=50000, sublinear_tf=True, min_df=2).fit_transform([texts.get(i, '') for i in items])
    return normalize(TruncatedSVD(min(cfg['lsa_dim'], tf.shape[1] - 1), random_state=cfg['seed']).fit_transform(tf))
def relevance(pairs, E, cfg):
    """Авторазметка: косинус LSA-эмбеддингов >= квантиль; признаки модели не включают текст."""
    s = (E[pairs.a.values] * E[pairs.c.values]).sum(1); thr = np.quantile(s, cfg['rel_quantile'])
    y = (s >= thr).astype(int); m = GB(random_state=cfg['seed'], max_iter=100).fit(pairs[PF], y)
    return m.predict_proba(pairs[PF])[:, 1], y
def run(users, texts, cfg):
    items, ix, sp_ = prepare(users, texts, cfg)
    pos = lambda d: [ix[i] for i, r in d.items() if r == 1]
    hist = [pos(sp_[u][0]) for u, _, _ in users]; hist_u = [h for h in hist if h]
    pairs, pop = build_i2i(hist_u, len(items), cfg)
    E = text_emb(items, texts, cfg)
    pairs['rel'], pairs['rel_label'] = relevance(pairs, E, cfg)
    kept = pairs[pairs.rel >= cfg['rel_keep']].copy(); out = {'pairs_before': len(pairs), 'pairs_after': len(kept)}
    out['related_share_before'] = float(pairs.rel_label.mean()); out['related_share_after'] = float(kept.rel_label.mean())
    # Аттрактивность: пользователи, лайкнувшие a в history; цель = оценка c в attr-части
    key = lambda df: df.set_index(['a', 'c'])
    cp = pop.copy(); posrate = np.zeros(len(items)); tot = np.zeros(len(items))
    ex = []
    kd = {(a, c): (rk, co, al, pa, pc, rl) for a, c, rk, co, al, pa, pc, rl in kept[['a', 'c'] + PF + ['rel']].itertuples(index=False)}
    nbr = kept.groupby('a').c.apply(list).to_dict()
    for u, _, _ in users:
        h, at, va = sp_[u]
        for split, d in (('attr', at), ('val', va)):
            for a in pos(h):
                for c in nbr.get(a, []):
                    ic = items[c]
                    if ic in d: ex.append((u, a, c, d[ic], split) + kd[(a, c)])
    E_ = pd.DataFrame(ex, columns=['u', 'a', 'c', 'y', 'split'] + PF + ['rel'])
    tr_, va_ = E_[E_.split == 'attr'], E_[E_.split == 'val']
    # признаки по объекту только из history (без утечки)
    AF = PF + ['rel']
    att = GB(random_state=cfg['seed'], max_iter=150).fit(tr_[AF], tr_.y)
    va_ = va_.copy(); va_['attr'] = att.predict_proba(va_[AF])[:, 1]
    out['group_ndcg_rel'] = group_ndcg(va_.reset_index(drop=True), ['u', 'a'], 'rel')
    out['group_ndcg_attr'] = group_ndcg(va_.reset_index(drop=True), ['u', 'a'], 'attr')
    kept['attr'] = att.predict_proba(kept[AF])[:, 1]
    # Пользовательские кандидаты
    kk = kept.set_index(['a', 'c'])
    def cands(h):
        df = kept[kept.a.isin(h)]
        if df.empty: return df
        g = df.groupby('c').agg(rel_sum=('rel', 'sum'), rel_max=('rel', 'max'), attr_sum=('attr', 'sum'), attr_max=('attr', 'max'), n=('a', 'size'), best_rank=('rank', 'min'), pop_c=('pop_c', 'first')).reset_index()
        return g[~g.c.isin(h)]
    def build(hfun, tfun, uids):
        parts = []
        for u in uids:
            h = hfun(u); g = cands(h)
            if g.empty: continue
            g = g.copy(); g['u'] = u; g['y'] = [int(items[c] in tfun(u)) for c in g.c]; parts.append(g)
        return pd.concat(parts) if parts else pd.DataFrame()
    uids = [u for u, _, _ in users]; ud = {u: (tr, te) for u, tr, te in users}
    valpos = lambda u: {i for i, r in sp_[u][2].items() if r == 1}
    H0 = lambda u: pos(sp_[u][0]); Hall = lambda u: [ix[i] for i, r in ud[u][0].items() if r == 1]
    D_tr = build(H0, valpos, uids)
    F = ['rel_sum', 'rel_max', 'attr_sum', 'attr_max', 'n', 'best_rank', 'pop_c']
    rk = GB(random_state=cfg['seed'], max_iter=150).fit(D_tr[F], D_tr.y) if D_tr.y.sum() > 0 else None
    # Тест: история = вся train-часть; цели = все test==1 из каталога (включая не попавшие в списки)
    D_te = build(Hall, lambda u: set(), uids)
    targets = {u: {i for i, r in ud[u][1].items() if r == 1 and i in ix} for u in uids}
    seen = {u: set(items[c] for c in Hall(u)) for u in uids}
    n_all = sum(1 for u in uids if targets[u]); out['test_users_with_targets'] = n_all
    out['test_users_excluded'] = len(uids) - n_all; out['test_targets_total'] = int(sum(len(t) for t in targets.values()))
    D_te['items'] = [items[c] for c in D_te.c]
    if rk is not None: D_te['rk'] = rk.predict_proba(D_te[F])[:, 1]
    mk = lambda col: {u: list(g.sort_values(col, ascending=False)['items']) for u, g in D_te.groupby('u')}
    popsorted = [items[i] for i in np.argsort(-pop)]
    pops = {u: [i for i in popsorted if i not in seen[u]][:10] for u in uids}
    res = {'popularity': evaluate(pops, targets), 'i2i + relevance': evaluate(mk('rel_sum'), targets), 'i2i + attractiveness': evaluate(mk('attr_sum'), targets)}
    if rk is not None: res['ranker (rel+attr features)'] = evaluate(mk('rk'), targets)
    out['table'] = pd.DataFrame(res).T
    out['example_pair_dropped'] = pairs[pairs.rel < cfg['rel_keep']].head(5)[['a', 'c', 'rel']].assign(a=lambda d: [items[i] for i in d.a], c=lambda d: [items[i] for i in d.c]).values.tolist()
    return out
