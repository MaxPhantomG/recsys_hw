import gzip, json, csv, sys, ast
import numpy as np
csv.field_size_limit(2**31 - 1)
def _rows(path):
    with gzip.open(path, 'rt', encoding='utf-8', errors='replace', newline='') as f:
        head = f.read(1); f.seek(0)
        if head == '[':
            yield from json.load(f); return
        if head == '{':
            for line in f:
                if line.strip(): yield json.loads(line)
            return
        for r in csv.DictReader(f): yield r
def _d(x):
    if isinstance(x, dict): return {int(k): int(v) for k, v in x.items()}
    if not x: return {}
    try: x = json.loads(x)
    except Exception: x = ast.literal_eval(x)
    return {int(k): int(v) for k, v in x.items()}
def load_ratings(path, n_users, seed):
    """Подвыборка: n_users пользователей с самой длинной обучающей частью (детерминированно); test сохраняется как есть."""
    users = [(int(r['userId']), _d(r['trainRatings']), _d(r.get('testRatings'))) for r in _rows(path)]
    stats = {'users_before': len(users), 'inter_before': sum(len(u[1]) for u in users)}
    users.sort(key=lambda u: (-len(u[1]), u[0])); users = users[:n_users]
    return users, stats
def load_texts(path, items, max_text):
    out = {}
    for r in _rows(path):
        i = int(r['itemId'])
        if i in items: out[i] = ((r.get('title') or '') + ' ' + (r.get('content') or '')[:max_text]).strip()
    return out
def filter_items(users, min_users):
    cnt = {}
    for _, tr, _ in users:
        for i in tr: cnt[i] = cnt.get(i, 0) + 1
    keep = {i for i, c in cnt.items() if c >= min_users}
    f = [(u, {i: r for i, r in tr.items() if i in keep}, te) for u, tr, te in users]
    return [x for x in f if x[1]], keep
def split_user(tr, cfg, uid):
    """Без меток времени: перемешивание внутри пользователя с seed = seed+uid."""
    ks = sorted(tr); rng = np.random.RandomState(cfg['seed'] + uid % 1000003); rng.shuffle(ks)
    a = int(len(ks) * cfg['hist_frac']); b = a + int(len(ks) * cfg['attr_frac'])
    return {k: tr[k] for k in ks[:a]}, {k: tr[k] for k in ks[a:b]}, {k: tr[k] for k in ks[b:]}
