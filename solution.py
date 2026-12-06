import os
import re
import gc
import time
import zipfile
import Stemmer
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
from tqdm.auto import tqdm
from sklearn.model_selection import GroupShuffleSplit
from catboost import CatBoostRanker, Pool
from urllib.parse import unquote
START = time.perf_counter()
import argparse
import torch
parser = argparse.ArgumentParser(description='VK MARCO two-stage ranking')
parser.add_argument('--root', type=Path, default=Path.cwd())
args = parser.parse_args()
ROOT = args.root
DATA = ROOT / 'data'
WORK = ROOT / 'results'
DATA.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
COMPETITION = 'search-project-vk-ir-hse-fall-2026'
ZIP_PATH = DATA / f'{COMPETITION}.zip'
SEED = 42
if not ZIP_PATH.is_file():
    raise FileNotFoundError(ZIP_PATH)
if not torch.cuda.is_available():
    raise RuntimeError('CUDA GPU required for neural reranking')

with zipfile.ZipFile(ZIP_PATH) as z:
    train_queries = pd.read_csv(z.open('vkmarco-doctrain-queries.tsv'), sep='\t', header=None, names=['QueryId', 'Query'])
    test_queries = pd.read_csv(z.open('vkmarco-doceval-queries.tsv'), sep='\t', header=None, names=['QueryId', 'Query'])
    qrels = pd.read_csv(z.open('vkmarco-doctrain-qrels.tsv'), sep='\\s+', header=None, names=['QueryId', 'Unused', 'DocumentId', 'Relevance']).drop(columns='Unused')
    objects = pd.read_csv(z.open('objects.csv'))
    sample = pd.read_csv(z.open('sample_submission.csv'))
train = qrels.merge(train_queries, on='QueryId', how='left', validate='many_to_one')
test = objects.merge(test_queries, on='QueryId', how='left', validate='many_to_one')
assert train.Query.notna().all()
assert test.Query.notna().all()
train['is_test'] = False
test['is_test'] = True
pairs = pd.concat([train, test], ignore_index=True)
needed_docs = set(pairs.DocumentId)
print('Train pairs:', len(train))
print('Test pairs:', len(test))
print('Required documents:', len(needed_docs))
doc_to_pairs = defaultdict(list)
for idx, doc_id in enumerate(pairs.DocumentId):
    doc_to_pairs[doc_id].append(idx)
FEATURE_NAMES = ['query_len', 'title_len', 'body_len', 'url_len', 'title_overlap', 'body_overlap', 'url_overlap', 'title_coverage', 'body_coverage', 'url_coverage', 'title_tf', 'body_tf', 'url_tf', 'title_max_tf', 'body_max_tf', 'title_exact', 'body_exact', 'title_bigram', 'body_bigram', 'title_jaccard', 'body_jaccard', 'url_depth', 'url_digits', 'url_chars']
X = np.zeros((len(pairs), len(FEATURE_NAMES)), dtype=np.float32)
term_records = [None] * len(pairs)
document_frequency = Counter()
total_title_len = 0
total_body_len = 0
total_url_len = 0
n_documents = 0
found = set()
import Stemmer
stemmer_fast = Stemmer.Stemmer('russian')
stemmer_fast.maxCacheSize = 200000
TOKEN_RE = re.compile('[a-zа-яё0-9]+', re.IGNORECASE)

def tokenize(text):
    words = TOKEN_RE.findall(str(text).lower().replace('ё', 'е'))
    return stemmer_fast.stemWords(words)
unique_queries = pairs.Query.unique()
query_cache = {}
for query in unique_queries:
    tokens = tokenize(query)
    terms = set(tokens)
    bigrams = set(zip(tokens, tokens[1:]))
    query_cache[query] = (tokens, terms, bigrams, str(query).lower())
pair_queries = pairs.Query.to_numpy()
vocabulary = set()
for tokens, terms, bigrams, text in query_cache.values():
    vocabulary.update(terms)
print('Queries:', len(query_cache))
print('Vocabulary:', len(vocabulary))
MAX_BODY_CHARS = 8000
X = np.zeros((len(pairs), len(FEATURE_NAMES)), dtype=np.float32)
term_records = [None] * len(pairs)
document_frequency = Counter()
total_title_len = 0
total_body_len = 0
total_url_len = 0
n_documents = 0
found = set()
gc.collect()

def fast_bigram_coverage(qb, tokens):
    if not qb:
        return 0.0
    matched = set()
    for a, b in zip(tokens, tokens[1:]):
        if (a, b) in qb:
            matched.add((a, b))
            if len(matched) == len(qb):
                return 1.0
    return len(matched) / len(qb)
start = time.perf_counter()
with zipfile.ZipFile(ZIP_PATH) as z:
    info = z.getinfo('vkmarco-docs.tsv')
    with z.open(info) as f, tqdm(total=info.file_size, unit='B', unit_scale=True, mininterval=1, desc='Processing corpus') as pbar:
        for raw in f:
            pbar.update(len(raw))
            doc_id = raw.split(b'\t', 1)[0].decode('utf-8', errors='replace')
            indices = doc_to_pairs.get(doc_id)
            if indices is None or doc_id in found:
                continue
            parts = raw.rstrip(b'\r\n').split(b'\t', 3)
            if len(parts) != 4:
                continue
            url = unquote(parts[1].decode('utf-8', errors='replace'))
            title = parts[2].decode('utf-8', errors='replace')
            body = parts[3][:MAX_BODY_CHARS * 4].decode('utf-8', errors='replace')[:MAX_BODY_CHARS]
            tt = tokenize(title)
            bt = tokenize(body)
            ut = tokenize(url)
            tc = Counter(tt)
            bc = Counter(bt)
            uc = Counter(ut)
            tl = len(tt)
            bl = len(bt)
            ul = len(ut)
            ts = set(tc)
            bs = set(bc)
            us = set(uc)
            total_title_len += tl
            total_body_len += bl
            total_url_len += ul
            n_documents += 1
            document_frequency.update((ts | bs | us) & vocabulary)
            title_lower = title.lower()
            body_lower = body.lower()
            url_depth = url.count('/')
            url_digits = sum((c.isdigit() for c in url))
            url_chars = len(url)
            for idx in indices:
                qt, qs, qb, query = query_cache[pair_queries[idx]]
                qlen = max(len(qs), 1)
                to = len(qs & ts)
                bo = len(qs & bs)
                uo = len(qs & us)
                title_tf = []
                body_tf = []
                url_tf = []
                records = []
                for word in qs:
                    tf_t = tc.get(word, 0)
                    tf_b = bc.get(word, 0)
                    tf_u = uc.get(word, 0)
                    title_tf.append(tf_t)
                    body_tf.append(tf_b)
                    url_tf.append(tf_u)
                    if tf_t or tf_b or tf_u:
                        records.append((word, tf_t, tf_b, tf_u))
                X[idx] = [len(qt), tl, bl, ul, to, bo, uo, to / qlen, bo / qlen, uo / qlen, sum(title_tf), sum(body_tf), sum(url_tf), max(title_tf, default=0), max(body_tf, default=0), int(bool(query) and query in title_lower), int(bool(query) and query in body_lower), fast_bigram_coverage(qb, tt), fast_bigram_coverage(qb, bt), to / max(len(qs) + len(ts) - to, 1), bo / max(len(qs) + len(bs) - bo, 1), url_depth, url_digits, url_chars]
                term_records[idx] = records
            found.add(doc_id)
            if n_documents % 10000 == 0:
                pbar.set_postfix(docs=f'{n_documents}/{len(needed_docs)}', refresh=False)
print('Found:', len(found))
print('Required:', len(needed_docs))
print('Missing:', len(needed_docs - found))
print('Processing time:', round((time.perf_counter() - start) / 60, 2), 'minutes')
assert len(needed_docs - found) == 0, 'Some required documents are missing'
gc.collect()
avg_title = total_title_len / n_documents
avg_body = total_body_len / n_documents
avg_url = total_url_len / n_documents
idf = {word: np.log1p((n_documents - df + 0.5) / (df + 0.5)) for word, df in document_frequency.items()}
print('Average title length:', avg_title)
print('Average body length:', avg_body)
print('Average URL length:', avg_url)

def compute_bm25f(title_weight=2.0, body_weight=1.0, url_weight=0.5, k1=1.2, b=0.75):
    scores = np.zeros(len(pairs), dtype=np.float32)
    for i, records in enumerate(term_records):
        if not records:
            continue
        tl = X[i, 1]
        bl = X[i, 2]
        ul = X[i, 3]
        nt = 1 - b + b * tl / max(avg_title, 1)
        nb = 1 - b + b * bl / max(avg_body, 1)
        nu = 1 - b + b * ul / max(avg_url, 1)
        score = 0.0
        for word, tf_t, tf_b, tf_u in records:
            tf = title_weight * tf_t / nt + body_weight * tf_b / nb + url_weight * tf_u / nu
            score += idf.get(word, 0.0) * ((k1 + 1) * tf / (k1 + tf))
        scores[i] = score
    return scores
features = pd.DataFrame(X, columns=FEATURE_NAMES)
features['bm25f'] = compute_bm25f()
features['bm25f_title'] = compute_bm25f(title_weight=4.0, body_weight=1.0, url_weight=0.5)
features['bm25f_body'] = compute_bm25f(title_weight=1.0, body_weight=3.0, url_weight=0.5)
features['bm25f_url'] = compute_bm25f(title_weight=1.0, body_weight=1.0, url_weight=3.0)
features['QueryId'] = pairs.QueryId
features['DocumentId'] = pairs.DocumentId
features['Relevance'] = pairs.Relevance
features['ObjectId'] = pairs.ObjectId
features['is_test'] = pairs.is_test
del term_records, X
gc.collect()
print(features.shape)
RELATIVE_COLUMNS = ['bm25f', 'bm25f_title', 'bm25f_body', 'bm25f_url', 'title_coverage', 'body_coverage', 'url_coverage', 'title_tf', 'body_tf', 'title_bigram', 'body_bigram', 'title_jaccard', 'body_jaccard']
groups = features.groupby(['is_test', 'QueryId'])
for col in tqdm(RELATIVE_COLUMNS):
    mean = groups[col].transform('mean')
    std = groups[col].transform('std').fillna(0)
    maximum = groups[col].transform('max')
    minimum = groups[col].transform('min')
    features[f'{col}_zscore'] = (features[col] - mean) / (std + 1e-06)
    features[f'{col}_minmax'] = (features[col] - minimum) / (maximum - minimum + 1e-06)
    features[f'{col}_rank'] = groups[col].rank(ascending=False, pct=True)
    features[f'{col}_gap'] = maximum - features[col]
features['candidate_count'] = groups['bm25f'].transform('size')
FEATURES = [c for c in features.columns if c not in ['QueryId', 'DocumentId', 'Relevance', 'ObjectId', 'is_test']]
features[FEATURES] = features[FEATURES].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
print('Total features:', len(FEATURES))
train_df = features[~features.is_test].copy().reset_index(drop=True)
test_df = features[features.is_test].copy().reset_index(drop=True)
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr_idx, va_idx = next(splitter.split(train_df, groups=train_df.QueryId))
tr = train_df.iloc[tr_idx].sort_values('QueryId').reset_index(drop=True)
va = train_df.iloc[va_idx].sort_values('QueryId').reset_index(drop=True)
assert not set(tr.QueryId) & set(va.QueryId)
print('Train pairs:', len(tr))
print('Validation pairs:', len(va))
print('Train queries:', tr.QueryId.nunique())
print('Validation queries:', va.QueryId.nunique())

DEVICE = 'GPU'

def train_ranker(columns, iterations=600):
    train_pool = Pool(tr[columns], label=tr.Relevance, group_id=tr.QueryId)
    val_pool = Pool(va[columns], label=va.Relevance, group_id=va.QueryId)
    params = dict(iterations=iterations, depth=6, learning_rate=0.08, loss_function='YetiRank', eval_metric='NDCG:top=10;type=Exp', random_seed=SEED, verbose=100, early_stopping_rounds=80, task_type=DEVICE)
    try:
        model = CatBoostRanker(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    except Exception as error:
        if params['task_type'] != 'GPU':
            raise
        print('GPU failed:', error)
        print('Switching to CPU')
        params['task_type'] = 'CPU'
        model = CatBoostRanker(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    return model
start = time.perf_counter()
model = train_ranker(FEATURES, iterations=600)
model.save_model(str(WORK / 'catboost_ranker.cbm'))
neural_df = test_df.copy()
neural_df['cat_score'] = model.predict(test_df[FEATURES])
neural_df['split'] = 'test'
neural_df['row_id'] = np.arange(len(neural_df))
neural_df['cat_rank'] = neural_df.groupby('QueryId')['cat_score'].rank(ascending=False, method='first')
candidates = neural_df[neural_df.cat_rank <= 10].copy()
NEURAL_DOCS_PATH = WORK / 'neural_documents.parquet'
required_ids = set(candidates.DocumentId)
if NEURAL_DOCS_PATH.exists() and required_ids.issubset(set(pd.read_parquet(NEURAL_DOCS_PATH).DocumentId)):
    neural_docs = pd.read_parquet(NEURAL_DOCS_PATH)
else:
    records = []
    found_neural = set()
    with zipfile.ZipFile(ZIP_PATH) as z:
        info = z.getinfo('vkmarco-docs.tsv')
        with z.open(info) as f, tqdm(total=info.file_size, unit='B', unit_scale=True, desc='Extracting neural candidates') as pbar:
            for raw in f:
                pbar.update(len(raw))
                doc_id = raw.split(b'\t', 1)[0].decode('utf-8', errors='replace')
                if doc_id not in required_ids:
                    continue
                if doc_id in found_neural:
                    continue
                parts = raw.rstrip(b'\r\n').split(b'\t', 3)
                if len(parts) != 4:
                    continue
                title = parts[2].decode('utf-8', errors='replace')
                body = parts[3][:16000].decode('utf-8', errors='replace')[:4000]
                records.append({'DocumentId': doc_id, 'Text': title + '\n' + body})
                found_neural.add(doc_id)
                if len(found_neural) == len(required_ids):
                    break
    neural_docs = pd.DataFrame(records)
    neural_docs.to_parquet(NEURAL_DOCS_PATH, index=False)
print('Required:', len(required_ids))
print('Found:', len(neural_docs))
assert required_ids.issubset(set(neural_docs.DocumentId))
query_mapping = pd.concat([train_queries.assign(split='val'), test_queries.assign(split='test')], ignore_index=True)
candidates = candidates.merge(query_mapping[['split', 'QueryId', 'Query']], on=['split', 'QueryId'], how='left', validate='many_to_one')
candidates = candidates.merge(neural_docs, on='DocumentId', how='left', validate='many_to_one')
assert candidates.Query.notna().all()
assert candidates.Text.notna().all()
candidates = candidates.sort_values(['split', 'QueryId', 'cat_rank']).reset_index(drop=True)
print(candidates.shape)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
MODEL_NAME = 'BAAI/bge-reranker-v2-m3'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
reranker = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to('cuda')
reranker.eval()
print('Cross-Encoder loaded')
BATCH_SIZE = 32
MAX_LENGTH = 256
NEURAL_SCORES_PATH = WORK / 'final_neural_scores.parquet'
key_cols = ['split', 'QueryId', 'DocumentId']
if NEURAL_SCORES_PATH.exists():
    saved_scores = pd.read_parquet(NEURAL_SCORES_PATH)
else:
    saved_scores = pd.DataFrame(columns=key_cols + ['neural_score'])
candidates = candidates.drop(columns=['neural_score'], errors='ignore').merge(saved_scores, on=key_cols, how='left', validate='many_to_one')
scores = candidates.neural_score.to_numpy(dtype=np.float32, copy=True)
pending = np.flatnonzero(~np.isfinite(scores))
print('Already processed:', len(scores) - len(pending))
print('Remaining:', len(pending))

def save_neural_checkpoint():
    candidates['neural_score'] = scores
    checkpoint = candidates.loc[np.isfinite(scores), key_cols + ['neural_score']]
    temp_path = WORK / 'neural_scores_tmp.parquet'
    checkpoint.to_parquet(temp_path, index=False)
    os.replace(temp_path, NEURAL_SCORES_PATH)
neural_start = time.perf_counter()
offset = 0
batch_number = 0
with tqdm(total=len(pending), desc='Cross-Encoder inference') as pbar:
    while offset < len(pending):
        idx = pending[offset:offset + BATCH_SIZE]
        batch = candidates.iloc[idx]
        try:
            inputs = tokenizer(batch.Query.tolist(), batch.Text.tolist(), padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors='pt')
            inputs = {k: v.to('cuda') for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = reranker(**inputs)
                batch_scores = outputs.logits.reshape(-1).float().cpu().numpy()
            scores[idx] = batch_scores
            del inputs, outputs
            offset += len(idx)
            batch_number += 1
            pbar.update(len(idx))
            if batch_number % 50 == 0:
                save_neural_checkpoint()
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if BATCH_SIZE <= 1:
                raise
            BATCH_SIZE = max(1, BATCH_SIZE // 2)
            print('New batch size:', BATCH_SIZE)
save_neural_checkpoint()
assert np.isfinite(scores).all()
print('Inference minutes:', (time.perf_counter() - neural_start) / 60)
print('Neural scores saved')
neural_df = neural_df.drop(columns=['neural_score'], errors='ignore').merge(candidates[['row_id', 'neural_score']], on='row_id', how='left', validate='one_to_one')

def minmax(x):
    x = np.asarray(x, dtype=float)
    return (x - x.min()) / (x.max() - x.min() + 1e-08)

def neural_fusion(df, alpha=0.7):
    output = np.zeros(len(df))
    cat = df.cat_score.to_numpy()
    neural = df.neural_score.to_numpy()
    for _, idx in df.groupby('QueryId').indices.items():
        c = cat[idx]
        n = neural[idx]
        mask = np.isfinite(n)
        output[idx] = minmax(c) - 2
        if mask.any():
            output[idx[mask]] = (1 - alpha) * minmax(c[mask]) + alpha * minmax(n[mask])
    return output
test_eval = neural_df.reset_index(drop=True)
hybrid_scores = neural_fusion(test_eval, alpha=1.0)
hybrid_submission = pd.DataFrame({'ObjectId': test_eval.ObjectId.astype(int), 'Score': hybrid_scores})
hybrid_submission = sample[['ObjectId']].merge(hybrid_submission, on='ObjectId', how='left', validate='one_to_one')
assert len(hybrid_submission) == 63546
assert hybrid_submission.Score.notna().all()
assert np.isfinite(hybrid_submission.Score).all()
hybrid_submission.to_csv(WORK / 'submission_neural.csv', index=False)
print('Saved:', WORK / 'submission_neural.csv')
print('Total elapsed minutes:', (time.perf_counter() - START) / 60)
