from typing import Dict, List
from bertopic import BERTopic
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def labels_from_bertopic_topics(model: BERTopic, cluster_ids: List[int]) -> Dict[int, List[str]]:
    labels = {}
    for cid in cluster_ids:
        if cid == -1: 
            continue
        words_scores = model.get_topic(cid)
        labels[cid] = [w for (w, s) in (words_scores or [])[:4]]
    return labels

def labels_from_tfidf(clean_msgs: List[str], cluster_assign) -> Dict[int, List[str]]:
    docs_by_cid = {}
    for i, txt in enumerate(clean_msgs):
        cid = int(cluster_assign[i])
        if cid == -1 or not txt:
            continue
        docs_by_cid.setdefault(cid, []).append(txt)
    out = {}
    for cid, docs in docs_by_cid.items():
        vec = TfidfVectorizer(max_features=3000, ngram_range=(1,2))
        X = vec.fit_transform(docs)
        terms = np.array(vec.get_feature_names_out())
        scores = np.asarray(X.sum(axis=0)).ravel()
        top = terms[scores.argsort()[::-1][:4]].tolist() if scores.size else []
        out[cid] = top
    return out
