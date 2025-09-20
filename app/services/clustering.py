import numpy as np, umap, hdbscan
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer

def cluster_hdbscan_umap(X_norm: np.ndarray, min_cluster_size: int, min_samples: int, kept_idxs: list[int], total: int):

    reducer = umap.UMAP(n_components=15, n_neighbors=15, metric="cosine", random_state=42)
    Xr = reducer.fit_transform(X_norm)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, metric="euclidean", prediction_data=True)

    labels = clusterer.fit_predict(Xr)
    probs = clusterer.probabilities_

    assign = np.full(total, -1, dtype=int)
    conf = np.zeros(total, dtype=float)

    for j, idx in enumerate(kept_idxs):
        assign[idx] = int(labels[j])
        conf[idx] = float(probs[j])
        
    return assign, conf

def cluster_bertopic(X_norm: np.ndarray, docs: list[str], min_topic_size: int = 8):
    
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1,2), token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_+-]{1,}\b")

    model = BERTopic(vectorizer_model=vectorizer, calculate_probabilities=True, nr_topics="auto", min_topic_size=min_topic_size, low_memory=True)
    
    topics, probs = model.fit_transform(docs, embeddings=X_norm)

    return topics, probs, model
