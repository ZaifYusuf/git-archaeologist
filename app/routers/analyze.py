import shutil, tempfile, time
from fastapi import APIRouter, HTTPException
from git import Repo
from ..config import settings
from ..models import RepoRequest, AnalyzeResponse, RepoStats
from ..services.git_intake import get_commits
from ..services.embeddings import clean_message, embed_texts
from ..services.clustering import cluster_hdbscan_umap, cluster_bertopic
from ..services.labeling import labels_from_bertopic_topics, labels_from_tfidf
from ..Utils.timing import since

router = APIRouter()

@router.post("/analyze/", response_model=AnalyzeResponse)
def analyze_repository(req: RepoRequest):
    t0 = time.time()
    tmp = tempfile.mkdtemp()
    repo = None
    try:
        Repo.clone_from(str(req.repo_url), tmp, depth=settings.MAX_COMMITS)
        repo = Repo(tmp)

        commits = get_commits(repo, max_count=settings.MAX_COMMITS)
        raw_msgs = [c.message for c in commits]
        clean_msgs = [clean_message(m) for m in raw_msgs]

        kept = [(i, m) for i, m in enumerate(clean_msgs) if m]
        kept_idxs = [i for i, _ in kept]
        kept_msgs = [m for _, m in kept]

        X = embed_texts(kept_msgs)

        use_bt = req.use_bertopic if req.use_bertopic is not None else settings.USE_BERTOPIC_DEFAULT
        mcs = req.min_cluster_size or settings.MIN_CLUSTER_SIZE
        ms  = req.min_samples or settings.MIN_SAMPLES

        if use_bt:
            topics, probs, topic_model = cluster_bertopic(X, kept_msgs, min_topic_size=max(mcs, 5))
            import numpy as np
            cluster_assign = np.full(len(commits), -1, dtype=int)
            cluster_prob = np.zeros(len(commits), dtype=float)
            for j, idx in enumerate(kept_idxs):
                cluster_assign[idx] = int(topics[j])
                cluster_prob[idx] = float(probs[j].max() if probs[j] is not None else 0.0)
            cluster_labels = labels_from_bertopic_topics(topic_model, list(set(cluster_assign)))
        else:
            cluster_assign, cluster_prob = cluster_hdbscan_umap(X, mcs, ms, kept_idxs, total=len(commits))
            cluster_labels = labels_from_tfidf(clean_msgs, cluster_assign)

        from collections import defaultdict
        clustered_commits, noise_commits = defaultdict(list), []
        subjects = [m.strip().split("\n",1)[0] for m in raw_msgs]

        for i, subj in enumerate(subjects):
            cid = int(cluster_assign[i])
            if cid == -1:
                noise_commits.append(subj)
            else:
                clustered_commits[cid].append(subj)

        import numpy as np
        cluster_sizes = {cid: len(msgs) for cid, msgs in clustered_commits.items()}
        avg_prob = {}
        for cid in cluster_sizes.keys():
            idxs = [i for i,c in enumerate(cluster_assign) if c == cid]
            avg_prob[cid] = float(np.mean([cluster_prob[i] for i in idxs])) if idxs else 0.0
        noise_rate = float(np.mean([1 if c == -1 else 0 for c in cluster_assign]))

        stats = RepoStats(
            total_commits=len(commits),
            total_contributors=0,
            python_files_tracked=0,
            clusters_found=len(clustered_commits)
        )

        if since(t0) > settings.TIMEOUT_SECONDS:
            raise HTTPException(status_code=408, detail="Analysis timed out. Try fewer commits.")

        return AnalyzeResponse(
            clusters=dict(clustered_commits),
            noise=noise_commits,
            cluster_sizes=cluster_sizes,
            cluster_avg_prob=avg_prob,
            cluster_labels=cluster_labels,
            noise_rate=noise_rate,
            file_evolution={},
            contributor_stats={},
            timeline=[],
            repository_stats=stats
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
    finally:
        if repo: repo.close()
        shutil.rmtree(tmp, ignore_errors=True)
