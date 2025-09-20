from pydantic import BaseModel, HttpUrl
from typing import Dict, List, Optional, Any

class RepoRequest(BaseModel):
    repo_url: HttpUrl
    use_bertopic: Optional[bool] = None
    min_cluster_size: Optional[int] = None
    min_samples: Optional[int] = None

class RepoStats(BaseModel):
    total_commits: int
    total_contributors: int
    python_files_tracked: int
    clusters_found: int

class AnalyzeResponse(BaseModel):
    clusters: Dict[int, List[str]]
    noise: List[str]
    cluster_sizes: Dict[int, int]
    cluster_avg_prob: Dict[int, float]
    cluster_labels: Dict[int, List[str]]
    noise_rate: float
    file_evolution: Dict[str, Any]
    contributor_stats: Dict[str, Any]
    timeline: List[Dict[str, Any]]
    repository_stats: RepoStats
