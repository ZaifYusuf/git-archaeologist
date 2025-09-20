from typing import List
from git import Repo

def get_commits(repo: Repo, max_count: int) -> List:
    branch = repo.head.reference
    return list(repo.iter_commits(branch, max_count=max_count))
