import tempfile
import shutil
from git import Repo
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl

# --- Configuration ---
MAX_COMMITS = 100
NUMBER_OF_CLUSTERS = 8

# --- FASTAPI APP ---
app = FastAPI(
    title="Git Archaeologist API",
    description="An API to analyze Git repositories and cluster commit messages.",
    version="0.1.0",
)

# --- REQUEST DATA SHAPE ---
class RepoRequest(BaseModel):
    repo_url: HttpUrl

# --- API ENDPOINT ---
@app.post("/analyze/")
def analyze_repository(request: RepoRequest):
    """
    Clones a Git repository, analyzes its commit history,
    and returns clustered commit messages.
    """
    print(f"--- Received request to analyze: {request.repo_url} ---")
    
    # Use our robust manual temp directory handling
    temp_dir = tempfile.mkdtemp()
    print(f"[System] Created temporary directory: {temp_dir}")
    
    repo = None # Initialize repo to None
    try:
        # Clone the repository
        Repo.clone_from(str(request.repo_url), temp_dir, depth=MAX_COMMITS)
        repo = Repo(temp_dir)
        
        # Get commits
        branch_name = repo.head.reference
        commits = list(repo.iter_commits(branch_name, max_count=MAX_COMMITS))
        commit_messages = [commit.message.strip().split('\n')[0] for commit in commits]

        # AI Brain
        print("[AI Brain] Loading model and processing...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(commit_messages)
        kmeans = KMeans(n_clusters=NUMBER_OF_CLUSTERS, random_state=0, n_init=10)
        kmeans.fit(embeddings)
        cluster_assignments = kmeans.labels_

        # Organize results
        clustered_commits = {}
        for i, commit_message in enumerate(commit_messages):
            cluster_id = int(cluster_assignments[i])
            if cluster_id not in clustered_commits:
                clustered_commits[cluster_id] = []
            clustered_commits[cluster_id].append(commit_message)
        
        print("[System] Analysis complete. Returning results.")
        # Return the results as JSON
        return {"clusters": clustered_commits}

    except Exception as e:
        print(f"An error occurred: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")

    finally:
        print("\n[System] Starting cleanup...")
        if repo:
            repo.close()
        shutil.rmtree(temp_dir, ignore_errors=True)
        print("[System] Temporary folder has been cleaned up.")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Git Archaeologist API! Visit /docs to see the interactive API documentation."}
