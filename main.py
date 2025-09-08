import tempfile
import shutil
from git import Repo
from sentence_transformers import SentenceTransformer
from fastapi.middleware.cors import CORSMiddleware
import hdbscan
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl

# --- Configuration ---
MAX_COMMITS = 500
MIN_CLUSTER_SIZE = 3    # Minimum size of clusters for HDBSCAN
MIN_SAMPLES = 2         # Minimum samples for HDBSCAN

# --- FASTAPI APP ---
app = FastAPI(
    title="Git Archaeologist API",
    description="An API to analyze Git repositories and cluster commit messages.",
    version="0.1.0",
)

origins = [
    "http://localhost:3000",
    "http://localhost",
]

# 3. Add the middleware to your app.
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], # Allows all methods (GET, POST, etc.)
    allow_headers=["*"], # Allows all headers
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

        # AI Brain - Using HDBSCAN
        print("[AI Brain] Loading model and processing...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(commit_messages)
        
        # HDBSCAN clustering
        clusterer = hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES)
        cluster_assignments = clusterer.fit_predict(embeddings)

        # Organize results (handle noise points labeled as -1)
        clustered_commits = {}
        noise_commits = []
        
        for i, commit_message in enumerate(commit_messages):
            cluster_id = int(cluster_assignments[i])
            if cluster_id == -1:  # Noise point
                noise_commits.append(commit_message)
            else:
                if cluster_id not in clustered_commits:
                    clustered_commits[cluster_id] = []
                clustered_commits[cluster_id].append(commit_message)
        
        # Add noise commits if any exist
        result = {"clusters": clustered_commits}
        if noise_commits:
            result["noise"] = noise_commits
            
        print(f"[System] Analysis complete. Found {len(clustered_commits)} clusters and {len(noise_commits)} noise commits.")
        
        # Return the results as JSON
        return result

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
