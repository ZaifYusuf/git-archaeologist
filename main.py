import tempfile
import shutil
import ast
from datetime import datetime
from git import Repo
from sentence_transformers import SentenceTransformer
from fastapi.middleware.cors import CORSMiddleware
import hdbscan
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from collections import defaultdict
import radon.complexity as radon_complexity

# --- Configuration ---
MAX_COMMITS = 500
MIN_CLUSTER_SIZE = 3    # Minimum size of clusters for HDBSCAN
MIN_SAMPLES = 2         # Minimum samples for HDBSCAN

# --- FASTAPI APP ---
app = FastAPI(
    title="Git Archaeologist API",
    description="An API to analyze Git repositories and cluster commit messages.",
    version="0.2.0",
)

origins = [
    "http://localhost:3000",
    "http://localhost",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- REQUEST DATA SHAPE ---
class RepoRequest(BaseModel):
    repo_url: HttpUrl

# --- HELPER FUNCTIONS ---
def calculate_complexity(code_content):
    """Calculate cyclomatic complexity of Python code"""
    try:
        complexity_visitor = radon_complexity.ComplexityVisitor.from_code(code_content)
        return sum(block.complexity for block in complexity_visitor.blocks)
    except:
        return 0

def analyze_commit_details(commit):
    """Extract detailed information from a commit"""
    try:
        # Get file changes
        files_changed = []
        if commit.parents:
            diff = commit.diff(commit.parents[0])
            files_changed = [item.a_path or item.b_path for item in diff]
        
        return {
            'hash': commit.hexsha,
            'message': commit.message.strip(),
            'author': commit.author.name,
            'author_email': commit.author.email,
            'date': commit.committed_datetime.isoformat(),
            'files_changed': files_changed,
            'insertions': commit.stats.total['insertions'],
            'deletions': commit.stats.total['deletions']
        }
    except Exception as e:
        print(f"Error analyzing commit {commit.hexsha}: {e}")
        return None

def track_file_evolution(repo, commits):
    """Track how files evolve over time with complexity analysis"""
    file_evolution = defaultdict(list)
    
    for commit in commits:
        try:
            if commit.parents:
                diff = commit.diff(commit.parents[0])
                for item in diff:
                    file_path = item.a_path or item.b_path
                    if file_path and file_path.endswith('.py'):
                        try:
                            # Get file content at this commit
                            file_content = (commit.tree / file_path).data_stream.read().decode('utf-8')
                            lines_count = len(file_content.split('\n'))
                            complexity = calculate_complexity(file_content)
                            
                            file_evolution[file_path].append({
                                'commit': commit.hexsha,
                                'date': commit.committed_datetime.isoformat(),
                                'lines': lines_count,
                                'complexity': complexity,
                                'author': commit.author.name
                            })
                        except:
                            continue
        except:
            continue
    
    return dict(file_evolution)

def analyze_contributors(commits):
    """Analyze contributor statistics"""
    contributor_stats = defaultdict(lambda: {
        'commits': 0,
        'files_touched': set(),
        'total_insertions': 0,
        'total_deletions': 0,
        'first_commit': None,
        'last_commit': None
    })
    
    for commit in commits:
        author = commit.author.name
        commit_date = commit.committed_datetime
        
        contributor_stats[author]['commits'] += 1
        contributor_stats[author]['total_insertions'] += commit.stats.total['insertions']
        contributor_stats[author]['total_deletions'] += commit.stats.total['deletions']
        
        # Track date range
        if not contributor_stats[author]['first_commit'] or commit_date < contributor_stats[author]['first_commit']:
            contributor_stats[author]['first_commit'] = commit_date
        if not contributor_stats[author]['last_commit'] or commit_date > contributor_stats[author]['last_commit']:
            contributor_stats[author]['last_commit'] = commit_date
        
        # Track files touched
        if commit.parents:
            try:
                diff = commit.diff(commit.parents[0])
                for item in diff:
                    file_path = item.a_path or item.b_path
                    if file_path:
                        contributor_stats[author]['files_touched'].add(file_path)
            except:
                continue
    
    # Convert sets to lists for JSON serialization and datetime to ISO format
    for author in contributor_stats:
        contributor_stats[author]['files_touched'] = list(contributor_stats[author]['files_touched'])
        contributor_stats[author]['files_count'] = len(contributor_stats[author]['files_touched'])
        
        # Convert datetime objects to ISO format strings for JSON serialization
        if contributor_stats[author]['first_commit']:
            contributor_stats[author]['first_commit'] = contributor_stats[author]['first_commit'].isoformat()
        if contributor_stats[author]['last_commit']:
            contributor_stats[author]['last_commit'] = contributor_stats[author]['last_commit'].isoformat()
    
    return dict(contributor_stats)

def create_timeline_data(commits, cluster_assignments):
    """Create timeline data with clustered commits"""
    timeline = []
    cluster_commits = defaultdict(list)
    
    # Group commits by cluster
    for i, commit in enumerate(commits):
        cluster_id = int(cluster_assignments[i])
        commit_data = analyze_commit_details(commit)
        if commit_data:
            commit_data['cluster_id'] = cluster_id
            cluster_commits[cluster_id].append(commit_data)
    
    # Create timeline entries for each cluster
    for cluster_id, cluster_commit_list in cluster_commits.items():
        if cluster_id != -1:  # Ignore noise
            # Sort by date
            cluster_commit_list.sort(key=lambda x: x['date'])
            
            timeline.append({
                'cluster_id': cluster_id,
                'commit_count': len(cluster_commit_list),
                'start_date': cluster_commit_list[0]['date'],
                'end_date': cluster_commit_list[-1]['date'],
                'primary_author': max(set(c['author'] for c in cluster_commit_list), 
                                    key=lambda x: sum(1 for c in cluster_commit_list if c['author'] == x)),
                'files_affected': list(set(f for c in cluster_commit_list for f in c['files_changed'])),
                'total_insertions': sum(c['insertions'] for c in cluster_commit_list),
                'total_deletions': sum(c['deletions'] for c in cluster_commit_list),
                'commits': cluster_commit_list
            })
    
    # Sort timeline by start date
    timeline.sort(key=lambda x: x['start_date'])
    return timeline

# --- API ENDPOINT ---
@app.post("/analyze/")
def analyze_repository(request: RepoRequest):
    """
    Clones a Git repository, analyzes its commit history,
    and returns comprehensive analysis including clustering, file evolution, and timeline data.
    """
    print(f"--- Received request to analyze: {request.repo_url} ---")
    
    temp_dir = tempfile.mkdtemp()
    print(f"[System] Created temporary directory: {temp_dir}")
    
    repo = None
    try:
        # Clone the repository
        Repo.clone_from(str(request.repo_url), temp_dir, depth=MAX_COMMITS)
        repo = Repo(temp_dir)
        
        # Get commits
        branch_name = repo.head.reference
        commits = list(repo.iter_commits(branch_name, max_count=MAX_COMMITS))
        commit_messages = [commit.message.strip().split('\n')[0] for commit in commits]

        print(f"[System] Analyzing {len(commits)} commits...")

        # AI Brain - Using HDBSCAN for clustering
        print("[AI Brain] Loading model and processing...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(commit_messages)
        
        # HDBSCAN clustering
        clusterer = hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES)
        cluster_assignments = clusterer.fit_predict(embeddings)

        # Organize clustering results
        clustered_commits = {}
        noise_commits = []
        
        for i, commit_message in enumerate(commit_messages):
            cluster_id = int(cluster_assignments[i])
            if cluster_id == -1:
                noise_commits.append(commit_message)
            else:
                if cluster_id not in clustered_commits:
                    clustered_commits[cluster_id] = []
                clustered_commits[cluster_id].append(commit_message)

        print("[Analysis] Performing file evolution tracking...")
        file_evolution = track_file_evolution(repo, commits)
        
        print("[Analysis] Analyzing contributors...")
        contributor_stats = analyze_contributors(commits)
        
        print("[Analysis] Creating timeline data...")
        timeline = create_timeline_data(commits, cluster_assignments)

        # Comprehensive result
        result = {
            "clusters": clustered_commits,
            "noise": noise_commits,
            "file_evolution": file_evolution,
            "contributor_stats": contributor_stats,
            "timeline": timeline,
            "repository_stats": {
                "total_commits": len(commits),
                "total_contributors": len(contributor_stats),
                "python_files_tracked": len(file_evolution),
                "clusters_found": len(clustered_commits)
            }
        }
        
        print(f"[System] Analysis complete. Found {len(clustered_commits)} clusters, "
              f"tracked {len(file_evolution)} Python files, "
              f"analyzed {len(contributor_stats)} contributors.")
        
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
    return {"message": "Welcome to the Git Archaeologist API v0.2.0! Visit /docs to see the interactive API documentation."}
