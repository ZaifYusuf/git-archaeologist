import tempfile
import shutil # We need this for the cleanup
from git import Repo
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

# --- CONFIGURATION ---
REPO_URL = "https://github.com/tiangolo/fastapi.git" 
MAX_COMMITS = 100
NUMBER_OF_CLUSTERS = 8

def run():
    """
    The main function that runs our analysis from the command line.
    """
    print(f"--- Git Archaeologist ---")
    print(f"Analyzing repository: {REPO_URL}")

    # --- NEW: Manual temporary directory handling ---
    temp_dir = tempfile.mkdtemp()
    print(f"[System] Created temporary directory: {temp_dir}")
    
    try:
        # 1. Clone the repository
        Repo.clone_from(REPO_URL, temp_dir)
        repo = Repo(temp_dir)

        # 2. Get the list of commits
        branch_name = repo.head.reference
        print(f"Analyzing branch: '{branch_name}'")
        commits = list(repo.iter_commits(branch_name, max_count=MAX_COMMITS))
        commit_messages = [commit.message.strip().split('\n')[0] for commit in commits]

        # --- THE AI BRAIN (No changes here) ---
        print("\n[AI Brain] Loading AI model...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("[AI Brain] Converting commit messages into vectors...")
        embeddings = model.encode(commit_messages)
        print("[AI Brain] Clustering vectors to find related commits...")
        kmeans = KMeans(n_clusters=NUMBER_OF_CLUSTERS, random_state=0, n_init=10)
        kmeans.fit(embeddings)
        cluster_assignments = kmeans.labels_
        
        # --- DISPLAY RESULTS (No changes here) ---
        print(f"\n--- Found {NUMBER_OF_CLUSTERS} Commit Groups from the latest {len(commits)} commits ---")
        clustered_commits = {}
        for i, commit_message in enumerate(commit_messages):
            cluster_id = cluster_assignments[i]
            if cluster_id not in clustered_commits:
                clustered_commits[cluster_id] = []
            clustered_commits[cluster_id].append(commit_message)

        for cluster_id, messages in sorted(clustered_commits.items()):
            title_words = ' '.join(messages).split()
            common_word = max(set(title_words), key=title_words.count) if title_words else "N/A"
            print(f"\n--- Group {cluster_id + 1} (Topic guess: '{common_word}') ---")
            for message in messages:
                print(f"- {message}")

    finally:
        print("\n[System] Starting cleanup...")
        if 'repo' in locals():
            repo.close()
        
        shutil.rmtree(temp_dir, ignore_errors=True)
        print("[System] Temporary folder has been cleaned up.")


if __name__ == "__main__":
    run()
