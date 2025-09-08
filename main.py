from git import Repo

# --- CONFIGURATION ---
# TODO: Change this path to a Git repository on YOUR computer.
# For example: 'C:/Users/yourname/Documents/some-repo'
# We will use '.' which means the current directory for now.
PATH_TO_REPO = 'C:/Users/zaify/Coding Projects/math-problem-agent' 

# The maximum number of commits we want to look at.
MAX_COMMITS = 25

def run():
    """
    The main function that runs our analysis.
    """
    print("--- Git Archaeologist ---")

    # Open the repository
    try:
        repo = Repo(PATH_TO_REPO)
    except Exception as e:
        print(f"Error: Could not open repository at '{PATH_TO_REPO}'. Make sure the path is correct and it's a valid Git repo.")
        print(f"Details: {e}")
        return

    # Get the list of commits
    try:
        branch_name = repo.active_branch.name
        print(f"Analyzing branch: '{branch_name}'")
        commits = list(repo.iter_commits(branch_name, max_count=MAX_COMMITS))
    except Exception as e:
        print(f"Error: Could not get commits. Does the repo have a 'main' or 'master' branch with commits?")
        print(f"Details: {e}")
        return

    # Loop through commits and print their messages
    print(f"\n--- Last {len(commits)} Commits ---")
    for commit in commits:
        first_line_of_message = commit.message.strip().split('\n')[0]
        print(f"- {first_line_of_message}")


if __name__ == "__main__":
    run()
