# main.py
import os
import subprocess
import time
import shutil
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
import httpx
import google.generativeai as genai

# --- Pydantic Models ---
class Attachment(BaseModel):
    name: str
    url: str

class TaskRequest(BaseModel):
    email: str
    secret: str
    task: str
    round: int
    nonce: str
    brief: str
    checks: list[str]
    evaluation_url: str
    attachments: list[Attachment] | None = None

class NotificationPayload(BaseModel):
    email: str
    task: str
    round: int
    nonce: str
    repo_url: str
    commit_sha: str
    pages_url: str

# --- FastAPI App ---
app = FastAPI()

# --- Environment Variables & API Config ---
STUDENT_SECRET = os.environ.get("MY_SECRET")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GITHUB_PAT = os.environ.get("GITHUB_PAT")
GITHUB_USERNAME = os.environ.get("GITHUB_USERNAME")

if not all([STUDENT_SECRET, GEMINI_API_KEY, GITHUB_PAT, GITHUB_USERNAME]):
    raise ValueError("One or more required environment variables are not set!")

genai.configure(api_key=GEMINI_API_KEY)

# --- Helper Functions ---
def run_command(command: list[str], working_dir: str = "."):
    """Run a shell command and raise an error if it fails."""
    print(f"Running command: {' '.join(command)}")
    result = subprocess.run(command, capture_output=True, text=True, cwd=working_dir)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        raise RuntimeError(f"Command failed: {' '.join(command)}\nError: {result.stderr}")
    print(result.stdout)
    return result

def generate_code_with_gemini(brief: str, checks: list[str], previous_code: str | None = None) -> str:
    """Generates or revises HTML code using the Gemini API."""
    print("Generating code with Gemini...")

    if previous_code:
        prompt = f"""
        You are an expert web developer who revises existing code based on new requirements.
        Your task is to modify the following HTML code based on the brief.

        PREVIOUS CODE:
        ```html
        {previous_code}
        ```

        BRIEF FOR MODIFICATION:
        "{brief}"

        The page will be evaluated using these automated checks:
        {checks}

        RULES:
        1. Create a complete, valid HTML file with all CSS and JavaScript embedded.
        2. Output ONLY the raw, complete, and updated HTML code. Do not include explanations or markdown.
        """
    else:
        prompt = f"""
        You are an expert web developer creating single-file, zero-dependency HTML applications.
        Your task is to generate the code for a web page based on the following brief.
        BRIEF: "{brief}"
        The page will be evaluated using these automated checks: {checks}
        RULES:
        1. Create a complete, valid HTML file with all CSS and JavaScript embedded.
        2. Output ONLY the raw HTML code. Do not include explanations or markdown fences like ```html.
        """

    try:
        model = genai.GenerativeModel('models/gemini-flash-latest')
        response = model.generate_content(prompt)
        return response.text.strip().replace("```html", "").replace("```", "").strip()
    except Exception as e:
        print(f"An error occurred with the Gemini API: {e}")
        return f"<html><body><h1>Error generating code</h1><p>{e}</p></body></html>"

def setup_github_repo(repo_name: str, generated_html: str):
    """Creates a new GitHub repo, pushes code, and enables Pages."""
    repo_url = f"https://github.com/{GITHUB_USERNAME}/{repo_name}.git"
    pages_url = f"https://{GITHUB_USERNAME}.github.io/{repo_name}/"
    local_repo_path = f"./{repo_name}"

    if os.path.exists(local_repo_path):
        shutil.rmtree(local_repo_path)

    run_command(["gh", "repo", "create", repo_name, "--public"])
    run_command(["git", "clone", repo_url, local_repo_path])

    with open(os.path.join(local_repo_path, "index.html"), "w") as f:
        f.write(generated_html)
    with open(os.path.join(local_repo_path, "LICENSE"), "w") as f:
        f.write("MIT License...")
    with open(os.path.join(local_repo_path, "README.md"), "w") as f:
        f.write(f"# {repo_name}\n\nThis project was auto-generated.")

    run_command(["git", "add", "."], working_dir=local_repo_path)
    run_command(["git", "commit", "-m", "Initial commit (Round 1)"], working_dir=local_repo_path)
    run_command(["git", "push", "origin", "main"], working_dir=local_repo_path)

    commit_sha = run_command(["git", "rev-parse", "HEAD"], working_dir=local_repo_path).stdout.strip()

    print("Enabling GitHub Pages...")
    run_command([
        "gh", "api", "--method", "POST",
        f"/repos/{GITHUB_USERNAME}/{repo_name}/pages",
        "-f", "build_type=workflow",
        "-f", "source[branch]=main",
        "-f", "source[path]=/"
    ])

    print("Waiting 60 seconds for GitHub Pages to deploy...")
    time.sleep(60)
    return repo_url, pages_url, commit_sha

def revise_github_repo(repo_name: str, revised_html: str):
    """Clones an existing repo, updates files, and pushes changes."""
    repo_url = f"https://github.com/{GITHUB_USERNAME}/{repo_name}.git"
    pages_url = f"https://{GITHUB_USERNAME}.github.io/{repo_name}/"
    local_repo_path = f"./{repo_name}"

    if os.path.exists(local_repo_path):
        shutil.rmtree(local_repo_path)

    run_command(["git", "clone", repo_url, local_repo_path])

    with open(os.path.join(local_repo_path, "index.html"), "w") as f:
        f.write(revised_html)
    with open(os.path.join(local_repo_path, "README.md"), "a") as f:
        f.write("\n\n## Round 2 Update\n\n- The application was updated based on a new brief.")

    run_command(["git", "add", "."], working_dir=local_repo_path)
    run_command(["git", "commit", "-m", "Apply revisions (Round 2)"], working_dir=local_repo_path)
    run_command(["git", "push", "origin", "main"], working_dir=local_repo_path)

    commit_sha = run_command(["git", "rev-parse", "HEAD"], working_dir=local_repo_path).stdout.strip()

    print("Waiting 60 seconds for GitHub Pages to redeploy...")
    time.sleep(60)
    return repo_url, pages_url, commit_sha

def notify_evaluation_server(url: str, payload: NotificationPayload):
    """Sends final data to evaluation server with retries."""
    delays = [1, 2, 4, 8]
    for attempt, delay in enumerate(delays):
        try:
            print(f"Attempting to notify evaluation server at {url}...")
            with httpx.Client() as client:
                response = client.post(url, json=payload.model_dump(), timeout=20.0)
            print(f"Evaluation server responded with status: {response.status_code}")
            if response.status_code == 200:
                print("Notification successful!")
                return
        except httpx.RequestError as e:
            print(f"An error occurred while sending notification: {e}")

        if attempt < len(delays) - 1:
            print(f"Retrying in {delay} seconds...")
            time.sleep(delay)

    print("Failed to notify evaluation server after multiple attempts.")

# --- Main Endpoint ---
@app.post("/api-endpoint")
async def process_task_request(request: TaskRequest, background_tasks: BackgroundTasks):
    if request.secret != STUDENT_SECRET:
        raise HTTPException(status_code=403, detail="Invalid secret")
    background_tasks.add_task(handle_build_or_revise, request)
    return {"status": "Request received and is being processed."}

def handle_build_or_revise(request: TaskRequest):
    print(f"Background task started for task: {request.task}, round: {request.round}")
    repo_name = request.task

    if request.round == 1:
        generated_html = generate_code_with_gemini(request.brief, request.checks)
        repo_url, pages_url, commit_sha = setup_github_repo(repo_name, generated_html)
    else:
        local_repo_path = f"./{repo_name}"
        repo_url = f"https://github.com/{GITHUB_USERNAME}/{repo_name}.git"
        if os.path.exists(local_repo_path):
            shutil.rmtree(local_repo_path)
        run_command(["git", "clone", repo_url, local_repo_path])

        with open(os.path.join(local_repo_path, "index.html"), "r") as f:
            previous_code = f.read()

        revised_html = generate_code_with_gemini(request.brief, request.checks, previous_code)
        repo_url, pages_url, commit_sha = revise_github_repo(repo_name, revised_html)

    print("GitHub setup and deployment complete.")

    payload = NotificationPayload(
        email=request.email,
        task=request.task,
        round=request.round,
        nonce=request.nonce,
        repo_url=repo_url.replace(".git", ""),
        commit_sha=commit_sha,
        pages_url=pages_url,
    )

    notify_evaluation_server(request.evaluation_url, payload)
    print("--- Background task finished ---")

@app.get("/")
def read_root():
    return {"message": "API server is running!"}
