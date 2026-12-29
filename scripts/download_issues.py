"""
Download Kubernetes bug reports for IncidentLens.

1. Ask GitHub's API for bug reports in kubernetes/kubernetes that carry one of our 5 team labels.
2. Keep only real issues (not pull requests) that have exactly ONE of the 5 team labels.
3. Save each issue's number, team, title, opening text and date to data/raw/issues.jsonl
   (data/raw/ is in .gitignore, so the issue text never goes public).
"""

import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# The 5 teams (SIGs) we route bug reports to
TEAM_LABELS = ["sig/node", "sig/api-machinery", "sig/storage", "sig/network", "sig/cli"]

REPO = "kubernetes/kubernetes"
ISSUES_URL = f"https://api.github.com/repos/{REPO}/issues"
PAGES_PER_TEAM = 20  # 20 pages x 100 issues = up to 2,000 issues per team
OUTPUT_FILE = Path("data/raw/issues.jsonl")

# Read GITHUB_TOKEN from the .env file, so the token is never written in the code
load_dotenv()
github_token = os.getenv("GITHUB_TOKEN")
if not github_token:
    raise SystemExit("No GITHUB_TOKEN found. Add it to the .env file.")

request_headers = {
    "Authorization": f"Bearer {github_token}",  # proves the request comes from me
    "Accept": "application/vnd.github+json",    # asks GitHub for its standard JSON answer
}


def fetch_issue_page(team_label, page_number):
    """Ask GitHub for one page (up to 100) of bug reports with this team label."""
    query_parameters = {
        "labels": f"kind/bug,{team_label}",  # the issue must have BOTH labels
        "state": "all",                       # open and closed issues
        "per_page": 100,
        "page": page_number,
    }
    response = requests.get(ISSUES_URL, headers=request_headers, params=query_parameters, timeout=30)
    response.raise_for_status()  # stop with a clear error if GitHub refuses
    return response.json()       # turns GitHub's JSON text into a list of Python dictionaries


def team_labels_on(issue):
    """Return which of our 5 team labels this issue carries."""
    label_names = [label["name"] for label in issue["labels"]]
    return [name for name in label_names if name in TEAM_LABELS]


kept_issues = {}  # issue number -> record (a dictionary, so the same issue is never saved twice)

for team_label in TEAM_LABELS:
    for page_number in range(1, PAGES_PER_TEAM + 1):
        issues_on_page = fetch_issue_page(team_label, page_number)
        if not issues_on_page:
            break  # no more issues for this team

        for issue in issues_on_page:
            if "pull_request" in issue:
                continue  # GitHub lists pull requests here too; we only want bug reports
            teams = team_labels_on(issue)
            if len(teams) != 1:
                continue  # owned by 2+ teams: no single right answer, so skip it
            kept_issues[issue["number"]] = {
                "issue_number": issue["number"],
                "team": teams[0],
                "title": issue["title"],
                "body": issue["body"] or "",  # some issues have no text at all
                "created_at": issue["created_at"],
            }

        print(f"{team_label}: page {page_number} done, {len(kept_issues)} issues kept so far")
        time.sleep(1)  # short pause between requests, to be polite to GitHub's servers

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)  # create data/raw/ if it doesn't exist
with OUTPUT_FILE.open("w", encoding="utf-8") as output_file:
    for record in kept_issues.values():
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Saved {len(kept_issues)} issues to {OUTPUT_FILE}")