"""
Clean the downloaded bug reports so a model learns from real technical words, not shortcuts.

1. Join each issue's title and body into one text.
2. Remove leakage: any place where the text names a team (like "sig/storage" or "/sig node"),
   because that is the answer written inside the question.
3. Remove noise: GitHub's template headings, hidden HTML comments, links and very long pasted logs.
4. Save the result to data/processed/issues_clean.jsonl (kept local by .gitignore, like the raw text).
"""

import re
from pathlib import Path

import pandas as pd

RAW_FILE = Path("data/raw/issues.jsonl")
CLEAN_FILE = Path("data/processed/issues_clean.jsonl")
MAX_CHARS_PER_CODE_BLOCK = 300  # keep the first lines of a pasted log (usually the error), drop the rest

# All Kubernetes team names, not just our 5, so no team name of any kind is left as a hint
SIG_NAMES = (
    "node|storage|network|cli|api-machinery|apps|auth|autoscaling|architecture|cloud-provider|"
    "cluster-lifecycle|instrumentation|scheduling|release|testing|windows|multicluster|docs|"
    "contributor-experience|scalability|security|k8s-infra|etcd"
)

# Team mentions such as "sig/node", "sig-storage", "sig network", "@kubernetes/sig-cli-bugs"
TEAM_MENTION = re.compile(rf"@?(kubernetes/)?\bsig[/\- ]({SIG_NAMES})(-[a-z-]+)?", re.IGNORECASE)

# Bot commands on their own line, such as "/sig node", "/kind bug", "/triage accepted"
BOT_COMMAND_LINE = re.compile(r"^\s*/[a-z-]+.*$", re.IGNORECASE | re.MULTILINE)

# The questions GitHub's bug template puts in every report (same in every issue, so no signal)
TEMPLATE_HEADINGS = re.compile(
    r"^#+\s*(what happened\??|what did you expect to happen\??|how can we reproduce it.*|"
    r"anything else we need to know\??|kubernetes version|cloud provider|os version|install tools|"
    r"container runtime.*|related plugins.*)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)            # hidden notes in the template
HTML_TAG = re.compile(r"</?(details|summary)[^>]*>", re.IGNORECASE)
MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\((https?://[^)]+)\)")  # [text](url) -> keep the text
BARE_URL = re.compile(r"https?://\S+")
CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)


def shorten_code_block(match):
    """Keep only the start of a pasted log or code block."""
    block_text = match.group(0).strip("`")
    return " " + block_text[:MAX_CHARS_PER_CODE_BLOCK] + " "


def clean_issue_text(title, body):
    """Turn one issue's title and body into one clean text."""
    text = f"{title}\n{body}"
    text = HTML_COMMENT.sub(" ", text)
    text = CODE_BLOCK.sub(shorten_code_block, text)
    text = BOT_COMMAND_LINE.sub(" ", text)
    text = TEAM_MENTION.sub(" ", text)
    text = TEMPLATE_HEADINGS.sub(" ", text)
    text = HTML_TAG.sub(" ", text)
    text = MARKDOWN_LINK.sub(r"\1", text)
    text = BARE_URL.sub(" ", text)
    text = re.sub(r"\s+", " ", text)  # many spaces, tabs and newlines -> one space
    return text.strip()


if __name__ == "__main__":  # I clean the saved file only when I run this script directly
    issues = pd.read_json(RAW_FILE, lines=True)
    raw_text = issues["title"] + "\n" + issues["body"]

    issues["text"] = [clean_issue_text(title, body) for title, body in zip(issues["title"], issues["body"])]

    # Visible checks: leakage before and after, and how much shorter the texts got
    mentions_before = raw_text.apply(lambda t: bool(TEAM_MENTION.search(t))).sum()
    mentions_after = issues["text"].apply(lambda t: bool(TEAM_MENTION.search(t))).sum()
    print(f"Issues that name a team in their text: before {mentions_before}, after {mentions_after}")
    print(f"Median text length in characters: before {raw_text.str.len().median():.0f}, after {issues['text'].str.len().median():.0f}")
    print(f"Issues with empty text after cleaning: {(issues['text'] == '').sum()}")
    print("\nExample, first 400 characters after cleaning:")
    print(issues["text"].iloc[0][:400])

    CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    issues[["issue_number", "team", "text"]].to_json(CLEAN_FILE, orient="records", lines=True, force_ascii=False)
    print(f"\nSaved {len(issues)} cleaned issues to {CLEAN_FILE}")
