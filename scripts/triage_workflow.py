"""
Run an incident through the first two steps of my LangGraph workflow.
1. Classify: predict the team with my saved TF-IDF and Logistic Regression model.
2. Retrieve: find the 3 closest Kubernetes documentation chunks with FAISS.
I run this file from the repository root: python scripts/triage_workflow.py
"""

import json
import os
from pathlib import Path
from typing import TypedDict

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"  # I hide download progress bars
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"  # I hide the Windows cache warning

import faiss
import joblib
import numpy as np
from langgraph.graph import END, START, StateGraph
from sentence_transformers import SentenceTransformer

from clean_text import clean_issue_text  # I reuse the same cleaning as on Day 1

CLASSIFIER_FILE = Path("models/baseline_tfidf_logreg.joblib")  # I saved this model on Day 2
INDEX_FILE = Path("models/runbook_index.faiss")  # I built this search index on Day 3
METADATA_FILE = Path("models/runbook_metadata.json")  # I stored each chunk's title and URL here
REPORT_FILE = Path("reports/classification_retrieval_check.txt")
TOP_K = 3  # I retrieve the 3 closest chunks
PREVIEW_CHARS = 300  # I print only the start of each chunk

SAMPLES = [
    {
        "title": "Pod stays in Pending",
        "body": "I created a Pod, but it stays in Pending and never starts. How do I find out why?",
    },
    {
        "title": "PersistentVolumeClaim is not bound",
        "body": "My PersistentVolumeClaim stays unbound, and the persistent volume is never attached or mounted into my Pod.",
    },
    {
        "title": "Cannot connect to my Service",
        "body": "I created a Service, but other Pods cannot connect to my application through it.\n/sig network",
    },
    {
        "title": "kubectl completion does not work",
        "body": "The kubectl command prints different output than before, and shell completion for kubectl is broken in my terminal.",
    },
]


class TriageState(TypedDict, total=False):
    """The shared data I pass between the steps."""
    title: str
    body: str
    text: str
    classifier: str
    predicted_team: str
    confidence: float
    sources: list[dict]


def create_workflow():
    """Load my saved models once and connect the workflow steps."""
    for path in [CLASSIFIER_FILE, INDEX_FILE, METADATA_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"I could not find {path}. Run from the repository root and check the saved files.")

    saved = joblib.load(CLASSIFIER_FILE)  # I load the dictionary saved by scripts/tune_baseline.py
    tfidf = saved["tfidf"]  # I reuse the word weights learned from training issues
    classifier = saved["model"]  # I reuse the trained Logistic Regression model

    index = faiss.read_index(str(INDEX_FILE))  # I load my FAISS search index
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    with Path(metadata["chunks_file"]).open(encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file]  # I read one documentation chunk per line
    assert index.ntotal == len(metadata["chunks"]) == len(chunks), "My index and chunks have different lengths"
    for position, chunk in enumerate(chunks):
        assert chunk["chunk_id"] == metadata["chunks"][position]["chunk_id"] == position, "My chunk order does not match"
    embedder = SentenceTransformer(metadata["model_name"], device="cpu")  # I load the same MiniLM model used for the index

    def classify(state: TriageState) -> dict:
        """Clean the incident and predict its team."""
        title = state.get("title", "")
        body = state.get("body", "")
        if not isinstance(title, str) or not isinstance(body, str):
            raise ValueError("The incident title and body must be text.")
        text = clean_issue_text(title, body)
        if not text:
            raise ValueError("The incident is empty after cleaning.")

        numbers = tfidf.transform([text])  # I turn the incident into TF-IDF numbers without learning new words
        probabilities = classifier.predict_proba(numbers)[0]  # I get one probability for each team
        # By hand: I look through the probabilities and keep the position of the largest one
        best = int(np.argmax(probabilities))
        return {
            "text": text,
            "classifier": "TF-IDF + Logistic Regression",
            "predicted_team": str(classifier.classes_[best]),
            "confidence": float(probabilities[best]),
        }

    def retrieve(state: TriageState) -> dict:
        """Find the documentation chunks closest to the cleaned incident."""
        vector = embedder.encode(
            [state["text"]],
            normalize_embeddings=True,  # I make the vector length 1, as I did for the index
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vector = np.ascontiguousarray(vector, dtype="float32")  # I give FAISS the number format it expects
        scores, ids = index.search(vector, TOP_K)

        sources = []
        for score, chunk_id in zip(scores[0], ids[0]):
            chunk = chunks[int(chunk_id)]
            sources.append({
                "chunk_id": int(chunk_id),
                "title": chunk["title"],
                "url": chunk["url"],
                "similarity": round(float(score), 4),
                "text": chunk["text"],  # I keep the full chunk for the later drafting step
            })
        return {"sources": sources}

    graph = StateGraph(TriageState)
    graph.add_node("classify", classify)  # I add my first step
    graph.add_node("retrieve", retrieve)  # I add my second step
    graph.add_edge(START, "classify")  # I start with classification
    graph.add_edge("classify", "retrieve")  # I then search for documentation
    graph.add_edge("retrieve", END)  # I stop here until I add drafting or escalation
    return graph.compile()


if __name__ == "__main__":
    workflow = create_workflow()
    lines = ["Starting at classify, then retrieve. Loaded my saved classifier and runbook index.", ""]

    for number, sample in enumerate(SAMPLES, start=1):
        result = workflow.invoke(sample)
        output = {
            "text": result["text"],
            "classifier": result["classifier"],
            "predicted_team": result["predicted_team"],
            "confidence": round(result["confidence"], 4),
            "sources": [
                {
                    "chunk_id": source["chunk_id"],
                    "title": source["title"],
                    "url": source["url"],
                    "similarity": source["similarity"],
                    "preview": source["text"][:PREVIEW_CHARS],
                }
                for source in result["sources"]
            ],
        }
        lines.append(f"Sample incident {number} (made up): {sample['title']}")
        lines.append(json.dumps(output, indent=2, ensure_ascii=False))
        lines.append(f"Conclusion: I predicted {result['predicted_team']} and found {len(result['sources'])} documentation chunks.")
        lines.append("")

    try:
        workflow.invoke({"title": " ", "body": ""})
    except ValueError as error:
        lines.append(f"Empty incident check: {error}")
    else:
        raise AssertionError("I expected the empty incident to be rejected.")

    lines.append("Source: Kubernetes documentation by The Kubernetes Authors, CC BY 4.0; text cleaned and split into chunks.")
    report = "\n".join(lines) + "\n"
    print(report, end="")
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(f"Saved {REPORT_FILE.as_posix()}")
