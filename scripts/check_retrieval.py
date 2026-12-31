"""
Check retrieval (finding the doc chunks that best match a question) with 5 sample incident questions.
Print the top 3 chunks for each question and save the printed results to reports/retrieval_check.txt.
"""

import json  # json reads and writes JSON, a text format with named fields and values
import os  # os sets environment variables, settings the program reads when it starts
from pathlib import Path  # Path handles file and folder locations

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"  # keep download progress bars out of my terminal output
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"  # hide the harmless Windows warning about storing downloaded files

import faiss  # FAISS is the library that stores vectors and searches for the closest ones
import numpy as np  # NumPy handles tables of numbers
from sentence_transformers import SentenceTransformer  # SentenceTransformer turns text into embeddings, lists of numbers representing meaning

INDEX_FILE = Path("models/runbook_index.faiss")  # the FAISS index saved in stage 3
METADATA_FILE = Path("models/runbook_metadata.json")  # the details linking each vector to its chunk
REPORT_FILE = Path("reports/retrieval_check.txt")  # where I save the printed results
TOP_K = 3  # show the 3 closest chunks for each question
PREVIEW_CHARS = 300  # show the first 300 characters of each chunk

QUESTIONS = [  # 5 sample incident questions about different parts of the troubleshooting docs
    "My Pod stays stuck in Pending and never starts. How do I find out why?",  # Pod: the smallest unit Kubernetes runs; Pending means waiting to be placed on a machine
    "How do I find out why a container exited or crashed?",  # container: a packaged program running inside a Pod
    "I created a Service but I cannot connect to my application. What should I check?",  # Service: a stable name and address that sends traffic to a set of Pods
    "How do I inspect the containers directly on a node with crictl?",  # node: one machine in the cluster; crictl inspects containers on that machine
    "kubectl keeps losing its connection or returning errors. How can I see more details?",  # kubectl: the command-line tool for controlling a Kubernetes cluster
]  # end of the question list

index = faiss.read_index(str(INDEX_FILE))  # load the saved index
metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))  # load the saved metadata
chunks = [json.loads(line) for line in Path(metadata["chunks_file"]).read_text(encoding="utf-8").splitlines()]  # load the full text of the chunks
assert index.ntotal == len(metadata["chunks"]) == len(chunks)  # make sure the three files still match
model = SentenceTransformer(metadata["model_name"], device="cpu")  # load the same model that embedded the chunks

query_vectors = model.encode(  # turn my questions into vectors with the same settings as stage 3
    QUESTIONS,  # all 5 questions
    normalize_embeddings=True,  # scale each vector to length 1 so the score is cosine similarity, a measure of how similar two meanings are
    convert_to_numpy=True,  # return a NumPy table of numbers
    show_progress_bar=False,  # keep my output short
)  # end of the encode call
query_vectors = np.ascontiguousarray(query_vectors, dtype="float32")  # FAISS needs 32-bit decimal numbers in one continuous block
scores, ids = index.search(query_vectors, TOP_K)  # find the top 3 chunks for each question

lines = []  # the lines I print and save
for q, question in enumerate(QUESTIONS):  # go through each question with its position
    lines.append(f"Question {q + 1}: {question}")  # show the question, numbered from 1
    for rank in range(TOP_K):  # go through its 3 results, best first
        chunk_id = int(ids[q][rank])  # the position FAISS returned, which is also the chunk ID
        info = metadata["chunks"][chunk_id]  # look up the title and source address
        preview = chunks[chunk_id]["text"][:PREVIEW_CHARS]  # take a short preview of the chunk text
        lines.append(f"  {rank + 1}. score {float(scores[q][rank]):.4f} | chunk {chunk_id} | {info['title']}")  # show the rank, score and source
        lines.append(f"     {info['url']}")  # show the link to the source page
        lines.append(f"     {preview}...")  # show the preview
    lines.append("")  # add a blank line between questions

lines.append("Source: Kubernetes documentation by The Kubernetes Authors, CC BY 4.0; text cleaned and split into chunks.")  # credit the source as its license requires
output = "\n".join(lines) + "\n"  # join everything into one text
print(output, end="")  # print the results in the terminal
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)  # create reports/ if it doesn't exist
REPORT_FILE.write_text(output, encoding="utf-8")  # save the same results as a report
