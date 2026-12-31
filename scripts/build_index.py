"""
Build the searchable FAISS index of the Kubernetes troubleshooting doc chunks.

1. Read the chunks saved in stage 2.
2. Turn each chunk into a normalized embedding with MiniLM.
3. Save the FAISS index and a small metadata file in models/ (kept local by .gitignore).
"""

import json  # json reads and writes JSON records, a text format with named fields and values
import os  # os lets me set environment variables, settings the program reads when it starts
from pathlib import Path  # Path handles file and folder locations

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"  # keep download progress bars out of my terminal output
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"  # hide the harmless Windows warning about how downloaded files are stored

import faiss  # FAISS is the library that stores vectors and searches for the closest ones
import numpy as np  # NumPy handles tables of numbers; np is its usual short nickname
from sentence_transformers import SentenceTransformer  # SentenceTransformer loads the model that turns text into vectors

CHUNKS_FILE = Path("data/docs/troubleshooting_chunks.jsonl")  # stage 2 chunks, one JSON record per line
INDEX_FILE = Path("models/runbook_index.faiss")  # the searchable index I save here
METADATA_FILE = Path("models/runbook_metadata.json")  # metadata (descriptive details) that links each vector back to its chunk
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # the small embedding model, matching the tokenizer used in stage 2
DIMENSION = 384  # MiniLM represents each text with 384 numbers

chunks = [json.loads(line) for line in CHUNKS_FILE.read_text(encoding="utf-8").splitlines()]  # read every chunk
assert [chunk["chunk_id"] for chunk in chunks] == list(range(len(chunks)))  # chunk IDs must be 0, 1, 2, ... so they match FAISS positions
texts = [chunk["text"] for chunk in chunks]  # take the text of each chunk

model = SentenceTransformer(MODEL_NAME, device="cpu")  # load the model and run it on the CPU, my computer's main processor
embeddings = model.encode(  # turn each text into an embedding, a list of numbers representing its meaning
    texts,  # the chunk texts to embed
    batch_size=32,  # process 32 chunks at a time
    normalize_embeddings=True,  # scale each embedding to length 1, so inner product equals cosine similarity (how similar two directions are)
    convert_to_numpy=True,  # return a NumPy table of numbers
    show_progress_bar=False,  # keep my output short
)  # end of the encode call
embeddings = np.ascontiguousarray(embeddings, dtype="float32")  # FAISS needs 32-bit decimal numbers stored in one continuous block
assert embeddings.shape == (len(chunks), DIMENSION)  # check that I have one row per chunk and 384 numbers in each row

index = faiss.IndexFlatIP(DIMENSION)  # IndexFlatIP compares a query with every stored vector using the inner product
index.add(embeddings)  # store the vectors in order; FAISS position i holds chunk i

metadata = {  # details I need when I load the index later
    "model_name": MODEL_NAME,  # stage 4 must embed questions with the same model
    "dimension": DIMENSION,  # remember how many numbers each vector has
    "chunks_file": CHUNKS_FILE.as_posix(),  # where the full chunk text is saved, written with forward slashes
    "chunks": [  # one metadata entry per vector, in the same order as the index
        {"chunk_id": chunk["chunk_id"], "title": chunk["title"], "url": chunk["url"]}  # ID, page title and source page address
        for chunk in chunks  # repeat for every chunk
    ],  # end of the chunk list
}  # end of the metadata

INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)  # create models/ if it doesn't exist
faiss.write_index(index, str(INDEX_FILE))  # save the FAISS index to disk
METADATA_FILE.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")  # save the metadata as readable JSON

saved_index = faiss.read_index(str(INDEX_FILE))  # reload the index to check that the saved file works
saved_metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))  # reload the metadata too
assert saved_index.ntotal == len(saved_metadata["chunks"]) == len(chunks)  # the index, metadata and chunks must have the same count

scores, ids = saved_index.search(embeddings[:1], 1)  # search the reloaded index with chunk 0's own vector, asking for the top 1 result
best_score = float(scores[0][0])  # the similarity score; 1.0 means the same direction
best_id = int(ids[0][0])  # the position of the best match, which is also its chunk ID
assert best_id == 0 and abs(best_score - 1.0) < 0.001  # chunk 0 should find itself with a score very close to 1

print(f"Vectors: {saved_index.ntotal}")  # show how many vectors are stored
print(f"Dimension: {saved_index.d}")  # show how many numbers are in each vector
print(f"Sanity check: chunk 0 -> chunk {best_id}, score {best_score:.4f} ({saved_metadata['chunks'][best_id]['title']})")  # show the search result
print(f"Saved index to {INDEX_FILE} ({INDEX_FILE.stat().st_size} bytes)")  # show the saved index and its size
print(f"Saved metadata to {METADATA_FILE} ({METADATA_FILE.stat().st_size} bytes)")  # show the saved metadata and its size
