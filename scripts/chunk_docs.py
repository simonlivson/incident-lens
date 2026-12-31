"""
Clean the downloaded Kubernetes troubleshooting docs and split them into chunks.
A chunk (a smaller piece of a document) is what the search will return later.

1. Remove the feedback footer from each page and join the lines into one text.
2. Split each page into chunks of at most 200 tokens with about 30 tokens of overlap.
3. Save the chunks with their source URL and license to data/docs/troubleshooting_chunks.jsonl.
"""

import json  # json reads and writes JSON records, a text format that stores named fields and values
from pathlib import Path  # Path handles file and folder locations

from transformers import AutoTokenizer  # AutoTokenizer loads the matching tokenizer, the tool that splits text into tokens

INPUT_FILE = Path("data/docs/troubleshooting_docs.jsonl")  # stage 1 pages in JSONL, one JSON record per line
OUTPUT_FILE = Path("data/docs/troubleshooting_chunks.jsonl")  # where the cleaned chunks are saved
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # the small model that, in stage 3, turns each chunk into an embedding (a list of numbers representing its meaning)
CHUNK_TOKENS = 200  # maximum per chunk; a token is a word or part of a word, and MiniLM reads at most 256 and cuts off the rest
OVERLAP_TOKENS = 30  # repeat about 30 tokens between neighboring chunks so a sentence split at a boundary is still readable
FOOTER = "Feedback\n\nWas this page helpful?"  # marks the start of the repeated footer at the end of every page

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)  # load only the tokenizer; a token (a word or part of a word) is what the model counts


def count_tokens(text):  # define a function, a reusable named block of code, that counts tokens
    """Count all tokens, including the two special tokens that mark the start and end."""
    encoded = tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)  # tokenize the whole text without cutting it
    return len(encoded["input_ids"])  # input_ids is the list of numbers that stand for the tokens


def clean_text(page):  # define the function that cleans one page
    """Remove the feedback footer and extra spaces and line breaks from one page."""
    text = page["text"]  # the article text saved in stage 1
    footer_at = text.rfind(FOOTER)  # find the last occurrence of the footer
    if footer_at == -1:  # -1 means the footer was not found
        raise SystemExit(f"Feedback footer not found on {page['url']}")  # stop rather than silently keep unwanted text
    text = text[:footer_at]  # keep only the text before the footer
    text = " ".join(text.split())  # join all words with single spaces, keeping commands and their capitalization
    return text.removeprefix(page["title"] + " ")  # remove the opening page title here, because each chunk adds its own


def split_page(title, text):  # define the function that splits one page into chunks
    """Split one page into overlapping chunks that start and end on whole words."""
    words = text.split()  # split the page into whole words
    chunks = []  # the chunks made from this page
    start = 0  # index (position in the list) of the first word of the current chunk
    while start < len(words):  # continue until every word is covered
        end = start  # position just after the last word of the current chunk
        used = count_tokens(title + ".")  # count the title, which goes at the start of every chunk for context
        while end < len(words):  # add words while they fit
            word_tokens = len(tokenizer.tokenize(words[end]))  # count the tokens in the next single word
            if used + word_tokens > CHUNK_TOKENS:  # adding this word would make the chunk too long
                break  # stop adding words to this chunk
            used += word_tokens  # add this word's tokens to the running count
            end += 1  # include this word in the chunk
        if end == start:  # not even one word fit
            raise SystemExit(f"Cannot split page: {title}")  # stop instead of looping forever
        chunk_text = title + ". " + " ".join(words[start:end])  # put the page title before the chunk's words
        while count_tokens(chunk_text) > CHUNK_TOKENS:  # joining words can slightly change the token count
            end -= 1  # remove the last word
            if end == start:  # nothing is left
                raise SystemExit(f"Cannot split page: {title}")  # stop instead of looping forever
            chunk_text = title + ". " + " ".join(words[start:end])  # rebuild the shorter chunk
        chunks.append(chunk_text)  # keep this chunk
        if end == len(words):  # this chunk reached the end of the page
            break  # no need to create another chunk
        next_start = end  # start looking backward from the end of this chunk
        overlap = 0  # how many tokens will be repeated
        while next_start > start + 1:  # always move forward by at least one word
            word_tokens = len(tokenizer.tokenize(words[next_start - 1]))  # count the tokens in the previous word
            if overlap + word_tokens > OVERLAP_TOKENS:  # repeating this word would exceed the overlap
                break  # stop adding overlap
            overlap += word_tokens  # add this word to the overlap count
            next_start -= 1  # move the next chunk's start back by one word
        start = next_start  # begin the next chunk with the repeated words
    return chunks  # all chunks of this page, in reading order


pages = [json.loads(line) for line in INPUT_FILE.read_text(encoding="utf-8").splitlines()]  # read every saved page; UTF-8 is the standard text encoding
chunks = []  # all chunks from all pages

for page in pages:  # process each page in order
    cleaned = clean_text(page)  # remove the footer and tidy the spacing
    page_chunks = split_page(page["title"], cleaned)  # split this page into overlapping chunks
    for number, chunk_text in enumerate(page_chunks, start=1):  # number the chunks of this page starting at 1
        chunks.append({  # save one record per chunk
            "chunk_id": len(chunks),  # position across all chunks, starting at 0; it will match the FAISS index (the searchable collection of number lists) in stage 3
            "url": page["url"],  # the source page, so a search result can link back to it
            "title": page["title"],  # the source page title
            "part": number,  # which chunk this is within its page
            "text": chunk_text,  # the page title followed by the chunk's text
            "tokens": count_tokens(chunk_text),  # the total number of tokens the model will read
            "license": page["license"],  # keep the license, CC BY 4.0, which allows reuse with credit
            "license_url": page["license_url"],  # keep the link to the license
            "changes": "Kubernetes documentation by The Kubernetes Authors; feedback footer removed, whitespace joined, split into chunks, and title added.",  # say what I changed, as the license asks
        })  # end of this chunk record
    print(f"{page['title']}: {len(page['text'])} -> {len(cleaned)} characters, {len(page_chunks)} chunks")  # show the cleaning result per page

OUTPUT_FILE.write_text("".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks), encoding="utf-8")  # write all chunks, one JSON record per line

print(f"Saved {len(chunks)} chunks from {len(pages)} pages to {OUTPUT_FILE}")  # final count
print(f"Tokens per chunk: smallest {min(c['tokens'] for c in chunks)}, largest {max(c['tokens'] for c in chunks)}")  # check that every chunk respects the limit
example = next(c for c in chunks if "If a Pod is stuck in Pending it means" in c["text"] and "hostPort" in c["text"])  # pick one example chunk about a pending Pod (the smallest unit Kubernetes runs, waiting to be placed on a machine)
print(f"\nExample chunk {example['chunk_id']} ({example['tokens']} tokens, {example['url']}):")  # show where the example came from
print(example["text"])  # show the example text
