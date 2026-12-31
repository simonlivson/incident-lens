"""
Download the official Kubernetes troubleshooting docs for IncidentLens.

1. Fetch each chosen kubernetes.io troubleshooting page.
2. Keep the page title, the page URL, and the main article text.
3. Save one JSON record per page to data/docs/troubleshooting_docs.jsonl.
   The docs are public and licensed CC BY 4.0, so the saved text may be committed
   together with the attribution in data/docs/ATTRIBUTION.txt.
"""

import json  # json writes each page as one JSON line. JSON is a text format for structured data
import time  # time adds a short pause between downloads
from html.parser import HTMLParser  # HTMLParser is Python's HTML parser: it reads the page tags one by one
from pathlib import Path  # Path builds the output folder and file paths

import requests  # requests downloads each page over HTTP, the protocol used to ask a website for a page

# The official troubleshooting pages used for Day 3.
# Monitoring and logging setup pages are left out to keep the index focused on troubleshooting.
DOC_URLS = [  # the list of pages to download
    "https://kubernetes.io/docs/tasks/debug/",  # overview of monitoring, logging, and debugging
    "https://kubernetes.io/docs/tasks/debug/debug-application/",  # troubleshooting applications overview
    "https://kubernetes.io/docs/tasks/debug/debug-application/debug-pods/",  # how to debug Pods. A Pod is the smallest thing Kubernetes runs, holding one or more containers. A container is a packaged program kept separate from other programs on the same machine
    "https://kubernetes.io/docs/tasks/debug/debug-application/debug-running-pod/",  # how to debug a Pod that is already running
    "https://kubernetes.io/docs/tasks/debug/debug-application/debug-service/",  # how to debug Services. A Service is a stable name and address for a set of Pods
    "https://kubernetes.io/docs/tasks/debug/debug-application/debug-statefulset/",  # how to debug a StatefulSet, which manages Pods that keep a stable name and storage
    "https://kubernetes.io/docs/tasks/debug/debug-application/determine-reason-pod-failure/",  # why a Pod failed
    "https://kubernetes.io/docs/tasks/debug/debug-application/debug-init-containers/",  # how to debug init containers, which run before the main containers in a Pod
    "https://kubernetes.io/docs/tasks/debug/debug-application/get-shell-running-container/",  # how to open a shell in a running container, a packaged program
    "https://kubernetes.io/docs/tasks/debug/debug-cluster/",  # troubleshooting clusters. A cluster is the group of machines Kubernetes manages
    "https://kubernetes.io/docs/tasks/debug/debug-cluster/troubleshoot-kubectl/",  # troubleshooting kubectl, the command-line tool for a Kubernetes cluster
    "https://kubernetes.io/docs/tasks/debug/debug-cluster/crictl/",  # debugging nodes with crictl. A node is one machine; crictl inspects containers on that node
    "https://kubernetes.io/docs/tasks/debug/debug-cluster/kubectl-node-debug/",  # debugging nodes with kubectl
    "https://kubernetes.io/docs/tasks/debug/debug-cluster/topology/",  # troubleshooting topology, meaning how processors and devices are laid out on a node
    "https://kubernetes.io/docs/tasks/debug/debug-cluster/windows/",  # Windows debugging tips
    "https://kubernetes.io/docs/tasks/debug/debug-cluster/local-debugging/",  # debugging services locally with telepresence, which connects a local program to a cluster
]  # end of the page list

OUTPUT_FILE = Path("data/docs/troubleshooting_docs.jsonl")  # JSONL: one JSON record, one downloaded page, per line
ATTRIBUTION_FILE = Path("data/docs/ATTRIBUTION.txt")  # license and source note saved next to the text
LICENSE_NAME = "CC BY 4.0"  # the license printed in the kubernetes.io footer
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"  # the license text itself
ATTRIBUTION = (  # start of the attribution text
    "Kubernetes documentation, copyright The Kubernetes Authors. "
    "Distributed under CC BY 4.0. "
    "Source pages are listed in troubleshooting_docs.jsonl. "
    "Stage 1 keeps the main article text, including the page feedback footer, "
    "which the cleaning stage removes."
)  # attribution required by CC BY 4.0


class ArticleParser(HTMLParser):  # an HTML parser that keeps only the article text
    """Collect the visible text inside the main article of one docs page."""

    def __init__(self):  # set up the empty parser
        super().__init__()  # start the HTML parser itself
        self.in_article = False  # True while we are inside the main article
        self.article_depth = 0  # how many div tags deep we are inside that article
        self.skip_depth = 0  # how many skipped tags, such as script, we are inside
        self.in_heading = False  # True while reading the page heading
        self.title_parts = []  # pieces of the page heading
        self.text_parts = []  # pieces of the article text

    def handle_starttag(self, tag, attrs):  # called when an opening tag is read
        attributes = dict(attrs)  # turn the tag attributes into a dictionary
        if tag == "div" and attributes.get("class") == "td-content":  # the article starts here
            self.in_article = True  # this div is the main article
            self.article_depth = 1  # we have entered one div
            return  # the opening div itself is not text
        if not self.in_article:  # still outside the article
            return  # ignore the site menu and the rest of the page
        if tag == "div":  # another div inside the article
            self.article_depth += 1  # a nested div inside the article
        if tag in {"script", "style"}:  # script and style are not article text
            self.skip_depth += 1  # do not keep script or style text
        if tag in {"p", "h1", "h2", "h3", "h4", "li", "pre", "tr", "br"}:  # these tags begin a new block
            self.text_parts.append("\n")  # start these blocks on a new line
        if tag == "h1":  # the main heading
            self.in_heading = True  # the next text is the page title

    def handle_endtag(self, tag):  # called when a closing tag is read
        if self.in_article and tag in {"script", "style"} and self.skip_depth:  # leaving a skipped tag
            self.skip_depth -= 1  # finished a skipped tag
        if self.in_article and tag == "div":  # leaving a div
            self.article_depth -= 1  # leaving one div
            if self.article_depth == 0:  # this was the article's own div
                self.in_article = False  # leaving the main article
        if tag == "h1":  # the heading is finished
            self.in_heading = False  # finished the page heading
        if self.in_article and tag in {"p", "h1", "h2", "h3", "h4", "li", "pre"}:  # these tags end a block
            self.text_parts.append("\n")  # end these blocks with a new line

    def handle_data(self, data):  # called for the text between tags
        if self.in_heading:  # this text belongs to the title
            self.title_parts.append(data)  # keep the heading as the title
        if self.in_article and self.skip_depth == 0:  # visible article text
            self.text_parts.append(data)  # keep visible article text

    def title(self):  # return the page title
        return " ".join("".join(self.title_parts).split())  # one clean title line

    def text(self):  # return the cleaned article text
        raw_text = "".join(self.text_parts)  # join the collected pieces
        lines = [" ".join(line.split()) for line in raw_text.splitlines()]  # squeeze extra spaces
        kept_lines = []  # lines we keep, without long runs of blank lines
        blank_run = 0  # how many blank lines we have just seen
        for line in lines:  # look at each line
            if line == "":  # this line is blank
                blank_run += 1  # count this blank line
                if blank_run > 1:  # a second blank line in a row
                    continue  # keep at most one blank line in a row
            else:  # this line has text
                blank_run = 0  # a text line ends the blank run
            kept_lines.append(line)  # keep this line
        return "\n".join(kept_lines).strip()  # the article text as one string


def download_page(url):  # download one page
    """Download one docs page and return its title and article text."""
    response = requests.get(url, timeout=30, headers={"User-Agent": "IncidentLens-docs-download"})  # fetch the page
    response.raise_for_status()  # stop with a clear error if the site refuses
    parser = ArticleParser()  # a fresh parser for this page
    parser.feed(response.text)  # read the HTML and collect the article
    title = parser.title()  # the page heading
    text = parser.text()  # the main article text
    if not title or not text:  # the page did not give us a title and text
        raise SystemExit(f"No article text found on {url}")  # stop if the page layout changed
    return title, text  # give both back to the caller


records = []  # downloaded pages, in the same order as DOC_URLS

for url in DOC_URLS:  # download each chosen page
    title, text = download_page(url)  # download and extract one page
    records.append({  # store this page
        "url": url,  # where the page came from
        "title": title,  # the page heading
        "text": text,  # the main article text
        "license": LICENSE_NAME,  # CC BY 4.0
        "license_url": LICENSE_URL,  # link to the license
    })  # one record for this page
    print(f"Downloaded: {title} ({len(text)} characters)")  # show progress
    time.sleep(1)  # short pause between requests, to be polite to the docs site

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)  # create data/docs/ if it does not exist
with OUTPUT_FILE.open("w", encoding="utf-8") as output_file:  # open the output file for writing
    for record in records:  # write each page
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")  # save one page per line

ATTRIBUTION_FILE.write_text(ATTRIBUTION + "\n", encoding="utf-8")  # save the attribution note

print(f"Saved {len(records)} pages to {OUTPUT_FILE}")  # final count
print(f"Saved attribution to {ATTRIBUTION_FILE}")  # confirm the attribution file
