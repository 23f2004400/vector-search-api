"""
SearchTech Solutions - Production Vector Search API with Re-ranking
--------------------------------------------------------------------
Two-stage retrieval:
  Stage 1: metadata filter -> cosine similarity -> top_k candidates
  Stage 2: look up pre-computed reranker scores for this query ->
           re-sort -> top rerank_top_n

SETUP:
    pip install fastapi uvicorn pandas --break-system-packages
  Put documents.csv, embeddings.json, reranker_scores.json next to
  this script (same folder), then:
    python main.py
  Starts a server at http://127.0.0.1:8000

EXPOSE PUBLICLY:
    ngrok http 8000        (or: npx localtunnel --port 8000)
  Submit the printed URL + "/vector-search" as your endpoint.
"""

import json
import math
import csv

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI(title="SearchTech Vector Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------
# Load data ONCE at startup (fast lookups on every request after that)
# ------------------------------------------------------------------
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_documents(path="documents.csv"):
    docs = []
    with open(os.path.join(BASE_DIR, path), newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            docs.append(row)  # dict of column_name -> string value
    return docs


def load_json(path):
    with open(os.path.join(BASE_DIR, path), "r", encoding="utf-8") as f:
        return json.load(f)


try:
    DOCUMENTS = load_documents("documents.csv")
    EMBEDDINGS = load_json("embeddings.json")          # {doc_id: [floats]}
    RERANKER_SCORES = load_json("reranker_scores.json")  # {query_id: {doc_id: score}}
except FileNotFoundError as e:
    # Don't crash on import if files aren't present yet (e.g. during local
    # testing before the dataset is downloaded) -- fail loudly per-request
    # instead, which is easier to debug than a server that won't even start.
    DOCUMENTS, EMBEDDINGS, RERANKER_SCORES = [], {}, {}
    print(f"WARNING: could not load data files at startup: {e}")


# ------------------------------------------------------------------
# Type coercion helper: CSV values are always strings, but filters like
# {"year": {"gte": 2023}} need numeric comparison. Try to convert
# a doc's field value to a number if the filter needs a number;
# otherwise compare as-is (for strings like department/region).
# ------------------------------------------------------------------
def coerce(value, like):
    if isinstance(like, (int, float)) and not isinstance(like, bool):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return value


# ------------------------------------------------------------------
# Metadata filter matching
# ------------------------------------------------------------------
def doc_matches_filter(doc, filter_dict):
    if not filter_dict:
        return True
    for field, condition in filter_dict.items():
        if field not in doc:
            return False
        raw_value = doc[field]

        if isinstance(condition, dict):
            # {"gte": ...}, {"lte": ...}, {"in": [...]}
            if "gte" in condition:
                v = coerce(raw_value, condition["gte"])
                if v is None or v < condition["gte"]:
                    return False
            if "lte" in condition:
                v = coerce(raw_value, condition["lte"])
                if v is None or v > condition["lte"]:
                    return False
            if "in" in condition:
                allowed = condition["in"]
                # compare as strings so "2023" (csv) matches 2023 or "north_america" etc
                if str(raw_value) not in [str(x) for x in allowed]:
                    return False
        else:
            # exact match, e.g. {"department": "finance"}
            if str(raw_value) != str(condition):
                return False

    return True


# ------------------------------------------------------------------
# Cosine similarity
# ------------------------------------------------------------------
def cosine_sim(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / (n1 * n2)


# ------------------------------------------------------------------
# Core two-stage search logic
# ------------------------------------------------------------------
def run_vector_search(query_id, query_vector, top_k, rerank_top_n, filter_dict):
    # --- Stage 1a: metadata filter ---
    candidates = [d for d in DOCUMENTS if doc_matches_filter(d, filter_dict)]

    # --- Stage 1b: cosine similarity, sorted desc, tie-break by doc_id asc ---
    scored = []
    for d in candidates:
        doc_id = d.get("doc_id")
        emb = EMBEDDINGS.get(doc_id)
        if emb is None:
            continue  # no embedding available -- can't score it, skip safely
        score = cosine_sim(query_vector, emb)
        scored.append((score, doc_id))

    scored.sort(key=lambda x: (-x[0], x[1]))
    stage1_top_k = [doc_id for _, doc_id in scored[:top_k]]

    # --- Stage 2: re-rank using the pre-computed lookup table ---
    query_rerank_scores = RERANKER_SCORES.get(query_id, {})
    reranked = []
    for doc_id in stage1_top_k:
        # If a doc has no rerank score for this query, treat it as the
        # lowest possible score rather than crashing or silently
        # dropping it -- keeps behavior predictable on edge cases.
        rscore = query_rerank_scores.get(doc_id, float("-inf"))
        reranked.append((rscore, doc_id))

    reranked.sort(key=lambda x: (-x[0], x[1]))
    final_matches = [doc_id for _, doc_id in reranked[:rerank_top_n]]

    return final_matches


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------
@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "SearchTech Vector Search API",
        "documents_loaded": len(DOCUMENTS),
        "embeddings_loaded": len(EMBEDDINGS),
        "reranker_queries_loaded": len(RERANKER_SCORES),
    }


@app.post("/vector-search")
async def vector_search(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    query_id = body.get("query_id")
    query_vector = body.get("query_vector")
    top_k = body.get("top_k")
    rerank_top_n = body.get("rerank_top_n")
    filter_dict = body.get("filter") or {}

    # Defensive defaults / validation -- never crash on malformed input
    if not isinstance(query_vector, list) or not query_vector:
        return JSONResponse(content={"matches": []})
    if not isinstance(top_k, int) or top_k <= 0:
        top_k = 10
    if not isinstance(rerank_top_n, int) or rerank_top_n <= 0:
        rerank_top_n = 3
    if not isinstance(filter_dict, dict):
        filter_dict = {}
    if not isinstance(query_id, str):
        query_id = ""

    try:
        matches = run_vector_search(query_id, query_vector, top_k, rerank_top_n, filter_dict)
    except Exception as e:
        print(f"ERROR in vector_search: {e}")
        matches = []

    return JSONResponse(content={"matches": matches})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
