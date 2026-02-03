# ...existing code...
import argparse
from endee_client import EndeeClient
from embeddings import embed_one

def query(base_url: str, index: str, query_text: str, k: int = 5, token: str = None):
    client = EndeeClient(base_url=base_url, token=token)
    vec = embed_one(query_text)
    res = client.search(index, vec, k=k, include_vectors=False)
    results = res if isinstance(res, list) else (res.get("results") if isinstance(res, dict) else [])

    print(f"Top {k} results for query: '{query_text}'")
    for i, r in enumerate(results[:k]):
        sim = r.get("sim")
        vid = r.get("id")
        text = r.get("text") or ""
        preview = text if len(text) < 300 else text[:300] + "..."
        print(f"{i+1}. id={vid} sim={sim}\n   {preview}\n")

if __name__ == "__main__":
    p = argparse.ArgumentParser("Query Endee demo index")
    p.add_argument("--base-url", default="http://localhost:8080")
    p.add_argument("--token", default=None)
    p.add_argument("--index", default="demo")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("query", nargs="+", help="Query text to search")
    args = p.parse_args()
    q = " ".join(args.query)
    query(args.base_url, args.index, q, k=args.k, token=args.token)
# ...existing code...