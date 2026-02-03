# ...existing code...
import argparse
import requests
from sentence_transformers import SentenceTransformer
from pathlib import Path

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_docs(path: Path):
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    return parts

def embed_texts(model, texts):
    return model.encode(texts, show_progress_bar=True).tolist()

def main(base_url: str, index: str, data_file: str):
    model = SentenceTransformer(MODEL_NAME)
    docs = load_docs(Path(data_file))
    if not docs:
        print("No documents found in", data_file); return
    vectors = embed_texts(model, docs)
    dim = len(vectors[0])
    # create index
    resp = requests.post(f"{base_url.rstrip('/')}/api/v1/index/create", json={"index_name": index, "dim": dim})
    resp.raise_for_status()
    # prepare payload
    payload = []
    for i, (vec, text) in enumerate(zip(vectors, docs)):
        payload.append({"id": f"doc_{i}", "vector": vec, "text": text})
    # insert in batches
    batch = 64
    for i in range(0, len(payload), batch):
        chunk = payload[i:i+batch]
        r = requests.post(f"{base_url.rstrip('/')}/api/v1/index/{index}/vector/insert", json=chunk)
        r.raise_for_status()
    print(f"Inserted {len(payload)} vectors into index '{index}'")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8080")
    p.add_argument("--index", default="demo")
    p.add_argument("--data-file", default="semantic_search_endee/data/sample_docs.txt")
    args = p.parse_args()
    main(args.base_url, args.index, args.data_file)
# ...existing code...