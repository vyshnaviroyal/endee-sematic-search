# ...existing code...
from flask import Flask, request, jsonify, Response
import msgpack
import numpy as np
from typing import Dict, List

app = Flask(__name__)

# In-memory store: index_name -> {id: {"vector": [...], "text": "..."}}
INDICES: Dict[str, Dict[str, Dict]] = {}

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

@app.route("/api/v1/index/create", methods=["POST"])
def create_index():
    body = request.get_json(force=True)
    index_name = body.get("index_name")
    if not index_name:
        return jsonify({"error": "index_name required"}), 400
    INDICES.setdefault(index_name, {})
    return jsonify({"ok": True, "index_name": index_name}), 200

@app.route("/api/v1/index/<index_name>/vector/insert", methods=["POST"])
def insert_vectors(index_name):
    if index_name not in INDICES:
        return jsonify({"error": "index not found"}), 404
    payload = request.get_json(force=True)
    items = payload if isinstance(payload, list) else [payload]
    inserted = 0
    for it in items:
        vid = it.get("id")
        vec = it.get("vector")
        text = it.get("text") or it.get("metadata") or it.get("doc") or ""
        if vid is None or vec is None:
            continue
        INDICES[index_name][str(vid)] = {"vector": list(vec), "text": str(text)}
        inserted += 1
    return jsonify({"ok": True, "inserted": inserted}), 200

@app.route("/api/v1/index/<index_name>/search", methods=["POST"])
def search(index_name):
    if index_name not in INDICES:
        return jsonify({"error": "index not found"}), 404
    body = request.get_json(force=True)
    k = int(body.get("k", 5))
    qvec = body.get("vector")
    include_vectors = bool(body.get("include_vectors", True))
    if qvec is None:
        return jsonify({"error": "vector required"}), 400
    q = np.array(qvec, dtype=float)
    results = []
    for vid, data in INDICES[index_name].items():
        v = np.array(data["vector"], dtype=float)
        score = cosine_similarity(q, v)
        entry = {"id": vid, "score": score, "text": data.get("text", "")}
        if include_vectors:
            entry["vector"] = data["vector"]
        results.append(entry)
    results.sort(key=lambda x: x["score"], reverse=True)
    topk = results[:k]
    packed = msgpack.packb(topk, use_bin_type=True)
    return Response(packed, content_type="application/msgpack")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
# ...existing code...