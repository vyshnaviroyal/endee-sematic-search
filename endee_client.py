# ...existing code...
import requests
import msgpack
from typing import List, Optional, Dict, Any

class EndeeClient:
    def __init__(self, base_url: str = "http://localhost:8080", token: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.token = token

    def _headers(self, content_type: str = "application/json") -> Dict[str, str]:
        headers = {"Content-Type": content_type}
        if self.token:
            headers["Authorization"] = self.token
        return headers

    def create_index(self, index_name: str, dim: int, space_type: str = "cosine") -> bool:
        url = f"{self.base_url}/api/v1/index/create"
        body = {"index_name": index_name, "dim": dim, "space_type": space_type}
        r = requests.post(url, json=body, headers=self._headers())
        r.raise_for_status()
        return r.status_code == 200

    def insert_vectors(self, index_name: str, vectors: List[Dict[str, Any]]) -> bool:
        url = f"{self.base_url}/api/v1/index/{index_name}/vector/insert"
        r = requests.post(url, json=vectors, headers=self._headers())
        r.raise_for_status()
        return r.status_code == 200

    def _normalize_result(self, item: Dict[str, Any]) -> Dict[str, Any]:
        _id = item.get("id") or item.get("doc_id") or item.get("key")
        score = item.get("score")
        if score is None:
            score = item.get("sim") or item.get("similarity") or item.get("distance")
            # if distance is present, user may convert to similarity; keep as-is for now
        vec = item.get("vector") if "vector" in item else item.get("vec")
        text = item.get("text") or item.get("metadata") or item.get("doc") or ""
        try:
            if score is not None:
                score = float(score)
        except Exception:
            score = None
        return {"id": _id, "score": score, "sim": score, "vector": vec, "text": text}

    def search(self, index_name: str, vector: List[float], k: int = 5, include_vectors: bool = True) -> List[Dict[str, Any]]:
        url = f"{self.base_url}/api/v1/index/{index_name}/search"
        body = {"k": k, "vector": vector, "include_vectors": include_vectors}
        r = requests.post(url, json=body, headers=self._headers())
        r.raise_for_status()
        results = []
        ctype = r.headers.get("Content-Type", "")
        if ctype.startswith("application/msgpack") or ctype.startswith("application/x-msgpack"):
            raw = msgpack.unpackb(r.content, raw=False)
            for item in raw:
                results.append(self._normalize_result(item))
        else:
            raw = r.json()
            if isinstance(raw, list):
                for item in raw:
                    results.append(self._normalize_result(item))
            elif isinstance(raw, dict) and "results" in raw:
                for item in raw["results"]:
                    results.append(self._normalize_result(item))
            else:
                results.append(self._normalize_result(raw))
        return results
# ...existing code...