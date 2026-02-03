# Semantic Search with Endee 

This project is a simple, complete semantic search demo using **Endee** as the vector database and **sentence-transformers** for embeddings. It is designed to be beginner-friendly and ready to submit for evaluation.

Project structure
- `embeddings.py`: generate embeddings using `sentence-transformers`
- `endee_client.py`: simple HTTP client for Endee (create index, insert, search)
- `ingest.py`: loads sample documents, creates an index, and uploads vectors
- `app.py`: simple CLI to run queries against Endee
- `data/sample_docs.txt`: example documents to index
- `requirements.txt`: Python dependencies

Overview 
-------------------------
We build a small semantic search system. We convert documents to numeric vectors (embeddings) using a pretrained model. We store these vectors in Endee. When a user asks a question, we turn the question into a vector and find the nearest document vectors in Endee. This returns the most relevant documents.

Why vector databases?
- Text search with keywords misses meaning. Embeddings capture meaning.
- Vector DBs store high-dimensional vectors and run fast nearest-neighbor search.

Why Endee?
- Endee is open-source and fast. It supports HTTP APIs to create indexes, insert vectors, and search. It is a production-ready choice for vector search.

System design and workflow (step-by-step)
----------------------------------------
1. Prepare documents: simple text files split into passages.
2. Embedding generation: use `sentence-transformers` to convert text to vectors.
3. Index creation: call Endee API `/api/v1/index/create` with index name and dimension.
4. Insert vectors: POST list of objects `{id, vector}` to `/api/v1/index/{index}/vector/insert`.
5. Querying: POST `{k, vector}` to `/api/v1/index/{index}/search`. The server returns a MessagePack result set containing nearest documents.

Setup (easy steps)
------------------
1. Start Endee server (recommended: Docker):

```bash
# Create a directory and a docker-compose.yml with Endee service (or use the repo infra)
cat > docker-compose.yml <<EOF
services:
  endee:
    image: endeeio/endee-server:latest
    container_name: endee-server
    ports:
      - "8080:8080"
    environment:
      NDD_NUM_THREADS: 0
      NDD_AUTH_TOKEN: ""  # optional
    volumes:
      - endee-data:/data
    restart: unless-stopped

volumes:
  endee-data:
EOF

docker compose up -d
```

Alternatively, build and run Endee from the included `endee` repository per its `README.md`.

2. Create Python environment and install packages:

```bash
python -m venv .venv
source .venv/Scripts/activate    # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

3. Ingest sample documents into Endee (this will create an index named `demo`):

```bash
# from project root
python ingest.py --base-url http://localhost:8080 --index demo
```

4. Run a query (example):

```bash
python app.py --base-url http://localhost:8080 --index demo "What is Endee?"
```

Files explained (short)
- `embeddings.py`: small wrapper around `SentenceTransformer('all-MiniLM-L6-v2')`.
- `endee_client.py`: calls Endee HTTP endpoints. It handles index creation, vector insertion, and search. Search results are parsed from MessagePack.
- `ingest.py`: reads `data/sample_docs.txt`, creates index and pushes vectors in batches.
- `app.py`: simple CLI that embeds a query and runs a KNN search.

Example input and output
------------------------
Input (CLI): 

```bash
python app.py --index demo "What is a vector database?"
```

Output (example):

```
Top 5 results for query: 'What is a vector database?'
1. id=doc_2 sim=0.72 (vector included)
2. id=doc_0 sim=0.45 (vector included)
...
```

Notes and troubleshooting
-------------------------
- If Endee uses an auth token, pass `--token YOUR_TOKEN` to `ingest.py` and `app.py`.
- If messagepack responses cannot be parsed, confirm server is running and listening on `http://localhost:8080`.
- For production, tune index parameters (M, ef_con, quantization) when creating the index.

Next steps (optional enhancements)
---------------------------------
- Add metadata and filters for structured search.
- Build a small web UI (Flask) to allow interactive queries.
- Add unit tests and CI for reproducible evaluation.

This project is intentionally small and clear so it is easy to review during interviews. If you want, I can add a small Flask UI and example screenshots.