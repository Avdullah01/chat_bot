import hashlib
import logging
import os
import math
import uuid
import traceback
from typing import List, Optional, Literal
import redis
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import VectorParams, Distance
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from openai import OpenAI
DATA_PATH = "data"
PORT = 8000
EMBEDDING_DIMENSION = 384
KNOWLEDGE_COLLECTION = "knowledge_base"
QDRANT_ENDPOINT_URL = "https://554d9bcb-2bb6-41dc-8613-c47a5e1c7242.us-east4-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.YmwCu6yhSNupUuxW6vaOmTKhZvOdeX-QzcP3gVeoS6o"
OPENAI_API_KEY = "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"
OPENAI_MODEL = "gpt-4o-mini" 

REDIS_HOST='redis-11051.c330.asia-south1-1.gce.redns.redis-cloud.com'  
REDIS_PORT =11051  
REDIS_PASSWORD='nXkPUYZxtQPKYIsUVJjlKkkv3dalmGNL'

REDIS_USE_SSL = False   
REDIS_VERIFY_SSL = False
REDIS_USE_SSL = False  
REDIS_VERIFY_SSL = False
REDIS_DB = 0
r = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    password=REDIS_PASSWORD,
    ssl=True,
    decode_responses=True
)
REDIS_USE_SSL = False  
REDIS_VERIFY_SSL = False
REDIS_DB = 0
SEMANTIC_CACHE_THRESHOLD = float(os.environ.get("SEMANTIC_CACHE_THRESHOLD", "0.8"))

# Redis key set name to track cached keys
REDIS_CACHE_KEYS_SET = "kb:cached_keys"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if not QDRANT_ENDPOINT_URL:
    logger.warning("QDRANT_ENDPOINT_URL not set — Qdrant operations will fail until set.")

qdrant_client = QdrantClient(url=QDRANT_ENDPOINT_URL, api_key=QDRANT_API_KEY) if QDRANT_ENDPOINT_URL else None

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

if OPENAI_API_KEY is None:
    logger.warning("OPENAI_API_KEY not set. LLM calls will fail until set.")
openai_client = OpenAI(api_key=OPENAI_API_KEY)

r = None
try:
    redis_kwargs = dict(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        decode_responses=True,
    )
    if REDIS_PASSWORD:
        redis_kwargs["password"] = REDIS_PASSWORD
    if REDIS_USE_SSL:
        redis_kwargs.update({"ssl": True, "ssl_cert_reqs": None if not REDIS_VERIFY_SSL else "required"})

    r = redis.Redis(**redis_kwargs)
    r.set("__boot__", "ok", ex=10)
    logger.info("Redis reachable")
except Exception as e:
    logger.exception("Redis init failed, continuing but cache will be disabled: %s", e)
    r = None

class QuestionRequest(BaseModel):
    question: str
    subject: Optional[str] = None
    jurisdiction: Optional[str] = None
    area: Optional[str] = None
    depth: Optional[Literal["brief", "detailed"]] = "brief"
    semantic: Optional[bool] = False
    fetch_k: Optional[int] = 20
    mmr_k: Optional[int] = 3

class DebugSearchRequest(BaseModel):
    question: str
    subject: Optional[str] = None
    fetch_k: Optional[int] = 10

def _short_key(key: str) -> str:
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return f"kb:{h[:40]}"

def ensure_collection(collection_name: str):
    if qdrant_client is None:
        raise HTTPException(status_code=500, detail="Qdrant client not configured")
    try:
        existing = {c.name for c in qdrant_client.get_collections().collections}
        if collection_name not in existing:
            logger.info(f"Creating Qdrant collection: {collection_name}")
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=EMBEDDING_DIMENSION, distance=Distance.COSINE),
            )
    except Exception as e:
        logger.exception("ensure_collection failed")
        raise HTTPException(status_code=500, detail=f"Qdrant error: {e}")

def create_or_append_collection(collection_name: str, docs: List[Document], source_name: str):
    ensure_collection(collection_name)
    try:
        points = []
        for doc in docs:
            text = (doc.page_content or "").strip()
            if not text:
                continue
            vec = embedding_model.embed_query(text)
            points.append(
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec,
                    payload={"source": source_name, "text": text},
                )
            )
        if points:
            qdrant_client.upsert(collection_name=collection_name, points=points, wait=True)
            logger.info(f"Upserted {len(points)} points to {collection_name}")
    except Exception as e:
        logger.exception("create_or_append_collection failed")
        raise HTTPException(status_code=500, detail=str(e))

def generate_llm_response(messages: List[dict]) -> str:
    try:
        resp = openai_client.chat.completions.create(model=OPENAI_MODEL, messages=messages)
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.exception("OpenAI call failed: %s", e)
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

def get_cache(key: str) -> Optional[str]:
    if r is None:
        return None
    try:
        v = r.get(_short_key(key))
        return v if v is not None else None
    except Exception as e:
        logger.warning(f"Redis get_cache error: {e}")
        return None

def set_cache(key: str, value: str, question_embedding: Optional[List[float]] = None, expire: int = 3600):
    """
    Store answer in Redis under hashed-key.
    Also store the embedding alongside (key:emb) and add key to tracking set.
    """
    if r is None:
        return
    try:
        short = _short_key(key)
        r.set(short, value, ex=expire)
        if question_embedding is not None:
            emb_str = ",".join([str(x) for x in question_embedding])
            r.set(f"{short}:emb", emb_str, ex=expire)
            r.sadd(REDIS_CACHE_KEYS_SET, short)
    except Exception as e:
        logger.warning(f"Redis set_cache error: {e}")

def get_history() -> List[str]:
    if r is None:
        return []
    try:
        return r.lrange("history", 0, -1) or []
    except Exception as e:
        logger.warning(f"Redis lrange failed: {e}")
        return []

def push_history(answer: str):
    if r is None:
        return
    try:
        r.rpush("history", answer)
        r.ltrim("history", -50, -1)
    except Exception as e:
        logger.warning(f"Redis rpush failed: {e}")
def build_prompt(req: QuestionRequest, context: str, history: Optional[List[str]] = None) -> List[dict]:
    system = (""""
    You are a senior legal advisor specialized in Pakistani corporate law.
    Task: 
    Explain to a startup founder how to register a private limited company.
    Context: 
    The user has no legal background.
    Constraints:
    Answer in under 100 words, in plain English.
    Output format:
    Use headings and bullet points.

"""
    )
    if req.jurisdiction:
        system += f" Use laws and examples relevant to {req.jurisdiction}."
    if req.area:
        system += f" Focus on {req.area}."

    user_block = f"Context:\n{context}\n\nQuestion:\n{req.question}\n\nPlease answer in a {req.depth} format.".strip()
    messages = [{"role": "system", "content": system}]
    if history:
        for h in history:
            if h:
                messages.append({"role": "assistant", "content": h})
    messages.append({"role": "user", "content": user_block})
    return messages

def _cosine_sim(a: List[float], b: List[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0 or nb == 0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))

def mmr_select(query_emb: List[float], candidate_texts: List[str], candidate_embs: List[List[float]], k: int = 3, lambda_mul: float = 0.7):
    if not candidate_texts:
        return []

    selected = []
    selected_idxs = []
    sims_to_query = [_cosine_sim(query_emb, e) for e in candidate_embs]

    idx = max(range(len(candidate_texts)), key=lambda i: sims_to_query[i])
    selected.append(candidate_texts[idx])
    selected_idxs.append(idx)

    while len(selected) < min(k, len(candidate_texts)):
        best_score = None
        best_idx = None
        for i, (text, emb) in enumerate(zip(candidate_texts, candidate_embs)):
            if i in selected_idxs:
                continue
            sim_q = sims_to_query[i]
            max_sim_selected = 0.0
            for j in selected_idxs:
                sim = _cosine_sim(candidate_embs[i], candidate_embs[j])
                if sim > max_sim_selected:
                    max_sim_selected = sim
            score = lambda_mul * sim_q - (1 - lambda_mul) * max_sim_selected
            if (best_score is None) or (score > best_score):
                best_score = score
                best_idx = i
        if best_idx is None:
            break
        selected.append(candidate_texts[best_idx])
        selected_idxs.append(best_idx)

    return selected

def semantic_search_build_context(collection_name: str, question: str, fetch_k: int = 20, mmr_k: int = 3) -> str:
    if qdrant_client is None:
        return ""
    try:
        ensure_collection(collection_name)

        q_emb = embedding_model.embed_query(question)
        logger.info(f"Query embedding length: {len(q_emb)}")

        results = qdrant_client.search(
            collection_name=collection_name,
            query_vector=q_emb,
            limit=fetch_k,
            with_payload=True,
            with_vectors=True
        )

        logger.info(f"Qdrant returned {len(results)} candidate hits for semantic search")

        candidate_texts = []
        candidate_embs = []
        for hit in results:
            payload = getattr(hit, "payload", None) or {}
            text = payload.get("text") if payload else None
            if not text:
                continue
            candidate_texts.append(text)

            vec = None
            if getattr(hit, "vector", None):
                vec = list(hit.vector)
            elif payload and isinstance(payload.get("vector"), (list, tuple)):
                vec = payload.get("vector")
            if vec is None:
                vec = embedding_model.embed_query(text)
            candidate_embs.append(vec)

        if not candidate_texts:
            logger.warning("No candidate texts found from Qdrant search. Returning empty context.")
            return ""

        for e in candidate_embs:
            if len(e) != len(q_emb):
                logger.warning(f"Candidate emb dim {len(e)} != query emb dim {len(q_emb)}")

        selected_texts = mmr_select(q_emb, candidate_texts, candidate_embs, k=mmr_k)
        logger.info(f"Selected {len(selected_texts)} chunks via MMR (mmr_k={mmr_k})")

        context = "\n\n---\n\n".join(selected_texts)
        return context

    except Exception as exc:
        logger.exception("semantic_search_build_context error: %s", exc)
        logger.debug(traceback.format_exc())
        return ""

def _parse_emb_str(emb_str: str) -> List[float]:

    try:
        return [float(x) for x in emb_str.split(",") if x != ""]
    except Exception:
        return []

def get_semantic_cached_answer(question: str, threshold: float = SEMANTIC_CACHE_THRESHOLD) -> Optional[dict]:
    """
    Return a cached answer if a stored cached question embedding is >= threshold similarity.
    Returns dict: {"answer": str, "similarity": float, "cache_key": key} or None.
    """
    if r is None:
        return None
    try:
        q_emb = embedding_model.embed_query(question)
  
        keys = r.smembers(REDIS_CACHE_KEYS_SET) or set()
        best_sim = -1.0
        best_answer = None
        best_key = None
        
        for short_key in keys:
            emb_str = r.get(f"{short_key}:emb")
            if not emb_str:
                continue
            cand_emb = _parse_emb_str(emb_str)
            if not cand_emb or len(cand_emb) != len(q_emb):
                continue
            sim = _cosine_sim(q_emb, cand_emb)
            if sim > best_sim:
                best_sim = sim
                best_key = short_key
        if best_sim >= threshold and best_key:
            ans = r.get(best_key)
            return {"answer": ans, "similarity": best_sim, "cache_key": best_key}
        return None
    except Exception as e:
        logger.warning(f"get_semantic_cached_answer error: {e}")
        return None

app = FastAPI()

@app.get("/")
async def status():
    return {"status": "ok"}

@app.post("/upload-data/")
async def upload_data():
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=400, detail="Data folder missing")
    pdf_files = [f for f in os.listdir(DATA_PATH) if f.lower().endswith(".pdf")]
    if not pdf_files:
        return {"message": "No PDF files found."}

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    uploaded = 0
    for pdf_file in pdf_files:
        loader = PyPDFLoader(os.path.join(DATA_PATH, pdf_file))
        documents = loader.load()
        docs: List[Document] = []
        for doc in documents:
            chunks = [c for c in splitter.split_text(doc.page_content or "") if c.strip()]
            for ch in chunks:
                docs.append(Document(page_content=ch, metadata=doc.metadata))
        create_or_append_collection(KNOWLEDGE_COLLECTION, docs, source_name=pdf_file)
        uploaded += 1

    return {"message": f"Uploaded {uploaded} PDF file(s)", "collection": KNOWLEDGE_COLLECTION}

@app.post("/debug-search/")
async def debug_search(req: DebugSearchRequest):
    collection_name = req.subject or KNOWLEDGE_COLLECTION
    if qdrant_client is None:
        raise HTTPException(status_code=500, detail="Qdrant client not configured")
    try:
        try:
            cnt = qdrant_client.count(collection_name=collection_name).count
        except Exception:
            cnt = None

        q_emb = embedding_model.embed_query(req.question)
        results = qdrant_client.search(
            collection_name=collection_name,
            query_vector=q_emb,
            limit=req.fetch_k or 10,
            with_payload=True,
            with_vectors=True
        )

        hits = []
        for hit in results:
            payload = getattr(hit, "payload", None) or {}
            hits.append({
                "id": getattr(hit, "id", None),
                "score": getattr(hit, "score", None),
                "has_text": bool(payload.get("text")),
                "text_snippet": (payload.get("text") or "")[:400],
                "payload_keys": list(payload.keys()),
                "vector_len": len(hit.vector) if getattr(hit, "vector", None) else None
            })

        return {"collection": collection_name, "point_count": cnt, "query_dim": len(q_emb), "hits": hits}
    except Exception as e:
        logger.exception("debug-search failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask-question/")
async def ask_question(request: QuestionRequest):
    try:
        collection_name = getattr(request, "subject", None) or KNOWLEDGE_COLLECTION

        cache_key = f"question:{collection_name}:{request.question}:{request.semantic}:{request.fetch_k}:{request.mmr_k}"
        cached = get_cache(cache_key)
        if cached:
            return {"answer": cached, "source": "cache_exact", "confidence": 1.0}
        sem = get_semantic_cached_answer(request.question, threshold=SEMANTIC_CACHE_THRESHOLD)
        if sem:
            logger.info(f"Semantic cache hit: sim={sem['similarity']:.4f} key={sem['cache_key']}")
            return {"answer": sem["answer"], "source": "cache_semantic", "similarity": round(sem["similarity"], 4)}

        ensure_collection(collection_name)

        if request.semantic:
            fetch_k = request.fetch_k or 20
            mmr_k = request.mmr_k or 3
            context = semantic_search_build_context(collection_name, request.question, fetch_k=fetch_k, mmr_k=mmr_k)
            q_emb = embedding_model.embed_query(request.question)
            sample_results = qdrant_client.search(collection_name=collection_name, query_vector=q_emb, limit=fetch_k, with_payload=True)
            total, count = 0.0, 0
            for hit in sample_results:
                sc = getattr(hit, "score", None)
                if sc is not None:
                    total += sc
                    count += 1
            confidence = (total / count) if count else 0.0
        else:
            q_emb = embedding_model.embed_query(request.question)
            results = qdrant_client.search(
                collection_name=collection_name,
                query_vector=q_emb,
                limit=3,
                with_payload=True
            )
            context = "\n".join([hit.payload.get("text", "") for hit in results if getattr(hit, "payload", None)])
            total, count = 0.0, 0
            for hit in results:
                sc = getattr(hit, "score", None)
                if sc is not None:
                    total += sc
                    count += 1
            confidence = (total / count) if count else 0.0

        logger.info("PROMPT CONTEXT (first 2000 chars): %s", (context or "")[:2000])
        if not context:
            logger.warning("Context is empty for semantic search — LLM may answer from its base knowledge.")

        history = get_history()
        messages = build_prompt(request, context, history)
        answer = generate_llm_response(messages)

        q_emb_for_cache = embedding_model.embed_query(request.question)
        set_cache(cache_key, answer, question_embedding=q_emb_for_cache)

        push_history(answer)

        return {"answer": answer, "source": "LLM", "confidence": round(confidence, 4)}

    except Exception as e:
        logger.exception("ask_question failed")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)