import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
POLICY_DIR = DATA / "policies"
CHUNKS_PATH = DATA / "chunks.jsonl"
CASES_PATH = DATA / "cases.jsonl"

LLM_MODEL = os.getenv("LLM_MODEL", "google_genai:gemini-3.5-flash-lite")  # any langchain init_chat_model id
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")  # 384-dim
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "clinagent-policies")
MAX_JUDGE_LOOPS = int(os.getenv("MAX_JUDGE_LOOPS", "2"))
TOP_K = int(os.getenv("TOP_K", "5"))
