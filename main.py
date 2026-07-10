import os
import duckdb
from fastapi import FastAPI, HTTPException, Query
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from dotenv import load_dotenv
import logging

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ========== CONFIG ==========
API_KEY = os.getenv("API_KEY", "@Aerivue")
DATASET_URL = os.getenv("DATASET_URL", "https://huggingface.co/datasets/learnonix/icmr/resolve/main/icmr.parquet")
DEPLOYMENT_DATE = datetime.strptime(os.getenv("DEPLOYMENT_DATE", "2026-06-27"), "%Y-%m-%d")
EXPIRY_DAYS = int(os.getenv("EXPIRY_DAYS", 21))

def is_api_valid():
    return datetime.now() < DEPLOYMENT_DATE + timedelta(days=EXPIRY_DAYS)

# ========== GLOBAL CONNECTION & CACHE ==========
con = None
TABLE_EXISTS = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    global con, TABLE_EXISTS
    logger.info("🟢 Initializing DuckDB...")
    
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='400MB'")  # Render free tier ke hisaab se
    con.execute("PRAGMA threads=2")
    con.execute("SET enable_object_cache=true")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    
    # 🔥 FIX 1: Preload and Cache Dataset as Persistent Table
    logger.info("📥 Loading dataset into memory (this may take 10-15 sec first time)...")
    try:
        con.execute(f"""
            CREATE OR REPLACE TABLE icmr_data AS 
            SELECT * FROM read_parquet('{DATASET_URL}')
        """)
        TABLE_EXISTS = True
        logger.info("✅ Dataset loaded successfully!")
        
        # 🔥 FIX 2: Create Indexes for fast search
        con.execute("CREATE INDEX IF NOT EXISTS idx_phone ON icmr_data(phoneNumber)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_aadhar ON icmr_data(aadharNumber)")
        logger.info("✅ Indexes created!")
        
        # Get row count
        count = con.execute("SELECT COUNT(*) FROM icmr_data").fetchone()[0]
        logger.info(f"📊 Total rows: {count}")
        
    except Exception as e:
        logger.error(f"❌ Dataset load failed: {e}")
        TABLE_EXISTS = False
    
    yield
    con.close()

app = FastAPI(lifespan=lifespan)

# ========== MIDDLEWARE: Performance Logger ==========
@app.middleware("http")
async def log_performance(request, call_next):
    start = datetime.now()
    response = await call_next(request)
    duration = (datetime.now() - start).total_seconds()
    logger.info(f"⏱️ {request.method} {request.url.path} took {duration:.2f}s")
    return response

# ========== SEARCH FUNCTION ==========
def search_dataset(search_term: str):
    """Optimized search using indexed cached table"""
    global TABLE_EXISTS
    
    if not TABLE_EXISTS:
        raise Exception("Dataset not loaded. Please try again.")
    
    # 🔥 FIX 3: Use indexed columns with wildcard search
    query = """
        SELECT name, fathersName, phoneNumber, aadharNumber, 
               address, district, pincode, state, town 
        FROM icmr_data
        WHERE phoneNumber = ? 
           OR aadharNumber = ?
           OR LOWER(name) LIKE LOWER(?)
           OR LOWER(district) LIKE LOWER(?)
           OR LOWER(state) LIKE LOWER(?)
        LIMIT 5
    """
    
    # For partial matches, add % around term
    like_term = f"%{search_term}%"
    result = con.execute(query, [
        search_term,          # phoneNumber exact
        search_term,          # aadharNumber exact
        like_term,            # name partial
        like_term,            # district partial
        like_term             # state partial
    ]).fetchall()
    
    if not result:
        return None
    
    columns = [desc[0] for desc in con.description]
    return [dict(zip(columns, row)) for row in result]

# ========== ENDPOINTS ==========
@app.get("/")
def home(key: str = Query(...)):
    if key != API_KEY:
        raise HTTPException(401, "Invalid API key")
    if not is_api_valid():
        raise HTTPException(403, f"API expired. Valid till {DEPLOYMENT_DATE + timedelta(days=EXPIRY_DAYS)}")
    return {"status": "success", "message": "API Live! Use /search", "rows_loaded": "check /stats"}

@app.get("/search")
async def search(
    key: str = Query(...),
    number: str = Query(None),
    aadhar: str = Query(None),
    q: str = Query(None)
):
    # Validation
    if key != API_KEY:
        raise HTTPException(401, "Invalid API key")
    if not is_api_valid():
        raise HTTPException(403, "API expired")
    if not number and not aadhar and not q:
        raise HTTPException(400, "Provide number, aadhar, or q")
    
    search_term = q or number or aadhar
    
    try:
        results = search_dataset(search_term)
        
        if not results:
            return {
                "status": "error",
                "message": f"'{search_term}' not found",
                "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
            }
        
        return {
            "status": "success",
            "count": len(results),
            "data": results,
            "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
        }
    except Exception as e:
        logger.error(f"Search error: {e}")
        return {"status": "error", "message": str(e)}

@app.get("/stats")
def stats(key: str = Query(...)):
    if key != API_KEY:
        raise HTTPException(401, "Invalid API key")
    
    row_count = con.execute("SELECT COUNT(*) FROM icmr_data").fetchone()[0]
    return {
        "status": "success",
        "rows": row_count,
        "expires_on": (DEPLOYMENT_DATE + timedelta(days=EXPIRY_DAYS)).strftime("%Y-%m-%d"),
        "days_remaining": (DEPLOYMENT_DATE + timedelta(days=EXPIRY_DAYS) - datetime.now()).days
    }

# ========== OPTIONAL: Pre-warm endpoint ==========
@app.get("/warmup")
def warmup(key: str = Query(...)):
    """First request ko fast banane ke liye"""
    if key != API_KEY:
        raise HTTPException(401, "Invalid API key")
    con.execute("SELECT COUNT(*) FROM icmr_data").fetchone()
    return {"status": "success", "message": "Cache warmed up!"}
