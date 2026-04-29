"""
╔══════════════════════════════════════════════════════════════════════╗
║   core/rag_pipeline.py                                               ║
║   RAG Pipeline: FAISS vector index + Groq LLaMA 3.3 70B             ║
║   - build_vector_index()       : build FAISS from ARGO knowledge     ║
║   - retrieve_context()         : semantic search                     ║
║   - classify_intent()          : detect chart/query type             ║
║   - generate_sql_with_rag()    : LLM → SQL                          ║
║   - generate_scientific_response() : LLM → insight paragraph        ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os
import re
import json
import numpy as np
from groq import Groq

# ── Groq client ───────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
client = Groq(api_key=GROQ_API_KEY)
MODEL  = "llama-3.3-70b-versatile"

# ══════════════════════════════════════════════════════════════════════════════
# ARGO KNOWLEDGE BASE
# Documents that describe the database schema, oceanography concepts,
# Indian Ocean regions, and example queries — used for RAG retrieval
# ══════════════════════════════════════════════════════════════════════════════
KNOWLEDGE_DOCS = [
    # ── Schema ────────────────────────────────────────────────────────────────
    """ARGO database schema (DuckDB table: argo_full):
    float_id VARCHAR       - unique float identifier
    filename VARCHAR       - source NetCDF filename
    year INTEGER           - observation year (1999-2026)
    month INTEGER          - observation month (1-12)
    latitude DOUBLE        - degrees North (-75 to 30)
    longitude DOUBLE       - degrees East (20 to 130)
    depth DOUBLE           - pressure in dbar (approx depth in meters)
    temperature DOUBLE     - temperature in degrees Celsius
    salinity DOUBLE        - practical salinity in PSU
    pressure_adj DOUBLE    - adjusted pressure
    oxygen DOUBLE          - dissolved oxygen in umol/kg
    oxygen_adj DOUBLE      - adjusted oxygen
    chlorophyll DOUBLE     - chlorophyll-a in ug/L
    backscatter700 DOUBLE  - optical backscatter at 700nm
    nitrate DOUBLE         - nitrate in umol/kg
    ph DOUBLE              - pH in situ
    temperature_qc INTEGER - temperature quality flag (1=good, 2=prob good, 4=bad)
    salinity_qc INTEGER    - salinity quality flag
    pressure_qc INTEGER    - pressure quality flag
    oxygen_qc INTEGER      - oxygen quality flag
    position_qc INTEGER    - position quality flag""",

    # ── Indian Ocean regions ───────────────────────────────────────────────────
    """Indian Ocean geographic regions and bounding boxes:
    Arabian Sea:         latitude 5 to 25, longitude 50 to 78
    Bay of Bengal:       latitude 5 to 22, longitude 80 to 100
    Equatorial IO:       latitude -10 to 10, longitude 40 to 100
    Southern IO:         latitude -60 to -30, longitude 20 to 115
    Agulhas Current:     latitude -40 to -25, longitude 15 to 40
    Somali Current:      latitude 0 to 12, longitude 40 to 55
    Red Sea outflow:     latitude 10 to 25, longitude 42 to 55
    Persian Gulf outflow:latitude 20 to 28, longitude 55 to 65
    Mozambique Channel:  latitude -26 to -10, longitude 32 to 42
    Seychelles region:   latitude -10 to 0, longitude 50 to 65""",

    # ── QC flags ──────────────────────────────────────────────────────────────
    """ARGO quality control (QC) flags:
    1 = Good data (use this for analysis)
    2 = Probably good data
    3 = Probably bad data
    4 = Bad data (exclude)
    5 = Value changed
    8 = Estimated value
    9 = Missing value
    For reliable analysis always filter: temperature_qc = 1 AND salinity_qc = 1""",

    # ── Oceanography concepts ──────────────────────────────────────────────────
    """Key oceanographic parameters measured by ARGO floats:
    Temperature (°C): ranges from -2 to 32 in Indian Ocean. Surface >26 in tropics.
    Salinity (PSU): ranges 33-37. Arabian Sea is saltier (~36) than Bay of Bengal (~33).
    Depth/Pressure (dbar): 1 dbar ≈ 1 meter depth. Floats profile 0-2000m.
    Oxygen (umol/kg): surface ~200-230, decreases with depth, oxygen minimum zone ~200-800m.
    Chlorophyll (ug/L): highest near surface, deep chlorophyll maximum ~50-100m.
    pH: surface ~8.0-8.1, decreases with depth due to CO2.
    Nitrate (umol/kg): depleted at surface (<1), increases with depth (>30 below 500m).""",

    # ── Oxygen ──────────────────────────────────────────────────
    """Oxygen measurements in ARGO floats may appear in two columns:
    - 'oxygen' is the raw measurement (unadjusted).
    - 'oxygen_adj' is the adjusted value, usually preferred for scientific use.
    Not all floats carry oxygen sensors; always check for non‑null values.
    To get the best available oxygen data, use COALESCE(oxygen, oxygen_adj) in your SQL.
    Example: SELECT depth, AVG(COALESCE(oxygen, oxygen_adj)) as avg_oxygen FROM argo_full
    WHERE oxygen IS NOT NULL OR oxygen_adj IS NOT NULL GROUP BY depth;""",

    # ── T-S diagram ───────────────────────────────────────────────────────────
    """T-S (Temperature-Salinity) diagram analysis:
    Arabian Sea High Salinity Water: T~25°C, S~36.5 PSU
    Indian Central Water: T 8-15°C, S 34.5-35.5 PSU
    Antarctic Intermediate Water: T 2-5°C, S 33.8-34.5 PSU
    North Indian Deep Water: T~2°C, S~34.8 PSU
    T-S diagrams reveal water mass origins and mixing.
    SQL for T-S: SELECT temperature, salinity, depth, latitude, longitude FROM argo_full
    WHERE temperature_qc=1 AND salinity_qc=1""",

    # ── Seasonal patterns ─────────────────────────────────────────────────────
    """Indian Ocean seasonal patterns:
    SW Monsoon (Jun-Sep): Strong winds, upwelling in Arabian Sea and Somali coast.
      Somali Current reverses northward. Productivity high. Cold SST in upwelling zones.
    NE Monsoon (Nov-Feb): Weaker winds. Bay of Bengal surface freshening.
      Arabian Sea stratification. Less upwelling.
    Spring Intermonsoon (Mar-May): Highest SST. Calm conditions.
    Fall Intermonsoon (Oct-Nov): Transition. Convergence zones.
    Month groupings: SW Monsoon=6,7,8,9  NE Monsoon=11,12,1,2  Spring=3,4,5  Fall=10,11""",

    # ── SQL patterns ──────────────────────────────────────────────────────────
    """Common SQL patterns for ARGO queries:

    Surface data (top 50m):
    WHERE depth < 50

    Specific region (Arabian Sea):
    WHERE latitude BETWEEN 5 AND 25 AND longitude BETWEEN 50 AND 78

    Year range:
    WHERE year BETWEEN 2015 AND 2022

    Monthly trend:
    SELECT year, month, AVG(temperature) as avg_temp FROM argo_full
    WHERE temperature_qc=1 GROUP BY year, month ORDER BY year, month

    Depth profile:
    SELECT depth, AVG(temperature) as avg_temp, AVG(salinity) as avg_sal
    FROM argo_full WHERE temperature_qc=1 GROUP BY ROUND(depth/10)*10 ORDER BY depth

    Float trajectory:
    SELECT float_id, latitude, longitude, year, month
    FROM argo_full WHERE year=2022 GROUP BY float_id, latitude, longitude, year, month

    Nearest float to coordinate (10N, 65E):
    SELECT float_id, latitude, longitude,
    SQRT(POWER(latitude-10,2)+POWER(longitude-65,2)) as dist
    FROM argo_full GROUP BY float_id, latitude, longitude
    ORDER BY dist LIMIT 10""",

    # ── BGC parameters ────────────────────────────────────────────────────────
    """BGC (Biogeochemical) ARGO float parameters:
    Oxygen (DOXY): Biological productivity indicator. Low oxygen = oxygen minimum zone.
    Chlorophyll (CHLA): Phytoplankton biomass proxy. High during monsoon upwelling.
    Nitrate: Nutrient. Depleted in surface during stratification.
    pH: Ocean acidification monitoring. Decreasing trend globally.
    Backscatter700: Particle load, related to productivity and sediment.

    Not all floats have BGC sensors. Filter with IS NOT NULL:
    WHERE oxygen IS NOT NULL AND chlorophyll IS NOT NULL""",

    # ── Climate trends ────────────────────────────────────────────────────────
    """Indian Ocean climate trends 1999-2026:
    Indian Ocean Warming: +0.15°C per decade, strongest in western IO.
    Indian Ocean Dipole (IOD): Positive IOD = warm west, cool east.
    ENSO influence: El Nino warms central/eastern IO, raises sea level west.
    Salinity trends: Bay of Bengal freshening. Arabian Sea slight salinification.
    Thermocline deepening: Observed especially in tropical regions post-2000.
    Oxygen loss: Expanding oxygen minimum zones, especially Arabian Sea.""",

    # ── Heatmap / map queries ─────────────────────────────────────────────────
    """Spatial queries for maps and heatmaps:

    Surface temperature heatmap:
    SELECT ROUND(latitude,1) as lat, ROUND(longitude,1) as lon,
    AVG(temperature) as avg_temp
    FROM argo_full WHERE depth < 20 AND temperature_qc=1 AND year=2023
    GROUP BY ROUND(latitude,1), ROUND(longitude,1)

    Float positions map:
    SELECT float_id, AVG(latitude) as latitude, AVG(longitude) as longitude,
    COUNT(*) as observations
    FROM argo_full WHERE year=2022
    GROUP BY float_id

    Salinity anomaly by region:
    SELECT ROUND(latitude/5)*5 as lat_bin, ROUND(longitude/5)*5 as lon_bin,
    AVG(salinity) as avg_sal, COUNT(*) as n
    FROM argo_full WHERE salinity_qc=1 AND depth < 100
    GROUP BY lat_bin, lon_bin""",
]


# ══════════════════════════════════════════════════════════════════════════════
# VECTOR INDEX (FAISS)
# ══════════════════════════════════════════════════════════════════════════════

def _embed_texts(texts: list[str]) -> np.ndarray:
    """
    Simple TF-IDF style embedding using character n-grams + word overlap.
    Avoids needing sentence-transformers / OpenAI embeddings.
    Fast and good enough for this domain-specific use case.
    """
    vocab = {}
    def tokenize(text):
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        # Add bigrams
        bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words)-1)]
        return words + bigrams

    # Build vocabulary
    for text in texts:
        for token in tokenize(text):
            if token not in vocab:
                vocab[token] = len(vocab)

    # Build TF matrix
    matrix = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, text in enumerate(texts):
        tokens = tokenize(text)
        for token in tokens:
            if token in vocab:
                matrix[i, vocab[token]] += 1
        # L2 normalize
        norm = np.linalg.norm(matrix[i])
        if norm > 0:
            matrix[i] /= norm

    return matrix, vocab


def build_vector_index():
    """
    Build a simple in-memory vector index from ARGO knowledge docs.
    Returns (index_matrix, docs) tuple.
    Uses cosine similarity via dot product on L2-normalized vectors.
    """
    try:
        import faiss
        embeddings, vocab = _embed_texts(KNOWLEDGE_DOCS)
        # Use flat L2 index
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)   # Inner product = cosine on normalized vecs
        index.add(embeddings)
        return index, {"docs": KNOWLEDGE_DOCS, "vocab": vocab, "type": "faiss"}
    except ImportError:
        # Fallback: pure numpy cosine similarity (no faiss needed)
        embeddings, vocab = _embed_texts(KNOWLEDGE_DOCS)
        return embeddings, {"docs": KNOWLEDGE_DOCS, "vocab": vocab, "type": "numpy"}


def retrieve_context(question: str, index, index_data: dict, top_k: int = 5) -> str:
    """
    Retrieve the most relevant knowledge docs for a given question.
    Returns a concatenated string of top-k relevant docs.
    """
    docs  = index_data["docs"]
    vocab = index_data["vocab"]

    # Embed the question
    def tokenize(text):
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words)-1)]
        return words + bigrams

    q_vec = np.zeros(len(vocab), dtype=np.float32)
    for token in tokenize(question):
        if token in vocab:
            q_vec[vocab[token]] += 1
    norm = np.linalg.norm(q_vec)
    if norm > 0:
        q_vec /= norm

    if index_data["type"] == "faiss":
        q_vec_2d = q_vec.reshape(1, -1)
        scores, indices = index.search(q_vec_2d, top_k)
        top_docs = [docs[i] for i in indices[0] if i < len(docs)]
    else:
        # numpy fallback
        scores = index @ q_vec
        top_indices = np.argsort(scores)[::-1][:top_k]
        top_docs = [docs[i] for i in top_indices]

    return "\n\n---\n\n".join(top_docs)


# ══════════════════════════════════════════════════════════════════════════════
# INTENT CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════

def classify_intent(question: str) -> dict:
    """
    Rule-based intent classifier. Returns a dict of flags used by
    visualizations.py to pick the right chart type.
    """
    q = question.lower()

    return {
        "is_map":        any(w in q for w in ["map", "position", "location", "where", "trajectory", "track", "float"]),
        "is_profile":    any(w in q for w in ["profile", "depth", "vertical", "column", "layer", "pressure"]),
        "is_timeseries": any(w in q for w in ["trend", "time", "year", "month", "season", "annual", "monthly", "over time", "temporal"]),
        "is_heatmap":    any(w in q for w in ["heatmap", "heat map", "spatial", "distribution", "surface", "sst"]),
        "is_ts_diagram": any(w in q for w in ["t-s", "ts diagram", "water mass", "thermohaline"]),
        "is_comparison": any(w in q for w in ["compare", "vs", "versus", "difference", "between", "contrast"]),
        "is_bgc":        any(w in q for w in ["oxygen", "chlorophyll", "nitrate", "ph", "bgc", "biogeochem", "backscatter"]),
        "is_stats":      any(w in q for w in ["average", "mean", "max", "min", "highest", "lowest", "statistics", "anomaly"]),
        "region":        _detect_region(q),
        "years":         _detect_years(q),
        "months":        _detect_months(q),
    }


def _detect_region(q: str) -> str:
    regions = {
        "arabian sea":     "arabian_sea",
        "bay of bengal":   "bay_of_bengal",
        "southern ocean":  "southern_io",
        "agulhas":         "agulhas",
        "somali":          "somali",
        "equatorial":      "equatorial",
        "mozambique":      "mozambique",
        "seychelles":      "seychelles",
        "red sea":         "red_sea",
        "persian gulf":    "persian_gulf",
    }
    for name, code in regions.items():
        if name in q:
            return code
    return "indian_ocean"


def _detect_years(q: str) -> list:
    return [int(y) for y in re.findall(r'\b(19[9]\d|20[0-2]\d)\b', q)]


def _detect_months(q: str) -> list:
    month_map = {
        "january":1,"february":2,"march":3,"april":4,"may":5,"june":6,
        "july":7,"august":8,"september":9,"october":10,"november":11,"december":12,
        "jan":1,"feb":2,"mar":3,"apr":4,"jun":6,"jul":7,"aug":8,
        "sep":9,"oct":10,"nov":11,"dec":12,
        "monsoon":[6,7,8,9], "summer":[3,4,5], "winter":[11,12,1,2],
    }
    found = []
    for name, val in month_map.items():
        if name in q:
            if isinstance(val, list):
                found.extend(val)
            else:
                found.append(val)
    return list(set(found))


# ══════════════════════════════════════════════════════════════════════════════
# SQL GENERATION
# ══════════════════════════════════════════════════════════════════════════════

SQL_SYSTEM_PROMPT = """You are a SQL expert working with ARGO ocean float data in DuckDB.

CRITICAL: Return ONLY the raw SQL query. No markdown. No backticks. No explanation. No semicolon at end.
The very first characters of your response must be: SELECT

TABLE NAME: argo_full  (this is the ONLY table, always use exactly this name)

EXACT COLUMN NAMES (use only these, spelled exactly as shown):
  float_id, filename, year, month, latitude, longitude, depth,
  temperature, salinity, pressure_adj,
  oxygen, oxygen_adj, chlorophyll, backscatter700, nitrate, ph,
  temperature_qc, salinity_qc, pressure_qc, oxygen_qc, position_qc

QC RULES — only add QC filters when explicitly needed, never add them by default:
  - temperature_qc values: 1=good, 2=probably good, 4=bad
  - Do NOT add any QC filter unless the user asks for quality data

REGION BOUNDING BOXES (use these exact values):
  Arabian Sea:   latitude BETWEEN 5 AND 25 AND longitude BETWEEN 50 AND 78
  Bay of Bengal: latitude BETWEEN 5 AND 22 AND longitude BETWEEN 80 AND 100
  Indian Ocean:  latitude BETWEEN -75 AND 30 AND longitude BETWEEN 20 AND 130

LIMIT: Always end with LIMIT {max_rows}

EXAMPLES:
Q: Arabian Sea salinity 2020
A: SELECT latitude, longitude, depth, salinity, temperature, year, month FROM argo_full WHERE latitude BETWEEN 5 AND 25 AND longitude BETWEEN 50 AND 78 AND year = 2020 AND salinity IS NOT NULL LIMIT {max_rows}

Q: Show all floats 2022 map
A: SELECT float_id, AVG(latitude) as latitude, AVG(longitude) as longitude, COUNT(*) as observations FROM argo_full WHERE year = 2022 GROUP BY float_id LIMIT {max_rows}

Q: Temperature trend 2015 to 2022
A: SELECT year, month, AVG(temperature) as avg_temperature, COUNT(*) as records FROM argo_full WHERE year BETWEEN 2015 AND 2022 AND temperature IS NOT NULL GROUP BY year, month ORDER BY year, month LIMIT {max_rows}

Q: Oxygen depth profile
A: SELECT ROUND(depth/10)*10 as depth, AVG(COALESCE(oxygen, oxygen_adj)) as avg_oxygen, COUNT(*) as records FROM argo_full WHERE oxygen IS NOT NULL OR oxygen_adj IS NOT NULL GROUP BY ROUND(depth/10)*10 ORDER BY depth LIMIT {max_rows}

Q: Show temperature depth profile
A: SELECT ROUND(depth/10)*10 as depth, AVG(temperature) as avg_temperature, AVG(salinity) as avg_salinity, COUNT(*) as records FROM argo_full WHERE temperature IS NOT NULL GROUP BY ROUND(depth/10)*10 ORDER BY depth LIMIT {max_rows}

Q: Compare temp 2019 vs 2022
A: SELECT year, AVG(temperature) as avg_temperature, MIN(temperature) as min_temp, MAX(temperature) as max_temp, COUNT(*) as records FROM argo_full WHERE year IN (2019, 2022) AND temperature IS NOT NULL GROUP BY year ORDER BY year LIMIT {max_rows}"""


def _clean_sql(raw: str) -> str:
    """Strip markdown fences and whitespace from LLM output."""
    sql = re.sub(r"```sql\s*", "", raw, flags=re.IGNORECASE)
    sql = re.sub(r"```\s*",    "", sql)
    sql = sql.strip().rstrip(";").strip()
    # Sometimes LLM adds explanation after the SQL — cut it off
    lines = sql.split("\n")
    sql_lines = []
    for line in lines:
        stripped = line.strip()
        # Stop if we hit a plain English explanation line
        if stripped and not stripped.upper().startswith("SELECT") and \
           not any(stripped.upper().startswith(kw) for kw in
                   ["FROM","WHERE","AND","OR","GROUP","ORDER","HAVING",
                    "LIMIT","JOIN","LEFT","RIGHT","INNER","WITH","ROUND",
                    "AVG","COUNT","MIN","MAX","SUM","CASE","WHEN","THEN",
                    "--"]) and len(sql_lines) > 0:
            # Check if it looks like English prose
            if re.match(r'^[A-Z][a-z]', stripped):
                break
        sql_lines.append(line)
    return "\n".join(sql_lines).strip().rstrip(";")


def generate_sql_with_rag(question: str, context: str, max_rows: int = 3000) -> str:
    """
    Use Groq LLaMA to generate SQL from a natural language question.
    Includes cleaning, validation, and table-name correction.
    """
    system = SQL_SYSTEM_PROMPT.replace("{max_rows}", str(max_rows))

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": question}
        ],
        temperature=0.0,
        max_tokens=400,
    )

    raw = response.choices[0].message.content.strip()
    sql = _clean_sql(raw)

    # Force correct table name — LLM sometimes uses 'argo', 'argo_data', etc.
    sql = re.sub(r'\bFROM\s+\w+\b', 'FROM argo_full', sql, flags=re.IGNORECASE)
    sql = re.sub(r'\bJOIN\s+\w+\b',  'JOIN argo_full',  sql, flags=re.IGNORECASE)

    # Ensure LIMIT is present
    if "LIMIT" not in sql.upper():
        sql = f"{sql} LIMIT {max_rows}"

    # Safety: must be a SELECT
    if not sql.upper().lstrip().startswith("SELECT"):
        raise ValueError(f"LLM returned non-SELECT: {sql[:120]}")

    return sql


# ══════════════════════════════════════════════════════════════════════════════
# SCIENTIFIC RESPONSE GENERATION
# ══════════════════════════════════════════════════════════════════════════════

SCIENCE_SYSTEM_PROMPT = """You are a senior physical and biogeochemical oceanographer specializing in the Indian Ocean.

Given a user question and a summary of ARGO float data results, provide a concise, scientifically accurate interpretation.

Your response should:
1. Directly answer the question based on the data
2. Mention specific numeric values (means, ranges, trends)
3. Connect observations to known Indian Ocean dynamics (monsoon, IOD, water masses, currents)
4. Be 3-5 sentences, professional but readable
5. Use proper oceanographic terminology
6. Note any data limitations if relevant

Do not repeat the question. Do not use bullet points. Write in flowing scientific prose."""


def generate_scientific_response(question: str, df, context: str) -> str:
    """
    Generate a scientific interpretation of the query results using Groq.
    Summarizes the DataFrame into key statistics before sending to LLM.
    """
    import pandas as pd

    # Build a compact data summary (avoid sending huge DataFrames to LLM)
    summary_lines = [f"Query returned {len(df):,} records with columns: {', '.join(df.columns.tolist())}"]

    num_cols = df.select_dtypes(include="number").columns.tolist()
    for col in num_cols[:8]:  # max 8 numeric cols
        s = df[col].dropna()
        if len(s) > 0:
            summary_lines.append(
                f"  {col}: mean={s.mean():.3f}, min={s.min():.3f}, "
                f"max={s.max():.3f}, std={s.std():.3f}, n={len(s):,}"
            )

    if "year" in df.columns:
        summary_lines.append(f"  Years covered: {sorted(df['year'].unique().tolist())}")
    if "float_id" in df.columns:
        summary_lines.append(f"  Unique floats: {df['float_id'].nunique()}")

    data_summary = "\n".join(summary_lines)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SCIENCE_SYSTEM_PROMPT},
            {"role": "user", "content":
                f"Question: {question}\n\n"
                f"Data Summary:\n{data_summary}\n\n"
                f"Oceanographic Context:\n{context[:800]}"
            }
        ],
        temperature=0.4,
        max_tokens=400,
    )

    return response.choices[0].message.content.strip()