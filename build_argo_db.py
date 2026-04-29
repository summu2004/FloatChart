"""
=============================================================
  ARGO Indian Ocean -> DuckDB Builder  [PARALLEL, 12GB RAM]
  Optimized for Intel i7-11800H with 12 GB RAM
=============================================================
Usage:
    python build_argo_db.py              <- RESUME (skips already-inserted files)
    python build_argo_db.py --workers 6  <- override worker count
    python build_argo_db.py --rebuild    <- drop table and start fresh

RAM TUNING (12 GB laptop):
    Default 6 workers  -> ~1.2 GB peak parse memory, safe headroom
    BATCH_SIZE 10 000  -> flush buffer stays small between flushes
    If you still get memory errors, run with --workers 4
=============================================================
"""

import os, sys, duckdb, numpy as np
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

try:
    import netCDF4
except ImportError:
    print("pip install netCDF4"); sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    print("pip install tqdm"); sys.exit(1)

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DATA_DIR      = Path("data")
DB_PATH       = "argo_full.db"
LOG_FILE      = "build_log.txt"
BATCH_SIZE    = 10_000
FILE_TIMEOUT  = 25
FORCE_REBUILD = "--rebuild" in sys.argv

if "--workers" in sys.argv:
    N_WORKERS = int(sys.argv[sys.argv.index("--workers") + 1])
else:
    N_WORKERS = 6

# ─── SCHEMA ──────────────────────────────────────────────────────────────────
SCHEMA = [
    ("float_id",       "VARCHAR",  False),
    ("filename",       "VARCHAR",  False),
    ("year",           "INTEGER",  True),
    ("month",          "INTEGER",  True),
    ("latitude",       "DOUBLE",   False),
    ("longitude",      "DOUBLE",   False),
    ("depth",          "DOUBLE",   False),
    ("temperature",    "DOUBLE",   False),
    ("salinity",       "DOUBLE",   False),
    ("pressure_adj",   "DOUBLE",   False),
    ("oxygen",         "DOUBLE",   False),
    ("oxygen_adj",     "DOUBLE",   False),
    ("chlorophyll",    "DOUBLE",   False),
    ("backscatter700", "DOUBLE",   False),
    ("nitrate",        "DOUBLE",   False),
    ("ph",             "DOUBLE",   False),
    ("temperature_qc", "INTEGER",  True),
    ("salinity_qc",    "INTEGER",  True),
    ("pressure_qc",    "INTEGER",  True),
    ("oxygen_qc",      "INTEGER",  True),
    ("position_qc",    "INTEGER",  True),
]
COLS     = [s[0] for s in SCHEMA]
INT_COLS = {s[0] for s in SCHEMA if s[2]}
STR_COLS = {"float_id", "filename"}


# ─── RESUME ──────────────────────────────────────────────────────────────────
def get_done_filenames(con):
    try:
        rows = con.execute("SELECT DISTINCT filename FROM argo_full").fetchall()
        return {row[0] for row in rows}
    except Exception:
        return set()


# ─── DB ──────────────────────────────────────────────────────────────────────
def init_db(con):
    if FORCE_REBUILD:
        con.execute("DROP TABLE IF EXISTS argo_full")
        print("  Existing table dropped for full rebuild.")
    col_defs = ",\n            ".join(f"{c} {t}" for c, t, _ in SCHEMA)
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS argo_full (
            {col_defs}
        )
    """)


def create_indexes(con):
    print("\nBuilding indexes...")
    for name, cols in [
        ("idx_yr",  "year"),
        ("idx_yrm", "year, month"),
        ("idx_fid", "float_id"),
        ("idx_dep", "depth"),
        ("idx_ll",  "latitude, longitude"),
        ("idx_fn",  "filename"),
    ]:
        con.execute(f"CREATE INDEX IF NOT EXISTS {name} ON argo_full ({cols})")
        print(f"  + {name}  ({cols})")


# ─── FLUSH ───────────────────────────────────────────────────────────────────
def flush(con, batch):
    if not batch:
        return
    import pandas as pd

    n = len(batch)
    str_data = {c: [""] * n for c in STR_COLS}
    int_data = {c: np.full(n, -9999, dtype=np.int32)
                for c in INT_COLS if c not in STR_COLS}
    dbl_data = {c: np.full(n, np.nan, dtype=np.float64)
                for c in COLS if c not in INT_COLS and c not in STR_COLS}

    for i, row in enumerate(batch):
        for c in STR_COLS:
            str_data[c][i] = row.get(c) or ""
        for c, arr in int_data.items():
            v = row.get(c)
            arr[i] = -9999 if v is None else int(v)
        for c, arr in dbl_data.items():
            v = row.get(c)
            arr[i] = np.nan if v is None else float(v)

    df_data = {}
    for c in COLS:
        if c in str_data:
            df_data[c] = str_data[c]
        elif c in int_data:
            raw = int_data[c]
            df_data[c] = pd.array(
                [None if v == -9999 else int(v) for v in raw],
                dtype=pd.Int32Dtype()
            )
        else:
            df_data[c] = dbl_data[c]

    df = pd.DataFrame(df_data)
    col_list = ", ".join(COLS)
    con.execute(f"INSERT INTO argo_full ({col_list}) SELECT {col_list} FROM df")


# ─── NC EXTRACTION (runs in worker subprocess) ────────────────────────────────
def extract_nc(args):
    filepath_str, year, month = args
    filepath = Path(filepath_str)
    records  = []
    try:
        import netCDF4 as nc2
        import numpy as np2

        ds = nc2.Dataset(filepath, "r")
        vf = {v.upper(): v for v in ds.variables}

        float_id = filepath.stem
        if "PLATFORM_NUMBER" in vf:
            try:
                raw = ds.variables[vf["PLATFORM_NUMBER"]][:]
                if raw.ndim == 1:
                    float_id = (
                        b"".join(b if isinstance(b, bytes) else bytes([b]) for b in raw)
                        .decode("utf-8", errors="ignore").strip() or float_id
                    )
                elif raw.ndim == 2:
                    float_id = "".join(raw[0].astype(str)).strip() or float_id
            except Exception:
                pass

        def sa(key):
            try:
                d = ds.variables[vf[key]][:]
                return np2.array(
                    d.filled(np2.nan) if hasattr(d, "filled") else d, dtype=float
                )
            except Exception:
                return None

        lat      = sa("LATITUDE")
        lon      = sa("LONGITUDE")
        pres     = sa("PRES_ADJUSTED") if "PRES_ADJUSTED" in vf else sa("PRES")
        temp     = sa("TEMP_ADJUSTED") if "TEMP_ADJUSTED" in vf else sa("TEMP")
        psal     = sa("PSAL_ADJUSTED") if "PSAL_ADJUSTED" in vf else sa("PSAL")
        pres_adj = sa("PRES_ADJUSTED") if "PRES_ADJUSTED" in vf else None

        if pres is None:
            ds.close()
            return [], "no PRES variable"

        OPT = {
            "DOXY":             "oxygen",
            "DOXY_ADJUSTED":    "oxygen_adj",
            "CHLA":             "chlorophyll",
            "BBP700":           "backscatter700",
            "NITRATE":          "nitrate",
            "PH_IN_SITU_TOTAL": "ph",
            "TEMP_QC":          "temperature_qc",
            "PSAL_QC":          "salinity_qc",
            "PRES_QC":          "pressure_qc",
            "DOXY_QC":          "oxygen_qc",
            "POSITION_QC":      "position_qc",
        }
        opt = {col: sa(key) for key, col in OPT.items() if key in vf}

        def add_rows(ip, nlev, lv, lnv):
            if not (np2.isnan(lv) or np2.isnan(lnv)):
                if not (-75 <= lv <= 30 and 20 <= lnv <= 130):
                    return
            for k in range(nlev):
                try:
                    p  = float(pres[ip, k])      if pres.ndim == 2      else float(pres[k])
                    t  = (float(temp[ip, k])     if (temp is not None and temp.ndim == 2)
                          else (float(temp[k])   if temp is not None else np2.nan))
                    s  = (float(psal[ip, k])     if (psal is not None and psal.ndim == 2)
                          else (float(psal[k])   if psal is not None else np2.nan))
                    pa = (float(pres_adj[ip, k]) if (pres_adj is not None and pres_adj.ndim == 2)
                          else (float(pres_adj[k]) if pres_adj is not None else np2.nan))
                except Exception:
                    continue
                if np2.isnan(p) and np2.isnan(t):
                    continue
                row = dict(
                    float_id=float_id, filename=filepath.name,
                    year=year, month=month,
                    latitude=lv, longitude=lnv,
                    depth=p, temperature=t, salinity=s, pressure_adj=pa,
                )
                for col, arr in opt.items():
                    try:
                        v = float(arr[ip, k]) if arr.ndim == 2 else float(arr[k])
                        row[col] = (None if (v != v) else int(v)) if col in INT_COLS else v
                    except Exception:
                        row[col] = None if col in INT_COLS else np2.nan
                records.append(row)

        if pres.ndim == 2:
            for ip in range(pres.shape[0]):
                lv  = float(lat[ip]) if lat is not None else np2.nan
                lnv = float(lon[ip]) if lon is not None else np2.nan
                add_rows(ip, pres.shape[1], lv, lnv)
        else:
            lv  = float(lat[0]) if lat is not None else np2.nan
            lnv = float(lon[0]) if lon is not None else np2.nan
            add_rows(0, len(pres), lv, lnv)

        ds.close()
        return records, None

    except Exception as e:
        return [], str(e)


# ─── FILE COLLECTION ──────────────────────────────────────────────────────────
def collect_files():
    out = []
    if not DATA_DIR.exists():
        print(f"ERROR: {DATA_DIR.resolve()} not found"); sys.exit(1)
    for yd in sorted(DATA_DIR.iterdir()):
        if not yd.is_dir(): continue
        try: yr = int(yd.name)
        except ValueError: continue
        for md in sorted(yd.iterdir()):
            if not md.is_dir(): continue
            try: mo = int(md.name)
            except ValueError: continue
            for f in md.glob("*.nc"):
                out.append((str(f), yr, mo))
    return out


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    multiprocessing.freeze_support()

    print("=" * 62)
    print("  ARGO Indian Ocean -> DuckDB  [PARALLEL, 12GB RAM]")
    print(f"  Workers   : {N_WORKERS}  (safe for 12 GB RAM)")
    print(f"  Batch     : {BATCH_SIZE:,} records")
    print(f"  Timeout   : {FILE_TIMEOUT}s per file")
    print(f"  Mode      : {'FULL REBUILD' if FORCE_REBUILD else 'RESUME (skips already-inserted files)'}")
    print("=" * 62)

    all_files = collect_files()
    print(f"\nFound {len(all_files):,} .nc files on disk")

    con = duckdb.connect(DB_PATH)
    init_db(con)

    if not FORCE_REBUILD:
        print("Checking DB for already-inserted files...", end=" ", flush=True)
        done_names = get_done_filenames(con)
        print(f"{len(done_names):,} already in DB")
        todo = [a for a in all_files if Path(a[0]).name not in done_names]
    else:
        todo = all_files

    print(f"Already done : {len(all_files) - len(todo):,}")
    print(f"To process   : {len(todo):,}")
    print(f"Starting at  : {datetime.now().strftime('%H:%M:%S')}")
    print("-" * 62)
    sys.stdout.flush()

    if not todo:
        print("All files already in DB!")
        create_indexes(con)
        con.close()
        return

    total_rec = ok = err_count = timeouts = 0
    errors = []
    batch  = []
    t0     = datetime.now()

    pbar = tqdm(total=len(todo), desc="ARGO", unit="file", ncols=80,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]")

    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(extract_nc, args): args[0] for args in todo}

        for i, future in enumerate(as_completed(futures), 1):
            fpath = futures[future]
            try:
                records, err = future.result(timeout=FILE_TIMEOUT + 5)
            except Exception as e:
                err = str(e); records = []; timeouts += 1

            if err:
                err_count += 1
                errors.append(f"{Path(fpath).name} -- {err}")
            else:
                ok += 1

            batch.extend(records)
            total_rec += len(records)

            if len(batch) >= BATCH_SIZE:
                flush(con, batch)
                batch.clear()

            pbar.update(1)
            pbar.set_postfix({
                "rec"  : f"{total_rec:,}",
                "err"  : err_count,
                "f/s"  : f"{i / (datetime.now() - t0).total_seconds():.0f}"
                         if (datetime.now() - t0).total_seconds() > 0 else "0"
            })

    pbar.close()
    flush(con, batch)
    create_indexes(con)

    elapsed = (datetime.now() - t0).total_seconds()

    print("\n" + "=" * 62)
    print("  BUILD COMPLETE")
    print("=" * 62)
    print(f"  Files OK          : {ok:,}")
    print(f"  Files errored     : {err_count:,}")
    print(f"  Timeouts          : {timeouts:,}")
    print(f"  New records added : {total_rec:,}")
    print(f"  Speed             : {len(todo)/elapsed:.1f} files/sec")
    print(f"  Time elapsed      : {elapsed:.0f}s  ({elapsed/60:.1f} min)")
    print(f"  DB size           : {os.path.getsize(DB_PATH)/1e6:.1f} MB")
    print("=" * 62)

    try:
        import pandas as pd
        print("\nDB Summary by year:")
        print(con.execute("""
            SELECT year,
                   COUNT(*)                   AS records,
                   COUNT(DISTINCT float_id)   AS floats,
                   ROUND(AVG(temperature), 2) AS avg_temp_c
            FROM argo_full
            GROUP BY year
            ORDER BY year
        """).df().to_string(index=False))
    except Exception as e:
        print(f"  (summary failed: {e})")

    if errors:
        with open(LOG_FILE, "w") as f:
            f.write(f"Total errors: {len(errors)}\n\n" + "\n".join(errors[:500]))
        print(f"\n{len(errors)} errors saved to {LOG_FILE}")

    con.close()
    print(f"\nDatabase ready: {os.path.abspath(DB_PATH)}\n")


if __name__ == "__main__":
    main()