"""
╔══════════════════════════════════════════════════════════════════════╗
║   core/exports.py                                                    ║
║   Export query results to CSV, ASCII (ODV-style), and NetCDF4        ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import io
import numpy as np
import pandas as pd
from datetime import datetime


# ══════════════════════════════════════════════════════════════════════════════
# CSV EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def to_csv(df: pd.DataFrame) -> bytes:
    """
    Export DataFrame to CSV bytes.
    Adds a metadata header comment block at the top.
    """
    header = (
        f"# ARGO Indian Ocean Data Export\n"
        f"# Generated: {datetime.utcnow().isoformat()}Z\n"
        f"# Records: {len(df):,}\n"
        f"# Columns: {', '.join(df.columns.tolist())}\n"
        f"# Source: argo_full.db — Indian Ocean 1999-2026\n"
        f"# QC flags: 1=Good, 2=Probably Good, 4=Bad\n"
        f"#\n"
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return header.encode("utf-8") + csv_bytes


# ══════════════════════════════════════════════════════════════════════════════
# ASCII / ODV-STYLE EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def to_ascii(df: pd.DataFrame, title: str = "ARGO Query Result") -> bytes:
    """
    Export DataFrame to a formatted ASCII table.
    Format is inspired by Ocean Data View (ODV) exchange format.
    """
    lines = []

    # Header block
    lines.append("/" * 72)
    lines.append(f"// ARGO Ocean Intelligence — Data Export")
    lines.append(f"// Title   : {title}")
    lines.append(f"// Date    : {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
    lines.append(f"// Records : {len(df):,}")
    lines.append(f"// Columns : {len(df.columns)}")

    if "year" in df.columns:
        lines.append(f"// Years   : {df['year'].min()} – {df['year'].max()}")
    if "latitude" in df.columns and "longitude" in df.columns:
        lines.append(
            f"// Lat     : {df['latitude'].min():.2f}°N – {df['latitude'].max():.2f}°N"
        )
        lines.append(
            f"// Lon     : {df['longitude'].min():.2f}°E – {df['longitude'].max():.2f}°E"
        )
    if "float_id" in df.columns:
        lines.append(f"// Floats  : {df['float_id'].nunique():,} unique")

    lines.append(f"// Source  : argo_full.db — Indian Ocean 1999-2026")
    lines.append("/" * 72)
    lines.append("")

    # Column units reference
    UNITS = {
        "temperature":    "°C",
        "salinity":       "PSU",
        "depth":          "dbar",
        "pressure_adj":   "dbar",
        "oxygen":         "µmol/kg",
        "oxygen_adj":     "µmol/kg",
        "chlorophyll":    "µg/L",
        "nitrate":        "µmol/kg",
        "ph":             "—",
        "backscatter700": "m⁻¹sr⁻¹",
        "latitude":       "°N",
        "longitude":      "°E",
    }

    lines.append("// Column units:")
    for col in df.columns:
        unit = UNITS.get(col, "—")
        lines.append(f"//   {col:<20} [{unit}]")
    lines.append("")

    # Statistics block for numeric columns
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if num_cols:
        lines.append("// Statistics:")
        lines.append(f"//   {'Column':<22} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'N':>8}")
        lines.append("//   " + "-" * 65)
        for col in num_cols:
            s = df[col].dropna()
            if len(s) > 0:
                lines.append(
                    f"//   {col:<22} {s.mean():>10.4f} {s.std():>10.4f} "
                    f"{s.min():>10.4f} {s.max():>10.4f} {len(s):>8,}"
                )
        lines.append("")

    # Data table
    # Determine column widths
    col_widths = {}
    for col in df.columns:
        max_val_len = df[col].astype(str).str.len().max() if len(df) > 0 else 0
        col_widths[col] = max(len(col), int(max_val_len), 8)

    # Header row
    header_parts = [col.ljust(col_widths[col]) for col in df.columns]
    lines.append("  ".join(header_parts))
    lines.append("  ".join("-" * col_widths[col] for col in df.columns))

    # Data rows (cap at 5000 lines for ASCII)
    display_df = df.head(5000)
    for _, row in display_df.iterrows():
        row_parts = []
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                s = "NaN"
            elif isinstance(val, float):
                s = f"{val:.4f}"
            else:
                s = str(val)
            row_parts.append(s.ljust(col_widths[col]))
        lines.append("  ".join(row_parts))

    if len(df) > 5000:
        lines.append(f"\n// ... {len(df) - 5000:,} more rows truncated. Download CSV for full data.")

    lines.append("")
    lines.append("// End of export")
    lines.append("/" * 72)

    return "\n".join(lines).encode("utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# NETCDF4 EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def to_netcdf(df: pd.DataFrame) -> bytes:
    """
    Export DataFrame to NetCDF4 bytes (CF-1.8 conventions).
    Falls back to CSV bytes if netCDF4 library is not available.
    """
    try:
        import netCDF4 as nc4
        import tempfile, os

        # Write to a temp file, then read back as bytes
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            ds = nc4.Dataset(tmp_path, "w", format="NETCDF4")

            # Global attributes (CF conventions)
            ds.Conventions        = "CF-1.8"
            ds.title              = "ARGO Indian Ocean Float Data"
            ds.institution        = "ARGO Program / Coriolis GDAC"
            ds.source             = "argo_full.db export"
            ds.history            = f"Created {datetime.utcnow().isoformat()}Z"
            ds.comment            = "Indian Ocean ARGO float data 1999-2026"
            ds.featureType        = "trajectoryProfile"

            # Create observation dimension
            n = len(df)
            ds.createDimension("obs", n)

            # Variable metadata
            VAR_ATTRS = {
                "float_id":       dict(long_name="Float identifier",              units="1"),
                "filename":       dict(long_name="Source filename",                units="1"),
                "year":           dict(long_name="Year of observation",            units="year"),
                "month":          dict(long_name="Month of observation",           units="month"),
                "latitude":       dict(long_name="Latitude",                       units="degrees_north",
                                       standard_name="latitude",  valid_min=-90.0, valid_max=90.0),
                "longitude":      dict(long_name="Longitude",                      units="degrees_east",
                                       standard_name="longitude", valid_min=-180.0, valid_max=180.0),
                "depth":          dict(long_name="Sea water pressure",             units="dbar",
                                       standard_name="sea_water_pressure",         positive="down"),
                "temperature":    dict(long_name="Sea water temperature",          units="degree_Celsius",
                                       standard_name="sea_water_temperature"),
                "salinity":       dict(long_name="Sea water practical salinity",   units="1",
                                       standard_name="sea_water_practical_salinity"),
                "pressure_adj":   dict(long_name="Adjusted sea water pressure",   units="dbar"),
                "oxygen":         dict(long_name="Dissolved oxygen",               units="umol kg-1",
                                       standard_name="mole_concentration_of_dissolved_molecular_oxygen_in_sea_water"),
                "oxygen_adj":     dict(long_name="Adjusted dissolved oxygen",     units="umol kg-1"),
                "chlorophyll":    dict(long_name="Chlorophyll-a concentration",    units="mg m-3",
                                       standard_name="mass_concentration_of_chlorophyll_a_in_sea_water"),
                "backscatter700": dict(long_name="Optical backscatter 700nm",     units="m-1 sr-1"),
                "nitrate":        dict(long_name="Nitrate concentration",          units="umol kg-1"),
                "ph":             dict(long_name="pH in situ total scale",         units="1"),
                "temperature_qc": dict(long_name="Temperature quality flag",      units="1",
                                       flag_values="1 2 3 4", flag_meanings="good probably_good probably_bad bad"),
                "salinity_qc":    dict(long_name="Salinity quality flag",         units="1"),
                "pressure_qc":    dict(long_name="Pressure quality flag",         units="1"),
                "oxygen_qc":      dict(long_name="Oxygen quality flag",           units="1"),
                "position_qc":    dict(long_name="Position quality flag",         units="1"),
            }

            FILL_DOUBLE = 9.969209968386869e+36  # standard NetCDF fill value
            FILL_INT    = -9999

            for col in df.columns:
                if col not in VAR_ATTRS:
                    continue

                col_data = df[col]

                # Choose dtype
                if col in ("float_id", "filename"):
                    # String variable
                    ds.createDimension(f"str_{col}", 64)
                    var = ds.createVariable(col, "S1", ("obs", f"str_{col}"))
                    encoded = nc4.stringtochar(
                        np.array(col_data.fillna("").astype(str).str[:63].values,
                                 dtype="S63")
                    )
                    var[:] = encoded
                elif col_data.dtype in [np.int32, np.int64, int] or col.endswith("_qc"):
                    var = ds.createVariable(col, "i4", ("obs",),
                                            fill_value=FILL_INT)
                    arr = col_data.fillna(FILL_INT).astype(np.int32).values
                    var[:] = arr
                else:
                    var = ds.createVariable(col, "f8", ("obs",),
                                            fill_value=FILL_DOUBLE,
                                            zlib=True, complevel=4)
                    arr = col_data.fillna(np.nan).astype(np.float64).values
                    # Replace nan with fill value
                    arr = np.where(np.isnan(arr), FILL_DOUBLE, arr)
                    var[:] = arr

                # Set attributes
                attrs = VAR_ATTRS.get(col, {})
                for attr_name, attr_val in attrs.items():
                    if attr_name not in ("valid_min", "valid_max"):
                        setattr(var, attr_name, attr_val)

            ds.close()

            with open(tmp_path, "rb") as f:
                nc_bytes = f.read()

        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        return nc_bytes

    except ImportError:
        # Fallback to CSV if netCDF4 not installed
        warning = (
            b"# NetCDF4 library not available. Returning CSV instead.\n"
            b"# Install with: pip install netCDF4\n\n"
        )
        return warning + to_csv(df)

    except Exception as e:
        # Any other error — fallback to CSV
        warning = f"# NetCDF export failed ({e}). Returning CSV instead.\n\n".encode()
        return warning + to_csv(df)
