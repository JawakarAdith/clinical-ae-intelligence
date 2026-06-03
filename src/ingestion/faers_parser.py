import os
import zipfile
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from loguru import logger

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# FAERS quarterly URLs — 2023 Q3 and Q4 as starting point
# Full list: https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html
FAERS_URLS = [
    "https://fis.fda.gov/content/Exports/faers_ascii_2023q4.zip",
    "https://fis.fda.gov/content/Exports/faers_ascii_2023q3.zip",
]

# Core files we care about
CORE_FILES = ["DEMO", "DRUG", "REAC", "OUTC", "INDI"]


def download_faers(urls: list[str]) -> list[Path]:
    """Download FAERS quarterly zip files."""
    downloaded = []
    for url in urls:
        filename = url.split("/")[-1]
        dest = RAW_DIR / filename
        if dest.exists():
            logger.info(f"Already downloaded: {filename}")
            downloaded.append(dest)
            continue
        logger.info(f"Downloading {filename}...")
        response = requests.get(url, stream=True)
        total = int(response.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
        downloaded.append(dest)
        logger.success(f"Downloaded: {filename}")
    return downloaded


def extract_zip(zip_path: Path) -> Path:
    """Extract zip and return the ASCII folder path."""
    extract_dir = RAW_DIR / zip_path.stem
    if extract_dir.exists():
        logger.info(f"Already extracted: {zip_path.stem}")
        return extract_dir
    logger.info(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)
    logger.success(f"Extracted to: {extract_dir}")
    return extract_dir


def find_file(extract_dir: Path, file_prefix: str) -> Path | None:
    """Find a FAERS file by prefix (case-insensitive)."""
    for f in extract_dir.rglob("*"):
        if f.stem.upper().startswith(file_prefix.upper()) and f.suffix.upper() == ".TXT":
            return f
    return None


def parse_faers_file(file_path: Path) -> pd.DataFrame:
    """Parse a single pipe-delimited FAERS file."""
    try:
        df = pd.read_csv(
            file_path,
            delimiter="$",          # FAERS uses $ as delimiter
            encoding="latin-1",     # handles special chars in drug names
            low_memory=False,
            on_bad_lines="skip",    # some rows are malformed
        )
        # Normalize column names
        df.columns = [c.strip().lower() for c in df.columns]
        logger.info(f"Parsed {file_path.name}: {len(df)} rows, {len(df.columns)} cols")
        return df
    except Exception as e:
        logger.error(f"Failed to parse {file_path.name}: {e}")
        return pd.DataFrame()


def load_quarter(extract_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all core FAERS tables for one quarter."""
    tables = {}
    for prefix in CORE_FILES:
        file_path = find_file(extract_dir, prefix)
        if file_path:
            tables[prefix.lower()] = parse_faers_file(file_path)
        else:
            logger.warning(f"File not found for prefix: {prefix} in {extract_dir}")
    return tables


def merge_quarter(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Merge all tables on primaryid to create one flat adverse event record.
    Each row = one drug-reaction pair for a patient report.
    """
    demo = tables.get("demo", pd.DataFrame())
    drug = tables.get("drug", pd.DataFrame())
    reac = tables.get("reac", pd.DataFrame())
    outc = tables.get("outc", pd.DataFrame())
    indi = tables.get("indi", pd.DataFrame())

    if demo.empty or drug.empty or reac.empty:
        logger.error("Missing core tables (demo/drug/reac), cannot merge.")
        return pd.DataFrame()

    # Start with demographics
    merged = demo[["primaryid", "caseid", "age", "age_cod", "sex", "reporter_country", "event_dt"]].copy()

    # Add reactions (one row per reaction per case)
    merged = merged.merge(
        reac[["primaryid", "pt"]].rename(columns={"pt": "reaction_pt"}),
        on="primaryid", how="left"
    )

    # Add drugs (one row per drug per case — keep primary suspect only for MVP)
    primary_drugs = drug[drug["role_cod"].str.upper() == "PS"][["primaryid", "drugname", "prod_ai"]]
    merged = merged.merge(primary_drugs, on="primaryid", how="left")

    # Add outcomes
    if not outc.empty:
        outc_grouped = outc.groupby("primaryid")["outc_cod"].apply(
            lambda x: "|".join(sorted(set(x.dropna().astype(str))))
        ).reset_index()
        merged = merged.merge(outc_grouped, on="primaryid", how="left")

    # Add indications
    if not indi.empty:
        indi_grouped = indi.groupby("primaryid")["indi_pt"].apply(
            lambda x: "|".join(sorted(set(x.dropna().astype(str))))
        ).reset_index()
        merged = merged.merge(indi_grouped, on="primaryid", how="left")

    merged = merged.drop_duplicates()
    logger.success(f"Merged table: {len(merged)} rows")
    return merged


def run_ingestion(urls: list[str] = FAERS_URLS) -> pd.DataFrame:
    """Full pipeline: download → extract → parse → merge."""
    all_quarters = []

    zip_paths = download_faers(urls)

    for zip_path in zip_paths:
        extract_dir = extract_zip(zip_path)
        tables = load_quarter(extract_dir)
        merged = merge_quarter(tables)
        if not merged.empty:
            # Tag with quarter name for traceability
            merged["quarter"] = zip_path.stem
            all_quarters.append(merged)

    if not all_quarters:
        logger.error("No data loaded.")
        return pd.DataFrame()

    final_df = pd.concat(all_quarters, ignore_index=True)

    # Save processed data
    out_path = PROCESSED_DIR / "faers_merged.parquet"
    final_df.to_parquet(out_path, index=False)
    logger.success(f"Saved merged data: {out_path} ({len(final_df)} rows)")

    return final_df


if __name__ == "__main__":
    df = run_ingestion()
    print(df.head())
    print(df.dtypes)
    print(f"\nTotal records: {len(df)}")
    print(f"Unique drugs: {df['drugname'].nunique()}")
    print(f"Unique reactions: {df['reaction_pt'].nunique()}")