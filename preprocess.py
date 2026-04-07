import os
import pandas as pd
import pyarrow.parquet as pq

# ── CONFIG ──────────────────────────────────────────────────────────────────
DATA_ROOT = r"C:\Users\anujs\OneDrive\Desktop\LILA APM Assignment\player_data\player_data"
OUTPUT_FILE = "data/processed_data.parquet"

DAYS = ["February_10", "February_11", "February_12", "February_13", "February_14"]

MAP_CONFIG = {
    "AmbroseValley": {"scale": 900,  "origin_x": -370, "origin_z": -473},
    "GrandRift":     {"scale": 581,  "origin_x": -290, "origin_z": -290},
    "Lockdown":      {"scale": 1000, "origin_x": -500, "origin_z": -500},
}

# ── HELPERS ──────────────────────────────────────────────────────────────────
def is_bot(user_id: str) -> bool:
    """Bots have short numeric IDs; humans have UUIDs."""
    return str(user_id).strip().isdigit()


def world_to_pixel(x: float, z: float, map_id: str):
    """Convert world (x, z) to minimap pixel coordinates (1024×1024)."""
    cfg = MAP_CONFIG.get(map_id)
    if cfg is None:
        return None, None
    u = (x - cfg["origin_x"]) / cfg["scale"]
    v = (z - cfg["origin_z"]) / cfg["scale"]
    px = u * 1024
    py = (1 - v) * 1024          # Y-flip: image origin is top-left
    return round(px, 2), round(py, 2)


# ── MAIN ─────────────────────────────────────────────────────────────────────
def load_all_data():
    frames = []
    total_files = 0

    for day in DAYS:
        day_path = os.path.join(DATA_ROOT, day)
        if not os.path.exists(day_path):
            print(f"  [SKIP] Folder not found: {day_path}")
            continue

        files = os.listdir(day_path)
        print(f"  Loading {day}: {len(files)} files...")

        for fname in files:
            fpath = os.path.join(day_path, fname)
            try:
                df = pq.read_table(fpath).to_pandas()
            except Exception as e:
                print(f"    [ERROR] {fname}: {e}")
                continue

            # Decode bytes event column
            df["event"] = df["event"].apply(
                lambda x: x.decode("utf-8") if isinstance(x, bytes) else str(x)
            )

            # Add metadata from filename
            parts = fname.replace(".nakama-0", "").split("_", 1)
            uid = parts[0] if len(parts) >= 1 else "unknown"

            df["date"] = day
            df["is_bot"] = df["user_id"].apply(is_bot)

            # Compute pixel coordinates
            df["px"] = None
            df["py"] = None
            for map_id, cfg in MAP_CONFIG.items():
                mask = df["map_id"] == map_id
                if mask.any():
                    df.loc[mask, "px"], df.loc[mask, "py"] = zip(
                        *df.loc[mask].apply(
                            lambda r: world_to_pixel(r["x"], r["z"], r["map_id"]), axis=1
                        )
                    )

            frames.append(df)
            total_files += 1

    print(f"\n  Total files loaded: {total_files}")
    return pd.concat(frames, ignore_index=True)


def main():
    print("=" * 50)
    print("LILA BLACK — Data Preprocessor")
    print("=" * 50)

    os.makedirs("data", exist_ok=True)

    print("\n[1/3] Reading parquet files...")
    df = load_all_data()

    print(f"\n[2/3] Cleaning data... ({len(df):,} rows)")

    # Clean up match_id (strip .nakama-0 suffix for display)
    df["match_id_clean"] = df["match_id"].str.replace(r"\.nakama-0$", "", regex=True)

    # Convert ts to numeric ms for timeline use
    df["ts_ms"] = pd.to_numeric(df["ts"], errors="coerce")

    # Drop rows with missing coordinates
    df = df.dropna(subset=["px", "py"])

    # Keep only valid map_ids
    df = df[df["map_id"].isin(MAP_CONFIG.keys())]

    print(f"  Rows after cleaning: {len(df):,}")
    print(f"  Unique matches: {df['match_id_clean'].nunique()}")
    print(f"  Unique players: {df['user_id'].nunique()}")
    print(f"  Maps: {df['map_id'].unique()}")
    print(f"  Event types: {df['event'].unique()}")

    print(f"\n[3/3] Saving to {OUTPUT_FILE}...")
    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"  Done! File size: {os.path.getsize(OUTPUT_FILE) / 1024 / 1024:.1f} MB")
    print("\n✅ Preprocessing complete! Run app.py next.")


if __name__ == "__main__":
    main()
