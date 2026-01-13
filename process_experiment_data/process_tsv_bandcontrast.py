import pandas as pd

tsv_path = "/home/users/zhangqn8/storage/Partially reduced oxides 20 minutes Arbeitsbereich 3 Elementverteilungsdaten 5/EBSD/Bandkontrast 4.tsv"        # <-- change this
out_csv  = "20min_bandcontrast.csv" # output

# --- 1) read TSV, skipping first two metadata lines ---
# Row 0: width 512
# Row 1: height 384
# Row 2: header: "X Position", "Y Position", "BandContrast", ...
df = pd.read_csv(tsv_path, sep="\t", skiprows=2, engine="python")

# Normalize column names (strip spaces/case)
colmap = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
df.rename(columns=colmap, inplace=True)

# Try to locate the needed columns robustly
def pick(*cands):
    for c in cands:
        if c in df.columns:
            return c
    raise KeyError(f"None of {cands} found in columns {list(df.columns)[:10]} ...")

col_x = pick("x_position", "x", "xpos")
col_y = pick("y_position", "y", "ypos")
col_bc = pick("bandcontrast", "band_contrast", "bandcontrast_")

# Ensure ints/floats
df[col_x] = pd.to_numeric(df[col_x], errors="coerce").astype("Int64")
df[col_y] = pd.to_numeric(df[col_y], errors="coerce").astype("Int64")
df[col_bc] = pd.to_numeric(df[col_bc], errors="coerce")

# Drop rows with missing coords
df = df.dropna(subset=[col_x, col_y]).copy()
df[col_x] = df[col_x].astype(int)
df[col_y] = df[col_y].astype(int)

# --- 2) ROI filter: x in [0,494], y in [115,380] ---
x0, x1 = 0, 494
y0, y1 = 115, 380
roi = df[(df[col_x] >= x0) & (df[col_x] <= x1) &
        (df[col_y] >= y0) & (df[col_y] <= y1)].copy()

# --- 3) Reindex y to start at 0; x already starts at 0 ---
roi["x"] = roi[col_x] - x0
roi["y"] = roi[col_y] - y0
roi["bandcontrast"] = roi[col_bc]

# --- 4) Sort so rows go (0,0), (1,0), (2,0), ... ---
roi = roi.sort_values(["y", "x"], ascending=[True, True]).reset_index(drop=True)

# --- 5) Save CSV with the required columns ---
roi[["x", "y", "bandcontrast"]].to_csv(out_csv, index=False)

print(f"Saved {len(roi)} rows to {out_csv}")
print(f"x range in ROI (reindexed): {roi['x'].min()}..{roi['x'].max()}")
print(f"y range in ROI (reindexed): {roi['y'].min()}..{roi['y'].max()}")  # expect 0..265
