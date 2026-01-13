import pandas as pd

# 1) Load your file
df = pd.read_csv("20min_element_maps.csv")  # <-- change to your actual filename

# 2) Select region: x in [0, 494], y in [115, 380] (inclusive)
df_sel = df[df["x"].between(0, 494) & df["y"].between(115, 380)].copy()

# 3) Reindex y so that 115 -> 0, ..., 380 -> 265  (i.e., 0..265 = 266 rows in y)
# NOTE: If you truly need y to become 0..266 (267 rows), you must either
#       (a) include y=381 in the filter, or (b) shift your target range.
df_sel["y"] = df_sel["y"] - 115

# 4) Sort by y first, then x (i.e., (0,0), (1,0), (2,0), ... then (0,1), ...)
df_sel = df_sel.sort_values(["y", "x"]).reset_index(drop=True)

# 5) Put x,y first in the column order
cols = ["x", "y"] + [c for c in df_sel.columns if c not in ("x", "y")]
df_sel = df_sel[cols]

# 6) Save
df_sel.to_csv("20min_element_map_valid.csv", index=False)
print("Saved 20min_element_map_valid.csv")
