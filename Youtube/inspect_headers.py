import pandas as pd

df = pd.read_csv("data/youtube_studio_raw.csv", encoding="utf-8-sig")
print("rows:", len(df), "cols:", len(df.columns))
for idx, col in enumerate(df.columns):
    s = df[col]
    na_cnt = int(s.isna().sum())
    num = pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False),
        errors="coerce",
    )
    valid_num = num.dropna()
    if len(valid_num) > 0:
        stats = f"min={valid_num.min():.2f}, med={valid_num.median():.2f}, max={valid_num.max():.2f}"
    else:
        stats = f"samples={s.dropna().head(2).tolist()}"
    print(f"{idx:2d} | {ascii(col)} | na={na_cnt} | {stats}")