"""Compute country similarity using a numeric pipeline + cosine similarity (Option B).

Produces:
- data/neighbors_2008.csv : k nearest neighbors per country with similarity scores
- data/similarity_2008.npy : full cosine similarity matrix (rows in same order as neighbors file)

Usage: run this script from the project root:
    python .\similarity.py

The script reads `data/combined_rel_data_2008.csv` produced by `cleaning.py`.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.impute import SimpleImputer


def build_feature_matrix(df, include_xcr=True, top_xcr=8):
    # numeric columns we want to use
    numeric_cols = [
        "MUSPF",
        "JEWPF",
        "CHRPF",
        "CHRPP",
        "JEWPP",
        "MUSPP",
        "PRFG3C",
        "PRFG5C",
        "PRFG4C",
        "PRFG2C",
    ]

    present_numeric = [c for c in numeric_cols if c in df.columns]
    X_num = df[present_numeric].copy() if present_numeric else pd.DataFrame(index=df.index)

    # log-transform population/count columns to reduce skew if present
    for c in ["CHRPP", "JEWPP", "MUSPP"]:
        if c in X_num.columns:
            X_num[c] = np.log1p(X_num[c])

    # impute numeric missing with median
    if not X_num.empty:
        imputer = SimpleImputer(strategy="median")
        X_num = pd.DataFrame(imputer.fit_transform(X_num), columns=X_num.columns, index=df.index)

    # optionally include XCRNAME as one-hot (top categories -> OTHER)
    X_cat = None
    if include_xcr and "XCRNAME" in df.columns:
        xcr = df["XCRNAME"].fillna("__MISSING__").astype(str)
        top = xcr.value_counts().nlargest(top_xcr).index.tolist()
        xcr_reduced = xcr.where(xcr.isin(top), other="__OTHER__")
        # OneHotEncoder parameter name changed in newer scikit-learn versions
        try:
            enc = OneHotEncoder(sparse=False, handle_unknown="ignore")
        except TypeError:
            enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        X_cat = pd.DataFrame(enc.fit_transform(xcr_reduced.values.reshape(-1, 1)),
                             columns=[f"XCR_{c}" for c in enc.categories_[0]],
                             index=df.index)

    # scale numeric features
    if not X_num.empty:
        scaler = StandardScaler()
        X_num = pd.DataFrame(scaler.fit_transform(X_num), columns=X_num.columns, index=df.index)

    # combine
    if X_cat is not None and not X_num.empty:
        X = pd.concat([X_num, X_cat], axis=1)
    elif X_cat is not None:
        X = X_cat
    else:
        X = X_num

    return X


def compute_neighbors(df, X, k=5, out_dir="."):
    # compute cosine similarity
    sim = cosine_similarity(X)

    # save full similarity matrix as CSV (rows and columns labeled by ABBREV)
    os.makedirs(out_dir, exist_ok=True)
    sim_df = pd.DataFrame(sim, index=df["ABBREV"], columns=df["ABBREV"])
    sim_path = os.path.join(out_dir, "similarity_2008.csv")
    sim_df.to_csv(sim_path)

    n = sim.shape[0]
    neighbors = []
    for i in range(n):
        # argsort descending similarity, exclude self
        idx = np.argsort(-sim[i])
        idx = idx[idx != i]
        topk = idx[:k]
        row = {"ABBREV": df["ABBREV"].iat[i]}
        for rank, j in enumerate(topk, start=1):
            row[f"neighbor_{rank}"] = df["ABBREV"].iat[j]
            row[f"sim_{rank}"] = float(sim[i, j])
        neighbors.append(row)

    neighbors_df = pd.DataFrame(neighbors)
    neighbors_path = os.path.join(out_dir, "neighbors_2008.csv")
    neighbors_df.to_csv(neighbors_path, index=False)
    print(f"Wrote neighbors to: {neighbors_path}")
    print(f"Wrote similarity matrix to: {sim_path}")


def main():
    # look for combined CSV in the current directory first, then in the data/ folder
    candidates = [os.path.join(".", "combined_rel_data_2008.csv"), os.path.join("data", "combined_rel_data_2008.csv")]
    in_path = None
    for p in candidates:
        if os.path.exists(p):
            in_path = p
            break
    if in_path is None:
        raise FileNotFoundError(
            "Expected combined CSV at './combined_rel_data_2008.csv' or 'data/combined_rel_data_2008.csv'. Run cleaning.py first."
        )

    df = pd.read_csv(in_path)

    # keep ABBREV and drop duplicates while preserving order
    if "ABBREV" not in df.columns:
        raise KeyError("combined CSV must contain 'ABBREV' column")

    # build feature matrix (include XCRNAME one-hot by default)
    X = build_feature_matrix(df, include_xcr=True, top_xcr=8)

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise RuntimeError("No features available to compute similarity. Check combined CSV columns.")

    # save outputs next to the input file (same directory)
    out_dir = os.path.dirname(in_path) or "."
    compute_neighbors(df, X, k=5, out_dir=out_dir)

    # after computing similarity CSV, also load it and print/save top-10 similar countries
    sim_csv = os.path.join(out_dir, "similarity_2008.csv")
    if not os.path.exists(sim_csv):
        # try fallback locations
        candidates = ["./similarity_2008.csv", os.path.join("data", "similarity_2008.csv")]
        for p in candidates:
            if os.path.exists(p):
                sim_csv = p
                break

    if os.path.exists(sim_csv):
        print(f"Loading similarity CSV from {sim_csv} to extract top-10 neighbors for selected countries")
        sim_df = pd.read_csv(sim_csv, index_col=0)
        # sanitize: collapse duplicate columns or index entries (can happen if ABBREV had duplicates)
        if sim_df.columns.duplicated().any():
            print("Warning: duplicate column names detected in similarity CSV; collapsing duplicate columns by mean")
            sim_df = sim_df.groupby(sim_df.columns, axis=1).mean()
        if sim_df.index.duplicated().any():
            print("Warning: duplicate index labels detected in similarity CSV; collapsing duplicate rows by mean")
            sim_df = sim_df.groupby(sim_df.index).mean()

        # ensure we have a square matrix with matching rows/cols; intersect if necessary
        common = sim_df.index.intersection(sim_df.columns)
        if len(common) == 0:
            raise RuntimeError("Similarity CSV has no matching row/column labels (ABBREV).")
        if not common.equals(sim_df.index) or not common.equals(sim_df.columns):
            sim_df = sim_df.loc[common, common]

        def top_k_for(code, k=10):
            if code not in sim_df.index:
                print(f"Warning: code '{code}' not found in similarity data")
                return None
            row = sim_df.loc[code].drop(labels=[code], errors="ignore")
            top = row.sort_values(ascending=False).head(k)
            out = pd.DataFrame({"ABBREV": top.index, "similarity": top.values})
            return out

        targets = ["USA", "SAU", "IND"]
        for code in targets:
            out = top_k_for(code, k=10)
            if out is None:
                continue
            print(f"\nTop 10 similar countries to {code}:")
            print(out.to_string(index=False))
            # save per-country top10
            out_path = os.path.join(out_dir, f"top10_{code}.csv")
            out.to_csv(out_path, index=False)
            print(f"Saved top-10 for {code} to {out_path}")
    else:
        print("Could not find similarity_2008.csv to extract top-10 lists. Run compute step first.")


if __name__ == "__main__":
    main()
