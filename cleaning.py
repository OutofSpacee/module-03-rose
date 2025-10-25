# loading in the data collected and 
# cleaning the data collected by filtering and combining the dataframes

import pandas as pd
from functools import reduce

international_rel_prefrence = pd.read_csv("data/international-gov-rel-prefrence.csv")
international_head_of_state = pd.read_csv("data/international-heads-of-state-rel.csv")
international_rel_counts = pd.read_csv("data/international-rel-counts.csv")
gov_rel_pref_finance = pd.read_csv("data/gov-rel-pref-finance.csv")
gov_rel_pref_free_exercise = pd.read_csv("data/gov-rel-pref-free-exercise.csv")
gov_rel_pref_reg_burden = pd.read_csv("data/gov-rel-pref-reg-burden.csv")
gov_rel_pref_edu = pd.read_csv("data/gov-rel-pref-rel-edu.csv")
print("Files loaded")

# filtering for data only from 2008 since international-rel-freedom is only from 2008
international_rel_prefrence["YEAR"] = pd.to_numeric(international_rel_prefrence["YEAR"], errors="coerce")
international_rel_prefrence = international_rel_prefrence.loc[international_rel_prefrence["YEAR"] == 2008].copy()
# print(international_rel_prefrence.head(5))
# uncomment to check filtering

international_head_of_state["YEAR"] = pd.to_numeric(international_head_of_state["YEAR"], errors="coerce")
international_head_of_state = international_head_of_state.loc[international_head_of_state["YEAR"] == 2008].copy()
# print(international_head_of_state.head(5))
# uncomment to check filtering

international_rel_counts["YEAR"] = pd.to_numeric(international_rel_counts["YEAR"], errors="coerce")
international_rel_counts = international_rel_counts.loc[international_rel_counts["YEAR"] == 2008].copy()
# print(international_rel_counts.head(5))
# uncomment to check filtering

gov_rel_pref_finance["YEAR"] = pd.to_numeric(gov_rel_pref_finance["YEAR"], errors="coerce")
gov_rel_pref_finance = gov_rel_pref_finance.loc[gov_rel_pref_finance["YEAR"] == 2008].copy()
# print(gov_rel_pref_finance.head(5))
# uncomment to check filtering

gov_rel_pref_free_exercise["YEAR"] = pd.to_numeric(gov_rel_pref_free_exercise["YEAR"], errors="coerce")
gov_rel_pref_free_exercise = gov_rel_pref_free_exercise.loc[gov_rel_pref_free_exercise["YEAR"] == 2008].copy()
# print(gov_rel_pref_free_exercise.head(5))
# uncomment to check filtering

gov_rel_pref_reg_burden["YEAR"] = pd.to_numeric(gov_rel_pref_reg_burden["YEAR"], errors="coerce")
gov_rel_pref_reg_burden = gov_rel_pref_reg_burden.loc[gov_rel_pref_reg_burden["YEAR"] == 2008].copy()
# print(gov_rel_pref_reg_burden.head(5))
# uncomment to check filtering

gov_rel_pref_edu["YEAR"] = pd.to_numeric(gov_rel_pref_edu["YEAR"], errors="coerce")
gov_rel_pref_edu = gov_rel_pref_edu.loc[gov_rel_pref_edu["YEAR"] == 2008].copy()
# print(gov_rel_pref_edu.head(5))
# uncomment to check filtering

print("Filtering complete")

# gov rel preference cols to add: MUSPF, JEWPF, CHRPF (Muslim, Jewish and Christian preference)
# county rel counts cols to add: CHRPP, JEWPP, MUSPP (Populations of Christians, Jews and Muslims)
# gov rel prefrence for financial support cols to add: PRFG3C (Preferred Religion G3 Composite score (Financial Support))
# executive's rel cols to add: XCRNAME (name of the religion that the current executive prescribes to)
# gov rel prefrence for free exercise: PRFG5C (Preferred Religion G5 Composite score (Free Exercise))
# gov rel prefrence for regulatory burdens: PRFG4C (Preferred Religion G4 Composite score (Regulatory Burdens))
# gov rel prefrence for rel education: PRFG2C (Preferred Religion G2 Composite score (Religious Education))

# combining cols

# which columns to keep from each dataframe
pref_cols = ["ABBREV", "MUSPF", "JEWPF", "CHRPF"]
counts_cols = ["ABBREV", "CHRPP", "JEWPP", "MUSPP"]
head_cols = ["ABBREV", "XCRNAME"]


# Helper: safe column selector (warns if a column is missing)
def select_existing_cols(df, wanted_cols, df_name):
	cols = [c for c in wanted_cols if c in df.columns]
	missing = [c for c in wanted_cols if c not in df.columns]
	if missing:
		print(f"Warning: {df_name} missing columns: {missing}")
	return df.loc[:, cols].copy()


# (No per-dataset missing-value dropping: keep all rows even if values are missing)


# Helper: collapse duplicate ABBREV (or ISO3) rows by numeric mean and first for non-numeric
def collapse_by_abbrev(df, key_col="ABBREV"):
	"""Collapse duplicate rows grouped by key_col.

	Numeric columns are averaged, non-numeric columns take the first value.
	If the key column is not present, the dataframe is returned unchanged.
	"""
	if key_col not in df.columns:
		# nothing to collapse if there's no key column
		return df

	if df.duplicated(subset=[key_col]).any():
		numeric_cols = df.select_dtypes(include="number").columns.tolist()
		numeric_cols = [c for c in numeric_cols if c != key_col]
		other_cols = [c for c in df.columns if c not in numeric_cols + [key_col]]

		agg = {c: "mean" for c in numeric_cols}
		agg.update({c: "first" for c in other_cols})
		return df.groupby(key_col, as_index=False).agg(agg)

	return df


# --- select columns from each dataframe (including international_rel_freedom) ---
pref_sel = select_existing_cols(international_rel_prefrence, pref_cols, "international_rel_prefrence")
counts_sel = select_existing_cols(international_rel_counts, counts_cols, "international_rel_counts")
head_sel = select_existing_cols(international_head_of_state, head_cols, "international_head_of_state")

# select columns from the new gov preference datasets
finance_cols = ["ABBREV", "PRFG3C"]
free_ex_cols = ["ABBREV", "PRFG5C"]
regburden_cols = ["ABBREV", "PRFG4C"]
edu_cols = ["ABBREV", "PRFG2C"]

finance_sel = select_existing_cols(gov_rel_pref_finance, finance_cols, "gov_rel_pref_finance")
free_ex_sel = select_existing_cols(gov_rel_pref_free_exercise, free_ex_cols, "gov_rel_pref_free_exercise")
reg_sel = select_existing_cols(gov_rel_pref_reg_burden, regburden_cols, "gov_rel_pref_reg_burden")
edu_sel = select_existing_cols(gov_rel_pref_edu, edu_cols, "gov_rel_pref_edu")

# keep all rows from the selected datasets (do not drop based on missing values)


# collapse duplicate ABBREV rows if present
pref_sel = collapse_by_abbrev(pref_sel, key_col="ABBREV")
counts_sel = collapse_by_abbrev(counts_sel, key_col="ABBREV")
head_sel = collapse_by_abbrev(head_sel, key_col="ABBREV")
finance_sel = collapse_by_abbrev(finance_sel, key_col="ABBREV")
free_ex_sel = collapse_by_abbrev(free_ex_sel, key_col="ABBREV")
reg_sel = collapse_by_abbrev(reg_sel, key_col="ABBREV")
edu_sel = collapse_by_abbrev(edu_sel, key_col="ABBREV")


# Choose join type: use 'outer' so every country from any dataset is represented
join_type = "outer"

# prepare list of dataframes to merge - skip any that do not have ABBREV
dfs_to_merge = []
for name, df in [
	("international_rel_prefrence", pref_sel),
	("international_rel_counts", counts_sel),
	("international_head_of_state", head_sel),
	("gov_rel_pref_finance", finance_sel),
	("gov_rel_pref_free_exercise", free_ex_sel),
	("gov_rel_pref_reg_burden", reg_sel),
	("gov_rel_pref_edu", edu_sel),
]:
	if "ABBREV" not in df.columns:
		print(f"Warning: {name} has no ABBREV column and will be skipped in the merge.")
		continue
	dfs_to_merge.append(df)

if dfs_to_merge:
	combined = reduce(lambda left, right: pd.merge(left, right, on="ABBREV", how=join_type), dfs_to_merge)
	# optional: set YEAR explicitly to 2008 since we filtered where possible
	combined["YEAR"] = 2008

	# do not drop merged rows based on missing values; keep all countries
	# Now drop any rows where MUSPF is missing in the combined result (if MUSPF exists)
	if "MUSPF" in combined.columns:
		before_muspf = combined.shape[0]
		combined = combined.loc[combined["MUSPF"].notna()].copy()
		after_muspf = combined.shape[0]
		print(f"Dropped {before_muspf - after_muspf} rows with missing MUSPF values")
	else:
		print("Warning: MUSPF column not present in combined dataset; no MUSPF filtering applied")

	print("Combined shape:", combined.shape)
	print("Combined columns:", combined.columns.tolist())
	print(combined.head())
	combined.to_csv("combined_rel_data_2008.csv", index=False)
	print("Saved combined_rel_data_2008.csv")
else:
	print("No dataframes available to merge (no ABBREV keys found on selections).")