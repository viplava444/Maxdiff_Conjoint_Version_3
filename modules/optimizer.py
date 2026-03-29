import pandas as pd
import numpy as np
import itertools

# =========================================================
# 🏗️ SCENARIO GENERATION
# =========================================================
def generate_scenarios(attr_dict, n=20):
    keys = list(attr_dict.keys())
    values = list(attr_dict.values())

    combos = list(itertools.product(*values))
    df = pd.DataFrame(combos, columns=keys)

    if len(df) > n:
        df = df.sample(n, random_state=42)

    return df.reset_index(drop=True)

# =========================================================
# 🧠 UTILITY CALCULATION
# =========================================================
def compute_utility(df, util_df):
    X = pd.get_dummies(df, drop_first=True)
    util_map = dict(zip(util_df["Feature"], util_df["Utility"]))

    scores = []
    for _, row in X.iterrows():
        s = sum(row[col] * util_map.get(col, 0) for col in X.columns)
        scores.append(s)

    df["Utility"] = scores
    return df

# =========================================================
# 📊 LOGIT SHARE
# =========================================================
def compute_share(df):
    exp_u = np.exp(df["Utility"])
    df["Share"] = exp_u / exp_u.sum()
    return df

# =========================================================
# 💰 PRICE + REVENUE
# =========================================================
def add_revenue(df, price_col="Price"):
    if price_col in df.columns:
        df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
        df["Revenue"] = df["Share"] * df["Price"]
    return df

# =========================================================
# 🆚 COMPETITOR SIMULATION
# =========================================================
def simulate_competition(df, util_df):
    df = compute_utility(df, util_df)
    df = compute_share(df)
    df = add_revenue(df)
    return df.sort_values(by="Share", ascending=False)

# =========================================================
# 📉 PRICE ELASTICITY
# =========================================================
def price_sensitivity(base_product, util_df, price_range):

    results = []

    for p in price_range:
        temp = base_product.copy()
        temp["Price"] = p

        temp = compute_utility(temp, util_df)
        temp = compute_share(temp)
        temp = add_revenue(temp)

        results.append((p, temp["Share"].values[0], temp["Revenue"].values[0]))

    return pd.DataFrame(results, columns=["Price", "Share", "Revenue"])

# =========================================================
# 🧠 HB SIMULATION (SEGMENTS)
# =========================================================
def simulate_hb_segments(util_df, n_segments=5):

    segments = []

    base_util = util_df["Utility"].values

    for i in range(n_segments):
        noise = np.random.normal(0, 0.3, size=len(base_util))
        seg_util = base_util + noise

        segments.append(seg_util)

    return np.array(segments)