import pandas as pd
import numpy as np
import itertools
from sklearn.linear_model import LogisticRegression

def generate_conjoint_design(attr_dict, sample_size=30):
    keys = list(attr_dict.keys())
    levels = list(attr_dict.values())

    combos = list(itertools.product(*levels))
    df = pd.DataFrame(combos, columns=keys)

    if len(df) > sample_size:
        df = df.sample(sample_size)

    return df

def encode_design(df):
    return pd.get_dummies(df, drop_first=True)

def conjoint_mnl(df_design, choices):
    X = encode_design(df_design)
    model = LogisticRegression()
    model.fit(X, choices)

    return pd.DataFrame({
        "Feature": X.columns,
        "Utility": model.coef_[0]
    })

def attribute_importance(df):
    df["Attr"] = df["Feature"].apply(lambda x: x.split("_")[0])
    out = []

    for a in df["Attr"].unique():
        sub = df[df["Attr"] == a]
        rng = sub["Utility"].max() - sub["Utility"].min()
        out.append((a, rng))

    res = pd.DataFrame(out, columns=["Attr", "Range"])
    res["Importance"] = res["Range"] / res["Range"].sum()
    return res

def simulate_choices(df_design, util_df):
    X = encode_design(df_design)
    util_map = dict(zip(util_df["Feature"], util_df["Utility"]))

    scores = []
    for _, r in X.iterrows():
        s = sum(r[c] * util_map.get(c, 0) for c in X.columns)
        scores.append(s)

    scores = np.array(scores)
    share = np.exp(scores) / np.exp(scores).sum()

    df_design["Share"] = share
    return df_design

def get_attr_dict_from_design(df):
    attr_dict = {}
    for col in df.columns:
        attr_dict[col] = df[col].unique().tolist()
    return attr_dict