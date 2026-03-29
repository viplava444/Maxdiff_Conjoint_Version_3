import pandas as pd
import numpy as np
from scipy.optimize import minimize

def count_analysis(df, items):
    score = {i: 0 for i in items}

    for _, r in df.iterrows():
        score[r["Best"]] += 1
        score[r["Worst"]] -= 1

    return pd.DataFrame(score.items(), columns=["Item", "Score"])

def mnl_analysis(df, items):
    idx = {i: k for k, i in enumerate(items)}

    X = []
    for _, r in df.iterrows():
        x = np.zeros(len(items))
        x[idx[r["Best"]]] = 1
        x[idx[r["Worst"]]] = -1
        X.append(x)

    X = np.array(X)

    def loss(b):
        return -np.sum(np.log(1/(1+np.exp(-X @ b))))

    res = minimize(loss, np.zeros(len(items)))

    return pd.DataFrame({"Item": items, "Utility": res.x})