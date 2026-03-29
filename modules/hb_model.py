import pymc as pm
import numpy as np
import pandas as pd

def run_hb(df, items):
    idx = {i: k for k, i in enumerate(items)}

    X = []
    for _, r in df.iterrows():
        x = np.zeros(len(items))
        x[idx[r["Best"]]] = 1
        x[idx[r["Worst"]]] = -1
        X.append(x)

    X = np.array(X)

    with pm.Model():
        beta = pm.Normal("beta", 0, 1, shape=len(items))
        logits = pm.math.dot(X, beta)
        pm.Bernoulli("y", logit_p=logits, observed=np.ones(len(X)))
        trace = pm.sample(500, tune=500, cores=1, progressbar=False)

    mean = trace.posterior["beta"].mean(("chain","draw")).values

    return pd.DataFrame({"Item": items, "HB Utility": mean})