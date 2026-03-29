import streamlit as st
import pandas as pd

def get_inputs(method):
    if method == "Manual":
        txt = st.text_area("Enter items or attributes")
        return [i.strip() for i in txt.split("\n") if i.strip()]
    else:
        f = st.file_uploader("Upload Excel")
        if f:
            df = pd.read_excel(f)
            return df.iloc[:,0].tolist()
        return []

def parse_attributes(text):
    d = {}
    for line in text.split("\n"):
        if ":" in line:
            k,v = line.split(":")
            d[k.strip()] = [i.strip() for i in v.split("|")]
    return d

def export_all():
    st.download_button("Download Responses", "done", "responses.csv")