# =========================================================
# 📦 IMPORTS
# =========================================================
import streamlit as st
import pandas as pd

from modules import (
    design,
    maxdiff,
    conjoint,
    hb_model,
    optimizer,
    utils
)

# =========================================================
# ⚙️ PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Conjoint & MaxDiff Platform",
    layout="wide"
)

# =========================================================
# 🧠 SESSION STATE INIT
# =========================================================
if "step" not in st.session_state:
    st.session_state.step = 0

if "responses" not in st.session_state:
    st.session_state.responses = []

if "design" not in st.session_state:
    st.session_state.design = None

# =========================================================
# 🎛️ SIDEBAR CONFIGURATION
# =========================================================
st.sidebar.title("⚙️ Configuration")

study_type = st.sidebar.selectbox(
    "Study Type",
    ["MaxDiff", "Conjoint"]
)

input_method = st.sidebar.radio(
    "Input Method",
    ["Manual", "Excel"]
)

model_choice = st.sidebar.multiselect(
    "Model Selection",
    ["Count", "MNL", "HB"],
    default=["MNL"]
)

# =========================================================
# 🧾 INPUT SECTION
# =========================================================
st.title("📊 Advanced Conjoint & MaxDiff Platform")

items = utils.get_inputs(input_method)

# =========================================================
# 🏗️ DESIGN GENERATION
# =========================================================
if st.button("🚀 Generate Design"):

    if study_type == "MaxDiff":
        design_data = design.generate_maxdiff_design(items)

    else:
        # Convert text input into attribute dictionary
        attr_dict = utils.parse_attributes("\n".join(items))
        design_data = conjoint.generate_conjoint_design(attr_dict)

    # Save to session
    st.session_state.design = design_data
    st.session_state.step = 0
    st.session_state.responses = []

# =========================================================
# 🧪 SURVEY ENGINE (ONE SCREEN AT A TIME)
# =========================================================
if st.session_state.design:

    design_data = st.session_state.design
    step = st.session_state.step

    # ----------------------------
    # 🟢 SURVEY IN PROGRESS
    # ----------------------------
    if step < len(design_data):

        st.progress(step / len(design_data))

        st.subheader(f"Question {step + 1}")

        q = design_data[step]

        # ----------------------------
        # MAXDIFF UI
        # ----------------------------
        if study_type == "MaxDiff":

            best = st.radio("Select BEST", q, key=f"best_{step}")
            worst = st.radio("Select WORST", q, key=f"worst_{step}")

            if st.button("Next"):
                st.session_state.responses.append((best, worst))
                st.session_state.step += 1
                st.rerun()

        # ----------------------------
        # CONJOINT UI (BASIC)
        # ----------------------------
        else:
            st.write(q)

            choice = st.radio(
                "Do you choose this option?",
                ["Yes", "No"],
                key=f"choice_{step}"
            )

            if st.button("Next"):
                st.session_state.responses.append(1 if choice == "Yes" else 0)
                st.session_state.step += 1
                st.rerun()

    # =========================================================
    # ✅ SURVEY COMPLETED
    # =========================================================
    else:
        st.success("✅ Survey Completed")

        # =====================================================
        # 📊 MAXDIFF ANALYSIS
        # =====================================================
        if study_type == "MaxDiff":

            df = pd.DataFrame(
                st.session_state.responses,
                columns=["Best", "Worst"]
            )

            if "Count" in model_choice:
                st.subheader("📊 Count Analysis")
                st.dataframe(maxdiff.count_analysis(df, items))

            if "MNL" in model_choice:
                st.subheader("📈 MNL Model")
                st.dataframe(maxdiff.mnl_analysis(df, items))

            if "HB" in model_choice:
                st.subheader("🧠 Hierarchical Bayes")
                st.dataframe(hb_model.run_hb(df, items))

        # =====================================================
        # 📊 CONJOINT ANALYSIS + V3 SIMULATOR
        # =====================================================
        else:

            df_design = pd.DataFrame(design_data)
            choices = st.session_state.responses

            # ----------------------------
            # 📈 MNL MODEL
            # ----------------------------
            st.subheader("📈 Conjoint MNL Utilities")
            util = conjoint.conjoint_mnl(df_design, choices)
            st.dataframe(util)

            # ----------------------------
            # 📊 ATTRIBUTE IMPORTANCE
            # ----------------------------
            st.subheader("📊 Attribute Importance")
            imp = conjoint.attribute_importance(util)
            st.dataframe(imp)

            # =================================================
            # 🚀 V3: SAWTOOTH-STYLE MARKET SIMULATOR
            # =================================================
            st.subheader("🚀 Market Simulator (Sawtooth-style)")

            # Extract attribute structure
            attr_dict = conjoint.get_attr_dict_from_design(df_design)

            # User control
            n_scenarios = st.slider(
                "Number of Scenarios",
                min_value=5,
                max_value=50,
                value=20
            )

            # Run simulation
            scenarios, contrib = optimizer.run_simulation(
                attr_dict,
                util,
                n_scenarios
            )

            # ----------------------------
            # 📦 OUTPUT: SCENARIOS
            # ----------------------------
            st.write("### 🧾 Product Scenarios")
            st.dataframe(scenarios)

            # ----------------------------
            # 📊 OUTPUT: CONTRIBUTION
            # ----------------------------
            st.write("### 📊 Attribute Contribution")
            st.dataframe(contrib)

            # ----------------------------
            # 💾 DOWNLOADS
            # ----------------------------
            st.download_button(
                "⬇️ Download Scenarios",
                scenarios.to_csv(index=False),
                file_name="scenarios.csv"
            )

            st.download_button(
                "⬇️ Download Contributions",
                contrib.to_csv(index=False),
                file_name="contribution.csv"
            )

# =========================================================
# 📌 FOOTER
# =========================================================
st.markdown("---")
st.caption("V3: MaxDiff + Conjoint + Sawtooth-style Simulator")