import streamlit as st
import pandas as pd
import numpy as np
import scipy.stats as stats
import plotly.express as px
from groq import Groq
import os
from dotenv import load_dotenv
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# 1. SETUP & CONFIG
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="ANOVA Pro: Variable Manager", layout="wide")

st.title("📊 Two-Way ANOVA Suite (without repetitions)")

if GROQ_API_KEY:
    client = Groq(api_key=GROQ_API_KEY)
else:
    st.sidebar.warning("⚠️ Groq API Key missing in .env")

# 2. SIDEBAR
st.sidebar.header("📂 Data Input Settings")
input_method = st.sidebar.radio("Select Input Method", ("Manual Entry / Sample", "Upload CSV"))

st.sidebar.header("📊 Hypothesis Settings")
tail_type = st.sidebar.selectbox("Test Tail Type", ["Right-Tail (Standard)", "Two-Tailed", "Left-Tail"])
alpha = st.sidebar.slider("Significance Level (α)", 0.01, 0.10, 0.05)
user_context = st.sidebar.text_area("Analysis Context", "Enter what this data represents (e.g., Sales by Region)")

# 3. DATA LOADING
if input_method == "Manual Entry / Sample":
    num_cols = st.sidebar.number_input("Number of Columns", 3, 12, 4)
    num_rows = st.sidebar.number_input("Number of Rows", 2, 10, 5)
    np.random.seed(42)
    initial_data = np.random.normal(50, 10, size=(num_rows, num_cols)).round(2)
    df = pd.DataFrame(
        initial_data, 
        columns=[f"Col_{i+1}" for i in range(num_cols)],
        index=[f"Row_{i+1}" for i in range(num_rows)]
    )
else:
    uploaded_file = st.sidebar.file_uploader("Upload your CSV", type="csv")
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, index_col=0)
    else:
        st.info("Please upload a CSV to begin.")
        st.stop()

# 4. DYNAMIC HEADER RENAMING
st.sidebar.header("✏️ Rename Column Headers")
new_col_names = []
for i, old_name in enumerate(df.columns):
    name = st.sidebar.text_input(f"Rename '{old_name}' to:", value=old_name, key=f"header_{i}")
    new_col_names.append(name)
df.columns = new_col_names

# 5. DATA EDITOR
st.markdown("### 1. Data Input")
st.caption("Edit the numbers below. To change headers, use the text boxes in the sidebar.")
df = st.data_editor(df, use_container_width=True)

# 6. STATISTICAL CALCULATIONS
if not df.empty:
    data_values = df.values
    r, c = data_values.shape
    grand_mean = np.mean(data_values)
    ss_total = np.sum((data_values - grand_mean)**2)
    ss_treat = r * np.sum((np.mean(data_values, axis=0) - grand_mean)**2)
    df_treat = c - 1
    ms_treat = ss_treat / df_treat
    ss_block = c * np.sum((np.mean(data_values, axis=1) - grand_mean)**2)
    df_block = r - 1
    ms_block = ss_block / df_block
    ss_error = ss_total - ss_treat - ss_block
    df_error = df_treat * df_block
    ms_error = ss_error / df_error

    f_treat = ms_treat / ms_error
    f_block = ms_block / ms_error

    def calculate_p(f_val, dfn, dfd, tail):
        if tail == "Right-Tail (Standard)":
            return 1 - stats.f.cdf(f_val, dfn, dfd)
        elif tail == "Left-Tail":
            return stats.f.cdf(f_val, dfn, dfd)
        else: # Two-Tailed
            return min(1.0, (1 - stats.f.cdf(f_val, dfn, dfd)) * 2)

    p_treat = calculate_p(f_treat, df_treat, df_error, tail_type)
    p_block = calculate_p(f_block, df_block, df_error, tail_type)
    f_crit = stats.f.ppf(1 - alpha, df_treat, df_error)
    eta_sq = ss_treat / ss_total

    # 7. DASHBOARD & TABLE
    st.markdown("---")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("F-Stat (Treat)", f"{f_treat:.3f}")
    k2.metric("P-Value", f"{p_treat:.4f}", delta="Significant" if p_treat < alpha else "Not Sig")
    k3.metric("F-Critical", f"{f_crit:.3f}")
    k4.metric("Effect Size (η²)", f"{eta_sq:.3f}")

    anova_df = pd.DataFrame({
        "Source": ["Treatments (Cols)", "Blocks (Rows)", "Error", "Total"],
        "SS": [ss_treat, ss_block, ss_error, ss_total],
        "df": [df_treat, df_block, df_error, df_treat + df_block + df_error],
        "MS": [ms_treat, ms_block, ms_error, np.nan],
        "F": [f_treat, f_block, np.nan, np.nan],
        "P-value": [p_treat, p_block, np.nan, np.nan]
    })
    st.table(anova_df.set_index("Source"))

    # 8. VISUALIZATIONS
    st.markdown("### 2. Interaction & Marginal Means Plots")
    vis_col1, vis_col2 = st.columns(2)
    melt_df = df.reset_index().melt(id_vars=df.index.name if df.index.name else 'index')
    melt_df.columns = ['Block', 'Treatment', 'Value']

    with vis_col1:
        fig1 = px.line(melt_df, x="Treatment", y="Value", color="Block", markers=True, 
                      template="plotly_white", title="Response by Treatment")
        st.plotly_chart(fig1, use_container_width=True)

    with vis_col2:
        fig2 = px.line(melt_df, x="Block", y="Value", color="Treatment", markers=True, 
                      template="plotly_white", title="Response by Block")
        st.plotly_chart(fig2, use_container_width=True)

    # 9. POST HOC PREP & UI (Matching Image)
    tukey_summary = "None - Treatment effect not significant."
    
    if p_treat < alpha:
        # Calculate Tukey HSD
        melted_tukey = df.melt(var_name='Treatment', value_name='Value')
        tukey = pairwise_tukeyhsd(endog=melted_tukey['Value'], groups=melted_tukey['Treatment'], alpha=alpha)
        
        # Convert to DataFrame
        tukey_df = pd.DataFrame(data=tukey.summary().data[1:], columns=tukey.summary().data[0])
        significant_pairs = tukey_df[tukey_df['reject'] == True]
        
        # Identify top performer
        group_means = df.mean()
        top_group = group_means.idxmax()
        top_mean = group_means.max()

        # Prep summary for LLM
        tukey_summary = significant_pairs[['group1', 'group2', 'meandiff']].to_string()

        # UI LAYOUT (Matching Image 1)
        st.markdown("---")
        st.markdown("### 🔍 3. Post Hoc Analysis (Tukey HSD)")
        st.write("Since the Treatment effect is significant, we perform Tukey's HSD to identify specific differences.")

        k_col1, k_col2 = st.columns(2)
        k_col1.metric("Significant Pairs Found", len(significant_pairs))
        k_col2.metric("Top Performing Group", top_group, f"↑ Mean: {top_mean:.2f}")

        # Highlighting function (Matching Image 1)
        def highlight_reject(val):
            color = 'background-color: lightgreen' if val == True else ''
            return color

        # Display highlighted dataframe
        st.dataframe(
            tukey_df.style.applymap(highlight_reject, subset=['reject']), 
            use_container_width=True
        )

    else:
        st.markdown("---")
        st.info("💡 Post Hoc test is not required because the Treatment effect is not statistically significant.")

    # 10. CONSOLIDATED LLM INFERENCE
    st.markdown("---")
    if st.button("Generate Full Strategic Report"):
        if GROQ_API_KEY:
            with st.spinner("Generating Consolidated Executive Summary..."):
                sig_status = "REJECT the Null Hypothesis" if p_treat < alpha else "FAIL TO REJECT the Null Hypothesis"
                
                full_prompt = f"""
                You are a Senior Data Scientist. Perform a complete statistical and strategic analysis based on these Two-Way ANOVA and Tukey HSD results.

                CONTEXT: {user_context}
                TREATMENTS: {list(df.columns)}
                BLOCKS: {list(df.index)}

                ANOVA RESULTS:
                - F-Statistic: {f_treat:.4f} (Critical: {f_crit:.4f})
                - P-Value: {p_treat:.4f} (Alpha: {alpha})
                - Effect Size (Eta Squared): {eta_sq:.4f}
                - Conclusion: {sig_status}

                POST-HOC RESULTS (Significant Pairings Only):
                {tukey_summary}

                REQUIRED STRUCTURE:
                1. Executive Summary: Clearly state the formal statistical conclusion ("Based on p={p_treat:.4f} and alpha={alpha}, we {sig_status}."). Interpret what this implies for {user_context} without jargon.
                2. Effect Magnitude: Discuss the Effect Size (Eta Squared). Is it a small, medium, or large practical effect?
                3. Actionable Pairings: If the test is significant, list which specific {list(df.columns)} are distinct from one another. Highlight which one is the mathematical top performer based on means. If not significant, explain why no further comparison is valid.
                4. Strategic Recommendation: Specific, actionable "Next Steps" for a business stakeholder using the custom variable names.
                """

                try:
                    res = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[{"role": "user", "content": full_prompt}],
                        temperature=0.2
                    )
                    st.success("Analysis Complete")
                    st.info(res.choices[0].message.content)
                except Exception as e:
                    st.error(f"Error connecting to Groq: {e}")
        else:
            st.error("Groq API Key is missing.")