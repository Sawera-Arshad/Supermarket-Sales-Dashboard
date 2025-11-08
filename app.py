# app.py - Streamlit version converted from your Colab code
# Original Colab code reference included in project (see file metadata).
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os

st.set_page_config(page_title="SuperMarket Sales Dashboard", layout="wide")
sns.set(style="whitegrid", palette="Set2")

st.title("SuperMarket Sales Dashboard (Streamlit)")
st.markdown("Converted from your Colab EDA script. If your CSV is on Google Drive, download it locally first or upload it below.")

# ---- Sidebar: file input ----
st.sidebar.header("Data input")
uploaded_file = st.sidebar.file_uploader("Upload CSV file (SuperMarket Analysis.csv)", type=["csv"])
use_local_path = st.sidebar.checkbox("Use local path instead of upload", value=False)
local_path = st.sidebar.text_input("Local CSV path (if checked)", value="data/SuperMarket Analysis.csv")

# ---- Load Data ----
@st.cache_data
def load_data_from_path(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

@st.cache_data
def load_data_from_buffer(buffer) -> pd.DataFrame:
    df = pd.read_csv(buffer)
    return df

df = None
if uploaded_file is not None:
    try:
        df = load_data_from_buffer(uploaded_file)
        st.sidebar.success("CSV loaded from upload")
    except Exception as e:
        st.sidebar.error(f"Error reading uploaded CSV: {e}")
elif use_local_path:
    p = Path(local_path)
    if p.exists():
        try:
            df = load_data_from_path(str(p))
            st.sidebar.success(f"CSV loaded from {p}")
        except Exception as e:
            st.sidebar.error(f"Error reading local CSV: {e}")
    else:
        st.sidebar.warning(f"Local path not found: {p}")
else:
    st.info("Upload CSV from sidebar or check 'Use local path' and provide path.")
    st.stop()

# ---- Basic info ----
st.subheader("Dataset snapshot")
st.write("Shape:", df.shape)
st.write("Columns:", df.columns.tolist())

# Attempt to parse Date column if present
if 'Date' in df.columns:
    try:
        df['Date'] = pd.to_datetime(df['Date'])
    except Exception:
        # try common formats
        try:
            df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
        except Exception:
            pass

# Show raw data (toggle)
if st.checkbox("Show raw data", value=False):
    st.dataframe(df.head(200))

# Missing values and dtypes
st.subheader("Data types & missing values")
col1, col2 = st.columns([1,2])
with col1:
    st.write(df.dtypes)
with col2:
    missing = df.isnull().sum()
    st.bar_chart(missing[missing > 0])

# ---- Quick EDA visuals ----
st.subheader("Exploratory plots")

# Controls for plots
plot_choice = st.selectbox("Choose plot to display", [
    "Total Sales by Gender",
    "Total Sales by Product line",
    "Sales by Branch",
    "Transactions by Payment Method",
    "Daily Sales Trend",
    "Combined dashboard (2x2)"
])

# Helper: ensure 'Sales' numeric
if 'Sales' in df.columns:
    df['Sales'] = pd.to_numeric(df['Sales'], errors='coerce').fillna(0)

def plot_bar_sum(x_col, y_col='Sales', top_n=None):
    fig, ax = plt.subplots(figsize=(8,4))
    agg = df.groupby(x_col)[y_col].sum().sort_values(ascending=False)
    if top_n:
        agg = agg.head(top_n)
    sns.barplot(x=agg.index, y=agg.values, ax=ax)
    ax.set_title(f"{y_col} by {x_col}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

if plot_choice == "Total Sales by Gender":
    if 'Gender' in df.columns:
        fig = plot_bar_sum('Gender')
        st.pyplot(fig)
    else:
        st.warning("No 'Gender' column found in data.")

elif plot_choice == "Total Sales by Product line":
    if 'Product line' in df.columns:
        fig = plot_bar_sum('Product line', top_n=20)
        st.pyplot(fig)
    else:
        st.warning("No 'Product line' column found in data.")

elif plot_choice == "Sales by Branch":
    if 'Branch' in df.columns:
        fig = plot_bar_sum('Branch')
        st.pyplot(fig)
    else:
        st.warning("No 'Branch' column found in data.")

elif plot_choice == "Transactions by Payment Method":
    if 'Payment' in df.columns:
        fig, ax = plt.subplots(figsize=(6,4))
        sns.countplot(x='Payment', data=df, ax=ax)
        ax.set_title("Number of Transactions by Payment Method")
        plt.xticks(rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.warning("No 'Payment' column found in data.")

elif plot_choice == "Daily Sales Trend":
    if 'Date' in df.columns and 'Sales' in df.columns:
        daily_sales = df.groupby('Date')['Sales'].sum().reset_index().sort_values('Date')
        fig, ax = plt.subplots(figsize=(10,4))
        ax.plot(daily_sales['Date'], daily_sales['Sales'], marker='o')
        ax.set_title("Daily Sales Trend")
        ax.set_xlabel("Date")
        ax.set_ylabel("Total Sales")
        ax.grid(True)
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.warning("Ensure 'Date' and 'Sales' columns exist and 'Date' is parseable.")

elif plot_choice == "Combined dashboard (2x2)":
    # 2x2 layout
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # 1. Sales by Gender
    if 'Gender' in df.columns:
        sns.barplot(x='Gender', y='Sales', data=df, estimator=sum, ax=axes[0,0])
        axes[0,0].set_title('Total Sales by Gender')
    else:
        axes[0,0].text(0.5, 0.5, "No Gender column", ha='center')
    # 2. Sales by Product line
    if 'Product line' in df.columns:
        sns.barplot(x='Product line', y='Sales', data=df, estimator=sum, ax=axes[0,1])
        axes[0,1].set_title('Total Sales by Product Line')
        axes[0,1].tick_params(axis='x', rotation=45)
    else:
        axes[0,1].text(0.5, 0.5, "No Product line", ha='center')
    # 3. Branch Performance
    if 'Branch' in df.columns:
        sns.barplot(x='Branch', y='Sales', data=df, estimator=sum, ax=axes[1,0])
        axes[1,0].set_title('Sales by Branch')
    else:
        axes[1,0].text(0.5, 0.5, "No Branch column", ha='center')
    # 4. Payment Method Popularity
    if 'Payment' in df.columns:
        sns.countplot(x='Payment', data=df, ax=axes[1,1])
        axes[1,1].set_title('Transactions by Payment Method')
    else:
        axes[1,1].text(0.5, 0.5, "No Payment column", ha='center')
    plt.tight_layout()
    st.pyplot(fig)

# ---- Save figure (optional) ----
st.subheader("Save dashboard figure (optional)")
if st.button("Save combined dashboard to outputs/figures"):
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "sales_dashboard.png"
    # reuse combined dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    try:
        if 'Gender' in df.columns:
            sns.barplot(x='Gender', y='Sales', data=df, estimator=sum, ax=axes[0,0])
            axes[0,0].set_title('Total Sales by Gender')
        if 'Product line' in df.columns:
            sns.barplot(x='Product line', y='Sales', data=df, estimator=sum, ax=axes[0,1])
            axes[0,1].set_title('Total Sales by Product Line')
            axes[0,1].tick_params(axis='x', rotation=45)
        if 'Branch' in df.columns:
            sns.barplot(x='Branch', y='Sales', data=df, estimator=sum, ax=axes[1,0])
            axes[1,0].set_title('Sales by Branch')
        if 'Payment' in df.columns:
            sns.countplot(x='Payment', data=df, ax=axes[1,1])
            axes[1,1].set_title('Transactions by Payment Method')
        plt.tight_layout()
        fig.savefig(save_path, dpi=150)
        st.success(f"Saved dashboard to {save_path}")
    except Exception as e:
        st.error(f"Error saving figure: {e}")

# ---- Footer: download processed csv ----
st.subheader("Download processed CSV")
csv = df.to_csv(index=False).encode('utf-8')
st.download_button("Download CSV", data=csv, file_name="processed_supermarket.csv", mime='text/csv')

st.markdown("---")
st.caption("This Streamlit app was generated from your Colab EDA script. Original Colab snippet used for reference is included in project files.")
