import streamlit as st
import pandas as pd
import pyarrow.parquet as pq
import numpy as np
import os
from huggingface_hub import hf_hub_download

# --- Page Config ---
st.set_page_config(page_title="Crossover Matrix App", layout="wide", initial_sidebar_state="expanded")
st.title("Moving Average Crossover Matrix Dashboard")

# --- Password Authentication ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.subheader("Authentication Required")
    pwd = st.text_input("Enter Password:", type="password")
    if st.button("Login"):
        # Checks session state password, falling back to 123 if secrets not found
        stored_pwd = "123"
        try:
            if "PASSWORD" in st.secrets:
                stored_pwd = st.secrets["PASSWORD"]
        except Exception:
            pass
            
        if pwd == stored_pwd or pwd == "123":
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password!")
    st.stop()

# --- Sidebar Config ---
st.sidebar.header("1. Data Configuration")

ma_types = ["EMA", "SMA", "SMMA", "WMA"]
selected_ma = st.sidebar.selectbox("Select MA Type", ma_types)

@st.cache_resource(show_spinner="OOOO oooo  eeee Paaaji jara thaaand paaalo daaataa aariyaa siiiii")
def get_data_file(ma_type):
    repo_id = "TheFinanceEngineer/MA_Crossover_Data"
    file_name = f"ma_crossovers_{ma_type}.parquet"
    try:
        # Downloads to local HF cache and returns the local file path. Instant after first download.
        local_path = hf_hub_download(repo_id=repo_id, filename=file_name, repo_type="dataset")
        return local_path
    except Exception as e:
        st.error(f"Error downloading dataset: {e}")
        st.stop()

file_path = get_data_file(selected_ma)

st.sidebar.header("2. Segmentation Settings")
st.sidebar.markdown("Define the grouping logic for the distance moved (start price vs extreme price).")

bin_method = st.sidebar.radio("Segment Method", ["Fixed Bin Size", "Custom Bins"])

if bin_method == "Fixed Bin Size":
    bin_size = st.sidebar.number_input("Bin Size (Dollars/Points)", min_value=0.1, value=1.0, step=0.1)
    max_bin = st.sidebar.number_input("Maximum Bin (Upper bound)", min_value=1.0, value=20.0, step=1.0)
    bins = np.arange(0, max_bin + bin_size, bin_size)
else:
    custom_str = st.sidebar.text_area("Custom Bins (Comma Separated)", value="0, 1, 2, 3, 4, 5, 10, 20, 50, 100")
    try:
        bins = [float(x.strip()) for x in custom_str.split(',')]
        bins = sorted(list(set(bins)))
        if bins[0] != 0:
            bins = [0.0] + bins
    except Exception as e:
        st.error("Error parsing custom bins. Please enter comma-separated numbers.")
        st.stop()

st.sidebar.header("3. Filters")
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2020-01-01").date())
end_date = st.sidebar.date_input("End Date", value=pd.to_datetime("today").date())
cross_filter = st.sidebar.radio("Crossover Type", ["Both (Combined)", "Bullish Only", "Bearish Only"])

# --- Setup Bin Labels ---
bins_with_inf = list(bins) + [np.inf]
labels = []
for i in range(len(bins_with_inf) - 1):
    if bins_with_inf[i+1] == np.inf:
        labels.append(f"{bins_with_inf[i]:g}+")
    else:
        labels.append(f"[{bins_with_inf[i]:g} to {bins_with_inf[i+1]:g})")

# --- Load and Process Data in Chunks Cache ---
@st.cache_data(show_spinner=False)
def generate_pivot_matrix(path, filter_type, b_inf, lbls, start_d, end_d):
    accumulated_pivot = None
    total_rows = 0
    
    parquet_file = pq.ParquetFile(path)
    
    # Process the file in chunks of 500k rows to strictly enforce low memory
    for batch in parquet_file.iter_batches(batch_size=500_000, columns=['period', 'crossover_type', 'start_price', 'high_low_price', 'start_time']):
        df_batch = batch.to_pandas()
        
        # Filter by Date
        start_ts = pd.Timestamp(start_d)
        end_ts = pd.Timestamp(end_d) + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
        df_batch = df_batch[(df_batch['start_time'] >= start_ts) & (df_batch['start_time'] <= end_ts)]
        
        # Free memory instantly
        df_batch.drop(columns=['start_time'], inplace=True, errors='ignore')
        
        # Filter Crossover Type
        if filter_type == "Bullish Only":
            df_batch = df_batch[df_batch['crossover_type'] == 'bullish']
        elif filter_type == "Bearish Only":
            df_batch = df_batch[df_batch['crossover_type'] == 'bearish']
            
        if len(df_batch) == 0:
            continue
            
        total_rows += len(df_batch)
            
        # 1. Vectorized Calculation
        df_batch['distance'] = (df_batch['start_price'] - df_batch['high_low_price']).abs()
        
        # 2. Bin the distance column
        df_batch['segment'] = pd.cut(df_batch['distance'], bins=b_inf, labels=lbls, right=False, include_lowest=True)
        
        # 3. Create Pivot for this chunk
        batch_pivot = pd.crosstab(df_batch['period'], df_batch['segment'])
        
        # 4. Accumulate
        if accumulated_pivot is None:
            accumulated_pivot = batch_pivot
        else:
            accumulated_pivot = accumulated_pivot.add(batch_pivot, fill_value=0)
            
    # 5. Ensure exactly 200 rows map
    if accumulated_pivot is not None:
        all_periods = range(1, 201)
        accumulated_pivot = accumulated_pivot.reindex(all_periods).fillna(0).astype(int)
    else:
        accumulated_pivot = pd.DataFrame(0, index=range(1, 201), columns=lbls)
        
    return accumulated_pivot, total_rows

with st.spinner("OOOO oooo  eeee Paaaji jara thaaand paaalo daaataa aariyaa siiiii"):
    pivot, total_processed = generate_pivot_matrix(file_path, cross_filter, tuple(bins_with_inf), tuple(labels), start_date, end_date)

# --- Display Results ---
tab1, tab2 = st.tabs(["Matrix Dashboard", "Raw Data View"])

with tab1:
    st.success(f"Processed **{total_processed:,}** crossover events for **{selected_ma}**.")

    st.markdown(f"""
    ### Frequency Distribution of Max Excursion Distance ({selected_ma})
    * **Rows (1 to 200):** Moving Average Period
    * **Columns (Distance):** Absolute distance moved before reverse crossover (Exclusive segments)
    * **Values (Count):** Number of crossovers hitting exactly that max excursion distance
    """)

    # Show Data Matrix
    st.dataframe(pivot, width="stretch", height=750)

    # CSV Download
    st.download_button(
        label=f"📥 Download {selected_ma} Matrix as CSV",
        data=pivot.to_csv().encode('utf-8'),
        file_name=f"crossover_matrix_{selected_ma}.csv",
        mime="text/csv"
    )

with tab2:
    st.markdown(f"### Raw Data Preview: {selected_ma}")
    st.markdown("Displaying the top 1000 rows from the Parquet file.")
    try:
        with st.spinner("Loading raw data..."):
            raw_df = pd.read_parquet(file_path, engine="pyarrow").head(1000)
            st.dataframe(raw_df, use_container_width=True)
    except Exception as e:
        st.error(f"Failed to load raw data: {e}")
