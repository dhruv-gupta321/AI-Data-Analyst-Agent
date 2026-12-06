import streamlit as st
import pandas as pd
import plotly.express as px
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None
# Page configuration
st.set_page_config(
    page_title="AI Data Analyst Agent",
    page_icon="📊",
    layout="wide"
)

# Project title
st.title("📊 AI Data Analyst Agent")

st.write(
    "Upload your dataset and start exploring your data."
)

# File uploader
uploaded_file = st.file_uploader(
    "Upload your CSV or Excel file",
    type=["csv", "xlsx"]
)

# Process uploaded file
if uploaded_file is not None:

    # Read dataset
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.success("Dataset uploaded successfully!")

    # Dataset information
    st.subheader("Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Rows", df.shape[0])

    with col2:
        st.metric("Total Columns", df.shape[1])

    # Dataset preview
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10))

    # Missing values analysis
    st.subheader("Missing Values Analysis")

    missing_count = df.isnull().sum()
    missing_percentage = (missing_count / len(df)) * 100

    missing_data = pd.DataFrame({
        "Missing Values": missing_count,
        "Percentage (%)": missing_percentage
    })

    st.dataframe(missing_data)

    # Duplicate rows analysis
    st.subheader("Duplicate Rows")

    duplicate_count = df.duplicated().sum()

    st.metric("Total Duplicate Rows", duplicate_count)

    if duplicate_count > 0:
        st.warning(
            f"Dataset contains {duplicate_count} duplicate row(s)."
        )
        st.dataframe(df[df.duplicated()])
    else:
        st.success("No duplicate rows found.")
    # Data Profiling
    st.subheader("Data Profiling")

    # Column data types
    st.write("### Column Data Types")

    data_types = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(data_types, use_container_width=True)

    # Statistical summary
    st.write("### Statistical Summary")

    numeric_columns = df.select_dtypes(include="number").columns

    if len(numeric_columns) > 0:
        st.dataframe(
            df[numeric_columns].describe(),
            use_container_width=True
        )
    else:
        st.info("No numerical columns found in the dataset.")
    # Data Visualization
    st.subheader("Data Visualization")

    if len(numeric_columns) > 0:

        selected_column = st.selectbox(
            "Select a numerical column to visualize",
            numeric_columns
        )

        # Histogram
        st.write(f"### Distribution of {selected_column}")

        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Box Plot
        st.write(f"### Box Plot of {selected_column}")

        box_fig = px.box(
            df,
            y=selected_column,
            title=f"Box Plot of {selected_column}"
        )

        st.plotly_chart(box_fig, use_container_width=True)

    else:
        st.info("No numerical columns available for visualization.")
    # AI Data Analyst
    st.subheader("🤖 Ask AI About Your Data")

    st.write(
        "Ask questions about your uploaded dataset and get AI-powered insights."
    )

    user_question = st.text_input(
        "Ask a question",
        placeholder="Example: What insights can you find in this dataset?"
    )

    if st.button("Analyze with AI"):

        if not user_question:
            st.warning("Please enter a question.")

        elif client is None:
            st.error("Gemini API key not found. Please check your .env file.")

        else:
            try:
                # Create dataset context for Gemini
                dataset_info = f"""
                Dataset columns:
                {list(df.columns)}

                Dataset shape:
                {df.shape}

                Dataset preview:
                {df.head(20).to_string()}

                Statistical summary:
                {df.describe(include='all').to_string()}

                Missing values:
                {df.isnull().sum().to_string()}
                """

                prompt = f"""
                You are an AI Data Analyst.

                Analyze the dataset information provided below and answer
                the user's question.

                Give a clear and concise answer based only on the dataset.

                DATASET INFORMATION:
                {dataset_info}

                USER QUESTION:
                {user_question}
                """

                with st.spinner("AI is analyzing your data..."):

                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt
                    )

                st.write("### AI Analysis")
                st.write(response.text)

            except Exception as e:
                st.error(f"Error: {e}")
else:
    st.info("Please upload a CSV or Excel file to begin.")