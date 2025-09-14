"""
Main web application file for the Resume-to-Job-Matcher.
"""
import io
import time

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

# --- Configuration ---
# FIXED FOR LOCAL DEVELOPMENT:
# --- Configuration ---
API_URL = "http://localhost:8000/parse-resume/"
st.set_page_config(layout="wide", page_title="Resume-to-Job-Matcher")



def main():
    """Main function for the Streamlit app."""
    st.title("📄 Resume-to-Job-Matcher")
    st.markdown(
        "Upload your PDF resume to get an instant analysis of the best job category, "
        "top matching job titles, and a skills gap analysis."
    )

    uploaded_file = st.file_uploader(
        "Drag and drop your resume here or click to upload", type="pdf"
    )

    if uploaded_file is not None:
        with st.spinner("Analyzing your resume... This may take a moment."):
            # Progress bar
            progress_bar = st.progress(0)
            for percent_complete in range(100):
                time.sleep(0.01)  # Simulate processing time
                progress_bar.progress(percent_complete + 1)

            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            try:
                response = requests.post(API_URL, files=files, timeout=60)
                response.raise_for_status()  # Raise an exception for bad status codes
                results = response.json()

                # Display results
                st.success("✅ Analysis Complete!")
                display_results(results)

            except requests.exceptions.RequestException as e:
                st.error(f"Error connecting to the API: {e}")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")


def display_results(results):
    """Displays the analysis results in a structured layout."""
    predicted_category = results.get("predicted_category", "N/A")
    confidence_scores = results.get("confidence_scores", [])
    top_5_matches = results.get("top_5_matches", [])
    skills_gap = results.get("skills_gap", [])

    st.header(f"Predicted Job Category: **{predicted_category}**")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Confidence Scores")
        if confidence_scores:
            df = pd.DataFrame(confidence_scores)
            df = df.sort_values("confidence", ascending=False).head(10)

            fig, ax = plt.subplots()
            ax.barh(df["job_category"], df["confidence"], color="skyblue")
            ax.set_xlabel("Confidence")
            ax.set_title("Top 10 Job Category Matches")
            plt.gca().invert_yaxis()
            st.pyplot(fig)
        else:
            st.write("No confidence scores available.")

    with col2:
        st.subheader("Top 5 Matching Job Titles")
        if top_5_matches:
            for job_title in top_5_matches:
                st.markdown(f"- {job_title}")
        else:
            st.write("No matching job titles found.")

        st.subheader("Skills Gap")
        if skills_gap:
            for skill in skills_gap:
                st.markdown(f"- **{skill['skill']}**: {skill['description']}")
        else:
            st.write("No skills gap identified.")


if __name__ == "__main__":
    main()
