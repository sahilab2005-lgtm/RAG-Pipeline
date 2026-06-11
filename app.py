import streamlit as st
import requests

st.set_page_config(page_title="Offline RAG with Qwen3-14B", layout="centered")

st.title("RAG piplewith Qwen3-14B")
st.write("Upload PDFs or text and ask questions in Marathi/English")


# PDF Upload Section

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file is not None:
    files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
    response = requests.post("http://localhost:http://127.0.0.1:8000/upload_pdf", files=files)

    if response.status_code == 200:
        st.success("PDF indexed successfully")
        st.json(response.json())
    else:
        st.error(f"Error indexing PDF: {response.text}")



# Ask Question Section

query = st.text_input("Enter your question:")
limit = st.slider("Number of limit to use", min_value=1, max_value=10, value=3)

if st.button("Ask"):
    try:
        response = requests.post(
            "http://localhosthttp:/127.0.0.1:8000/ask",
            json={"query": query, "limit": limit}
        )
        if response.status_code == 200:
            data = response.json()
            st.subheader("Answer")
            st.write(data["answer"])

            st.subheader("Chunks Retrieved")
            st.write(data["chunks_used"])
        else:
            st.error(f"Error: {response.text}")
    except Exception as e:
        st.error(f"Request failed: {e}")
