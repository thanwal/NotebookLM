import json
import re
import requests
import streamlit as st
import rag_pipeline

def clean_latex_for_streamlit(text):
    if not isinstance(text, str):
        return text
    text = re.sub(r'\\\[(.*?)\\\]', r'$$\1$$', text, flags=re.DOTALL)
    text = re.sub(r'\\\((.*?)\\\)', r'$\1$', text, flags=re.DOTALL)
    return text

# Paste ONLY the active Base URL printed by Kaggle (no trailing slash or /solve)
KAGGLE_API_URL = "https://YOUR-KAGGLE-URL.trycloudflare.com"

st.set_page_config(page_title="PCM NotebookLM Solver", layout="wide")
st.title("Class 12 & JEE NotebookLM Solver")

# Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = set()

# Sidebar: Subject + Multi-File RAG Ingestion 
with st.sidebar:
    st.header("Settings")
    subject = st.selectbox("Subject", ["Mathematics", "Physics", "Chemistry"])

    st.header("Knowledge Base")
    uploaded_docs = st.file_uploader(
        "Upload Chapter Notes (PDF/PPTX)",
        type=["pdf", "pptx"],
        accept_multiple_files=True,
    )
    if uploaded_docs:
        for doc in uploaded_docs:
            if doc.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {doc.name}..."):
                    result_msg = rag_pipeline.process_document(doc)
                    st.session_state.indexed_files.add(doc.name)
                    st.success(result_msg)
            else:
                st.info(f"Already indexed: {doc.name}")

# Render Chat History 
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("image_bytes"):
            st.image(message["image_bytes"], width=250)
        if message.get("content"):
            st.markdown(clean_latex_for_streamlit(message["content"]))

        if message.get("solution"):
            st.markdown("Step-by-Step Solution")
            st.markdown(clean_latex_for_streamlit(message["solution"]))

            if message.get("scored_steps"):
                with st.expander("🔍 View Process Reward Model (PRM) Step-by-Step Audit"):
                    for i, step in enumerate(message["scored_steps"]):
                        badge = "Correct" if step["score"] > 0.8 else "Flawed / Risk of Error"
                        st.markdown(f"**Step {i+1} ({badge} - Score: {step['score']})**")
                        st.markdown(f"> {clean_latex_for_streamlit(step['text'])}")
                        st.divider()

# Main Chat Input (Pinned to Bottom with Built-in Image Attachment) 
prompt = st.chat_input(
    "Ask a PCM numerical problem or attach a screenshot...",
    accept_file=True,
    file_type=["png", "jpg", "jpeg"],
)

# Handle Submission 
if prompt:
    problem_query = prompt.text.strip()
    uploaded_image = prompt.files[0] if prompt.files else None

    active_problem = ""
    image_bytes = None

    if uploaded_image is not None:
        image_bytes = uploaded_image.getvalue()
        with st.spinner("🔍 Running Math + Text OCR (Pix2Text) on Kaggle..."):
            try:
                ocr_res = requests.post(
                    f"{KAGGLE_API_URL}/ocr",
                    files={"file": (uploaded_image.name, image_bytes, uploaded_image.type or "image/png")},
                    timeout=90,
                )
                if ocr_res.status_code == 200 and "extracted_text" in ocr_res.json():
                    ocr_text = ocr_res.json()["extracted_text"]
                    active_problem += f"[Extracted from Screenshot]:\n{ocr_text}\n\n"
                else:
                    st.error(f"OCR failed: {ocr_res.text}")
                    st.stop()
            except Exception as e:
                st.error(f"OCR Connection Failed: {e}")
                st.stop()

    active_problem += problem_query or "Solve this problem step-by-step."

    with st.chat_message("user"):
        if image_bytes:
            st.image(image_bytes, width=250)
        st.markdown(clean_latex_for_streamlit(active_problem))

    solution_text = ""
    scored_steps = []

    with st.chat_message("assistant"):
        st.markdown("Step-by-Step Solution")
        solution_placeholder = st.empty()

        retrieved_context = rag_pipeline.retrieve_context(active_problem)
        payload = {
            "problem": active_problem,
            "context": retrieved_context,
            "subject": subject,
            "max_new_tokens": 2048,
        }

        try:
            with requests.post(
                f"{KAGGLE_API_URL}/solve_stream",
                json=payload,
                stream=True,
                timeout=300,
            ) as response:
                if response.status_code == 200:
                    for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                        if not line:
                            continue
                        event = json.loads(line)
                        if event["type"] == "token":
                            solution_text += event["text"]
                            solution_placeholder.markdown(clean_latex_for_streamlit(solution_text) + " ▌")
                        elif event["type"] == "audit":
                            scored_steps = event["scored_steps"]
                    solution_placeholder.markdown(clean_latex_for_streamlit(solution_text))
                else:
                    solution_text = f"Backend Error: Status Code {response.status_code}"
                    solution_placeholder.markdown(solution_text)
        except Exception as e:
            solution_text = f"Could not connect to Kaggle backend: {e}"
            solution_placeholder.markdown(solution_text)

        if scored_steps:
            with st.expander("🔍 View Process Reward Model (PRM) Step-by-Step Audit"):
                for i, step in enumerate(scored_steps):
                    badge = "Correct" if step["score"] > 0.8 else "Flawed / Risk of Error"
                    st.markdown(f"**Step {i+1} ({badge} - Score: {step['score']})**")
                    st.markdown(f"> {clean_latex_for_streamlit(step['text'])}")
                    st.divider()

    st.session_state.messages.append({
        "role": "user",
        "content": active_problem,
        "image_bytes": image_bytes,
    })
    st.session_state.messages.append({
        "role": "assistant",
        "content": "",
        "solution": solution_text,
        "scored_steps": scored_steps,
    })