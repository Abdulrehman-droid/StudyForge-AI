import os
import streamlit as st
from groq import Groq
from pypdf import PdfReader

st.set_page_config(
    page_title="StudyForge AI — Student Exam & Assignment Copilot",
    page_icon="🎓",
    layout="wide",
)

DEFAULT_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

SAMPLE_INPUTS = {
    "Operating Systems — Deadlock & Banker's Algorithm": """Deadlock occurs in a multiprogramming system when a set of processes is blocked because each process holds a resource and waits for another resource acquired by some other process.
Four Coffman conditions must hold simultaneously for a deadlock to occur:
1. Mutual Exclusion: At least one resource must be held in a non-shareable mode.
2. Hold and Wait: A process holds at least one resource and is waiting to acquire additional resources held by other processes.
3. No Preemption: Resources cannot be forcibly taken from a process; they must be released voluntarily.
4. Circular Wait: A closed chain of processes exists where each process waits for a resource held by the next process in the chain.

Deadlock prevention invalidates at least one Coffman condition. Deadlock avoidance dynamically checks resource allocation state using safety algorithms (such as Banker's Algorithm) so the system never enters an unsafe state.""",
    "Assignment Rubric — Smart Campus Energy Dashboard": """Course: Software Engineering & Applied AI
Task: Design a Smart Campus Energy Monitoring & Anomaly Alert System.
Requirements:
- Ingest hourly electricity and occupancy data from campus buildings.
- Detect abnormal spikes and suggest actionable conservation steps for facilities staff.
- Present findings in a clear architecture overview, data pipeline, evaluation metrics, and limitations.
Deliverable: 1,200-word technical report + 6-slide presentation outline.""",
    "Project Report Excerpt — Phishing Email Classifier": """We built a prototype classifier using TF-IDF n-grams and a gradient-boosted model on 15,000 labeled emails (benign vs. credential-harvesting phishing).
Header anomalies (SPF/DKIM/DMARC mismatches, mismatched Return-Path) and urgent call-to-action phrases were strong signals.
On a stratified test split, precision was 0.94 and recall was 0.91, with false positives mostly occurring on automated marketing newsletters containing tracking links.""",
}

MODES = {
    "Cornell Notes & Cheat Sheet": (
        "Create structured Cornell-style notes (Cues/Questions, Main Notes, Summary), "
        "key definitions, and a compact last-minute exam cheat sheet."
    ),
    "Active-Recall Quiz (MCQs + Explanations)": (
        "Generate 6 exam-level multiple-choice questions and 2 short-answer questions. "
        "Provide the answer key at the bottom with brief explanations of why the right answer works "
        "and why common distractors fail."
    ),
    "Stuck Concept Breakdown": (
        "Explain the hardest concepts using a clear everyday analogy, a step-by-step worked example, "
        "and a list of common exam traps to avoid."
    ),
    "Assignment & Lab Outliner": (
        "Turn the prompt/rubric into a section-by-section outline, suggested structure/thesis points, "
        "and a pre-submission self-grading checklist."
    ),
    "Viva / Oral Defense Prep": (
        "Generate 8 likely viva/oral defense questions based on the text—ranging from foundational "
        "concepts to design trade-offs and edge cases—along with concise model talking points."
    ),
}


def get_api_key() -> str:
    typed_key = st.session_state.get("groq_api_key_input", "").strip()
    if typed_key:
        return typed_key
    if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
        return st.secrets["GROQ_API_KEY"]
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    return ""


def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(f"--- Page {idx} ---\n{txt}")
    return "\n\n".join(pages)


def generate_study_output(
    api_key: str,
    model_name: str,
    study_mode: str,
    source_text: str,
    focus_note: str,
    detail_level: str,
    temperature: float,
) -> str:
    client = Groq(api_key=api_key)
    system_prompt = (
        "You are StudyForge AI, a sharp, accurate academic study assistant for students. "
        "Ground your output strictly in the provided material; mark any outside background context clearly. "
        "Use clean Markdown headings, bullet points, and tables where helpful."
    )
    user_prompt = (
        f"Study Mode: {study_mode}\n"
        f"Task Instruction: {MODES[study_mode]}\n"
        f"Detail Level: {detail_level}\n"
        f"Student Focus / Extra Instructions: {focus_note or 'None'}\n\n"
        f"Source Material:\n{source_text[:24000]}"
    )
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_completion_tokens=2048,
    )
    return response.choices[0].message.content or ""


def main() -> None:
    st.title("🎓 StudyForge AI")
    st.caption("Turn lecture notes, PDFs, or assignment prompts into Cornell notes, quizzes, outlines, and viva prep.")

    with st.sidebar:
        st.header("API & Model Settings")
        st.text_input(
            "Enter Groq API Key",
            type="password",
            key="groq_api_key_input",
            placeholder="gsk_...",
            help="Paste your Groq API key here. Falls back to st.secrets or GROQ_API_KEY if left blank.",
        )

        active_key = get_api_key()
        if active_key:
            st.caption("API key ready for requests.")
        else:
            st.caption("No API key entered yet.")

        selected_preset = st.selectbox("Groq Model", DEFAULT_MODELS, index=0)
        custom_model = st.text_input(
            "Custom Model ID (optional override)",
            placeholder="Leave blank to use selected model",
        ).strip()
        model_name = custom_model or selected_preset

        detail_level = st.select_slider(
            "Detail Level",
            options=["Concise", "Standard", "Deep"],
            value="Standard",
        )
        temperature = st.slider("Creativity (Temperature)", 0.0, 1.0, 0.3, 0.1)

    if "study_text" not in st.session_state:
        st.session_state.study_text = SAMPLE_INPUTS["Operating Systems — Deadlock & Banker's Algorithm"]
    if "last_output" not in st.session_state:
        st.session_state.last_output = ""

    col_left, col_right = st.columns([1.05, 1.25], gap="large")

    with col_left:
        st.subheader("1. Study Material")

        sample_choice = st.selectbox(
            "Load a sample input",
            ["-- Keep current text --"] + list(SAMPLE_INPUTS.keys()),
        )
        if sample_choice != "-- Keep current text --" and st.button("Load Sample"):
            st.session_state.study_text = SAMPLE_INPUTS[sample_choice]
            st.rerun()

        uploaded_pdf = st.file_uploader("Or upload a lecture/notes PDF", type=["pdf"])
        if uploaded_pdf is not None:
            extracted = extract_pdf_text(uploaded_pdf)
            if extracted:
                st.session_state.study_text = extracted
                st.info(f"Extracted text from **{uploaded_pdf.name}** ({len(extracted):,} chars).")
            else:
                st.warning("No selectable text found in that PDF (it may be scanned images).")

        st.session_state.study_text = st.text_area(
            "Notes, reading text, or assignment prompt",
            value=st.session_state.study_text,
            height=260,
        )

        study_mode = st.selectbox("2. Choose Study Mode", list(MODES.keys()))
        focus_note = st.text_input(
            "Specific focus or question (optional)",
            placeholder="e.g., Focus on exam traps or emphasize evaluation metrics",
        )

        run_btn = st.button("Generate Study Pack", type="primary", use_container_width=True)

    with col_right:
        st.subheader("3. Generated Output")
        if run_btn:
            api_key = get_api_key()
            if not api_key:
                st.error("Please enter your Groq API key in the sidebar box first.")
            elif not st.session_state.study_text.strip():
                st.warning("Please enter or upload some study text first.")
            else:
                with st.spinner(f"Generating with `{model_name}`..."):
                    try:
                        st.session_state.last_output = generate_study_output(
                            api_key=api_key,
                            model_name=model_name,
                            study_mode=study_mode,
                            source_text=st.session_state.study_text,
                            focus_note=focus_note,
                            detail_level=detail_level,
                            temperature=temperature,
                        )
                    except Exception as exc:
                        st.error(f"Groq API error: {exc}")

        if st.session_state.last_output:
            st.markdown(st.session_state.last_output)
            st.download_button(
                label="Download as Markdown (.md)",
                data=st.session_state.last_output,
                file_name="studyforge_output.md",
                mime="text/markdown",
            )
        else:
            st.info("Enter your Groq API key in the sidebar, select a sample or paste your material, and click **Generate Study Pack**.")


if __name__ == "__main__":
    main()
