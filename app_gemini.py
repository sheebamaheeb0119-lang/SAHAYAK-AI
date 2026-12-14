import os
import json
import streamlit as st
import pymupdf
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"

# marks: (normal format, format when N points are asked,
#         number of diagrams, page preview if none)
MARK_RULES = {
    2: ("Give only the definition in 1-2 lines. "
        "Nothing else.",
        "give exactly that many numbered points, each a bold "
        "keyword and one short line. Nothing else.",
        0, False),
    5: ("Write a 5-mark answer of about 150-200 words: "
        "2-3 paragraphs, then 1 example.",
        "give exactly that many numbered points, each a bold "
        "keyword and 1-2 lines, about 150-200 words in total.",
        1, False),
    8: ("Write an 8-mark answer of about 300-350 words: "
        "4-5 paragraphs covering the definition, explanation "
        "and key points, then 2 examples as bullet points.",
        "give exactly that many numbered points, each a bold "
        "keyword and 2-3 lines, about 300-350 words in total.",
        1, True),
}

st.set_page_config(
    page_title="CogniDoc AI", page_icon="📘", layout="wide")

CSS = """
<style>
.hero {
    padding: 1.4rem 1.8rem;
    border-radius: 16px;
    background: linear-gradient(90deg, #E8F0FE, #F5F8FF);
    margin-bottom: 1.2rem;
}
.hero h1 {
    margin: 0;
    padding: 0;
    color: #1D4ED8;
    font-size: 2.2rem;
}
.hero p {
    margin: 0.3rem 0 0 0;
    color: #4B5563;
    font-size: 1.05rem;
}
.stButton > button {
    background: #2563EB;
    border: none;
    border-radius: 10px;
    padding: 0.5rem 1.5rem;
}
.stButton > button p {
    color: white !important;
    font-weight: 600;
}
.stButton > button:hover {
    background: #1D4ED8;
}
div[data-testid="stExpander"] {
    border-radius: 12px;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>📘 CogniDoc AI</h1>'
    "<p>Upload your notes. Get quizzes and "
    "exam-ready answers.</p></div>",
    unsafe_allow_html=True)

if not os.environ.get("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not set in this terminal.")
    st.stop()

client = genai.Client()  # reads GEMINI_API_KEY from the environment
JSON_CFG = types.GenerateContentConfig(
    response_mime_type="application/json")


def ask_json(prompt):
    resp = client.models.generate_content(
        model=MODEL, contents=prompt, config=JSON_CFG)
    return json.loads(resp.text)


def img_png(doc, page, img):
    # draw the image area, so transparent images do not turn black
    rects = page.get_image_rects(img[0])
    if rects and not rects[0].is_empty:
        return page.get_pixmap(clip=rects[0], dpi=150).tobytes("png")
    return doc.extract_image(img[0])["image"]


@st.cache_data(show_spinner="Generating quiz...")
def make_quiz(text):
    prompt = (
        "You are a VTU exam paper setter. From the notes below, "
        "write 8 multiple-choice questions. Use only the notes. "
        "Return ONLY a JSON list. Each item has: question, "
        "options (4 short strings, no A/B/C/D prefix), "
        "answer (the letter A, B, C or D), "
        "explanation (one short line)."
        "\n\nNOTES:\n" + text
    )
    return ask_json(prompt)


@st.cache_data(show_spinner="Writing answer...")
def answer_question(topic, rule, points, text):
    prompt = (
        "You are a VTU exam answer writer. "
        "Answer exactly what is asked in the topic or question "
        "below, using ONLY the notes. "
        f"{rule} "
        "But if the question asks for a number of points, "
        "principles, steps or types (for example 'explain 5' "
        "or 'any two'), ignore that format and "
        f"{points} "
        "If the question says apply or illustrate, add a short "
        "example to each point. "
        "Write a standalone exam answer. Never write 'the notes' "
        "or 'according to the notes' in the answer. "
        "Do not describe images. "
        "If the question asks to compare or differentiate, "
        "use a table. "
        "Return ONLY JSON with two keys. "
        "Key answer: the answer as markdown text. "
        "Key sources: a list of up to 3 objects, each with "
        "file (the file name) and page (the page number), "
        "taken from the [File | Page] markers, that the "
        "answer is based on, most relevant first. "
        "If the notes do not cover it, answer must be "
        "'Not found in the notes.' and sources must be []."
        "\n\n"
        f"TOPIC OR QUESTION: {topic}\n\nNOTES:\n{text}"
    )
    return ask_json(prompt)


def show_quiz(quiz, key):
    picks = []
    for n, q in enumerate(quiz, start=1):
        with st.container(border=True):
            picks.append(st.radio(
                f"{n}. {q['question']}", q["options"],
                index=None, key=f"{key}_{n}"))
    if st.button("Check answers"):
        score = 0
        for n, (q, pick) in enumerate(zip(quiz, picks), start=1):
            letter = q["answer"].strip().upper()[0]
            right = q["options"]["ABCD".index(letter)]
            if pick == right:
                score += 1
                st.success(f"Q{n}: Correct. {q['explanation']}")
            else:
                st.error(f"Q{n}: Answer is {right}. {q['explanation']}")
        st.subheader(f"Score: {score}/{len(quiz)}")


def show_diagrams(docs, sources, n_diagrams, fallback):
    imgs = []
    for name, i in sources:
        doc = docs[name]
        for img in doc[i].get_images(full=True):
            big = img[2] > 100 and img[3] > 100
            if big and len(imgs) < n_diagrams:
                data = img_png(doc, doc[i], img)
                imgs.append((name, i + 1, data))
    for name, pg, data in imgs:
        st.image(data, caption=f"Diagram: {name}, page {pg}")
    if not imgs and fallback:
        name, i = sources[0]
        st.info(f"No diagram image found. Refer to {name}, page {i + 1}:")
        pix = docs[name][i].get_pixmap(dpi=100)
        st.image(pix.tobytes("png"),
                 caption=f"{name}, page {i + 1} preview")


# ---------- sidebar: upload ----------
with st.sidebar:
    st.header("Your notes")
    pdfs = st.file_uploader(
        "Upload PDFs", type="pdf", accept_multiple_files=True)
    st.caption("Tip: upload one module at a time for best results.")
    st.divider()
    st.write("**Guide:** Guide Name")
    st.write("**Team:** Name 1, Name 2, Name 3")


# ---------- start screen ----------
if not pdfs:
    st.info("Upload your PDF notes in the sidebar to begin.")
    cards = [
        ("📝 Quiz Generator",
         "8 multiple-choice questions from your notes, "
         "with answers and a score."),
        ("✍️ Summarizer",
         "Type a topic or question and get a 2, 5 or 8 mark "
         "answer with a diagram."),
        ("📄 Pages",
         "Browse every page of your notes with text "
         "and previews."),
    ]
    for col, (title, desc) in zip(st.columns(3), cards):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(desc)
    st.stop()

# ---------- load PDFs ----------
docs = {}
for f in pdfs:
    docs[f.name] = pymupdf.open(stream=f.getvalue(), filetype="pdf")
total = sum(len(d) for d in docs.values())
st.sidebar.success(f"Loaded {len(docs)} PDF(s), {total} pages")

tab_quiz, tab_sum, tab_pages = st.tabs(
    ["📝 Quiz Generator", "✍️ Summarizer", "📄 Pages"])

# ---------- quiz (only when the button is clicked) ----------
with tab_quiz:
    c0, c1, c2 = st.columns([2, 1, 1])
    qname = c0.selectbox("PDF for the quiz", list(docs))
    doc = docs[qname]
    start = c1.number_input("From page", 1, len(doc), 1)
    end = c2.number_input("To page", 1, len(doc), min(10, len(doc)))

    if st.button("Generate quiz"):
        if end < start:
            st.warning("'To page' must be after 'From page'.")
        else:
            text = "".join(
                doc[p].get_text() for p in range(start - 1, end))
            if not text.strip():
                st.warning("No text found here (scanned PDF?).")
            else:
                try:
                    items = make_quiz(text)
                    st.session_state["quiz"] = {
                        "label": f"{qname}, pages {start}-{end}",
                        "items": items,
                    }
                except Exception as e:
                    st.error(f"Quiz failed: {e}")

    saved = st.session_state.get("quiz")
    if saved:
        st.caption(f"Quiz from {saved['label']}")
        show_quiz(saved["items"], saved["label"])
    else:
        st.info("Choose the pages and click Generate quiz.")

# ---------- summarizer ----------
with tab_sum:
    c1, c2 = st.columns([4, 1])
    topic = c1.text_input("Type a topic or a full question")
    marks = c2.selectbox("Marks", list(MARK_RULES))
    if st.button("Summarize") and topic.strip():
        parts = []
        for name, d in docs.items():
            for i, p in enumerate(d):
                head = f"[File: {name} | Page {i + 1}]"
                parts.append(head + "\n" + p.get_text())
        full_text = "\n".join(parts)
        if len(full_text) > 400000:
            st.warning("Too much text. Upload fewer or smaller PDFs.")
        else:
            rule, points, n_diagrams, fallback = MARK_RULES[marks]
            sources = []
            try:
                result = answer_question(
                    topic, rule, points, full_text)
                with st.container(border=True):
                    st.markdown(result["answer"])
                for s in result.get("sources", []):
                    name, pg = s.get("file"), s.get("page")
                    ok = name in docs and str(pg).isdigit()
                    if ok and 1 <= int(pg) <= len(docs[name]):
                        sources.append((name, int(pg) - 1))
            except Exception as e:
                st.error(f"Answer failed: {e}")
            if sources:
                names = ", ".join(
                    f"{n} (p. {i + 1})" for n, i in sources)
                st.caption("Sources: " + names)
                if n_diagrams:
                    show_diagrams(docs, sources, n_diagrams, fallback)

# ---------- pages ----------
with tab_pages:
    pname = st.selectbox("PDF to view", list(docs))
    doc = docs[pname]
    for i, page in enumerate(doc, start=1):
        with st.expander(f"Page {i}"):
            st.write(page.get_text())
            for img in page.get_images(full=True):
                if img[2] > 100 and img[3] > 100:
                    st.image(img_png(doc, page, img),
                             caption=f"Diagram from page {i}")
            st.image(page.get_pixmap(dpi=100).tobytes("png"),
                     caption=f"Page {i} preview")
