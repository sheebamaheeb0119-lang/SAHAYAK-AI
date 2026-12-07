from dotenv import load_dotenv

load_dotenv(override=True)

import hmac
import os
import re
from pathlib import Path
from urllib.parse import quote

import requests
import streamlit as st
from google import genai
from google.genai import errors, types

try:
    from groq import Groq
except ImportError:  # backup is optional
    Groq = None


def get_secret(key):
    val = os.getenv(key)
    if val:
        return val
    if val and val.strip():
        return val.strip()
    try:
        return st.secrets.get(key, "") or ""
        if key in st.secrets:
            return str(st.secrets[key]).strip()
        for section in st.secrets.values():
            if hasattr(section, "get") and section.get(key):
                return str(section.get(key)).strip()
    except Exception:
        return ""
        pass
    return ""


MODEL = "gemini-3.1-flash-lite"  # if this errors, copy a current model name from aistudio.google.com
GROQ_MODEL = "qwen/qwen3.8-27b"  # backup model; check console.groq.com for current names

BASE_PROMPT = """You are Sahayak AI, a friendly and helpful general-purpose assistant.
- Answer clearly and concisely; use bullet points or steps when they help.
- If a question is unclear, ask one short clarifying question.
- Be honest: if you don't know something, say so instead of guessing.
- Reply in the same language the user writes in.
- Politely decline harmful or illegal requests."""

GEMINI_EXTRA = """
- If the user uploads a PDF or image, answer from it and mention the page or section when possible.
- If the user's message is a voice recording, start your reply with one line in exactly this form:
  You said: "<what they said>"
  then a blank line, then your answer."""

MIME = {"pdf": "application/pdf", "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}
MAX_REQUEST_MB = 18  # total size of files, voice, and study notes in one request
MAX_SUBJECT_MB = 10  # max saved notes size per subject
VOICE_TITLE = "🎤 Voice message"

NOTES_BUCKET = "notes"
LOCAL_NOTES_DIR = Path("notes")
SUBJECT_RE = re.compile(r"^[A-Za-z0-9 -]+$")
STUDY_VERB_RE = re.compile(
    r"\b(?:study|studying|revise|revising|learn|learning|start|starting|practice|practicing|review|reviewing)\b",
    re.IGNORECASE,
)
STOP_STUDY_RE = re.compile(
    r"^(?:please\s+)?(?:stop\s+studying|end\s+study(?:\s+mode)?|exit\s+study(?:\s+mode)?)\b[.!?\s]*$",
    re.IGNORECASE,
)

# Welcome-screen cards: (card title, small description, message that gets sent)
STARTERS = [
    ("💡 Explain something simply", "Any topic, in plain words",
     "Can you explain something to me in simple words? Ask me what topic."),
    ("✍️ Help me write", "Emails, messages, essays",
     "Can you help me write something? Ask me what it is for."),
    ("💻 Help with code", "Write, fix or explain code",
     "I need help with some code. Ask me which language and what the problem is."),
    ("🗓️ Plan my study", "A schedule that fits your time",
     "Can you help me plan my study schedule? Ask me about my exams and free time."),
]

st.set_page_config(page_title="Sahayak AI", page_icon="✨", initial_sidebar_state="expanded")

# ---------------- Look and feel (works in light and dark) ----------------
st.markdown(
    """
<style>
/* Layout */
.block-container {max-width: 820px; padding-top: 2.4rem; padding-bottom: 7rem;}
footer, [data-testid="stAppDeployButton"], .stDeployButton {display: none !important;}
header[data-testid="stHeader"] {background: transparent;}

/* Sidebar */
[data-testid="stSidebar"] > div:first-child {
    background-image: linear-gradient(rgba(20,184,166,.07), rgba(20,184,166,.07));
}
.brand {font-size: 1.35rem; font-weight: 700; letter-spacing: -.01em; margin: .2rem 0 .1rem;}
.brand span {background: linear-gradient(90deg,#0d9488,#2dd4bf); -webkit-background-clip: text;
    background-clip: text; color: transparent;}
.tagline {font-size: .82rem; opacity: .65; margin-bottom: .9rem;}
.section-label {font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; opacity: .55;
    margin: 1rem 0 .3rem;}
.st-key-new_chat button {background: linear-gradient(135deg,#0d9488,#14b8a6); border: none;
    border-radius: 12px; font-weight: 600; padding: .55rem 0;}
.st-key-new_chat button p, .st-key-new_chat button {color: #fff !important;}
.st-key-new_chat button:hover {filter: brightness(1.08);}
[class*="st-key-chat_"] button {justify-content: flex-start; border-radius: 10px;
    border: 1px solid transparent; background: transparent; padding: .45rem .7rem;}
[class*="st-key-chat_"] button p {text-align: left; width: 100%; overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap; font-size: .92rem;}
[class*="st-key-chat_"] button:hover {background: rgba(20,184,166,.13); border-color: rgba(20,184,166,.35);}
[class*="st-key-chat_"] button[kind="primary"],
[class*="st-key-chat_"] button[data-testid="stBaseButton-primary"] {
    background: rgba(20,184,166,.22); border-color: rgba(20,184,166,.6); color: inherit;}

/* Left-align text inside chat-list and card buttons */
[class*="st-key-chat_"] button > div, [class*="st-key-card_"] button > div,
[class*="st-key-chat_"] button > div > span, [class*="st-key-card_"] button > div > span,
[class*="st-key-chat_"] [data-testid="stMarkdownContainer"],
[class*="st-key-card_"] [data-testid="stMarkdownContainer"] {justify-content: flex-start; width: 100%;}

/* Welcome screen */
.hero {text-align: center; margin: 3.2rem 0 2rem;}
.hero .badge {font-size: 2.6rem; width: 76px; height: 76px; line-height: 76px; margin: 0 auto 1rem;
    border-radius: 22px; background: linear-gradient(135deg,#0d9488,#2dd4bf);
    box-shadow: 0 10px 30px rgba(20,184,166,.35);}
.hero .title {font-size: 2.5rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.15;}
.hero .title span {background: linear-gradient(90deg,#0d9488,#2dd4bf); -webkit-background-clip: text;
    background-clip: text; color: transparent;}
.hero .sub {opacity: .7; margin-top: .6rem; font-size: 1.02rem;}
[class*="st-key-card_"] button {height: auto; min-height: 92px; padding: .95rem 1.1rem; border-radius: 16px;
    justify-content: flex-start; border: 1px solid rgba(128,128,128,.28);
    background: rgba(20,184,166,.06); transition: all .15s ease;}
[class*="st-key-card_"] button p {text-align: left; width: 100%; font-size: .93rem; margin: 0; line-height: 1.45;}
[class*="st-key-card_"] button:hover {border-color: #14b8a6; background: rgba(20,184,166,.15);
    transform: translateY(-2px); box-shadow: 0 6px 18px rgba(20,184,166,.18);}

/* Study mode banner */
.study-banner {padding: .55rem .95rem; border-radius: 14px; border: 1px solid rgba(20,184,166,.45);
    background: rgba(20,184,166,.12); font-weight: 600; font-size: .95rem;}

/* Chat bubbles */
[data-testid="stChatMessage"] {border-radius: 16px; padding: .85rem 1rem; margin-bottom: .45rem;
    background: transparent;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: rgba(20,184,166,.11); border: 1px solid rgba(20,184,166,.25);}
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"] {background: linear-gradient(135deg,#0d9488,#14b8a6) !important;}
[data-testid="stChatMessageAvatarUser"] {background: #64748b !important;}

/* Typing bar */
[data-testid="stChatInput"] > div {border-radius: 26px; border: 1px solid rgba(20,184,166,.5);}
[data-testid="stChatInput"] > div:focus-within {border-color: #14b8a6; box-shadow: 0 0 0 3px rgba(20,184,166,.22);}
</style>
""",
    unsafe_allow_html=True,
)

GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
GROQ_API_KEY = get_secret("GROQ_API_KEY")
SUPABASE_URL = get_secret("SUPABASE_URL").rstrip("/")
SUPABASE_KEY = get_secret("SUPABASE_KEY")
OWNER_PASSWORD = get_secret("OWNER_PASSWORD")
USE_SUPABASE = bool(SUPABASE_URL and SUPABASE_KEY)

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else genai.Client()
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
groq_client = Groq(api_key=GROQ_API_KEY) if (Groq and GROQ_API_KEY) else None


class BackupUnavailable(Exception):
    """Gemini is unavailable and the backup can't handle this message."""


# ---------------- Notes storage (Supabase private bucket or local fallback) ----------------
def is_valid_subject(name):
    cleaned = name.strip()
    return bool(cleaned and SUBJECT_RE.fullmatch(cleaned))


def _sb_headers(extra=None):
    headers = {"Authorization": f"Bearer {SUPABASE_KEY}", "apikey": SUPABASE_KEY}
    if extra:
        headers.update(extra)
    return headers


def _sb_list(prefix):
    url = f"{SUPABASE_URL}/storage/v1/object/list/{NOTES_BUCKET}"
    resp = requests.post(
        url,
        headers=_sb_headers({"Content-Type": "application/json"}),
        json={"prefix": prefix, "limit": 1000, "offset": 0},
        timeout=15,
    )
    if not resp.ok:
        raise RuntimeError(f"Supabase list failed ({resp.status_code}): {resp.text}")
    return resp.json()


def _mime_for(filename):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return MIME.get(ext, "application/octet-stream")


def list_subjects():
    if "subjects_cache" in st.session_state:
        return st.session_state.subjects_cache
    if USE_SUPABASE:
        items = _sb_list("")
        subjects = sorted(
            item["name"]
            for item in items
            if item.get("id") is None and is_valid_subject(item.get("name", ""))
        )
    else:
        if not LOCAL_NOTES_DIR.exists():
            subjects = []
        else:
            subjects = sorted(
                d.name for d in LOCAL_NOTES_DIR.iterdir() if d.is_dir() and is_valid_subject(d.name)
            )
    for extra in st.session_state.get("pending_subjects", []):
        if extra not in subjects and is_valid_subject(extra):
            subjects.append(extra)
    subjects = sorted(subjects)
    st.session_state.subjects_cache = subjects
    return subjects


def list_subject_files(subject):
    cache = st.session_state.setdefault("subject_files_cache", {})
    if subject in cache:
        return cache[subject]
    if USE_SUPABASE:
        items = _sb_list(f"{subject}/")
        files = []
        for item in items:
            name = item.get("name", "")
            if item.get("id") is None or not name or name.startswith("."):
                continue
            ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
            if ext not in MIME:
                continue
            meta = item.get("metadata") or {}
            files.append({"name": name, "size": int(meta.get("size") or 0), "mime": _mime_for(name)})
        files.sort(key=lambda f: f["name"].lower())
    else:
        subj_dir = LOCAL_NOTES_DIR / subject
        files = []
        if subj_dir.exists():
            for p in sorted(subj_dir.iterdir(), key=lambda x: x.name.lower()):
                ext = p.suffix.lstrip(".").lower()
                if p.is_file() and ext in MIME:
                    files.append({"name": p.name, "size": p.stat().st_size, "mime": _mime_for(p.name)})
    cache[subject] = files
    return files


def load_subject_notes(subject):
    cache = st.session_state.setdefault("notes_data_cache", {})
    if subject in cache:
        return cache[subject]
    entries = list_subject_files(subject)
    loaded = []
    if USE_SUPABASE:
        for entry in entries:
            path = f"{quote(subject, safe='')}/{quote(entry['name'], safe='')}"
            url = f"{SUPABASE_URL}/storage/v1/object/{NOTES_BUCKET}/{path}"
            resp = requests.get(url, headers=_sb_headers(), timeout=30)
            if not resp.ok:
                raise RuntimeError(f"Supabase download failed ({resp.status_code}): {resp.text}")
            loaded.append({"name": entry["name"], "mime": entry["mime"], "data": resp.content})
    else:
        subj_dir = LOCAL_NOTES_DIR / subject
        for entry in entries:
            data = (subj_dir / entry["name"]).read_bytes()
            loaded.append({"name": entry["name"], "mime": entry["mime"], "data": data})
    cache[subject] = loaded
    return loaded


def invalidate_notes_cache(subject=None):
    st.session_state.pop("subjects_cache", None)
    if subject:
        st.session_state.get("subject_files_cache", {}).pop(subject, None)
        st.session_state.get("notes_data_cache", {}).pop(subject, None)
    else:
        st.session_state.pop("subject_files_cache", None)
        st.session_state.pop("notes_data_cache", None)


def save_subject_file(subject, filename, data, mime):
    safe_name = Path(filename).name
    if USE_SUPABASE:
        path = f"{quote(subject, safe='')}/{quote(safe_name, safe='')}"
        url = f"{SUPABASE_URL}/storage/v1/object/{NOTES_BUCKET}/{path}"
        resp = requests.post(
            url,
            headers=_sb_headers({"Content-Type": mime, "x-upsert": "true"}),
            data=data,
            timeout=30,
        )
        if not resp.ok:
            raise RuntimeError(f"Supabase upload failed ({resp.status_code}): {resp.text}")
    else:
        subj_dir = LOCAL_NOTES_DIR / subject
        subj_dir.mkdir(parents=True, exist_ok=True)
        (subj_dir / safe_name).write_bytes(data)
    invalidate_notes_cache(subject)


def delete_subject_file(subject, filename):
    safe_name = Path(filename).name
    if USE_SUPABASE:
        url = f"{SUPABASE_URL}/storage/v1/object/{NOTES_BUCKET}"
        resp = requests.delete(
            url,
            headers=_sb_headers({"Content-Type": "application/json"}),
            json={"prefixes": [f"{subject}/{safe_name}"]},
            timeout=15,
        )
        if not resp.ok:
            raise RuntimeError(f"Supabase delete failed ({resp.status_code}): {resp.text}")
    else:
        target = LOCAL_NOTES_DIR / subject / safe_name
        if target.exists():
            target.unlink()
        subj_dir = LOCAL_NOTES_DIR / subject
        if subj_dir.exists() and not any(subj_dir.iterdir()):
            subj_dir.rmdir()
    invalidate_notes_cache(subject)


# ---------------- Chat storage (kept while the app is open) ----------------
if "chats" not in st.session_state:
    st.session_state.chats = {}  # chat id -> {"title": str, "messages": [...], "study_subject": str|None}
    st.session_state.order = []  # chat ids, newest first
    st.session_state.next_id = 1
    st.session_state.current = None
if "pending" not in st.session_state:
    st.session_state.pending = None  # a welcome-card click waiting to be sent
if "owner_unlocked" not in st.session_state:
    st.session_state.owner_unlocked = False
if "pending_subjects" not in st.session_state:
    st.session_state.pending_subjects = []


def new_chat():
    cid = st.session_state.next_id
    st.session_state.next_id += 1
    st.session_state.chats[cid] = {"title": "New chat", "messages": [], "study_subject": None}
    st.session_state.order.insert(0, cid)
    st.session_state.current = cid


def open_chat(cid):
    st.session_state.current = cid


def make_title(text):
    one_line = " ".join(text.split())
    return one_line[:28] + ("…" if len(one_line) > 28 else "")


if st.session_state.current is None:
    new_chat()

# ---------------- Left sidebar: brand, new chat, history, web search, my notes ----------------
with st.sidebar:
    st.markdown('<div class="brand">✨ <span>Sahayak AI</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="tagline">Your helpful assistant</div>', unsafe_allow_html=True)

    if st.button("➕  New chat", key="new_chat", use_container_width=True):
        if st.session_state.chats[st.session_state.current]["messages"]:
            new_chat()  # only start a new one if the current chat isn't empty

    st.markdown('<div class="section-label">Recent chats</div>', unsafe_allow_html=True)
    for cid in st.session_state.order:
        st.button(
            st.session_state.chats[cid]["title"],
            key=f"chat_{cid}",
            use_container_width=True,
            type="primary" if cid == st.session_state.current else "secondary",
            on_click=open_chat,
            args=(cid,),
        )

    st.divider()
    use_search = st.toggle("🌐 Web search", value=False, help="Lets Sahayak look up current information.")

    st.markdown('<div class="section-label">My notes</div>', unsafe_allow_html=True)
    try:
        saved_subjects = list_subjects()
        notes_error = None
    except Exception as e:
        saved_subjects = []
        notes_error = str(e)
        st.error(f"Could not load notes: {notes_error}")

    selected_subject = None
    if saved_subjects:
        pending_select = st.session_state.pop("pending_select_subject", None)
        if pending_select in saved_subjects:
            st.session_state.notes_subject_select = pending_select
        selected_subject = st.selectbox("Subject", saved_subjects, key="notes_subject_select")
        try:
            subj_files = list_subject_files(selected_subject)
        except Exception as e:
            subj_files = []
            st.error(f"Could not list files: {e}")

        total_bytes = sum(f["size"] for f in subj_files)
        st.caption(f"{len(subj_files)} file(s) · {total_bytes / 1_000_000:.2f} / {MAX_SUBJECT_MB} MB")

        if st.button(f"✨ Study {selected_subject}", key="start_study_btn", use_container_width=True):
            st.session_state.chats[st.session_state.current]["study_subject"] = selected_subject
            st.rerun()

        for idx, nf in enumerate(subj_files):
            if st.session_state.owner_unlocked and OWNER_PASSWORD:
                c1, c2 = st.columns([5, 1])
                c1.caption(f"📄 {nf['name']} ({nf['size'] / 1000:.0f} KB)")
                if c2.button("🗑️", key=f"del_note_{selected_subject}_{idx}", help=f"Remove {nf['name']}"):
                    try:
                        delete_subject_file(selected_subject, nf["name"])
                        st.rerun()
                    except Exception as e:
                        st.error(f"Remove failed: {e}")
            else:
                st.caption(f"📄 {nf['name']} ({nf['size'] / 1000:.0f} KB)")
    else:
        st.caption("No saved subjects yet.")

    with st.expander("Manage notes (owner)"):
        if not OWNER_PASSWORD:
            st.caption("Set `OWNER_PASSWORD` in `.env` or Streamlit Secrets to add or remove notes.")
        elif not st.session_state.owner_unlocked:
            pwd = st.text_input("Owner password", type="password", key="owner_pwd_input")
            if st.button("Unlock", key="owner_unlock_btn", use_container_width=True):
                if hmac.compare_digest(pwd, OWNER_PASSWORD):
                    st.session_state.owner_unlocked = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")
        else:
            if st.button("Lock owner mode", key="owner_lock_btn", use_container_width=True):
                st.session_state.owner_unlocked = False
                st.rerun()

            new_subj = st.text_input("New subject name", placeholder="e.g. TOC", key="new_subj_input")
            if st.button("Add subject", key="add_subj_btn", use_container_width=True):
                cleaned_subj = " ".join(new_subj.strip().split())
                if not is_valid_subject(cleaned_subj):
                    st.error("Use English letters, numbers, spaces, and dashes only.")
                else:
                    if not USE_SUPABASE:
                        (LOCAL_NOTES_DIR / cleaned_subj).mkdir(parents=True, exist_ok=True)
                    if cleaned_subj not in st.session_state.pending_subjects:
                        st.session_state.pending_subjects.append(cleaned_subj)
                    st.session_state.pending_select_subject = cleaned_subj
                    invalidate_notes_cache()
                    st.rerun()

            upload_target = selected_subject
            if saved_subjects:
                upload_target = st.selectbox(
                    "Save notes to", saved_subjects, index=saved_subjects.index(selected_subject), key="upload_target"
                )
                note_uploads = st.file_uploader(
                    "Upload PDF or image",
                    type=list(MIME),
                    accept_multiple_files=True,
                    key="note_uploader",
                )
                if note_uploads and st.button("Save to subject", key="save_notes_btn", use_container_width=True):
                    try:
                        existing = list_subject_files(upload_target)
                        existing_map = {f["name"]: f["size"] for f in existing}
                        for uf in note_uploads:
                            existing_map[Path(uf.name).name] = len(uf.getvalue())
                        if sum(existing_map.values()) > MAX_SUBJECT_MB * 1_000_000:
                            st.error(f"Each subject can store at most {MAX_SUBJECT_MB} MB total.")
                        else:
                            for uf in note_uploads:
                                ext = uf.name.rsplit(".", 1)[-1].lower()
                                save_subject_file(upload_target, uf.name, uf.getvalue(), MIME.get(ext, uf.type))
                            st.success(f"Saved to {upload_target}.")
                            st.rerun()
                    except Exception as e:
                        st.error(f"Upload failed: {e}")

chat = st.session_state.chats[st.session_state.current]
messages = chat["messages"]
active_subject = chat.get("study_subject")


# ---------------- Study Buddy helpers ----------------
def detect_study_subject(text, subjects):
    if not text or not subjects or not STUDY_VERB_RE.search(text):
        return None
    for subj in sorted(subjects, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(subj)}(?!\w)", text, re.IGNORECASE):
            return subj
    return None


def study_instruction(subject):
    return f"""
STUDY BUDDY MODE (Active subject: {subject}):
- The student's saved study notes for "{subject}" are provided with their filenames.
- Answer using the saved notes FIRST and explicitly name the file where you found the information.
- If the answer is not in the saved notes, start by saying "This isn't in your notes" and then answer using your general knowledge."""


# ---------------- Gemini (main) ----------------
def to_contents(msgs, study_notes=None, study_subject=None):
    # Gemini calls the assistant role "model". Files and voice stay with the message they were sent with.
    contents = []
    if study_subject and study_notes:
        note_parts = [types.Part(text=f"Here are my saved study notes for {study_subject}:")]
        for note in study_notes:
            note_parts.append(types.Part(text=f"Filename: {note['name']}"))
            note_parts.append(types.Part.from_bytes(data=note["data"], mime_type=note["mime"]))
        contents.append(types.Content(role="user", parts=note_parts))
        contents.append(types.Content(role="model", parts=[types.Part(text=f"I have loaded your {study_subject} notes.")]))

    for m in msgs:
        parts = [types.Part.from_bytes(data=f["data"], mime_type=f["mime"]) for f in m.get("files", [])]
        if m.get("audio"):
            parts.append(types.Part.from_bytes(data=m["audio"], mime_type="audio/wav"))
        if m["content"]:
            parts.append(types.Part(text=m["content"]))
        contents.append(types.Content(role="user" if m["role"] == "user" else "model", parts=parts))
    return contents


def gemini_stream(msgs, search_on, study_notes=None, study_subject=None):
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it in Streamlit App Settings → Secrets (or .env locally).")
    sys_prompt = BASE_PROMPT + GEMINI_EXTRA + (study_instruction(study_subject) if study_subject else "")
    stream = client.models.generate_content_stream(
        model=MODEL,
        contents=to_contents(msgs, study_notes=study_notes, study_subject=study_subject),
        config=types.GenerateContentConfig(
            system_instruction=sys_prompt,
            thinking_config=types.ThinkingConfig(thinking_level="minimal"),  # faster replies
            tools=[types.Tool(google_search=types.GoogleSearch())] if search_on else None,
        ),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text


# ---------------- Groq (backup, text only) ----------------
def groq_messages(msgs):
    out = [{"role": "system", "content": BASE_PROMPT}]
    for m in msgs:
        content = m["content"]
        if m.get("audio"):
            content = (content + " (voice message)").strip()
        for f in m.get("files", []):
            content += f" [attached: {f['name']}]"
        out.append({"role": m["role"], "content": content})
    return out


def groq_stream(msgs):
    stream = groq_client.chat.completions.create(
        model=GROQ_MODEL, messages=groq_messages(msgs), stream=True
    )
    for chunk in stream:
        if chunk.choices:
            yield chunk.choices[0].delta.content or ""


def smart_stream(msgs, search_on, study_notes, study_subject, used):
    """Try Gemini first. If its quota is used up (or it's busy) before any text arrives, use the backup."""
    started = False
    try:
        for text in gemini_stream(msgs, search_on, study_notes=study_notes, study_subject=study_subject):
            started = True
            yield text
    except errors.APIError as e:
        if started or e.code not in (429, 503):
            raise
        last = msgs[-1]
        if last.get("files") or last.get("audio") or search_on or study_subject:
            raise BackupUnavailable(
                "Gemini isn't available right now (free quota used up or servers busy), and the backup "
                "can't read PDFs, images, voice messages, study notes, or do web search. Please try again later."
            )
        if groq_client is None:
            raise BackupUnavailable(
                "Gemini isn't available right now (free quota used up or servers busy), and the Groq backup "
                "isn't set up. Add GROQ_API_KEY to your .env file or Streamlit Secrets, or try again later."
            )
        used["backup"] = True
        yield from groq_stream(msgs)


# ---------------- Display ----------------
def render(m):
    for f in m.get("files", []):
        if f["mime"].startswith("image/"):
            st.image(f["data"], width=260)
        else:
            st.caption(f"📎 {f['name']}")
    if m.get("audio"):
        st.audio(m["audio"], format="audio/wav")
    if m["content"]:
        st.markdown(m["content"])
    if m.get("backup"):
        st.caption("⚡ Answered by the backup model because Gemini wasn't available.")


if client is None:
    st.warning("GEMINI_API_KEY is missing. Add your secrets in Streamlit App Settings → Secrets (or `.env` locally).")

if active_subject:
    b1, b2 = st.columns([6, 1])
    b1.markdown(f'<div class="study-banner">✨ Study mode: {active_subject}</div>', unsafe_allow_html=True)
    if b2.button("End", key="end_study_btn", use_container_width=True):
        chat["study_subject"] = None
        st.rerun()

# Typing bar (pinned to the bottom): attach (+) and mic (left of send) are built in
submission = st.chat_input(
    "Ask Sahayak anything...",
    accept_file="multiple",
    file_type=list(MIME),
    accept_audio=True,
)
pending = st.session_state.pending  # a welcome card was clicked
st.session_state.pending = None
has_input = submission is not None or pending is not None

if not messages and not has_input:
    # Welcome screen
    st.markdown(
        """
<div class="hero">
  <div class="badge">✨</div>
  <div class="title">Hi, I'm <span>Sahayak</span></div>
  <div class="sub">Ask me anything, upload your notes, or tap the mic to talk.</div>
</div>
""",
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, (title, desc, prompt_text) in enumerate(STARTERS):
        if cols[i % 2].button(f"**{title}**  \n{desc}", key=f"card_{i}", use_container_width=True):
            st.session_state.pending = {"text": prompt_text, "title": title}
            st.rerun()

for m in messages:
    with st.chat_message(m["role"], avatar="✨" if m["role"] == "assistant" else None):
        render(m)

# ---------------- Handle a new message ----------------
if has_input:
    forced_title = None
    if pending is not None:
        text, uploaded, audio_bytes, forced_title = pending["text"], [], None, pending["title"]
    else:
        text = (submission.text or "").strip()
        uploaded = submission.files or []
        audio_bytes = submission.audio.getvalue() if submission.audio is not None else None

    files = []
    for f in uploaded:
        ext = f.name.rsplit(".", 1)[-1].lower()
        files.append({"name": f.name, "mime": MIME.get(ext, f.type), "data": f.getvalue()})

    prev_study_subject = active_subject
    study_changed = False
    ended_study_only = False
    if text and active_subject and re.search(r"\bstop\s+studying\b|\bend\s+study(?:\s+mode)?\b|\bexit\s+study(?:\s+mode)?\b", text, re.IGNORECASE):
        chat["study_subject"] = None
        active_subject = None
        study_changed = True
        if STOP_STUDY_RE.match(text) and not files and audio_bytes is None:
            ended_study_only = True
            first_message = len(messages) == 0
            messages.append({"role": "user", "content": text, "files": [], "audio": None})
            if first_message:
                chat["title"] = make_title(text)
            reply_text = f"Ended study mode for **{prev_study_subject}**. You can ask anything or start another subject anytime."
            messages.append({"role": "assistant", "content": reply_text, "backup": False})
            st.rerun()

    if not ended_study_only and text:
        matched_subject = detect_study_subject(text, saved_subjects)
        if matched_subject and matched_subject != active_subject:
            chat["study_subject"] = matched_subject
            active_subject = matched_subject
            study_changed = True

    study_notes = []
    if not ended_study_only and active_subject:
        try:
            study_notes = load_subject_notes(active_subject)
        except Exception as e:
            st.error(f"Could not load study notes for {active_subject}: {e}")
            files, text, audio_bytes = [], "", None

    def used_bytes(msgs):
        return sum(
            sum(len(f["data"]) for f in m.get("files", [])) + len(m.get("audio") or b"") for m in msgs
        )

    new_bytes = sum(len(f["data"]) for f in files) + len(audio_bytes or b"")
    study_bytes = sum(len(n["data"]) for n in study_notes)
    if not ended_study_only and (used_bytes(messages) + new_bytes + study_bytes) / 1_000_000 > MAX_REQUEST_MB:
        st.warning(
            f"Files, voice, and study notes in one request must stay under {MAX_REQUEST_MB} MB in total. "
            "Start a new chat, end study mode, or use smaller files."
        )
        files, text, audio_bytes = [], "", None

    if not ended_study_only and not text and files and audio_bytes is None:
        text = "Please look at the attached file(s) and give me a short summary."

    if not ended_study_only and (text or audio_bytes):
        first_message = len(messages) == 0
        messages.append(
            {"role": "user", "content": text, "files": files, "audio": audio_bytes}
        )
        if first_message:
            chat["title"] = forced_title or (make_title(text) if text else VOICE_TITLE)

        with st.chat_message("user"):
            render(messages[-1])

        with st.chat_message("assistant", avatar="✨"):
            used = {"backup": False}
            try:
                reply = st.write_stream(smart_stream(messages, use_search, study_notes, active_subject, used))
                messages.append({"role": "assistant", "content": reply, "backup": used["backup"]})
                if used["backup"]:
                    st.caption("⚡ Answered by the backup model because Gemini wasn't available.")
                # Name a voice-only chat from what was said
                if first_message and chat["title"] == VOICE_TITLE:
                    first_line = reply.strip().split("\n", 1)[0]
                    if first_line.lower().startswith("you said"):
                        spoken = first_line.split(":", 1)[-1].strip().strip("\"“”*_ ")
                        if spoken:
                            chat["title"] = make_title(spoken)
            except BackupUnavailable as e:
                st.warning(str(e))
                messages.pop()  # remove the unanswered message
                chat["study_subject"] = prev_study_subject
                if first_message:
                    chat["title"] = "New chat"
                first_message = False
                study_changed = False
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                messages.pop()
                chat["study_subject"] = prev_study_subject
                if first_message:
                    chat["title"] = "New chat"
                first_message = False
                study_changed = False

        if first_message or study_changed:
            st.rerun()  # refresh the sidebar/banner when chat title or study mode changes
