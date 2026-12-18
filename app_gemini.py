from dotenv import load_dotenv

load_dotenv()

import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import errors, types

try:
    from groq import Groq
except ImportError:  # backup is optional
    Groq = None

try:
    from supabase import create_client
except ImportError:  # only needed for online note storage
    create_client = None

MODEL = "gemini-3.1-flash-lite"  # if this errors, copy a current model name from aistudio.google.com
GROQ_MODEL = "llama-3.3-70b-versatile"  # backup model; check console.groq.com for current names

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

STUDY_RULES = """
STUDY MODE: the user is studying "{subject}". Their saved notes are attached at the start of the
conversation, each marked with [File: name].
- Answer from their notes first, and say which file (and page, when you can tell) the answer comes from.
- If the notes don't cover something, say "This isn't in your notes" and then answer from your general
  knowledge, clearly separated from what the notes say.
- Keep answers concise, with bullet points.
- If the user has just said they are starting to study this subject, briefly confirm the notes are loaded
  (mention how many files) and ask which topic or chapter to start with."""

MIME = {"pdf": "application/pdf", "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}
MAX_REQUEST_MB = 18  # files + voice + study notes sent together in one request
MAX_NOTES_MB = 10  # owner: saved notes per subject (bigger notes use up your free quota fast)
MAX_VISITOR_MB = 10  # each visitor's private space, in total
MAX_VISITOR_SUBJECTS = 5  # subjects per visitor space
VOICE_TITLE = "🎤 Voice message"
ASSISTANT_AVATAR = "✨"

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

# Words that mean "start studying <subject>" / "stop studying"
STUDY_RE = re.compile(
    r"\b(study|studying|revise|revising|revision|learn|learning|prepare|preparing|exam|switch|open|load|start|begin|continue)\b",
    re.I,
)
END_RE = re.compile(r"\b(stop|end|exit|quit|leave)\b.{0,20}\b(study|studying|notes)\b|\bnormal (chat|mode)\b", re.I)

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
.study-banner {display: inline-block; padding: .45rem .9rem; border-radius: 999px; font-size: .9rem;
    background: rgba(20,184,166,.14); border: 1px solid rgba(20,184,166,.45);}
.st-key-study_end button {border-radius: 999px; padding: .2rem .8rem;}

/* Chat bubbles */
[data-testid="stChatMessage"] {border-radius: 16px; padding: .85rem 1rem; margin-bottom: .45rem;
    background: transparent;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: rgba(20,184,166,.11); border: 1px solid rgba(20,184,166,.25);}
[data-testid="stChatMessageAvatarUser"] {background: #64748b !important;}

/* Typing bar */
[data-testid="stChatInput"] > div {border-radius: 26px; border: 1px solid rgba(20,184,166,.5);}
[data-testid="stChatInput"] > div:focus-within {border-color: #14b8a6; box-shadow: 0 0 0 3px rgba(20,184,166,.22);}
</style>
""",
    unsafe_allow_html=True,
)

def get_secret(name):
    """Read a setting from the environment / .env file, or from Streamlit's Secrets (when deployed)."""
    value = os.getenv(name)
    if not value:
        try:
            value = st.secrets.get(name)
        except Exception:
            value = None
    return str(value).strip() if value else None


GEMINI_KEY = get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")
GROQ_KEY = get_secret("GROQ_API_KEY")
SUPABASE_URL = get_secret("SUPABASE_URL")
SUPABASE_KEY = get_secret("SUPABASE_KEY")
OWNER_PASSWORD = get_secret("OWNER_PASSWORD")
USING_CLOUD = bool(create_client and SUPABASE_URL and SUPABASE_KEY)  # online notes storage

client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else genai.Client()
groq_client = Groq(api_key=GROQ_KEY) if (Groq and GROQ_KEY) else None  # backup, optional


class BackupUnavailable(Exception):
    """Gemini is unavailable and the backup can't handle this message."""


# ---------------- Saved study notes ----------------
# Online (Supabase Storage) when SUPABASE_URL + SUPABASE_KEY are set, otherwise a local "notes" folder.
BUCKET = "notes"


def _notes_root():
    custom = os.getenv("SAHAYAK_NOTES_DIR")
    if custom:
        return Path(custom)
    try:
        return Path(__file__).resolve().parent / "notes"
    except NameError:
        return Path.cwd() / "notes"


NOTES_DIR = _notes_root()


def clean_name(raw, max_len=40, allow_underscore=False):
    """Keep English letters, numbers, spaces and dashes (safe for file and storage names)."""
    pattern = r"[^A-Za-z0-9 _-]" if allow_underscore else r"[^A-Za-z0-9 -]"
    name = re.sub(pattern, "", raw or "").strip()
    return re.sub(r"\s+", " ", name)[:max_len].strip()


def key_of(subject):  # "Compiler Design" -> "Compiler_Design" (folder name)
    return subject.replace(" ", "_")


def display_of(key):  # "Compiler_Design" -> "Compiler Design"
    return key.replace("_", " ")


def note_ext(name):
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


@st.cache_resource
def get_bucket():
    sb = create_client(SUPABASE_URL, SUPABASE_KEY)
    try:
        sb.storage.create_bucket(BUCKET, options={"public": False})  # private; ignored if it already exists
    except Exception:
        pass
    return sb.storage.from_(BUCKET)


# --- who is working with which notes ---
# "Space" = a folder prefix. The owner's notes live at the top level (prefix ""); each visitor gets a private
# space "_users/<hash of their code>/". Subject names can't contain "_", so they can never clash with "_users".
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/1/I, easy to read out


def _checksum(body):
    digest = hashlib.sha256(("sahayak-check:" + body).encode()).digest()
    return "".join(CODE_ALPHABET[b % 32] for b in digest[:4])


def new_code():
    body = "".join(secrets.choice(CODE_ALPHABET) for _ in range(16))
    full = body + _checksum(body)
    return "-".join(full[i : i + 4] for i in range(0, 20, 4))  # e.g. K7M2-9QXP-4TWC-HN6D-7F3A


def parse_code(raw):
    """Typed code -> its 16-character body, or None if it has a typo."""
    code = re.sub(r"[^A-Za-z0-9]", "", raw or "").upper()
    if len(code) != 20 or any(c not in CODE_ALPHABET for c in code):
        return None
    return code[:16] if code[16:] == _checksum(code[:16]) else None


def space_of(body):
    return "_users/" + hashlib.sha256(("sahayak-space:" + body).encode()).hexdigest()[:32] + "/"


def owner_session():
    """The owner (after the password), or anyone using the app on their own computer with no password set."""
    return bool(st.session_state.get("is_owner")) or (not OWNER_PASSWORD and not USING_CLOUD)


def active_space():
    """Owner -> their own notes. Visitor -> their private space, or None until they create/open one."""
    return "" if owner_session() else st.session_state.get("visitor_space")


# --- the two storage back-ends (same four operations) ---
def _folder(space, subject):
    return f"{space}{key_of(subject)}"


def _backend_subjects(space):
    if USING_CLOUD:
        items = get_bucket().list(space.rstrip("/"), {"limit": 1000})
        folders = [display_of(i["name"]) for i in items if i.get("id") is None and not i["name"].startswith("_")]
        return sorted(s for s in folders if _backend_files(space, s))
    root = NOTES_DIR / space
    if not root.is_dir():
        return []
    subjects = [display_of(d.name) for d in root.iterdir() if d.is_dir() and not d.name.startswith("_")]
    return sorted(s for s in subjects if _backend_files(space, s))


def _backend_files(space, subject):
    """-> sorted list of (file name, size in bytes)"""
    if USING_CLOUD:
        items = get_bucket().list(_folder(space, subject), {"limit": 1000})
        return sorted(
            (i["name"], int((i.get("metadata") or {}).get("size") or 0))
            for i in items
            if i.get("id") and note_ext(i["name"]) in MIME
        )
    folder = NOTES_DIR / _folder(space, subject)
    if not folder.is_dir():
        return []
    return sorted((f.name, f.stat().st_size) for f in folder.iterdir() if f.is_file() and note_ext(f.name) in MIME)


def _backend_read(space, subject, fname):
    if USING_CLOUD:
        return get_bucket().download(f"{_folder(space, subject)}/{fname}")
    return (NOTES_DIR / _folder(space, subject) / fname).read_bytes()


def _backend_write(space, subject, fname, data):
    if USING_CLOUD:
        get_bucket().upload(
            f"{_folder(space, subject)}/{fname}", data, {"content-type": MIME[note_ext(fname)], "upsert": "true"}
        )
        return
    folder = NOTES_DIR / _folder(space, subject)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / fname).write_bytes(data)


def _backend_delete(space, subject, fname):
    if USING_CLOUD:
        get_bucket().remove([f"{_folder(space, subject)}/{fname}"])
        return
    folder = NOTES_DIR / _folder(space, subject)
    (folder / fname).unlink(missing_ok=True)
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()


# --- cached wrappers, so we don't hit the network on every click ---
@st.cache_data(ttl=60, show_spinner=False)
def _cached_subjects(space):
    return _backend_subjects(space)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_files(space, subject):
    return _backend_files(space, subject)


@st.cache_data(ttl=600, max_entries=20, show_spinner=False)
def read_note(space, subject, fname):
    return _backend_read(space, subject, fname)


def list_subjects():
    space = active_space()
    if space is None:
        return []
    try:
        return _cached_subjects(space)
    except Exception as e:
        st.session_state.store_error = f"Couldn't reach the notes storage: {e}"
        return []


def subject_files(subject):
    space = active_space()
    if space is None:
        return []
    try:
        return _cached_files(space, subject)
    except Exception as e:
        st.session_state.store_error = f"Couldn't reach the notes storage: {e}"
        return []


def subject_size(subject):
    return sum(size for _, size in subject_files(subject))


def save_notes(subject_raw, uploaded):
    space = active_space()
    if space is None:
        return False, "Create or open your private space first."
    subject = clean_name(subject_raw)
    if not subject:
        return False, "Please type a subject name using English letters or numbers (for example TOC)."
    if not uploaded:
        return False, "Please choose at least one PDF or image."
    new_size = sum(f.size for f in uploaded)
    if owner_session():
        if (subject_size(subject) + new_size) / 1_000_000 > MAX_NOTES_MB:
            return False, f"Notes for one subject must stay under {MAX_NOTES_MB} MB in total."
    else:
        subjects = list_subjects()
        if subject not in subjects and len(subjects) >= MAX_VISITOR_SUBJECTS:
            return False, f"Your private space holds up to {MAX_VISITOR_SUBJECTS} subjects. Remove one first."
        used = sum(subject_size(x) for x in subjects)
        if (used + new_size) / 1_000_000 > MAX_VISITOR_MB:
            return False, f"Your private space holds up to {MAX_VISITOR_MB} MB in total. Remove some files or use smaller ones."
    try:
        existing = {name for name, _ in subject_files(subject)}
        for f in uploaded:
            ext = note_ext(f.name)
            stem = clean_name(Path(f.name).stem, 80, allow_underscore=True).replace(" ", "_") or "notes"
            fname, n = f"{stem}.{ext}", 2
            while fname in existing:
                fname = f"{stem}_{n}.{ext}"
                n += 1
            existing.add(fname)
            _backend_write(space, subject, fname, f.getvalue())
    except Exception as e:
        st.cache_data.clear()
        return False, f"Couldn't save the notes: {e}"
    st.cache_data.clear()
    return True, f"Saved {len(uploaded)} file(s) to {subject}"


def remove_note(subject, fname):
    space = active_space()
    if space is None:
        return
    try:
        _backend_delete(space, subject, fname)
    finally:
        st.cache_data.clear()


def detect_subject(text):
    """'today we are studying TOC' -> 'TOC' (only if TOC has saved notes)."""
    if not STUDY_RE.search(text):
        return None
    for s in sorted(list_subjects(), key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(s)}(?!\w)", text, re.I):
            return s
    return None


# ---------------- Chat storage (kept while the app is open) ----------------
if "chats" not in st.session_state:
    st.session_state.chats = {}  # chat id -> {"title": str, "messages": [...], "subject": str | None}
    st.session_state.order = []  # chat ids, newest first
    st.session_state.next_id = 1
    st.session_state.current = None
if "pending" not in st.session_state:
    st.session_state.pending = None  # a welcome-card click waiting to be sent
if "notes_key" not in st.session_state:
    st.session_state.notes_key = 0  # bumping this clears the notes form
st.session_state.store_error = None  # filled in if the notes storage can't be reached
if (SUPABASE_URL or SUPABASE_KEY) and not create_client:
    st.session_state.store_error = "Online notes need the supabase library: run `python -m pip install supabase`."


def new_chat():
    cid = st.session_state.next_id
    st.session_state.next_id += 1
    st.session_state.chats[cid] = {"title": "New chat", "messages": [], "subject": None}
    st.session_state.order.insert(0, cid)
    st.session_state.current = cid


def open_chat(cid):
    st.session_state.current = cid


def end_study():
    st.session_state.chats[st.session_state.current]["subject"] = None


def make_title(text):
    one_line = " ".join(text.split())
    return one_line[:28] + ("…" if len(one_line) > 28 else "")


if st.session_state.current is None:
    new_chat()

# ---------------- Left sidebar: brand, new chat, history, web search, notes ----------------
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

    with st.expander("📚 My notes"):
        k = st.session_state.notes_key
        space = active_space()
        if st.session_state.store_error:
            st.warning(st.session_state.store_error)

        if space is None:
            # A visitor who hasn't opened a private space yet
            st.caption("Keep your own notes here. They're private to you, and no account is needed.")
            if st.button("✨ Create my private space", key="make_space", use_container_width=True):
                code = new_code()
                st.session_state.visitor_code = code
                st.session_state.visitor_space = space_of(parse_code(code))
                st.rerun()
            code_in = st.text_input("Already have a code?", placeholder="XXXX-XXXX-XXXX-XXXX-XXXX", key=f"code_in_{k}")
            if st.button("Open my space", key="open_space", use_container_width=True):
                body = parse_code(code_in)
                if body is None:
                    st.error("That code doesn't look right. Check it for typos.")
                else:
                    st.session_state.visitor_code = "-".join(
                        (body + _checksum(body))[i : i + 4] for i in range(0, 20, 4)
                    )
                    st.session_state.visitor_space = space_of(body)
                    st.rerun()
        else:
            if owner_session():
                if OWNER_PASSWORD or USING_CLOUD:
                    st.caption("🔑 Your own notes. Visitors can't see these.")
            else:
                st.caption("🔐 Your private space. Only someone with your code can open it.")
                st.code(st.session_state.get("visitor_code", ""), language=None, wrap_lines=True)
                st.caption("⚠️ Save this code. It's the only way to get your notes back, and we can't recover it.")

            st.caption('Save notes by subject, then tell Sahayak in chat: "today we\'re studying TOC".')
            subject_in = st.text_input("Subject name", placeholder="e.g. TOC", key=f"notes_subject_{k}")
            files_in = st.file_uploader(
                "PDFs or images", type=list(MIME), accept_multiple_files=True, key=f"notes_files_{k}"
            )
            if st.button("💾 Save notes", key="save_notes", use_container_width=True):
                ok, msg = save_notes(subject_in, files_in or [])
                if ok:
                    st.session_state.notes_key += 1
                    st.toast(msg, icon="✅")
                    st.rerun()
                else:
                    st.warning(msg)

            saved = list_subjects()
            if saved:
                st.markdown("**Saved subjects**")
                for s_name in saved:
                    st.caption(f"📘 {s_name} · {len(subject_files(s_name))} file(s) · {subject_size(s_name) / 1_000_000:.1f} MB")
                options = {f"{s_name} / {name}": (s_name, name) for s_name in saved for name, _ in subject_files(s_name)}
                pick = st.selectbox("Remove a file", ["—"] + list(options), key=f"notes_remove_{k}")
                if pick != "—" and st.button("🗑️ Remove it", key="remove_note", use_container_width=True):
                    remove_note(*options[pick])
                    st.session_state.notes_key += 1
                    st.toast("Removed", icon="🗑️")
                    st.rerun()
            elif not st.session_state.store_error:
                st.caption("No notes saved yet.")

            if not owner_session():
                if st.button("Leave my space", key="leave_space", use_container_width=True):
                    st.session_state.visitor_space = None
                    st.session_state.visitor_code = None
                    st.rerun()

        # Owner login (only when a password is set)
        if OWNER_PASSWORD:
            if st.session_state.get("is_owner"):
                if st.button("🔒 Lock owner notes", key="owner_lock", use_container_width=True):
                    st.session_state.is_owner = False
                    st.rerun()
            else:
                st.divider()
                st.caption("🔑 Owner only: unlock to manage the owner's notes.")
                pw = st.text_input("Owner password", type="password", key="owner_pw")
                if st.button("Unlock", key="owner_unlock", use_container_width=True):
                    if hmac.compare_digest(pw.encode(), OWNER_PASSWORD.encode()):
                        st.session_state.is_owner = True
                        st.rerun()
                    else:
                        st.error("Wrong password.")
        elif USING_CLOUD:
            st.caption("Owner notes are off: set OWNER_PASSWORD in the app's Secrets.")
        st.caption("Bigger notes use more of the free Gemini quota.")

chat = st.session_state.chats[st.session_state.current]
messages = chat["messages"]


# ---------------- Gemini (main) ----------------
def notes_parts(subject):
    files = subject_files(subject)
    parts = [types.Part(text=f"My study notes for {subject} ({len(files)} file(s)):")]
    for name, _ in files:
        parts.append(types.Part(text=f"[File: {name}]"))
        parts.append(types.Part.from_bytes(data=read_note(active_space(), subject, name), mime_type=MIME[note_ext(name)]))
    return parts


def to_contents(msgs, subject=None):
    # Gemini calls the assistant role "model". Files and voice stay with the message they were sent with.
    # In study mode the saved notes go at the very start.
    contents = []
    for i, m in enumerate(msgs):
        parts = notes_parts(subject) if (i == 0 and subject) else []
        parts += [types.Part.from_bytes(data=f["data"], mime_type=f["mime"]) for f in m.get("files", [])]
        if m.get("audio"):
            parts.append(types.Part.from_bytes(data=m["audio"], mime_type="audio/wav"))
        if m["content"]:
            parts.append(types.Part(text=m["content"]))
        contents.append(types.Content(role="user" if m["role"] == "user" else "model", parts=parts))
    return contents


def gemini_stream(msgs, search_on, subject=None):
    system = BASE_PROMPT + GEMINI_EXTRA + (STUDY_RULES.format(subject=subject) if subject else "")
    stream = client.models.generate_content_stream(
        model=MODEL,
        contents=to_contents(msgs, subject),
        config=types.GenerateContentConfig(
            system_instruction=system,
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


def smart_stream(msgs, search_on, used, subject=None):
    """Try Gemini first. If its quota is used up (or it's busy) before any text arrives, use the backup."""
    started = False
    try:
        for text in gemini_stream(msgs, search_on, subject):
            started = True
            yield text
    except errors.APIError as e:
        if started or e.code not in (429, 503):
            raise
        last = msgs[-1]
        if last.get("files") or last.get("audio") or search_on or subject:
            raise BackupUnavailable(
                "Gemini isn't available right now (free quota used up or servers busy), and the backup "
                "can't read PDFs, images, voice messages or study notes, or do web search. "
                "Please try this message again later."
            )
        if groq_client is None:
            raise BackupUnavailable(
                "Gemini isn't available right now (free quota used up or servers busy), and the Groq backup "
                "isn't set up. Add GROQ_API_KEY to your .env file and run `python -m pip install groq`, "
                "or try again later."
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

# Study mode banner
if chat.get("subject") and chat["subject"] not in list_subjects():
    chat["subject"] = None  # its notes were removed
if chat.get("subject"):
    c1, c2 = st.columns([5, 1], vertical_alignment="center")
    c1.markdown(
        f'<div class="study-banner">📚 Study mode: <b>{chat["subject"]}</b> · '
        f'{len(subject_files(chat["subject"]))} file(s) loaded</div>',
        unsafe_allow_html=True,
    )
    c2.button("End", key="study_end", on_click=end_study)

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
    with st.chat_message(m["role"], avatar=ASSISTANT_AVATAR if m["role"] == "assistant" else None):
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

    # "Today we're studying TOC" switches study mode on; "stop studying" switches it off
    old_subject = chat.get("subject")
    new_subject = old_subject
    if text:
        if old_subject and END_RE.search(text):
            new_subject = None
        else:
            new_subject = detect_subject(text) or old_subject

    def used_bytes(msgs):
        return sum(
            sum(len(f["data"]) for f in m.get("files", [])) + len(m.get("audio") or b"") for m in msgs
        )

    new_bytes = sum(len(f["data"]) for f in files) + len(audio_bytes or b"")
    notes_bytes = subject_size(new_subject) if new_subject else 0
    if (used_bytes(messages) + new_bytes + notes_bytes) / 1_000_000 > MAX_REQUEST_MB:
        st.warning(
            f"Files, voice and study notes together must stay under {MAX_REQUEST_MB} MB per message. "
            "Start a new chat or use smaller files."
        )
        files, text, audio_bytes, new_subject = [], "", None, old_subject

    if not text and files and audio_bytes is None:
        text = "Please look at the attached file(s) and give me a short summary."

    if text or audio_bytes:
        first_message = len(messages) == 0
        chat["subject"] = new_subject
        subject_changed = new_subject != old_subject
        messages.append(
            {"role": "user", "content": text, "files": files, "audio": audio_bytes}
        )
        if first_message:
            chat["title"] = forced_title or (make_title(text) if text else VOICE_TITLE)

        with st.chat_message("user"):
            render(messages[-1])

        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            used = {"backup": False}
            try:
                reply = st.write_stream(smart_stream(messages, use_search, used, chat.get("subject")))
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
            except (BackupUnavailable, Exception) as e:
                if isinstance(e, BackupUnavailable):
                    st.warning(str(e))
                else:
                    st.error(f"Something went wrong: {e}")
                messages.pop()  # remove the unanswered message
                chat["subject"] = old_subject  # undo a study-mode switch
                if first_message:
                    chat["title"] = "New chat"
                first_message = False
                subject_changed = False

        if first_message or subject_changed:
            st.rerun()  # refresh the sidebar title and the study banner
