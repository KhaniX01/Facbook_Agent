"""Facebook Post Agent: Groq post generation + real Meta Graph API Page publishing."""
import hashlib, hmac, html, os, re, secrets, time
from datetime import datetime, timezone
from urllib.parse import urlencode, urlparse

import requests
import streamlit as st
from groq import Groq

MODEL = "openai/gpt-oss-120b"
SCOPES = "pages_show_list,pages_read_engagement,pages_manage_posts"
REQUIRED_PERMS = SCOPES.split(",")
TIMEOUT = 20
STATE_TTL = 600
FB_LIMIT = 63206
TONES = ["Professional", "Informative", "Educational", "Engaging", "Inspirational", "Promotional"]

SYSTEM_PROMPT = """You are an expert Facebook content strategist writing for Facebook Pages.
Write ONE original, ready-to-publish Facebook post on the user's topic in the requested tone.
Rules:
1. Open with a strong hook in the first line.
2. Use natural, human, engaging language. No robotic phrasing or filler.
3. Short paragraphs (1-3 lines) for mobile reading, separated by blank lines.
4. Give genuinely valuable, relevant information. Never invent statistics, quotes or links.
5. Add an appropriate emotional connection and end with a natural call to action.
6. Use emojis sparingly where they fit. Add 2-5 relevant hashtags at the end only if appropriate.
7. Plain text only: no Markdown, no headings, no code fences, no preamble or explanation.
Output only the post text."""


# ---------- configuration ----------
def cfg(name, default=None):
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return (os.environ.get(name) or default or "").strip() or default


def graph(path=""):
    return f"https://graph.facebook.com/{cfg('META_GRAPH_API_VERSION', 'v25.0')}/{path}"


def missing_config():
    return [k for k in ("GROQ_API_KEY", "META_APP_ID", "META_APP_SECRET", "META_REDIRECT_URI") if not cfg(k)]


# ---------- OAuth ----------
def _sign(payload):
    return hmac.new(cfg("META_APP_SECRET").encode(), payload.encode(), hashlib.sha256).hexdigest()


def make_state():
    payload = f"{int(time.time())}.{secrets.token_urlsafe(16)}"
    return f"{payload}.{_sign(payload)}"


def valid_state(state):
    try:
        ts, nonce, sig = state.split(".")
        return hmac.compare_digest(sig, _sign(f"{ts}.{nonce}")) and 0 <= time.time() - int(ts) <= STATE_TTL
    except Exception:
        return False


def redirect_uri_ok():
    u = urlparse(cfg("META_REDIRECT_URI", ""))
    local = u.hostname in ("localhost", "127.0.0.1")
    return bool(u.hostname) and (u.scheme == "https" or (u.scheme == "http" and local))


def login_url():
    q = {"client_id": cfg("META_APP_ID"), "redirect_uri": cfg("META_REDIRECT_URI"),
         "state": make_state(), "scope": SCOPES, "response_type": "code"}
    if st.session_state.get("rerequest"):
        q["auth_type"] = "rerequest"  # re-ask permissions the user previously declined
    return f"https://www.facebook.com/{cfg('META_GRAPH_API_VERSION', 'v25.0')}/dialog/oauth?{urlencode(q)}"


def explain_error(resp=None, exc=None):
    """Return a safe, human-readable message (never includes tokens)."""
    if exc is not None:
        if isinstance(exc, requests.Timeout):
            return "Network error: the request to Meta timed out. Please try again."
        return "Network error: could not reach Meta. Check your connection and try again."
    try:
        err = resp.json().get("error", {})
    except Exception:
        err = {}
    code, sub, msg = err.get("code"), err.get("error_subcode"), err.get("message", "Unknown error")
    hint = ""
    if code == 190 or sub in (458, 459, 460, 463, 467):
        hint = "Your Facebook session is invalid or expired. Please reconnect."
    elif code in (10, 200, 283) or 200 <= (code or 0) <= 299:
        hint = "Missing permission, or the app is unauthorized/not live. Reconnect and approve all permissions; in Development mode your account needs an app role."
    elif code in (4, 17, 32, 613):
        hint = "Meta rate limit reached. Wait a few minutes and try again."
    elif code in (100, 803):
        hint = "Invalid Page ID or parameter. Reconnect and re-select the Page."
    return f"Meta API error (HTTP {resp.status_code}, code {code}): {hint or msg}"


def needs_reconnect(resp):
    try:
        return resp.json().get("error", {}).get("code") == 190
    except Exception:
        return False


def proof(token):
    """appsecret_proof: required when 'Require App Secret Proof' is on (recommended for live apps)."""
    return hmac.new(cfg("META_APP_SECRET").encode(), token.encode(), hashlib.sha256).hexdigest()


def missing_permissions(user_token):
    """Users can untick permissions in Facebook's dialog; verify what was really granted."""
    try:
        r = requests.get(graph("me/permissions"), timeout=TIMEOUT, params={"appsecret_proof": proof(user_token)},
                         headers={"Authorization": f"Bearer {user_token}"})
        if not r.ok:
            return []
        granted = {d.get("permission") for d in r.json().get("data", []) if d.get("status") == "granted"}
        return [p for p in REQUIRED_PERMS if p not in granted]
    except (requests.RequestException, ValueError):
        return []


def handle_callback():
    qp = st.query_params
    if "error" in qp:
        st.session_state.fb_error = "Facebook authorization was cancelled or denied."
        st.query_params.clear()
        return
    code, state = qp.get("code"), qp.get("state")
    if not code:
        return
    st.query_params.clear()
    if not state or not valid_state(state):
        st.session_state.fb_error = "Security check failed (invalid or expired OAuth state). Please try connecting again."
        return
    try:
        r = requests.get(graph("oauth/access_token"), timeout=TIMEOUT, params={
            "client_id": cfg("META_APP_ID"), "client_secret": cfg("META_APP_SECRET"),
            "redirect_uri": cfg("META_REDIRECT_URI"), "code": code})
        if not r.ok:
            st.session_state.fb_error = explain_error(resp=r)
            return
        user_token = r.json()["access_token"]
        # Long-lived user token => Page tokens that do not expire (short-lived ones die in ~1-2 hours).
        ll = requests.get(graph("oauth/access_token"), timeout=TIMEOUT, params={
            "grant_type": "fb_exchange_token", "client_id": cfg("META_APP_ID"),
            "client_secret": cfg("META_APP_SECRET"), "fb_exchange_token": user_token})
        if ll.ok and ll.json().get("access_token"):
            user_token = ll.json()["access_token"]
        missing = missing_permissions(user_token)
        if missing:
            st.session_state.rerequest = True
            st.session_state.fb_error = ("Facebook did not grant all required permissions (missing: "
                                         + ", ".join(missing) + "). Click Connect Facebook again and keep every permission enabled.")
            return
        st.session_state.rerequest = False
        pages, url = [], graph("me/accounts")
        params = {"fields": "id,name,access_token,tasks", "limit": 100, "appsecret_proof": proof(user_token)}
        while url:
            p = requests.get(url, params=params, headers={"Authorization": f"Bearer {user_token}"}, timeout=TIMEOUT)
            if not p.ok:
                st.session_state.fb_error = explain_error(resp=p)
                return
            body = p.json()
            pages += [x for x in body.get("data", []) if x.get("access_token") and "CREATE_CONTENT" in x.get("tasks", ["CREATE_CONTENT"])]
            url, params = body.get("paging", {}).get("next"), None
        if not pages:
            st.session_state.fb_error = ("Connected, but no Pages you can publish to were returned. Select a Page during "
                                         "authorization and make sure you have Content-creation access on it. Pages owned by a "
                                         "Business Portfolio may also require the business_management permission.")
            return
        st.session_state.pages = {p["id"]: {"name": p["name"], "token": p["access_token"]} for p in pages}
        st.session_state.page_id = pages[0]["id"]
        st.session_state.fb_error = None
    except requests.RequestException as e:
        st.session_state.fb_error = explain_error(exc=e)
    except (KeyError, ValueError):
        st.session_state.fb_error = "Unexpected response from Meta during connection."


def disconnect():
    for k in ("pages", "page_id", "published"):
        st.session_state.pop(k, None)


# ---------- formatting ----------
def format_for_facebook(text):
    if not text:
        return ""
    t = text.replace("\r\n", "\n")
    t = re.sub(r"```[a-zA-Z0-9]*\n?", "", t)                      # code fences
    t = re.sub(r"^\s*([-*_]\s*){3,}$", "", t, flags=re.M)           # horizontal rules
    t = re.sub(r"^\s{0,3}#{1,6}\s*(.+?)\s*#*\s*$", lambda m: m.group(1).upper() if m.group(0).lstrip().startswith("# ") else m.group(1), t, flags=re.M)
    t = re.sub(r"^(\s*)[-*+]\s+", r"\1• ", t, flags=re.M)           # bullets
    t = re.sub(r"^>\s?", "", t, flags=re.M)                         # blockquotes
    t = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r"\2", t)               # images -> URL
    t = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"\1: \2", t)  # links keep URL
    t = re.sub(r"(\*\*|__)(.+?)\1", r"\2", t)                       # bold
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", t)  # italic
    t = re.sub(r"`([^`]+)`", r"\1", t)                              # inline code
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# ---------- Groq ----------
def generate_post(topic, tone):
    client = Groq(api_key=cfg("GROQ_API_KEY"), timeout=60)
    r = client.chat.completions.create(
        model=MODEL, temperature=0.8, max_tokens=1500,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": f"Topic: {topic}\nTone: {tone}"}])
    return format_for_facebook(r.choices[0].message.content or "")


# ---------- publishing ----------
def publish_to_facebook(page_id, page_token, message):
    """Real POST /{page-id}/feed. Returns (result_dict, error_message)."""
    message = format_for_facebook(message)
    if not message:
        return None, "The post is empty."
    if len(message) > FB_LIMIT:
        return None, f"The post exceeds Facebook's {FB_LIMIT:,} character limit."
    try:
        r = requests.post(graph(f"{page_id}/feed"), data={"message": message, "access_token": page_token, "appsecret_proof": proof(page_token)}, timeout=TIMEOUT)
    except requests.RequestException as e:
        return None, explain_error(exc=e)
    if not r.ok:
        if needs_reconnect(r):
            disconnect()
        return None, explain_error(resp=r)
    post_id = r.json().get("id")
    if not post_id:
        return None, "Meta responded without a post ID, so publication could not be confirmed."
    link = f"https://www.facebook.com/{post_id}"
    try:
        p = requests.get(graph(post_id), params={"fields": "permalink_url", "appsecret_proof": proof(page_token)},
                         headers={"Authorization": f"Bearer {page_token}"}, timeout=TIMEOUT)
        if p.ok and p.json().get("permalink_url"):
            link = p.json()["permalink_url"]
    except requests.RequestException:
        pass
    return {"id": post_id, "link": link, "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}, None


# ---------- UI ----------
CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 1100px; padding-top: 2rem;}
.hero {background: linear-gradient(135deg,#1877F2,#0A4FB3); color:#fff; border-radius:16px; padding:28px 32px; margin-bottom:20px;}
.hero h1 {margin:0; font-size:1.9rem; letter-spacing:.08em; color:#fff;}
.hero p {margin:6px 0 0; opacity:.9;}
.status {border:1px solid #d0e3ff; background:#f0f6ff; color:#0b3a7e; border-radius:12px; padding:12px 16px; margin-bottom:8px;}
.fbcard {border:1px solid #dddfe2; border-radius:12px; background:#fff; color:#1c1e21; padding:16px; box-shadow:0 1px 3px rgba(0,0,0,.08);}
.fbhead {display:flex; align-items:center; gap:10px; margin-bottom:10px;}
.avatar {width:40px; height:40px; border-radius:50%; background:#1877F2; color:#fff; display:flex; align-items:center; justify-content:center; font-weight:700;}
.fbname {font-weight:600; font-size:.95rem;} .fbmeta {color:#65676b; font-size:.78rem;}
.fbbody {white-space:pre-wrap; word-wrap:break-word; font-size:.95rem; line-height:1.4;}
div.stButton > button[kind="primary"], div.stLinkButton > a {background:#1877F2; border-color:#1877F2; color:#fff; font-weight:600;}
</style>
"""


def preview_card(name, text):
    body = html.escape(text) if text else "<span style='color:#999'>Your post preview will appear here.</span>"
    st.markdown(f"""<div class="fbcard"><div class="fbhead"><div class="avatar">{html.escape((name or 'P')[:1].upper())}</div>
<div><div class="fbname">{html.escape(name or 'Your Page')}</div><div class="fbmeta">Just now · 🌐</div></div></div>
<div class="fbbody">{body}</div></div>""", unsafe_allow_html=True)


def on_generate():
    topic = st.session_state.get("topic", "").strip()
    if not topic:
        st.session_state.gen_error = "Please enter a post topic."
        return
    try:
        with st.spinner("Writing your Facebook post..."):
            st.session_state.draft = generate_post(topic, st.session_state.get("tone", TONES[0]))
        st.session_state.gen_error = None
        st.session_state.published = None
    except Exception as e:
        st.session_state.gen_error = f"AI generation failed ({type(e).__name__}). Check your Groq key and try again."


def on_clear():
    st.session_state.draft = ""
    st.session_state.published = None


def main():
    st.set_page_config(page_title="Facebook Post Agent", page_icon="📘", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>FACEBOOK POST AGENT</h1><p>Generate polished posts with AI and publish them to your Facebook Page in one click.</p></div>', unsafe_allow_html=True)

    miss = missing_config()
    if miss:
        st.error("The app is not configured yet. Missing: " + ", ".join(miss))
        st.stop()
    if not redirect_uri_ok():
        st.error("META_REDIRECT_URI must be an HTTPS URL (HTTP is allowed only for localhost).")
        st.stop()

    for k, v in (("draft", ""), ("pages", None), ("page_id", None), ("published", None), ("fb_error", None), ("gen_error", None)):
        st.session_state.setdefault(k, v)
    handle_callback()

    # --- connection ---
    pages = st.session_state.pages
    if st.session_state.fb_error:
        st.error(st.session_state.fb_error)
    if not pages:
        st.link_button("Connect Facebook", login_url(), type="primary", use_container_width=True)
        st.caption("You'll be sent to Facebook to choose the Page this app may post to.")
    else:
        c1, c2, c3 = st.columns([3, 3, 1])
        ids = list(pages)
        if st.session_state.page_id not in ids:
            st.session_state.page_id = ids[0]
        with c1:
            st.markdown(f'<div class="status">✅ <b>Connected to Facebook</b><br>Page: <b>{html.escape(pages[st.session_state.page_id]["name"])}</b> · Status: Active</div>', unsafe_allow_html=True)
        with c2:
            st.selectbox("Publishing Page", ids, key="page_id", format_func=lambda i: pages[i]["name"])
        with c3:
            st.write("")
            st.write("")
            st.button("Disconnect", on_click=disconnect, use_container_width=True)

    st.divider()

    # --- generation ---
    g1, g2 = st.columns([3, 1])
    g1.text_input("Enter your post topic", key="topic", placeholder="e.g. 5 habits that make remote teams more productive")
    g2.selectbox("Tone", TONES, key="tone")
    st.button("Generate Facebook Post", type="primary", use_container_width=True, on_click=on_generate)
    if st.session_state.gen_error:
        st.warning(st.session_state.gen_error)

    # --- workspace ---
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Edit your post")
        st.text_area("Post content", key="draft", height=360, label_visibility="collapsed",
                     placeholder="Your generated post will appear here. You can edit it freely.")
        n = len(st.session_state.draft)
        st.caption(f"{n:,} / {FB_LIMIT:,} characters")
        b1, b2, b3 = st.columns(3)
        b1.button("Regenerate Post", on_click=on_generate, use_container_width=True)
        b2.button("Clear Draft", on_click=on_clear, use_container_width=True)
        with b3.popover("Copy Post", use_container_width=True):
            st.caption("Use the copy icon at the top-right of the box:")
            st.code(format_for_facebook(st.session_state.draft) or " ", language=None)
    with right:
        st.subheader("Live preview")
        name = pages[st.session_state.page_id]["name"] if pages else "Your Page"
        preview_card(name, format_for_facebook(st.session_state.draft))

    st.divider()

    # --- publishing ---
    final = format_for_facebook(st.session_state.draft)
    disabled = not (pages and final)
    if st.button("Publish to Facebook", type="primary", use_container_width=True, disabled=disabled):
        page = pages[st.session_state.page_id]
        with st.spinner("Publishing to Facebook..."):
            result, err = publish_to_facebook(st.session_state.page_id, page["token"], final)
        if err:
            st.error(err)
            if not st.session_state.pages:
                st.info("Please click Connect Facebook to reconnect.")
        else:
            result["page"] = page["name"]
            st.session_state.published = result
    if disabled:
        st.caption("Connect a Facebook Page and write a post to enable publishing.")
    pub = st.session_state.published
    if pub:
        st.success("Post published successfully!")
        st.markdown(f"**Page:** {html.escape(pub['page'])}  \n**Post ID:** `{pub['id']}`  \n**Published:** {pub['time']}")
        st.link_button("View Published Post", pub["link"])


main()
