"""Facebook Post Agent: Groq post generation + real Meta Graph API Page publishing."""
import hashlib, hmac, html, os, re, secrets, time
from datetime import datetime, timezone
from urllib.parse import urlencode, urlparse

import requests
import streamlit as st
from groq import Groq

import shutil
import tempfile
import video_agent as va

MODEL = "openai/gpt-oss-120b"
SCOPES_BASE = "pages_show_list,pages_read_engagement,pages_manage_posts"
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm", "m4v", "wmv", "flv", "mpg", "mpeg", "3gp"]
MAX_VIDEO_MB = 1024


def scopes():
    """Base scopes plus optional META_EXTRA_SCOPES (e.g. publish_video if Meta requires it for your app)."""
    extra = [x.strip() for x in (cfg("META_EXTRA_SCOPES") or "").split(",") if x.strip()]
    return ",".join(dict.fromkeys(SCOPES_BASE.split(",") + extra))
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
    return f"https://graph.facebook.com/{cfg('META_GRAPH_API_VERSION', 'v26.0')}/{path}"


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
         "state": make_state(), "scope": scopes(), "response_type": "code"}
    if st.session_state.get("rerequest"):
        q["auth_type"] = "rerequest"  # re-ask permissions the user previously declined
    return f"https://www.facebook.com/{cfg('META_GRAPH_API_VERSION', 'v26.0')}/dialog/oauth?{urlencode(q)}"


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
        return [p for p in scopes().split(",") if p not in granted]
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
        st.session_state.user_token = user_token
        st.session_state.fb_error = None
    except requests.RequestException as e:
        st.session_state.fb_error = explain_error(exc=e)
    except (KeyError, ValueError):
        st.session_state.fb_error = "Unexpected response from Meta during connection."


def disconnect():
    _drop_video()
    for k in ("pages", "page_id", "published", "user_token"):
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



def _db():
    return cfg("HISTORY_DB_PATH", "history.db")


def _drop_video():
    v = st.session_state.get("vid")
    if v:
        try:
            os.remove(v["path"])
        except OSError:
            pass
    for k in ("vid", "analysis", "vdone", "vresult"):
        st.session_state.pop(k, None)


def _replace_video():
    _drop_video()
    st.session_state.vup_n = st.session_state.get("vup_n", 0) + 1


def _fill_seo(seo):
    st.session_state.update(vt_ai=seo["title"], vt_desc=seo["description"], vt_tags=" ".join(seo["hashtags"]),
                            vt_kw=", ".join(seo["keywords"]), vt_cta=seo["cta"])


def video_section(pages):
    st.subheader("Facebook Video Publisher")
    if not pages:
        st.info("Connect a Facebook Page above to publish videos.")
        return
    page_id = st.session_state.page_id
    page = pages[page_id]
    up = st.file_uploader("Drag and drop a video here, or browse your computer", type=VIDEO_TYPES,
                          key=f"vup{st.session_state.get('vup_n', 0)}")
    vid = st.session_state.get("vid")
    if up is None:
        if vid:
            _drop_video()
        vid = None
    elif not vid or vid["id"] != up.file_id:
        _drop_video()
        if up.size > MAX_VIDEO_MB * 1024 * 1024:
            st.error(f"File is larger than {MAX_VIDEO_MB} MB.")
            return
        fd, path = tempfile.mkstemp(suffix=os.path.splitext(up.name)[1].lower(), prefix="fbvid_")
        with os.fdopen(fd, "wb") as f:
            shutil.copyfileobj(up, f)
        st.session_state.vid = {"id": up.file_id, "name": up.name, "path": path, "size": up.size,
                                "duration": va.probe_duration(path), "fp": va.fingerprint(path)}
        vid = st.session_state.vid
    if not vid:
        st.caption("Upload a video to begin. Nothing is sent to Facebook until you click Publish.")
        return

    c1, c2 = st.columns([2, 3])
    with c1:
        st.video(vid["path"])
    with c2:
        d = vid["duration"]
        st.markdown(f"**File:** {html.escape(vid['name'])}  \n**Size:** {vid['size'] / 1048576:.1f} MB  \n"
                    f"**Duration:** {f'{int(d // 60)}:{int(d % 60):02d}' if d else 'unknown'}")
        if d is None:
            st.warning("Could not read this file's details. It may be unsupported; Meta may reject it.")
        st.button("Remove / replace video", on_click=_replace_video)
        st.text_input("Enter Your Original Video Title", key="vtitle")
    title = st.session_state.get("vtitle", "").strip()
    gkey = cfg("GROQ_API_KEY")

    if st.button("Analyze & Generate SEO", type="primary", use_container_width=True):
        if not title:
            st.warning("Please enter your original video title first.")
        else:
            with st.status("Analyzing video...", expanded=True) as s:
                st.write("Extracting frames and audio, then analyzing...")
                an = va.analyze_video(vid["path"], vid["duration"], gkey,
                                      cfg("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
                                      cfg("GROQ_STT_MODEL", "whisper-large-v3-turbo"))
                st.session_state.analysis = an
                st.write("Generating SEO metadata...")
                try:
                    _fill_seo(va.generate_facebook_video_seo(title, an, gkey))
                    s.update(label="Analysis complete", state="complete")
                except Exception as e:
                    s.update(label="SEO generation failed", state="error")
                    st.error(f"SEO generation failed ({type(e).__name__}). Try again.")
    an = st.session_state.get("analysis")
    if an:
        for line in an["status"]:
            st.caption(line)
    if "vt_ai" not in st.session_state:
        return

    st.markdown("#### Review & edit metadata")
    st.text_input("Original title", value=title, disabled=True)
    st.text_input("AI-optimized title", key="vt_ai")
    st.text_area("Description", key="vt_desc", height=180)
    k1, k2 = st.columns(2)
    k1.text_input("Hashtags (added to the description)", key="vt_tags")
    k2.text_input("Keywords (internal guidance only, not sent to Facebook)", key="vt_kw")
    st.text_input("Call to action", key="vt_cta")
    final = va.compose_description(st.session_state.vt_desc, st.session_state.vt_cta, st.session_state.vt_tags)

    thumb, frames = None, (an or {}).get("frames", [])
    opts = ["Let Facebook choose"] + [f"Frame {i + 1}" for i in range(len(frames))] + ["Upload custom image"]
    choice = st.radio("Thumbnail", opts, horizontal=True)
    if frames:
        for col, fr, i in zip(st.columns(len(frames)), frames, range(len(frames))):
            col.image(fr, caption=f"Frame {i + 1}")
    if choice.startswith("Frame"):
        thumb = frames[int(choice.split()[1]) - 1]
    elif choice == "Upload custom image":
        u = st.file_uploader("Custom thumbnail (JPG/PNG)", type=["jpg", "jpeg", "png"], key="vthumbup")
        if u:
            thumb = u.getvalue()
            st.image(thumb, width=240)

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Generate SEO Again", use_container_width=True, disabled=not (title and an)):
        try:
            with st.spinner("Regenerating..."):
                _fill_seo(va.generate_facebook_video_seo(title, an, gkey))
            st.rerun()
        except Exception as e:
            st.error(f"SEO generation failed ({type(e).__name__}).")
    with b2.popover("Copy Description", use_container_width=True):
        st.code(final or " ", language=None)
    with b3.popover("Copy Hashtags", use_container_width=True):
        st.code(st.session_state.vt_tags or " ", language=None)
    with b4.popover("Preview Video", use_container_width=True):
        st.video(vid["path"])
    st.text_area("Final description sent to Facebook", value=final, height=150, disabled=True)

    ftitle = st.session_state.vt_ai.strip() or title
    reenc = st.checkbox("Convert to Facebook-safe MP4 (H.264/AAC) before upload: slower, but fixes most upload errors", value=False)
    dup = va.find_duplicate(_db(), vid["fp"], page_id)
    ok = True
    if dup:
        st.warning(f"This video was already sent to this Page on {dup}.")
        ok = st.checkbox("Publish it again anyway")
    if st.button("Publish Video to Facebook", type="primary", use_container_width=True,
                 disabled=bool(st.session_state.get("vdone")) or not ok or not ftitle):
        bar = st.progress(0.0, text="Uploading video to Meta...")
        res, err = va.publish_facebook_video(
            path=vid["path"], title=ftitle, description=final, page_id=page_id, page_token=page["token"],
            user_token=st.session_state.get("user_token"), app_id=cfg("META_APP_ID"), thumb=thumb, reencode=reenc, graph=graph,
            proof=proof, explain=explain_error,
            on_progress=lambda f: bar.progress(min(f, 1.0), text=f"Uploading to Meta... {int(f * 100)}%"))
        bar.empty()
        base = dict(title=ftitle, page_name=page["name"], page_id=page_id, fingerprint=vid["fp"],
                    published_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
        if err:
            st.error(err)
            if "code 6000" in err or "[0/4" in err:
                st.caption("Meta could not process the video file. Tick the 'Convert to Facebook-safe MP4' box above and publish again.")
            else:
                st.caption("If this is a permission error: set META_EXTRA_SCOPES to publish_video, reconnect, and note that publishing for "
                           "people without an app role needs Advanced Access via Meta App Review.")
            va.save_history(_db(), video_id="", url="", status="Failed", **base)
            if "code 190" in err:
                disconnect()
        else:
            res.update(title=ftitle, page=page["name"])
            st.session_state.vresult, st.session_state.vdone = res, True
            va.save_history(_db(), video_id=res["video_id"], url=res["url"], status=res["status"], **base)
    r = st.session_state.get("vresult")
    if r:
        if r["status"] == "Published":
            st.success("Video published successfully!")
        else:
            st.info("Facebook accepted the video and is still processing it. It goes live automatically when processing finishes.")
        if r.get("note"):
            st.warning(r["note"])
        st.markdown(f"**Title:** {html.escape(r['title'])}  \n**Page:** {html.escape(r['page'])}  \n**Video ID:** `{r['video_id']}`  \n"
                    f"**Status:** {r['status']}  \n**Time:** {r['time']}")
        st.link_button("View Published Video", r["url"])


def history_section(pages):
    st.subheader("Publishing History")
    if not pages:
        st.info("Connect a Facebook Page to see its video publishing history.")
        return
    rows = va.load_history(_db(), list(pages))
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True,
                     column_config={"URL": st.column_config.LinkColumn("URL")})
    else:
        st.caption("No videos published yet.")
    st.caption("History is stored in a local SQLite file (no tokens). On Streamlit Community Cloud this file resets when the app restarts.")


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

    tab_text, tab_video, tab_hist = st.tabs(["📝 Text Post", "🎬 Video Publisher", "🗂️ History"])
    with tab_video:
        video_section(pages)
    with tab_hist:
        history_section(pages)
    with tab_text:
        text_post_section(pages)


def text_post_section(pages):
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
