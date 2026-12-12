"""Video analysis (ffmpeg + Groq vision/STT), SEO generation, Meta video publishing, SQLite history."""
import base64, hashlib, json, mimetypes, os, re, sqlite3, subprocess, tempfile, time
from contextlib import closing
from datetime import datetime, timezone

import requests

TEXT_MODEL = "openai/gpt-oss-120b"
N_FRAMES = 5

SEO_PROMPT = """You are a Facebook video SEO specialist. Using the creator's ORIGINAL TITLE and the extracted VIDEO CONTEXT, return ONLY a JSON object:
{"title": str, "description": str, "hashtags": [str], "keywords": [str], "cta": str}
Rules:
- title: concise (under 90 chars), natural search keywords, keeps the exact meaning of the original title. No misleading clickbait.
- description: 2-4 short paragraphs. Strong first sentence, accurately describes the video, weaves in search terms naturally. Do NOT include hashtags or the CTA inside it.
- hashtags: 5-10, topic-specific, mix of broad and niche, no duplicates, no unrelated trending tags.
- keywords: 5-10 search phrases (internal guidance only).
- cta: one natural call to action matching the content.
- Only state facts supported by the title, transcript or visual description. If context is missing, rely on the title and do not invent details.
No markdown, no text outside the JSON."""


# ---------- ffmpeg helpers ----------
def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_duration(path):
    try:
        r = subprocess.run([_ffmpeg(), "-i", path], capture_output=True, text=True, timeout=60)
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
        return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None
    except Exception:
        return None


def fingerprint(path):
    h, size = hashlib.sha256(), os.path.getsize(path)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(4 << 20))
        if size > 8 << 20:
            f.seek(-(4 << 20), 2)
            h.update(f.read())
    return h.hexdigest()


def _frames(path, duration):
    out = []
    with tempfile.TemporaryDirectory() as d:
        for i in range(N_FRAMES):
            t = duration * (i + 0.5) / N_FRAMES if duration else i * 2
            f = os.path.join(d, f"f{i}.jpg")
            subprocess.run([_ffmpeg(), "-y", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                            "-vf", "scale='min(960,iw)':-2", "-q:v", "3", f], capture_output=True, timeout=180)
            if os.path.exists(f):
                out.append(open(f, "rb").read())
    return out


def _audio(path):
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.mp3")
        r = subprocess.run([_ffmpeg(), "-y", "-i", path, "-t", "900", "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", f],
                           capture_output=True, timeout=900)
        if r.returncode != 0 or not os.path.exists(f) or os.path.getsize(f) < 2000:
            return None
        return open(f, "rb").read()


# ---------- analysis ----------
def analyze_video(path, duration, groq_key, vision_model, stt_model):
    """Returns {frames, visual, transcript, status}. Never claims analysis that did not happen."""
    from groq import Groq
    client = Groq(api_key=groq_key, timeout=120)
    res = {"frames": [], "visual": "", "transcript": "", "status": []}
    try:
        res["frames"] = _frames(path, duration)
    except Exception:
        pass
    if not res["frames"]:
        res["status"].append("⚠️ Could not extract frames: visual analysis unavailable.")
    else:
        try:
            parts = [{"type": "text", "text": "These frames were sampled in order from one video. Describe factually what is visible "
                      "(subjects, setting, actions, readable on-screen text). Do not guess beyond what you see. Max 150 words."}]
            for fr in res["frames"]:
                parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(fr).decode()}})
            r = client.chat.completions.create(model=vision_model, temperature=0.2, max_tokens=500,
                                               messages=[{"role": "user", "content": parts}])
            res["visual"] = (r.choices[0].message.content or "").strip()
            res["status"].append(f"✅ Visual analysis done ({len(res['frames'])} frames, model {vision_model}).")
        except Exception as e:
            res["status"].append(f"⚠️ Visual analysis failed ({type(e).__name__}); check GROQ_VISION_MODEL.")
    try:
        audio = _audio(path)
    except Exception:
        audio = None
    if not audio:
        res["status"].append("⚠️ No usable audio track: speech transcription skipped.")
    else:
        try:
            t = client.audio.transcriptions.create(file=("audio.mp3", audio), model=stt_model, response_format="text")
            res["transcript"] = (t if isinstance(t, str) else getattr(t, "text", "")).strip()[:6000]
            res["status"].append("✅ Speech transcribed." if res["transcript"] else "ℹ️ Audio found but no speech detected.")
        except Exception as e:
            res["status"].append(f"⚠️ Transcription failed ({type(e).__name__}); check GROQ_STT_MODEL.")
    if not res["visual"] and not res["transcript"]:
        res["status"].append("ℹ️ No video context was extracted. SEO is based on your title only.")
    return res


# ---------- SEO ----------
def _tags(items):
    seen, out = set(), []
    for t in items or []:
        t = "#" + re.sub(r"\W", "", str(t).lstrip("#"))
        if len(t) > 1 and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:10]


def generate_facebook_video_seo(original_title, analysis, groq_key):
    from groq import Groq
    ctx = (f"ORIGINAL TITLE: {original_title}\n\nVISUAL DESCRIPTION: {analysis.get('visual') or 'unavailable'}\n\n"
           f"TRANSCRIPT: {analysis.get('transcript') or 'unavailable'}")
    r = Groq(api_key=groq_key, timeout=90).chat.completions.create(
        model=TEXT_MODEL, temperature=0.6, max_tokens=4000,
        messages=[{"role": "system", "content": SEO_PROMPT}, {"role": "user", "content": ctx}])
    m = re.search(r"\{.*\}", r.choices[0].message.content or "", re.S)
    d = json.loads(m.group(0))
    return {"title": str(d.get("title", original_title)).strip(), "description": str(d.get("description", "")).strip(),
            "hashtags": _tags(d.get("hashtags")), "keywords": [str(k).strip() for k in d.get("keywords", [])][:10],
            "cta": str(d.get("cta", "")).strip()}


def compose_description(desc, cta, hashtags):
    tags = " ".join(_tags(re.split(r"[\s,]+", hashtags or "")))
    return "\n\n".join(p for p in (desc.strip(), cta.strip(), tags) if p)


# ---------- publishing ----------
class _Prog:
    """File-like body: gives requests a Content-Length and reports progress while streaming."""
    def __init__(self, path, offset, cb):
        self.f, self.total, self.pos, self.cb = open(path, "rb"), os.path.getsize(path), offset, cb
        self.f.seek(offset)
        self.n = self.total - offset

    def __len__(self):
        return self.n

    def read(self, size=-1):
        b = self.f.read(size if size and size > 0 else 1 << 20)
        self.pos += len(b)
        self.cb(self.pos / self.total)
        return b

    def __iter__(self):
        return iter(lambda: self.read(1 << 20), b"")

    def close(self):
        self.f.close()


def _publish(*, path, title, description, page_id, page_token, user_token, app_id, thumb,
                           graph, proof, explain, on_progress):
    """Resumable Upload API -> POST /{page-id}/videos. Returns (result, error). The final publish POST is never retried."""
    bearer = {"Authorization": f"Bearer {page_token}"}
    E = lambda stage, **kw: f"[{stage}] " + explain(**kw)
    try:  # token validation
        v = requests.get(graph(page_id), params={"fields": "id,name", "appsecret_proof": proof(page_token)}, headers=bearer, timeout=20)
    except requests.RequestException as e:
        return None, E("1/4 token check", exc=e)
    if not v.ok:
        return None, E("1/4 token check", resp=v)

    size, ftype = os.path.getsize(path), "video/mp4"
    session = tok = last_resp = last_exc = None
    for t in [x for x in (user_token, page_token) if x]:  # docs specify a user token; fall back to the Page token
        for _ in range(2):
            try:
                r = requests.post(graph(f"{app_id}/uploads"), timeout=30, params={
                    "file_name": os.path.basename(path), "file_length": size, "file_type": ftype,
                    "access_token": t, "appsecret_proof": proof(t)})
            except requests.RequestException as e:
                last_exc = e
                time.sleep(2)
                continue
            if r.ok and r.json().get("id"):
                session, tok = r.json()["id"], t
            else:
                last_resp = r
            break
        if session:
            break
    if not session:
        return None, (E("2/4 start upload session", resp=last_resp) if last_resp is not None else E("2/4 start upload session", exc=last_exc))

    hdr = lambda off: {"Authorization": f"OAuth {tok}", "file_offset": str(off)}
    handle, offset = None, 0
    for attempt in range(4):  # resumable: after a network failure, ask Meta for the offset and continue
        body = _Prog(path, offset, on_progress)
        try:
            r = requests.post(graph(session), headers=hdr(offset), params={"appsecret_proof": proof(tok)}, data=body, timeout=(15, 1800))
        except requests.RequestException as e:
            body.close()
            if attempt == 3:
                return None, E("3/4 file transfer", exc=e)
            time.sleep(3 * (attempt + 1))
            try:
                q = requests.get(graph(session), headers=hdr(0), params={"appsecret_proof": proof(tok)}, timeout=30)
                offset = int(q.json().get("file_offset", offset)) if q.ok else offset
            except (requests.RequestException, ValueError):
                pass
            continue
        body.close()
        if not r.ok:
            return None, E("3/4 file transfer", resp=r)
        handle = r.json().get("h")
        break
    if not handle:
        return None, "Upload to Meta did not return a file handle, so nothing was published."

    try:  # final publish: not retried, to avoid duplicate videos
        r = requests.post(graph(f"{page_id}/videos").replace("https://graph.facebook.com", "https://graph-video.facebook.com", 1), timeout=120, data={
            "access_token": page_token, "appsecret_proof": proof(page_token), "title": title[:255],
            "description": description, "fbuploader_video_file_chunk": handle, "published": "true"})
    except requests.RequestException:
        return None, ("Network error while finishing the publish request. The video may or may not have been published: "
                      "check your Page's video library before trying again.")
    if not r.ok:
        return None, E("4/4 publish video", resp=r)
    video_id = r.json().get("id")
    if not video_id:
        return None, "Meta did not return a video ID, so publication could not be confirmed."

    note = None
    if thumb:
        try:
            ct = "image/png" if thumb[:4] == b"\x89PNG" else "image/jpeg"
            tr = requests.post(graph(f"{video_id}/thumbnails"), timeout=60, files={"source": ("thumbnail", thumb, ct)},
                               data={"is_preferred": "true", "access_token": page_token, "appsecret_proof": proof(page_token)})
            if not tr.ok:
                note = "Video was accepted, but the thumbnail was not applied. " + explain(resp=tr)
        except requests.RequestException:
            note = "Video was accepted, but the thumbnail upload hit a network error."

    status, link = "Processing", f"https://www.facebook.com/watch/?v={video_id}"
    for _ in range(10):
        try:
            g = requests.get(graph(video_id), params={"fields": "permalink_url,status", "appsecret_proof": proof(page_token)}, headers=bearer, timeout=20)
        except requests.RequestException:
            break
        if g.ok:
            j = g.json()
            pl = j.get("permalink_url")
            if pl:
                link = pl if pl.startswith("http") else "https://www.facebook.com" + pl
            vs = (j.get("status") or {}).get("video_status")
            if vs == "ready":
                status = "Published"
                break
            if vs == "error":
                return None, f"Meta accepted the upload (video {video_id}) but processing failed. Check the file's format and codec."
        time.sleep(3)
    return {"video_id": video_id, "url": link, "status": status, "note": note,
            "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}, None


def _to_mp4(path):
    out = path.rsplit(".", 1)[0] + "_fb.mp4"
    try:
        r = subprocess.run([_ffmpeg(), "-y", "-i", path, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out], capture_output=True, timeout=3600)
    except Exception:
        return None
    return out if r.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 1000 else None


def publish_facebook_video(**kw):
    """Meta's Resumable Upload API accepts MP4 only, so other formats (or reencode=True) are converted to H.264/AAC MP4 first."""
    reencode, path, tmp = kw.pop("reencode", False), kw["path"], None
    try:
        if reencode or not path.lower().endswith(".mp4"):
            tmp = _to_mp4(path)
            if not tmp:
                return None, "[0/4 convert] Could not convert the video to MP4. Try a different file or export it as MP4 (H.264/AAC)."
            kw["path"] = tmp
        return _publish(**kw)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


# ---------- history (SQLite, no tokens stored) ----------
def _conn(db):
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, page_name TEXT, page_id TEXT,"
              " published_at TEXT, video_id TEXT, url TEXT, status TEXT, fingerprint TEXT)")
    return c


def save_history(db, **r):
    try:
        with closing(_conn(db)) as c, c:
            c.execute("INSERT INTO history(title,page_name,page_id,published_at,video_id,url,status,fingerprint) "
                      "VALUES(:title,:page_name,:page_id,:published_at,:video_id,:url,:status,:fingerprint)", r)
        return True
    except sqlite3.Error:
        return False


def find_duplicate(db, fp, page_id):
    try:
        with closing(_conn(db)) as c:
            row = c.execute("SELECT published_at FROM history WHERE fingerprint=? AND page_id=? AND status!='Failed' LIMIT 1", (fp, page_id)).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None


def load_history(db, page_ids):
    if not page_ids:
        return []
    try:
        with closing(_conn(db)) as c:
            rows = c.execute(f"SELECT title,page_name,published_at,video_id,url,status FROM history WHERE page_id IN "
                             f"({','.join('?' * len(page_ids))}) ORDER BY id DESC LIMIT 200", list(page_ids)).fetchall()
        return [dict(zip(("Title", "Page", "Published", "Video ID", "URL", "Status"), r)) for r in rows]
    except sqlite3.Error:
        return []
