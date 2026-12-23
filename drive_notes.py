#!/usr/bin/env python3
"""
drive_notes.py
==============
Upload Saty notes (and their screenshots) from Pi 2 to the user's own Google
Drive, as the user, with the narrow `drive.file` scope: this app can only see
files and folders IT created, nothing else in the Drive.

Files stay OUT of the public repo. Secrets live only on Pi 2:
  ~/.config/myTrading/pi2-drive-oauth.json   OAuth client (Desktop app)
  ~/.config/myTrading/pi2-drive-token.json   the user's sign-in (written here)
  ~/.config/myTrading/pi2-drive-folders.json folder ids this app created

    .venv/bin/python drive_notes.py login            # once (and if it expires)
    .venv/bin/python drive_notes.py sync             # ~/SATY/* -> Drive, new/changed only
    .venv/bin/python drive_notes.py prune            # Bin Drive slides deleted on Pi 2
    .venv/bin/python drive_notes.py rename VIDEOS YOUTUBE
    .venv/bin/python drive_notes.py upload ~/SATY/SATY-NOTES/2026-12-14
    .venv/bin/python drive_notes.py upload ~/SATY/SATY-NOTES/2026-12-14 --replace
    .venv/bin/python drive_notes.py mkdir YOUTUBE         # another top folder
    .venv/bin/python drive_notes.py upload ~/SATY/LESSONS/01-vix-pivot --root LESSONS
    .venv/bin/python drive_notes.py upload ~/SATY/KNOWLEDGE/topic.md --root KNOWLEDGE

`upload` puts the folder under "SATY-NOTES/<folder name>/" (or --root NAME:
"NAME/<folder name>/", e.g. YOUTUBE or LESSONS) in My Drive
(the user can move SATY-NOTES into any folder; access follows it). Markdown
files become Google Docs; everything else is uploaded as is. A file whose
name is already there is skipped, so re-running is safe; with --replace,
an existing file of the same name is moved to Drive's trash and uploaded
again (to update a notes doc).

The OAuth app is in Google's "Testing" mode, so the sign-in expires after
7 days; `upload` then says to run `login` again. Never prints a secret.
"""
import json
import mimetypes
import os
import sys
from pathlib import Path

CFG = Path.home() / ".config" / "myTrading"
CLIENT = CFG / "pi2-drive-oauth.json"
TOKEN = CFG / "pi2-drive-token.json"
FOLDERS = CFG / "pi2-drive-folders.json"
SCOPES = ["https://www.googleapis.com/auth/drive.file"]
ROOT_NAME = "SATY-NOTES"
REDIRECT = "http://localhost:8765/"
API = "https://www.googleapis.com/drive/v3/files"
UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"
DOC_MIME = "application/vnd.google-apps.document"


def _write_private(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def login():
    from google_auth_oauthlib.flow import Flow
    os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")   # localhost redirect
    flow = Flow.from_client_secrets_file(str(CLIENT), scopes=SCOPES,
                                         redirect_uri=REDIRECT)
    url, _ = flow.authorization_url(access_type="offline", prompt="consent")
    print("\n1. Open this link in your browser and click Allow:\n")
    print(url)
    print("\n2. The browser then shows an error page (localhost) - that is expected.")
    print("   Copy the WHOLE address from the address bar and paste it here.\n")
    resp = input("Pasted address: ").strip()
    flow.fetch_token(authorization_response=resp)
    _write_private(TOKEN, flow.credentials.to_json())
    print(f"\nSigned in. Saved to {TOKEN} (owner-only).")


def _session():
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import AuthorizedSession, Request
    if not TOKEN.exists():
        sys.exit("Not signed in yet: run  .venv/bin/python drive_notes.py login")
    creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES)
    if not creds.valid:
        try:
            creds.refresh(Request())
        except Exception as e:                               # noqa: BLE001
            sys.exit(f"Sign-in expired ({type(e).__name__}). Run: "
                     ".venv/bin/python drive_notes.py login")
        _write_private(TOKEN, creds.to_json())
    return AuthorizedSession(creds)


def _ok(r):
    if r.status_code >= 300:
        sys.exit(f"Drive error {r.status_code}: {r.text[:300]}")
    return r.json()


def _find(s, name, parent):
    q = (f"name = '{name.replace(chr(39), chr(92) + chr(39))}' and "
         f"'{parent}' in parents and trashed = false")
    r = _ok(s.get(API, params={"q": q, "fields": "files(id,name)"}))
    return r["files"][0]["id"] if r["files"] else None


def _folder(s, name, parent=None):
    meta = {"name": name, "mimeType": FOLDER_MIME}
    if parent:
        meta["parents"] = [parent]
    return _ok(s.post(API, json=meta, params={"fields": "id"}))["id"]


def _root(s, name=ROOT_NAME):
    ids = json.loads(FOLDERS.read_text()) if FOLDERS.exists() else {}
    fid = ids.get(name)
    if fid:
        r = s.get(f"{API}/{fid}", params={"fields": "id,trashed"})
        if r.status_code == 200 and not r.json().get("trashed"):
            return fid
    fid = _folder(s, name)
    ids[name] = fid
    _write_private(FOLDERS, json.dumps(ids, indent=1))
    print(f"Created '{name}' in My Drive (move it into your SATY folder).")
    return fid


DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _skip(path: Path) -> bool:
    """A NOTES.md with a NOTES.docx beside it: upload only the .docx (it has
    the slide images; both would become a Google Doc called NOTES)."""
    return path.suffix.lower() == ".md" and path.with_suffix(".docx").exists()


def _upload_file(s, path: Path, parent: str, replace: bool = False):
    is_md = path.suffix.lower() in (".md", ".docx")      # both become Google Docs
    name = path.stem if is_md else path.name
    old = _find(s, name, parent)
    if old and not replace:
        print(f"  skip (already there): {name}")
        return
    if old:
        _ok(s.patch(f"{API}/{old}", json={"trashed": True}, params={"fields": "id"}))
        print(f"  old copy moved to trash: {name}")
    meta = {"name": name, "parents": [parent]}
    media_type = (DOCX_MIME if path.suffix.lower() == ".docx" else
                  "text/markdown" if is_md else
                  mimetypes.guess_type(path.name)[0] or "application/octet-stream")
    if is_md:
        meta["mimeType"] = DOC_MIME
    boundary = "drive_notes_boundary"
    body = (f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
            f"{json.dumps(meta)}\r\n--{boundary}\r\nContent-Type: {media_type}\r\n\r\n"
            ).encode() + path.read_bytes() + f"\r\n--{boundary}--".encode()
    r = s.post(UPLOAD, params={"uploadType": "multipart", "fields": "id"}, data=body,
               headers={"Content-Type": f"multipart/related; boundary={boundary}"})
    if r.status_code >= 300 and path.suffix.lower() == ".md":   # import refused -> plain text
        meta.pop("mimeType")
        return _upload_file_plain(s, path, parent, meta)
    _ok(r)
    print(f"  uploaded: {name}{' (Google Doc)' if is_md else ''}")


def _upload_file_plain(s, path, parent, meta):
    boundary = "drive_notes_boundary"
    meta["name"] = path.name
    body = (f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
            f"{json.dumps(meta)}\r\n--{boundary}\r\nContent-Type: text/plain\r\n\r\n"
            ).encode() + path.read_bytes() + f"\r\n--{boundary}--".encode()
    _ok(s.post(UPLOAD, params={"uploadType": "multipart", "fields": "id"}, data=body,
               headers={"Content-Type": f"multipart/related; boundary={boundary}"}))
    print(f"  uploaded: {path.name} (plain text)")


def upload(src: str, replace: bool = False, root_name: str = ROOT_NAME):
    src_p = Path(src).expanduser()
    if src_p.is_file():                  # a single file goes straight into the root
        s = _session()
        print(f"{root_name}/")
        _upload_file(s, src_p, _root(s, root_name), replace)
        print("Done.")
        return
    if not src_p.is_dir():
        sys.exit(f"Not a folder: {src_p}")
    s = _session()
    root = _root(s, root_name)

    def walk(d: Path, parent: str):
        for p in sorted(d.iterdir()):
            if p.name.startswith("."):
                continue
            if p.is_dir():
                sub = _find(s, p.name, parent) or _folder(s, p.name, parent)
                print(f" {p.name}/")
                walk(p, sub)
            elif not _skip(p):
                _upload_file(s, p, parent, replace)

    day = _find(s, src_p.name, root) or _folder(s, src_p.name, root)
    print(f"{root_name}/{src_p.name}/")
    walk(src_p, day)
    print("Done.")


LOCAL_ROOT = Path.home() / "SATY"     # ~/SATY/<TOP>/... mirrors Drive <TOP>/...


def rename(old: str, new: str):
    """Rename a top folder this app created (e.g. VIDEOS -> YOUTUBE)."""
    s = _session()
    ids = json.loads(FOLDERS.read_text()) if FOLDERS.exists() else {}
    if old not in ids:
        sys.exit(f"No folder '{old}' made by this app (have: {', '.join(ids)})")
    if new in ids:
        sys.exit(f"'{new}' already exists")
    _ok(s.patch(f"{API}/{ids[old]}", json={"name": new}, params={"fields": "id"}))
    ids[new] = ids.pop(old)
    _write_private(FOLDERS, json.dumps(ids, indent=1))
    print(f"Renamed '{old}' to '{new}' in Drive.")


def _drive_time(s, fid):
    from datetime import datetime
    r = _ok(s.get(f"{API}/{fid}", params={"fields": "modifiedTime"}))
    return datetime.fromisoformat(r["modifiedTime"].replace("Z", "+00:00")).timestamp()


def _slides_not_ready(d: Path) -> bool:
    """A video's slides/ while it has no NOTES.docx yet: its duplicate frames
    are still to be removed, so hold them back (Drive copies are only
    replaced, never deleted, by sync)."""
    return (d.name == "slides" and d.parent.name.startswith("Video ")
            and not (d.parent / "NOTES.docx").exists())


def _children(s, parent):
    out, token = [], None
    while True:
        params = {"q": f"'{parent}' in parents and trashed = false",
                  "fields": "nextPageToken,files(id,name)", "pageSize": 1000}
        if token:
            params["pageToken"] = token
        r = _ok(s.get(API, params=params))
        out += r["files"]
        token = r.get("nextPageToken")
        if not token:
            return out


def prune(local_root: Path = LOCAL_ROOT):
    """Move to Drive's Bin the slides of YOUTUBE/<video>/slides/ (and
    YOUTUBE/TRADES/slides/) that are no longer on Pi 2: duplicate frames
    removed after an upload. Touches nothing else; restorable for 30 days."""
    s = _session()
    yt = _root(s, "YOUTUBE")
    n = 0
    for v in sorted(p for p in (local_root / "YOUTUBE").iterdir() if p.is_dir()):
        local = v / "slides"
        if not local.is_dir():
            continue
        vid = _find(s, v.name, yt)
        sid = vid and _find(s, "slides", vid)
        if not sid:
            continue
        keep = {p.name for p in local.iterdir()}
        for f in _children(s, sid):
            if f["name"] not in keep:
                _ok(s.patch(f"{API}/{f['id']}", json={"trashed": True},
                            params={"fields": "id"}))
                print(f"YOUTUBE/{v.name}/slides/  to Bin: {f['name']}")
                n += 1
    print(f"Moved {n} old slide(s) to Drive's Bin.")


def sync(local_root: Path = LOCAL_ROOT):
    """Copy ~/SATY/<TOP>/... to Drive <TOP>/...: new files are uploaded, and
    a file is replaced only when the Pi 2 copy is newer than Drive's."""
    s = _session()
    tops = sorted(p for p in local_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    counts = {"new": 0, "updated": 0, "same": 0}

    def walk(d: Path, parent: str, label: str):
        for p in sorted(d.iterdir()):
            if p.name.startswith("."):
                continue
            if p.is_dir():
                if _slides_not_ready(p):
                    continue
                sub = _find(s, p.name, parent) or _folder(s, p.name, parent)
                walk(p, sub, f"{label}/{p.name}")
                continue
            if _skip(p):
                continue
            name = p.stem if p.suffix.lower() in (".md", ".docx") else p.name
            old = _find(s, name, parent)
            if old and _drive_time(s, old) >= p.stat().st_mtime:
                counts["same"] += 1
                continue
            print(f"{label}/", end="")
            _upload_file(s, p, parent, replace=True)
            counts["updated" if old else "new"] += 1

    for top in tops:
        walk(top, _root(s, top.name), top.name)
    print(f"Synced {', '.join(t.name for t in tops)}: {counts['new']} new, "
          f"{counts['updated']} updated, {counts['same']} already up to date.")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "login":
        login()
    elif len(sys.argv) >= 2 and sys.argv[1] == "sync":
        sync()
    elif len(sys.argv) >= 2 and sys.argv[1] == "prune":
        prune()
    elif len(sys.argv) >= 4 and sys.argv[1] == "rename":
        rename(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 3 and sys.argv[1] == "mkdir":
        _root(_session(), sys.argv[2])
        print(f"'{sys.argv[2]}' is ready.")
    elif len(sys.argv) >= 3 and sys.argv[1] == "upload":
        rest = sys.argv[3:]
        root_name = rest[rest.index("--root") + 1] if "--root" in rest[:-1] else ROOT_NAME
        upload(sys.argv[2], replace="--replace" in rest, root_name=root_name)
    else:
        sys.exit(__doc__)
