#!/usr/bin/env python3
"""Mirror this GitHub repo to AtomGit (main branch, tags, releases, description).

Runs from GitHub Actions (.github/workflows/atomgit-mirror.yml) or by hand:
  ATOMGIT_TOKEN=... python3 .github/atomgit-mirror.py [--dry-run]

Modes (set by env MIRROR_MODE):
  ff     - AtomGit main must be an ancestor of GitHub main; plain fast-forward.
  replay - AtomGit history was rewritten once (sensitive file removed). GitHub
           commits are replayed onto the rewritten base with identical tree,
           author, committer, dates and message, so the result is deterministic
           and idempotent. Anchors map rewritten GitHub commits to AtomGit ones.
Never force-pushes. Existing AtomGit tags and releases are never modified.
"""
import json, os, subprocess, sys, tempfile, urllib.request, urllib.error

GH_REPO = os.environ["GH_REPO"]                  # e.g. opusceo/ascend-diffrast
AG_REPO = os.environ["AG_REPO"]                  # e.g. gcw_NydHJIdP/ascend-diffrast
MODE = os.environ.get("MIRROR_MODE", "ff")
ANCHORS = dict(p.split(":") for p in os.environ.get("MIRROR_ANCHORS", "").split() if p)
FORBIDDEN_PATHS = [p for p in os.environ.get("MIRROR_FORBIDDEN_PATHS", "").split() if p]
FORBIDDEN_TEXT = [p for p in os.environ.get("MIRROR_FORBIDDEN_TEXT", "").split() if p]
TOKEN = os.environ["ATOMGIT_TOKEN"].strip()
GH_TOKEN = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
DRY = "--dry-run" in sys.argv
if MODE == "replay" and not (FORBIDDEN_PATHS and FORBIDDEN_TEXT):
    sys.exit("ERROR: replay mode requires MIRROR_FORBIDDEN_PATHS and MIRROR_FORBIDDEN_TEXT (repo secrets)")
API = "https://api.atomgit.com/api/v5"


def die(msg):
    print("ERROR: " + msg.replace(TOKEN, "***"), file=sys.stderr)
    sys.exit(1)


def git(*args, inp=None, check=True):
    r = subprocess.run(["git", *args], input=inp, capture_output=True)
    if check and r.returncode != 0:
        die("git %s failed: %s" % (args[0], r.stderr.decode(errors="replace")))
    return r.stdout if inp is not None else r.stdout.decode(errors="replace").strip()


def http(method, url, token=None, data=None, auth="Bearer"):
    req = urllib.request.Request(url, method=method)
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", "atomgit-mirror")
    if token:
        req.add_header("Authorization", "%s %s" % (auth, token))
    if data is not None:
        req.add_header("Content-Type", "application/json")
        req.data = json.dumps(data).encode()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode()
            return json.loads(body) if body else None
    except urllib.error.HTTPError as e:
        die("%s %s -> HTTP %s: %s" % (method, url.split("?")[0], e.code, e.read().decode(errors="replace")[:300]))


def check_text(what, text):
    for bad in FORBIDDEN_TEXT:
        if bad in (text or ""):
            die("forbidden text %r found in %s; refusing to mirror" % (bad, what))


work = tempfile.mkdtemp(prefix="atomgit-mirror-")
os.chdir(work)
git("init", "-q", "--bare")
gh_url = "https://github.com/%s.git" % GH_REPO
ag_url = "https://oauth2:%s@atomgit.com/%s.git" % (TOKEN, AG_REPO)
git("fetch", "-q", "--no-tags", gh_url, "+refs/heads/main:refs/gh/main", "+refs/tags/*:refs/ghtags/*")
git("fetch", "-q", "--no-tags", ag_url, "+refs/heads/*:refs/ag/heads/*", "+refs/tags/*:refs/agtags/*")

ag_main = git("rev-parse", "-q", "--verify", "refs/ag/heads/main", check=False) or None
ag_known = set(git("rev-list", "--exclude=refs/gh/*", "--exclude=refs/ghtags/*", "--all").split())

mapping = {}


def rewrite_commit(sha):
    raw = git("cat-file", "commit", sha, inp=b"")
    head, _, msg = raw.partition(b"\n\n")
    out, skip = [], False
    for line in head.split(b"\n"):
        if skip and line.startswith(b" "):
            continue
        skip = False
        if line.startswith(b"gpgsig") or line.startswith(b"mergetag"):
            skip = True
            continue
        if line.startswith(b"parent "):
            out.append(b"parent " + mapping[line[7:].decode()].encode())
            continue
        out.append(line)
    check_text("commit message of %s" % sha[:7], msg.decode(errors="replace"))
    tree = git("rev-parse", sha + "^{tree}")
    names = git("ls-tree", "-r", "--name-only", tree).split("\n")
    for p in FORBIDDEN_PATHS:
        if p in names:
            die("forbidden path %s present in GitHub commit %s; refusing to mirror" % (p, sha[:7]))
    for bad in FORBIDDEN_TEXT:
        if subprocess.run(["git", "grep", "-q", "-F", bad, tree]).returncode == 0:
            die("forbidden text %r present in files of GitHub commit %s" % (bad, sha[:7]))
    return git("hash-object", "-t", "commit", "-w", "--stdin", inp=b"\n".join(out) + b"\n\n" + msg).decode().strip()


def map_commit(tip):
    if MODE == "ff":
        return tip
    todo = git("rev-list", "--topo-order", "--reverse", tip).split()
    for c in todo:
        if c in mapping:
            continue
        if c in ANCHORS:
            mapping[c] = ANCHORS[c]
        elif c in ag_known:
            mapping[c] = c  # shared, unchanged history
        else:
            mapping[c] = rewrite_commit(c)
    return mapping[tip]


gh_main = git("rev-parse", "refs/gh/main")
new_main = map_commit(gh_main)
if ag_main and ag_main != new_main:
    if subprocess.run(["git", "merge-base", "--is-ancestor", ag_main, new_main]).returncode != 0:
        die("AtomGit main %s is not an ancestor of mirrored main %s: histories diverged, not overwriting" % (ag_main[:7], new_main[:7]))
if MODE == "replay" and git("rev-parse", new_main + "^{tree}") != git("rev-parse", gh_main + "^{tree}"):
    die("tree mismatch after replay")

refspecs = []
if new_main != ag_main:
    refspecs.append("%s:refs/heads/main" % new_main)

new_tags = {}
for line in git("for-each-ref", "--format=%(refname:strip=2) %(objectname) %(objecttype)", "refs/ghtags").splitlines():
    name, obj, typ = line.split()
    existing = git("rev-parse", "-q", "--verify", "refs/agtags/" + name, check=False)
    target = git("rev-parse", obj + "^{}")
    if git("cat-file", "-t", target) != "commit":
        print("skip tag %s (not a commit)" % name)
        continue
    mt = map_commit(target)
    if typ == "tag":
        raw = git("cat-file", "tag", obj, inp=b"")
        head, _, msg = raw.partition(b"\n\n")
        head = b"\n".join(b"object " + mt.encode() if l.startswith(b"object ") else l for l in head.split(b"\n"))
        msg = msg.split(b"-----BEGIN PGP SIGNATURE-----")[0].split(b"-----BEGIN SSH SIGNATURE-----")[0]
        check_text("tag message %s" % name, msg.decode(errors="replace"))
        newobj = git("hash-object", "-t", "tag", "-w", "--stdin", inp=head + b"\n\n" + msg).decode().strip()
    else:
        newobj = mt
    if existing:
        if existing != newobj and git("rev-parse", existing + "^{}") != mt:
            print("WARNING: AtomGit tag %s points elsewhere; leaving it untouched" % name)
        continue
    new_tags[name] = mt
    refspecs.append("%s:refs/tags/%s" % (newobj, name))

# Final guard over everything AtomGit will have after the push.
tips = [r.split(":")[0] for r in refspecs] + ([ag_main] if ag_main else [])
if tips and FORBIDDEN_PATHS:
    hits = git("log", "--format=%H", *tips, "--", *FORBIDDEN_PATHS)
    if hits:
        die("forbidden path found in history to be pushed: %s" % hits.split()[0][:7])
for c in ANCHORS:
    for t in tips:
        if subprocess.run(["git", "merge-base", "--is-ancestor", c, t], capture_output=True).returncode == 0:
            die("rewritten GitHub commit %s would be pushed" % c[:7])
if tips and FORBIDDEN_TEXT:
    for bad in FORBIDDEN_TEXT:
        if git("log", "--format=%H", "-F", "--grep", bad, *tips):
            die("forbidden text %r in commit messages to be pushed" % bad)

print("GitHub main %s -> AtomGit main %s (was %s)" % (gh_main[:7], new_main[:7], (ag_main or "none")[:7]))
if refspecs:
    print("push:", " ".join(r.split(":")[1] for r in refspecs))
    if not DRY:
        r = subprocess.run(["git", "push", "--porcelain", ag_url, *refspecs], capture_output=True)
        print(r.stdout.decode().replace(TOKEN, "***"))
        if r.returncode != 0:
            die("push failed: " + r.stderr.decode(errors="replace"))
else:
    print("refs already in sync")

# Releases: create missing ones on AtomGit; never edit existing ones.
gh_headers_token = GH_TOKEN or None
gh_rel = http("GET", "https://api.github.com/repos/%s/releases?per_page=100" % GH_REPO, gh_headers_token)
ag_rel = http("GET", "%s/repos/%s/releases?per_page=100" % (API, AG_REPO), TOKEN) or []
have = {r.get("tag_name") for r in ag_rel}
ag_tag_names = set(git("for-each-ref", "--format=%(refname:strip=2)", "refs/agtags").split()) | set(new_tags)
for rel in reversed(gh_rel):
    tag = rel["tag_name"]
    if rel.get("draft") or tag in have:
        continue
    if tag not in ag_tag_names:
        print("skip release %s: tag not on AtomGit" % tag)
        continue
    check_text("release notes %s" % tag, (rel.get("name") or "") + (rel.get("body") or ""))
    payload = {"tag_name": tag, "name": rel.get("name") or tag, "body": rel.get("body") or tag,
               "prerelease": bool(rel.get("prerelease")), "target_commitish": "main"}
    print("create AtomGit release", tag, "(assets are not mirrored)" if rel.get("assets") else "")
    if not DRY:
        http("POST", "%s/repos/%s/releases" % (API, AG_REPO), TOKEN, payload)

# Description / homepage follow GitHub.
ghr = http("GET", "https://api.github.com/repos/%s" % GH_REPO, gh_headers_token)
agr = http("GET", "%s/repos/%s" % (API, AG_REPO), TOKEN)
want = {"description": ghr.get("description") or "", "homepage": ghr.get("homepage") or ""}
cur = {"description": agr.get("description") or "", "homepage": agr.get("homepage") or ""}
if want != cur:
    check_text("repo description", want["description"])
    print("update AtomGit description/homepage")
    if not DRY:
        http("PATCH", "%s/repos/%s" % (API, AG_REPO), TOKEN, dict(want, name=AG_REPO.split("/")[1]))
# Topics -> AtomGit repo labels (project_labels).
# AtomGit allows at most 5 repo labels; MIRROR_AG_LABELS picks which ones.
want_t = sorted((os.environ.get("MIRROR_AG_LABELS", "").split() or ghr.get("topics") or [])[:5])
cur_t = sorted((l.get("name") if isinstance(l, dict) else str(l)) for l in (agr.get("project_labels") or []))
if want_t and want_t != cur_t:
    print("update AtomGit labels:", ",".join(want_t))
    if not DRY:
        try:
            http("PUT", "%s/repos/%s/project_labels" % (API, AG_REPO), TOKEN, want_t)
        except SystemExit:
            print("WARNING: label update failed; continuing")
print("done")
