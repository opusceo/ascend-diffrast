"""Extract a locally built source archive into a fresh directory, without links."""
import shutil


def unpack(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or any(dest.iterdir()):
        raise ValueError("Expected an empty, private destination")
    seen = set()
    total = 0
    for member in archive:
        parts = member.name.split("/")
        total += member.size
        if (len(seen) >= 5000 or total > 128 * 1024**2 or member.size < 0
                or member.name in seen or "\\" in member.name or ":" in member.name
                or any(p in {"", ".", ".."} for p in parts)
                or not (member.isdir() or member.isfile()) or member.issparse()):
            raise ValueError("Invalid source archive member")
        seen.add(member.name)
        target = dest.joinpath(*parts)
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
