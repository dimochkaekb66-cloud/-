"""Online update checks for BRO AI. The app itself remains usable offline."""
import json
import re
import urllib.error
import urllib.request

from .version import APP_VERSION

RELEASE_API = "https://api.github.com/repos/dimochkaekb66-cloud/-/releases/latest"


def _version_parts(value):
    numbers = re.findall(r"\\d+", str(value))
    if not numbers:
        raise ValueError(f"Не удалось распознать номер версии: {value}")
    return tuple(int(part) for part in numbers)


def check_latest_release():
    request = urllib.request.Request(
        RELEASE_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "BRO-AI-Update-Checker",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            release = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {
                "available": False,
                "not_published": True,
                "current": APP_VERSION,
            }
        raise

    tag = release.get("tag_name", "")
    latest = tag.lstrip("vV")
    return {
        "available": _version_parts(latest) > _version_parts(APP_VERSION),
        "not_published": False,
        "current": APP_VERSION,
        "latest": latest,
        "url": release.get("html_url", "https://github.com/dimochkaekb66-cloud/-/releases"),
        "name": release.get("name") or f"BRO AI {latest}",
    }
