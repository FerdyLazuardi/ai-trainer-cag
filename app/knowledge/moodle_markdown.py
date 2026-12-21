import hashlib
import html
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
from loguru import logger


def _is_same_origin(target_url: str, base_url: str) -> bool:
    t = urlparse(target_url)
    b = urlparse(base_url)
    return (
        t.scheme.lower() in ("http", "https")
        and t.scheme.lower() == b.scheme.lower()
        and t.netloc.lower() == b.netloc.lower()
    )


@dataclass(frozen=True)
class MoodleMarkdownFile:
    course_id: int
    section_id: int
    section_name: str
    filename: str
    content: str
    content_hash: str


async def pull_moodle_markdown(
    course_ids: Iterable[int],
    *,
    client=None,
    api_url: str | None = None,
    token: str | None = None,
    target_sections: list[str] | None = None,
) -> list[MoodleMarkdownFile]:
    if api_url is None or token is None:
        from app.config.settings import get_settings

        settings = get_settings()
        api_url = api_url or settings.moodle_api_url
        token = token or settings.moodle_api_token

    if client is not None:
        return await _pull_with_client(course_ids, client, api_url, token, target_sections)

    async with httpx.AsyncClient(timeout=30.0) as owned_client:
        return await _pull_with_client(course_ids, owned_client, api_url, token, target_sections)


async def _pull_with_client(
    course_ids: Iterable[int],
    client,
    api_url: str,
    token: str,
    target_sections: list[str] | None,
) -> list[MoodleMarkdownFile]:
    docs: list[MoodleMarkdownFile] = []
    target_names = {s.strip().lower() for s in target_sections or []}

    # 1. Primary: Pull directly from Knowledge Manager local plugin API if installed
    km_endpoint = f"{api_url.rstrip('/')}/local/knowledge_manager/api.php"
    km_status: int | None = None
    try:
        km_resp = await client.get(km_endpoint, params={"token": token, "include_hidden": 0})
        km_status = getattr(km_resp, "status_code", None)
        if km_status == 200:
            km_data = km_resp.json()
            if isinstance(km_data, dict) and "files" in km_data and isinstance(km_data["files"], list):
                for item in km_data["files"]:
                    if item.get("hidden"):
                        continue
                    sec_name = html.unescape(item.get("section", "General") or "General")
                    if target_names and sec_name.strip().lower() not in target_names:
                        continue
                    filename = item.get("filename", "")
                    content = _normalize_text(item.get("content", ""))
                    docs.append(
                        MoodleMarkdownFile(
                            course_id=3,
                            section_id=int(item.get("id") or 0),
                            section_name=sec_name,
                            filename=filename,
                            content=content,
                            content_hash=hashlib.sha256(content.encode()).hexdigest(),
                        )
                    )
                logger.info(f"Successfully pulled {len(docs)} active markdown files from Knowledge Manager plugin API")
                # Return Knowledge Manager files directly without falling back to old course files!
                return sorted(docs, key=lambda d: (d.course_id, d.section_name, d.filename))
        elif km_status is not None and km_status != 404:
            logger.warning(f"Knowledge Manager API returned HTTP {km_status}")
            raise RuntimeError(f"Knowledge Manager API failed with HTTP {km_status}")
    except RuntimeError:
        raise
    except Exception as err:
        logger.warning(f"Knowledge Manager API pull error: {type(err).__name__}")
        if km_status not in (None, 404):
            raise

    # 2. Fallback: Pull from legacy Moodle course WS (core_course_get_contents) ONLY if Knowledge Manager API is not installed (404)
    logger.info("Falling back to legacy Moodle course WS (core_course_get_contents)...")
    endpoint = f"{api_url.rstrip('/')}/webservice/rest/server.php"
    for course_id in course_ids:
        resp = await client.post(
            endpoint,
            data={
                "wstoken": token,
                "wsfunction": "core_course_get_contents",
                "moodlewsrestformat": "json",
                "courseid": course_id,
            },
        )
        resp.raise_for_status()
        sections = resp.json()
        if isinstance(sections, dict) and "exception" in sections:
            raise ValueError(f"Moodle error: {sections.get('message', 'Unknown error')}")

        for section in sections:
            section_id = int(section.get("id") or section.get("section") or 0)
            section_name = html.unescape(section.get("name", "") or "")
            if target_names and section_name.strip().lower() not in target_names:
                continue
            for module in section.get("modules", []):
                for item in module.get("contents", []):
                    filename = item.get("filename", "")
                    fileurl = item.get("fileurl", "")
                    if not filename.lower().endswith(".md") or not fileurl:
                        continue
                    if not _is_same_origin(fileurl, api_url):
                        logger.warning(
                            f"Skipping cross-origin Moodle fileurl for {filename!r} (host mismatch)"
                        )
                        continue

                    file_resp = await client.get(fileurl, params={"token": token})
                    file_resp.raise_for_status()
                    content = _normalize_text(file_resp.content.decode("utf-8", errors="replace"))
                    docs.append(
                        MoodleMarkdownFile(
                            course_id=course_id,
                            section_id=section_id,
                            section_name=section_name,
                            filename=filename,
                            content=content,
                            content_hash=hashlib.sha256(content.encode()).hexdigest(),
                        )
                    )

    return sorted(docs, key=lambda d: (d.course_id, d.section_id, d.filename))


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")
