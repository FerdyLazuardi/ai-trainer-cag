import hashlib

import pytest


class FakeResponse:
    def __init__(self, payload=None, content=b"", status_code=200):
        self.payload = payload
        self.content = content
        self.status_code = status_code

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeMoodleClient:
    def __init__(self):
        self.downloads = []

    async def post(self, url, data):
        assert url == "https://moodle.test/webservice/rest/server.php"
        assert data["wsfunction"] == "core_course_get_contents"
        return FakeResponse([
            {
                "id": 20,
                "name": "Second",
                "modules": [
                    {"contents": [{"filename": "b.pdf", "fileurl": "https://moodle.test/files/b.pdf"}]},
                    {"contents": [{"filename": "b.md", "fileurl": "https://moodle.test/files/b.md"}]},
                    {"contents": [{"filename": "evil.md", "fileurl": "https://evil.test/steal.md"}]},
                ],
            },
            {
                "id": 10,
                "name": "First",
                "modules": [
                    {"contents": [{"filename": "a.md", "fileurl": "https://moodle.test/files/a.md"}]},
                ],
            },
        ])

    async def get(self, url, params):
        if url.endswith("/local/knowledge_manager/api.php"):
            return FakeResponse(payload=None, status_code=404)
        self.downloads.append((url, params))
        return FakeResponse(content=f"# {url}\r\nbody".encode())


@pytest.mark.asyncio
async def test_pull_moodle_markdown_downloads_md_files_sorted_and_hashed():
    from app.knowledge.moodle_markdown import pull_moodle_markdown

    client = FakeMoodleClient()

    docs = await pull_moodle_markdown(
        [7],
        client=client,
        api_url="https://moodle.test/",
        token="secret",
    )

    assert [(d.course_id, d.section_id, d.filename) for d in docs] == [
        (7, 10, "a.md"),
        (7, 20, "b.md"),
    ]
    assert docs[0].content == "# https://moodle.test/files/a.md\nbody"
    assert docs[0].content_hash == hashlib.sha256(docs[0].content.encode()).hexdigest()
    assert client.downloads == [
        ("https://moodle.test/files/b.md", {"token": "secret"}),
        ("https://moodle.test/files/a.md", {"token": "secret"}),
    ]
