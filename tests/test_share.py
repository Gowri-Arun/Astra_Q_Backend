from tests.conftest import TEST_USER


def _seed_thread(fake_store, thread_id="thread_abc"):
    fake_store.create_or_update_thread(TEST_USER, thread_id, "what is SST?", "SST is...", increment_by=2)
    fake_store.append_message(TEST_USER, thread_id, "user", "what is SST?")
    fake_store.append_message(TEST_USER, thread_id, "assistant", "SST is sea surface temperature.", mode="rag")
    return thread_id


def test_share_roundtrip(client, fake_store):
    thread_id = _seed_thread(fake_store)

    res = client.post(f"/api/threads/{thread_id}/share")
    assert res.status_code == 200
    token = res.json()["share_token"]
    assert token

    # Idempotent: sharing again returns the same token
    res2 = client.post(f"/api/threads/{thread_id}/share")
    assert res2.json()["share_token"] == token

    # Public view works without auth (client override only affects authed deps)
    view = client.get(f"/api/share/{token}")
    assert view.status_code == 200
    data = view.json()
    assert data["title"]
    assert len(data["messages"]) == 2
    assert data["messages"][1]["content"].startswith("SST is")
    # No user identifiers leaked
    assert "user_id" not in data
    assert TEST_USER not in str(data)


def test_share_unknown_thread_404(client, fake_store):
    res = client.post("/api/threads/nonexistent/share")
    assert res.status_code == 404


def test_revoked_share_404(client, fake_store):
    thread_id = _seed_thread(fake_store)
    token = client.post(f"/api/threads/{thread_id}/share").json()["share_token"]

    res = client.delete(f"/api/threads/{thread_id}/share")
    assert res.status_code == 200
    assert res.json()["revoked"] is True

    assert client.get(f"/api/share/{token}").status_code == 404


def test_invalid_token_format_404(client, fake_store):
    assert client.get("/api/share/!!bad!!").status_code == 404
    assert client.get("/api/share/short").status_code == 404
