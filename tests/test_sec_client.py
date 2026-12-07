import pytest

from ere.sec_client import NotFound, RateLimiter, SecClient, SecRequestFailed


class FakeResp:
    def __init__(self, status, content=b"ok"):
        self.status_code = status
        self.content = content

    def iter_content(self, chunk_size):
        yield self.content


class FakeSession:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.headers = {}
        self.calls = 0

    def get(self, url, timeout, stream=False):
        self.calls += 1
        return FakeResp(self.statuses.pop(0))


def test_rate_limiter_spaces_calls():
    clock = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        clock[0] += s

    rl = RateLimiter(8, clock=lambda: clock[0], sleep=sleep)
    for _ in range(9):
        rl.wait()
    # 9 calls at 8/s need 8 intervals of 0.125 s
    assert clock[0] == pytest.approx(1.0)


def test_user_agent_requires_email():
    with pytest.raises(ValueError):
        SecClient("no email here", session=FakeSession([]))


def test_headers_declared():
    s = FakeSession([200])
    SecClient("Jake Test jake@example.com", session=s, sleep=lambda _: None)
    assert s.headers["User-Agent"] == "Jake Test jake@example.com"


def test_retries_after_throttle_then_succeeds():
    s = FakeSession([429, 503, 200])
    client = SecClient("Jake Test jake@example.com", max_rps=1000, session=s, sleep=lambda _: None)
    assert client.get("https://www.sec.gov/x") == b"ok"
    assert s.calls == 3


def test_404_raises_not_found():
    client = SecClient("Jake Test jake@example.com", max_rps=1000,
                       session=FakeSession([404]), sleep=lambda _: None)
    with pytest.raises(NotFound):
        client.get("https://www.sec.gov/missing")


def test_gives_up_after_persistent_throttle():
    client = SecClient("Jake Test jake@example.com", max_rps=1000,
                       session=FakeSession([403] * 20), sleep=lambda _: None)
    with pytest.raises(SecRequestFailed):
        client.get("https://www.sec.gov/x")
