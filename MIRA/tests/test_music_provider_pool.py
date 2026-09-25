import threading
import time

from t2m_agent.providers.music import MusicProviderPool


class _SingleFlightProvider:
    file_format = "wav"
    supports_structured_controls = True
    supports_seed_control = True

    def __init__(self, name, delay):
        self.name = name
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self.calls = []
        self.lock = threading.Lock()

    def generate(self, request_id, **kwargs):
        del kwargs
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append(request_id)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        return {"request_id": request_id, "provider": self.name}


def test_generate_many_parallelizes_endpoints_without_reentering_one_endpoint():
    first = _SingleFlightProvider("first", delay=0.03)
    second = _SingleFlightProvider("second", delay=0.01)
    pool = MusicProviderPool([first, second])

    results = pool.generate_many([{"request_id": index} for index in range(6)])

    assert [row["request_id"] for row in results] == list(range(6))
    assert [row["provider"] for row in results] == [
        "first",
        "second",
        "first",
        "second",
        "first",
        "second",
    ]
    assert first.calls == [0, 2, 4]
    assert second.calls == [1, 3, 5]
    assert first.max_active == 1
    assert second.max_active == 1
