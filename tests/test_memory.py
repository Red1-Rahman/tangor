from tangor.memory import capture_memory_snapshot


def test_cpu_snapshot(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    snapshot = capture_memory_snapshot("baseline")
    assert snapshot.tag == "baseline"
    assert snapshot.hardware == "cpu"
    assert snapshot.allocated_mb == snapshot.reserved_mb == 0
    assert snapshot.peak_allocated_mb == snapshot.peak_reserved_mb == 0
