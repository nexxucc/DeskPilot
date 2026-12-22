import json

from bench.desktop import captions


def _run(folder, run_id, truth_ns, latency, text="Go back to the browser."):
    (folder / "traces").mkdir(exist_ok=True)
    events = [
        {"t_ns": truth_ns, "ev": "speech_end_truth", "run": run_id},
        {"t_ns": truth_ns + 5, "ev": "intent", "run": run_id, "text": text, "state": "FINAL"},
    ]
    (folder / "traces" / f"{run_id}.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    return {"run_id": run_id, "status": "ok", "outcome": "success", "latency_ms": latency}


def test_a_caption_starts_at_the_speech_end_on_the_video_clock(tmp_path):
    rows = [_run(tmp_path, "r0", 12_000_000_000, 1800.0)]
    rows.append({"run_id": "r1", "status": "discarded", "reason": "clip not found"})
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    caps = captions.captions(tmp_path, 2_000_000_000)
    assert len(caps) == 1
    assert caps[0].start_s == 10.0
    assert caps[0].end_s == 10.0 + 1.8 + captions.SHOW_AFTER_S
    assert caps[0].lines == ("Heard: Go back to the browser.", "1.8 s after the end of speech")


def test_the_filter_keeps_the_label_and_quotes_colons():
    caps = [captions.Caption(1.0, 4.0, ("Heard: a:b", "1.0 s"))]
    text = captions.filters(caps)
    assert captions.LABEL.split(";")[0] in text
    assert "a\\:b" in text and "between(t,1.00,4.00)" in text
