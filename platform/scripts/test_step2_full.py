"""
End-to-end smoke test: upload a clip, wait for completion, query results.
Requires the full stack to be running (API + worker + DB + Redis).
"""
import requests, time, os, tempfile

BASE = "http://localhost:8000"
POLL_INTERVAL = 10    # seconds between status checks
MAX_WAIT      = 1200   # 20 minutes max


def test_full():
    print("=== NeuralDrive Platform — Full E2E Test ===\n")

    # 1. Health
    assert requests.get(f"{BASE}/health").status_code == 200
    print("✓ API healthy")

    # 2. Analytics (empty)
    r = requests.get(f"{BASE}/analytics")
    assert r.status_code == 200
    print(f"✓ Analytics empty: {r.json()['total_videos']} videos")

    # 3. Upload a test clip
    clip_path = os.environ.get("TEST_CLIP", "demo/sample_clips/vid1.mp4")
    if not os.path.exists(clip_path):
        # Create a minimal fake mp4 for structure testing
        clip_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
        with open(clip_path, "wb") as f:
            f.write(b"\x00" * 1024)  # placeholder bytes

    with open(clip_path, "rb") as f:
        r = requests.post(
            f"{BASE}/videos/analyze",
            files={"file": (os.path.basename(clip_path), f, "video/mp4")},
        )
    assert r.status_code == 202
    job  = r.json()
    vid  = job["video_id"]
    jid  = job["job_id"]
    print(f"✓ Uploaded: video_id={vid}, job_id={jid}")

    # 4. Poll until complete or timeout
    print("  Polling job status", end="", flush=True)
    elapsed = 0
    final_status = None
    while elapsed < MAX_WAIT:
        r = requests.get(f"{BASE}/jobs/{jid}")
        s = r.json()["status"]
        print(".", end="", flush=True)
        if s in ("complete", "failed"):
            final_status = s
            break
        time.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL

    print()
    assert final_status == "complete", f"Job ended with status: {final_status}"
    print(f"✓ Job complete after {elapsed}s")

    # 5. Get video detail
    r = requests.get(f"{BASE}/videos/{vid}")
    assert r.status_code == 200
    detail = r.json()
    print(f"✓ Video detail: {detail['total_frames']} frames, "
          f"warning_share={detail['warning_frame_share']}, "
          f"events={detail['event_count']}")

    # 6. Get events
    r = requests.get(f"{BASE}/events/videos/{vid}")
    assert r.status_code == 200
    evs = r.json()
    print(f"✓ Events: {len(evs)} total")
    for ev in evs[:3]:
        print(f"    {ev['event_type']} ({ev['severity']}) "
              f"{ev['start_s']:.1f}s–{ev['end_s']:.1f}s")

    # 7. Analytics now has data
    r = requests.get(f"{BASE}/analytics")
    a = r.json()
    assert a["total_videos"] >= 1
    print(f"✓ Analytics: {a['total_videos']} video(s), "
          f"warning_share={a['warning_frame_share']}")

    # 8. Event filter
    r = requests.get(f"{BASE}/events?event_type=FCW_WARNING")
    assert r.status_code == 200
    print(f"✓ Event filter (FCW_WARNING): {len(r.json())} results")

    # 9. Warning timeline
    r = requests.get(f"{BASE}/analytics/timeline/{vid}")
    assert r.status_code == 200
    timeline = r.json()
    print(f"✓ Warning timeline: {len(timeline)} data points")

    # 10. Delete
    r = requests.delete(f"{BASE}/videos/{vid}")
    assert r.status_code == 204
    assert requests.get(f"{BASE}/videos/{vid}").status_code == 404
    print("✓ Delete + 404 confirmed")

    print("\n=== All tests passed ===")


if __name__ == "__main__":
    test_full()