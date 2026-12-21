"""Quick smoke test for the Part 1 API foundation."""
import requests, os, tempfile

BASE = "http://localhost:8000"

def test():
    # 1. Health check
    r = requests.get(f"{BASE}/health")
    assert r.status_code == 200, f"Health failed: {r.text}"
    print("✓ Health check")

    # 2. List videos (should be empty)
    r = requests.get(f"{BASE}/videos")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    print(f"✓ List videos: {len(data)} videos")

    # 3. Upload a tiny fake video file
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(b"fake mp4 content for testing")
        tmp_path = f.name

    with open(tmp_path, "rb") as f:
        r = requests.post(
            f"{BASE}/videos/analyze",
            files={"file": ("test_clip.mp4", f, "video/mp4")},
        )
    os.unlink(tmp_path)

    assert r.status_code == 202, f"Upload failed: {r.text}"
    job = r.json()
    print(f"✓ Upload accepted: video_id={job['video_id']}, job_id={job['job_id']}")

    # 4. Get the video record
    video_id = job["video_id"]
    r = requests.get(f"{BASE}/videos/{video_id}")
    assert r.status_code == 200
    video = r.json()
    assert video["status"] == "pending"
    print(f"✓ Video detail: status={video['status']}")

    # 5. List shows 1 video now
    r = requests.get(f"{BASE}/videos")
    assert len(r.json()) == 1
    print("✓ List videos: 1 video")

    # 6. Delete
    r = requests.delete(f"{BASE}/videos/{video_id}")
    assert r.status_code == 204
    print("✓ Delete video")

    # 7. Confirm gone
    r = requests.get(f"{BASE}/videos/{video_id}")
    assert r.status_code == 404
    print("✓ Video correctly returns 404 after delete")

    print("\nAll Part 1 tests passed.")

if __name__ == "__main__":
    test()