"""
Send a clip to the running service, follow the job and print what it found:

    python platform/client.py demo/sample_clips/vid2.mp4
"""
import argparse
import os
import sys
import time

import httpx


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('clip')
    p.add_argument('--url', default='http://localhost:8000')
    p.add_argument('--timeout', type=float, default=1800, help='seconds to wait for the result')
    a = p.parse_args()

    with httpx.Client(base_url=a.url, timeout=60) as api:
        with open(a.clip, 'rb') as f:
            r = api.post('/videos/analyze', files={'file': (os.path.basename(a.clip), f)})
        if r.status_code != 202:
            sys.exit(f"Upload refused ({r.status_code}): {r.text}")
        job, video = r.json()['job_id'], r.json()['video_id']

        start, shown = time.time(), None
        while True:
            s = api.get(f'/jobs/{job}').raise_for_status().json()
            now = s['status'] + (f" {s['progress']}%" if s['progress'] is not None else '')
            if now != shown:
                print(f"{time.time() - start:6.1f} s  {now}", flush=True)
                shown = now
            if s['status'] == 'failed':
                sys.exit(s['error'])
            if s['status'] == 'complete':
                break
            if time.time() - start > a.timeout:
                sys.exit('Gave up waiting.')
            time.sleep(2)

        v = api.get(f'/videos/{video}').raise_for_status().json()
        events = api.get(f'/events/videos/{video}').raise_for_status().json()
    ttc = f"{v['min_ttc_s']} s" if v['min_ttc_s'] is not None else 'none measured'
    print(f"{v['total_frames']} frames, {v['total_detections']} objects, warning on in "
          f"{100 * v['warning_frame_share']:.0f}% of frames, shortest time to collision: {ttc}")
    for e in events:
        print(f"{e['start_s']:6.1f} to {e['end_s']:.1f} s  {e['event_type']}, {e['severity']}, {e['details']}")


if __name__ == '__main__':
    main()
