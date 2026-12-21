import numpy as np


class IoUTracker:
    """
    IoU-based tracker with EMA smoothing on both pixel boxes and world positions.
    """

    def __init__(self, iou_threshold=0.3, max_age=15):   # max_age raised 8->15
        self.iou_threshold = iou_threshold
        self.max_age       = max_age
        self.tracks        = {}
        self.next_id       = 0
        self.frame_idx     = 0
        self._box_alpha    = 0.60    # pixel box EMA
        self._world_alpha  = 0.35    # world position EMA — more conservative
        # 0.35 means only 35% of each new MiDaS depth reading is trusted.
        # Prevents single-frame depth noise from moving a 30m car to 15m.

    def reset(self):
        self.tracks    = {}
        self.next_id   = 0
        self.frame_idx = 0

    @staticmethod
    def _iou(a, b):
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
        inter = max(0.0, ix2-ix1) * max(0.0, iy2-iy1)
        if inter == 0:
            return 0.0
        aa = (a[2]-a[0]) * (a[3]-a[1])
        ab = (b[2]-b[0]) * (b[3]-b[1])
        return inter / (aa + ab - inter + 1e-7)

    def update(self, detections):
        self.frame_idx += 1
        active = list(self.tracks.keys())

        if not active or not detections:
            result = []
            for det in detections:
                tid = self._new_track(det)
                result.append({**det, 'track_id': tid})
            self._expire()
            return result

        iou_mat = np.array([
            [self._iou(det['box'], self.tracks[tid]['last_box'])
             for tid in active]
            for det in detections
        ], dtype=np.float32)

        matched_d, matched_t = set(), set()
        matches = []
        work = iou_mat.copy()
        while True:
            best = work.max()
            if best < self.iou_threshold:
                break
            di, ti = np.unravel_index(work.argmax(), work.shape)
            matches.append((di, ti))
            matched_d.add(di); matched_t.add(ti)
            work[di, :] = -1; work[:, ti] = -1

        result = []
        for di, ti in matches:
            det = detections[di]
            tid = active[ti]
            self._update_track(tid, det)
            result.append({**det, 'track_id': tid})

        for i, det in enumerate(detections):
            if i not in matched_d:
                tid = self._new_track(det)
                result.append({**det, 'track_id': tid})

        self._expire()
        return result

    def get_history(self, track_id, max_len=20):
        if track_id not in self.tracks:
            return []
        return self.tracks[track_id]['history'][-max_len:]

    def get_velocity(self, track_id, dt=1.0):
        """
        Forward-axis velocity relative to ego, from a least-squares line fit
        over the last <=12 smoothed positions. dt = seconds between processed
        frames, so the result is in m/s when dt is given (m/frame if dt=1).
        Negative = the object is getting closer.
        """
        if track_id not in self.tracks:
            return 0.0
        history = self.tracks[track_id]['history']
        if len(history) < 8:
            return 0.0
        recent_z = np.array([pos[1] for pos in history[-12:]], dtype=np.float64)
        slope = np.polyfit(np.arange(len(recent_z)), recent_z, 1)[0]
        return float(slope / dt)

    def _new_track(self, det):
        tid = self.next_id
        self.next_id += 1
        wx = det.get('world_x', 0.0)
        wz = det.get('world_z', 20.0)
        self.tracks[tid] = {
            'last_box':  det['box'],
            'class_id':  det['class_id'],
            'last_seen': self.frame_idx,
            'world_x':   wx,
            'world_z':   wz,
            'history':   [(wx, wz)],
        }
        return tid

    def _update_track(self, tid, det):
        t = self.tracks[tid]

        # ── Pixel box EMA ──────────────────────────────────────────────
        a        = self._box_alpha
        old_box  = t['last_box']
        new_box  = det['box']
        smoothed = [int(round(a * n + (1-a) * o))
                    for n, o in zip(new_box, old_box)]
        det['box']    = smoothed
        t['last_box'] = smoothed

        # ── World position EMA ─────────────────────────────────────────
        # Smooth the MiDaS-derived world position.
        # alpha=0.35 is deliberately conservative: we trust the new depth
        # only 35% and rely 65% on the accumulated history.
        # This prevents a single noisy frame from jumping the car 15 metres.
        wa  = self._world_alpha
        new_wx = det.get('world_x', t['world_x'])
        new_wz = det.get('world_z', t['world_z'])

        smooth_wx = wa * new_wx + (1.0 - wa) * t['world_x']
        smooth_wz = wa * new_wz + (1.0 - wa) * t['world_z']

        t['world_x'] = smooth_wx
        t['world_z'] = smooth_wz

        # Push smoothed values back so the rest of the pipeline uses them
        det['world_x'] = smooth_wx
        det['world_z'] = smooth_wz

        t['last_seen'] = self.frame_idx
        t['history'].append((smooth_wx, smooth_wz))
        if len(t['history']) > 30:
            t['history'] = t['history'][-30:]

    def _expire(self):
        dead = [tid for tid, t in self.tracks.items()
                if self.frame_idx - t['last_seen'] > self.max_age]
        for tid in dead:
            del self.tracks[tid]