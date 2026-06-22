import numpy as np


class IoUTracker:
    """
    Greedy IoU-based multi-object tracker.

    Takes one frame of detections at a time, matches them to existing tracks
    using bounding box overlap, and maintains a history of positions in world
    space for trajectory prediction.
    """

    def __init__(self, iou_threshold=0.3, max_age=8):
        """
        iou_threshold : minimum IoU to consider two boxes the same object
        max_age       : frames a track can go unmatched before being deleted
        """
        self.iou_threshold = iou_threshold
        self.max_age       = max_age
        self.tracks        = {}    # track_id -> track dict
        self.next_id       = 0
        self.frame_idx     = 0

    def reset(self):
        """Call this when starting to process a new video."""
        self.tracks    = {}
        self.next_id   = 0
        self.frame_idx = 0

    @staticmethod
    def _iou(box_a, box_b):
        """
        Compute IoU (intersection over union) between two boxes.
        box format: [x1, y1, x2, y2]
        """
        ix1    = max(box_a[0], box_b[0])
        iy1    = max(box_a[1], box_b[1])
        ix2    = min(box_a[2], box_b[2])
        iy2    = min(box_a[3], box_b[3])
        inter  = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0.0:
            return 0.0
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        return inter / (area_a + area_b - inter + 1e-7)

    def update(self, detections):
        """
        Process one frame of detections and return them with track IDs.

        detections : list of dicts, each with:
            'box'        : [x1, y1, x2, y2] in image pixels
            'class_id'   : int (0-7 detection class)
            'confidence' : float
            'world_x'    : float (lateral world position in metres, from BEV projector)
            'world_z'    : float (forward world position in metres)

        Returns: same list of dicts with 'track_id' added to each.
        """
        self.frame_idx += 1
        active_ids = list(self.tracks.keys())

        if not active_ids or not detections:
            # Nothing to match; create a new track for every detection
            result = []
            for det in detections:
                tid = self._create_track(det)
                result.append({**det, 'track_id': tid})
            self._age_out_tracks()
            return result

        # Build IoU matrix: rows = new detections, cols = active tracks
        iou_matrix = np.zeros((len(detections), len(active_ids)), dtype=np.float32)
        for i, det in enumerate(detections):
            for j, tid in enumerate(active_ids):
                iou_matrix[i, j] = self._iou(det['box'], self.tracks[tid]['last_box'])

        # Greedy matching: pick the highest-IoU pair repeatedly
        matched_det_idx   = set()
        matched_track_idx = set()
        matches           = []

        working = iou_matrix.copy()
        while True:
            best_val = working.max()
            if best_val < self.iou_threshold:
                break
            di, ti = np.unravel_index(working.argmax(), working.shape)
            matches.append((di, ti))
            matched_det_idx.add(di)
            matched_track_idx.add(ti)
            working[di, :] = -1.0   # this detection is used
            working[:, ti] = -1.0   # this track is used

        result = []

        # Update matched tracks
        for di, ti in matches:
            det = detections[di]
            tid = active_ids[ti]
            self._update_track(tid, det)
            result.append({**det, 'track_id': tid})

        # New tracks for unmatched detections
        for i, det in enumerate(detections):
            if i not in matched_det_idx:
                tid = self._create_track(det)
                result.append({**det, 'track_id': tid})

        # Remove stale tracks
        self._age_out_tracks()

        return result

    def get_history(self, track_id, max_len=20):
        """
        Return the list of past world (x, z) positions for a track.
        Used by TrajectoryPredictor.
        """
        if track_id not in self.tracks:
            return []
        return self.tracks[track_id]['history'][-max_len:]

    def _create_track(self, det):
        tid = self.next_id
        self.next_id += 1
        self.tracks[tid] = {
            'last_box':  det['box'],
            'class_id':  det['class_id'],
            'last_seen': self.frame_idx,
            'history':   [(det['world_x'], det['world_z'])],
        }
        return tid

    def _update_track(self, tid, det):
        t = self.tracks[tid]
        t['last_box']  = det['box']
        t['last_seen'] = self.frame_idx
        t['history'].append((det['world_x'], det['world_z']))
        if len(t['history']) > 30:
            t['history'] = t['history'][-30:]

    def _age_out_tracks(self):
        dead = [tid for tid, t in self.tracks.items()
                if (self.frame_idx - t['last_seen']) > self.max_age]
        for tid in dead:
            del self.tracks[tid]