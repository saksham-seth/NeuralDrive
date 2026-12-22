"""
Multi-object tracker for a moving dashcam.

Confident detections are matched to the tracks, and a new track is confirmed
only when it is seen twice. ByteTrack's second step (Zhang et al., ECCV 2022),
in which low-confidence detections keep existing tracks alive, is available
through low_thresh but not used by the pipeline: on KITTI it mostly kept false
tracks going (scripts/study_unsure_detections.py). Matching is greedy on IoU against each track's
Kalman-predicted box, within compatible classes (a car can become a truck,
never a person). The IoU is "buffered" (C-BIoU, Yang et al., WACV 2023):
both boxes are enlarged by 30% and to at least 12 px first. Distant cars are
~5 px tall in the 256x512 frame, so at 6-8 processed frames per second a few
pixels of motion left them with zero plain IoU and they never confirmed.

Each track carries two constant-velocity Kalman filters:

- ImageKF on the box (cx, cy, w, h and their rates, per processed frame):
  predicts where the box will be, so matching survives the low processing
  rate (6-8 Hz on the sample clips) and short gaps.
- RangeKF on the ground-plane position (x, z and their rates, in metres and
  m/s): the measurement noise is the geometry model's own 1-sigma range
  error, so far objects, whose range is noisy, are smoothed more. It gives
  range rate and its uncertainty directly, which is what TTC needs. The old
  tracker used an EMA plus a line fit over 12 frames, which lagged.

World frame: ego at origin, X right, Z forward, relative to the ego car, so
"velocity" is relative velocity (negative vz = closing).
"""
import math

import numpy as np

from models.detector import CLASS_GROUP as _CLASS_GROUP
from models.geometry import MAX_RANGE_M, MIN_RANGE_M, box_edge_sigma_px, flat_of


def iou_matrix(a, b):
    """Pairwise IoU of boxes a [N,4] and b [M,4] (x1, y1, x2, y2)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def buffered_iou_matrix(a, b, buffer=0.3, min_size=12.0):
    """IoU after enlarging each box by `buffer` of its size and to >= min_size px."""
    def grow(x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, 4)
        w, h = x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]
        dx = np.maximum(buffer * w, (min_size - w) / 2).clip(0)
        dy = np.maximum(buffer * h, (min_size - h) / 2).clip(0)
        return np.stack([x[:, 0] - dx, x[:, 1] - dy, x[:, 2] + dx, x[:, 3] + dy], axis=1)
    return iou_matrix(grow(a), grow(b))


def greedy_match(score, threshold):
    """Repeatedly take the best remaining (row, col) pair with score >= threshold."""
    score = np.array(score, dtype=np.float64, copy=True)
    pairs = []
    if score.size == 0:
        return pairs
    while True:
        i, j = np.unravel_index(np.argmax(score), score.shape)
        if score[i, j] < threshold:
            return pairs
        pairs.append((int(i), int(j)))
        score[i, :] = -1.0
        score[:, j] = -1.0


class _ConstantVelocityKF:
    """Linear KF with state [p (d), v (d)] and a constant-velocity model."""

    def __init__(self, z, pos_std, vel_std):
        d = len(z)
        self.d = d
        self.x = np.concatenate([np.asarray(z, dtype=np.float64), np.zeros(d)])
        self.P = np.diag(np.concatenate([np.square(pos_std), np.square(vel_std)]))

    def _predict(self, dt, Q):
        d = self.d
        F = np.eye(2 * d)
        F[:d, d:] = dt * np.eye(d)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def _update(self, z, R, gate=None):
        """
        Standard KF update; returns the normalised innovation squared (NIS).
        With `gate` (a chi-square bound), an innovation beyond it is treated
        as an outlier: R is inflated until the NIS sits at the gate, so the
        measurement still counts, but only as much as a borderline one.
        """
        d = self.d
        H = np.hstack([np.eye(d), np.zeros((d, d))])
        y = np.asarray(z, dtype=np.float64) - H @ self.x
        S = H @ self.P @ H.T + R
        nis = float(y @ np.linalg.solve(S, y))
        if gate is not None and nis > gate:
            # find k with y^T (HPH^T + k R)^-1 y = gate (monotone in k: bisection)
            HPH = S - R
            lo, hi = 1.0, nis / gate * 4.0
            for _ in range(30):
                k = 0.5 * (lo + hi)
                if float(y @ np.linalg.solve(HPH + k * R, y)) > gate:
                    lo = k
                else:
                    hi = k
            S = HPH + hi * R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(2 * d) - K @ H) @ self.P
        return nis


class ImageKF(_ConstantVelocityKF):
    """
    Box state (cx, cy, w, h) per processed frame. Noise scales with box size,
    as in DeepSORT/BoT-SORT; the velocity noise is higher than theirs because
    we process 6-8 frames per second, not 30.
    """
    W_POS, W_VEL, W_MEAS = 1 / 20, 1 / 40, 1 / 20

    def __init__(self, box):
        z = self.box_to_z(box)
        s = np.array([z[2], z[3], z[2], z[3]])
        super().__init__(z, 2 * self.W_POS * s, 10 * self.W_VEL * s)

    @staticmethod
    def box_to_z(box):
        x1, y1, x2, y2 = box
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=np.float64)

    def predict(self, steps=1.0):
        w, h = max(self.x[2], 1.0), max(self.x[3], 1.0)
        s = np.array([w, h, w, h])
        Q = np.diag(np.concatenate([np.square(self.W_POS * s), np.square(self.W_VEL * s)]))
        self._predict(steps, Q * steps)
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)

    def update(self, box):
        z = self.box_to_z(box)
        s = np.array([z[2], z[3], z[2], z[3]])
        return self._update(z, np.diag(np.square(self.W_MEAS * s)))

    @property
    def box(self):
        cx, cy, w, h = self.x[:4]
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


class RangeKF(_ConstantVelocityKF):
    """
    Ground-plane state (x, z) in metres and (vx, vz) in m/s, relative to ego.
    Process noise: white relative acceleration with std accel_std (m/s^2).
    Measurement noise: the per-detection sigmas from the camera model.
    """

    def __init__(self, xz, sigma_xz, init_speed_std=10.0, accel_std=3.0):
        super().__init__(xz, np.asarray(sigma_xz, dtype=np.float64), [init_speed_std] * 2)
        self.accel_std = accel_std
        self.n_updates = 1

    def predict(self, dt):
        q = self.accel_std ** 2
        # Discretised white-noise acceleration, per axis
        q11, q12, q22 = dt ** 4 / 4 * q, dt ** 3 / 2 * q, dt ** 2 * q
        Q = np.zeros((4, 4))
        Q[0, 0] = Q[1, 1] = q11
        Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = q12
        Q[2, 2] = Q[3, 3] = q22
        self._predict(dt, Q)

    GATE = 13.8          # chi-square, 2 dof, 99.9%

    def update(self, xz, sigma_xz):
        """Returns the raw NIS (before outlier down-weighting), for diagnostics."""
        self.n_updates += 1
        return self._update(xz, np.diag(np.square(sigma_xz)), gate=self.GATE)


class ScaleKF(_ConstantVelocityKF):
    """
    The range implied by the box height, Z_h = K / h, and its rate (1D, CV).
    Box height goes as 1/range, so Z_h is the true range times an unknown
    constant (K over focal length x object height): Z_h / -dZ_h/dt is the
    time to collision with no horizon, camera height or FOV in it. Filtering
    Z_h, not h, matters: at a constant closing speed Z_h falls linearly but h
    grows faster and faster, and a constant-velocity filter on h lags (TTC
    +25% at 3 s on a synthetic approach). K = 256 px x 1.5 m, the 90 deg
    prior's focal length and a car's height, so the acceleration noise is in
    roughly true metres.
    """
    K = 256.0 * 1.5
    GATE = 10.8          # chi-square, 1 dof, 99.9%

    def __init__(self, box, init_speed_std=10.0, accel_std=3.0):
        z, sz = self.measure(box)
        super().__init__([z], [sz], [init_speed_std])
        self.accel_std = accel_std
        self.n_updates = 1

    @classmethod
    def measure(cls, box):
        h = max(box[3] - box[1], 1.0)
        sigma_h = math.sqrt(2.0) * box_edge_sigma_px(box)      # two edges
        return cls.K / h, cls.K / h * sigma_h / h

    def predict(self, dt):
        q = self.accel_std ** 2
        self._predict(dt, np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q)

    def update(self, box):
        z, sz = self.measure(box)
        self.n_updates += 1
        return self._update([z], np.array([[sz ** 2]]), gate=self.GATE)


class Track:
    def __init__(self, det, frame_idx, range_noise_scale, accel_std, nis_log):
        self.track_id = None               # assigned when confirmed
        self.kf = ImageKF(det['box'])
        self.scale_kf = None               # from the first box of the whole object
        self.class_votes = {}
        self.score = det.get('confidence', 1.0)
        self.hits = 1
        self.last_seen = frame_idx
        self.last_sure = frame_idx         # the last frame with a confident detection
        self.confirmed = False
        self.det = det
        self.range_kf = None
        self.range_noise_scale = range_noise_scale
        self.accel_std = accel_std
        self.nis_log = nis_log
        self.history = []
        self.range_offset_m = 0.0          # contact offset in the range state (m)
        self._vote(det)
        self._update_scale(det)
        self._update_range(det)

    @property
    def group(self):
        return _CLASS_GROUP.get(self.class_name, self.class_name)

    @property
    def class_name(self):
        return max(self.class_votes.items(), key=lambda kv: kv[1][0])[0]

    @property
    def class_id(self):
        return self.class_votes[self.class_name][1]

    def _vote(self, det):
        n, cid = self.class_votes.get(det['class_name'], (0.0, det['class_id']))
        self.class_votes[det['class_name']] = (n + det.get('confidence', 1.0), cid)

    def _measurement(self, det):
        # No range from a box whose bottom is not a fixed, visible ground point
        # (cut by an image side, the hood or the bottom border: geometry.contact_visible)
        if (not det.get('range_valid', False) or not det.get('contact_visible', True)
                or 'world_z' not in det):
            return None
        sz = det.get('range_sigma', 0.05 * det['world_z']) * self.range_noise_scale
        sx = det.get('lateral_sigma', 0.02 * det['world_z']) * self.range_noise_scale
        return (np.array([det['world_x'], det['world_z']]),
                np.array([max(sx, 0.05), max(sz, 0.05)]))

    def _update_scale(self, det):
        # A box around the visible part of a hidden object grows as it comes
        # into view, which is not an approach (inference.pipeline.is_hidden)
        if det.get('hidden', False):
            return
        if self.scale_kf is None:
            self.scale_kf = ScaleKF(flat_of(det), accel_std=self.accel_std)
        else:
            self.scale_kf.update(flat_of(det))

    def _update_range(self, det):
        m = self._measurement(det)
        if m is None:
            return
        self.range_offset_m = det.get('range_offset_m', 0.0)
        if self.range_kf is None:
            self.range_kf = RangeKF(m[0], m[1], accel_std=self.accel_std)
        else:
            self.nis_log.append(self.range_kf.update(*m))

    def predict(self, frame_dt):
        self.kf.predict(1.0)
        if self.scale_kf is not None:
            self.scale_kf.predict(frame_dt)
        if self.range_kf is not None:
            self.range_kf.predict(frame_dt)

    def update(self, det, frame_idx):
        self.kf.update(det['box'])
        self._update_scale(det)
        self._vote(det)
        self._update_range(det)
        if self.range_kf is not None and self.range_kf.x[1] <= 0:
            # Still in view, so not behind the camera: the filter ran away from
            # measurements it took for outliers. Start again from this box.
            self.range_kf = None
            self._update_range(det)
        self.score = det.get('confidence', 1.0)
        self.hits += 1
        self.last_seen = frame_idx
        self.det = det


class Tracker:
    """
    Call reset(frame_dt) per video, then update()
    once per processed frame with ALL detections down to low_thresh; it
    returns the confirmed tracks matched in this frame, as detection dicts
    with 'track_id', a Kalman-smoothed integer 'box', a majority-vote class,
    filtered 'world_x'/'world_z', and 'velocity'/'velocity_sigma' (m/s).
    """

    def __init__(self, high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
                 match_iou=0.2, low_match_iou=0.4, max_lost_s=1.5, frame_dt=1 / 30,
                 range_noise_scale=1.0, accel_std=3.0, match_buffer=0.3, match_min_px=12.0,
                 max_unsure_s=None):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_iou = match_iou
        self.low_match_iou = low_match_iou
        self.max_lost_s = max_lost_s
        self.range_noise_scale = range_noise_scale
        self.accel_std = accel_std
        self.match_buffer = match_buffer
        self.match_min_px = match_min_px
        self.max_unsure_s = max_unsure_s   # how long low-confidence detections alone keep a track; None = no limit
        self.reset(frame_dt)

    def reset(self, frame_dt=None):
        if frame_dt is not None:
            self.frame_dt = float(frame_dt)
        self.tracks = []            # confirmed and tentative, alive or recently lost
        self.nis_log = []           # range-KF normalised innovations, for tuning
        self.next_id = 0
        self.frame_idx = 0

    @property
    def max_lost_frames(self):
        return max(1, int(round(self.max_lost_s / self.frame_dt)))

    def _associate(self, tracks, dets, iou_thresh):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        iou = buffered_iou_matrix([t.kf.box for t in tracks], [d['box'] for d in dets],
                                  self.match_buffer, self.match_min_px)
        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                if _CLASS_GROUP.get(d['class_name'], d['class_name']) != t.group:
                    iou[i, j] = 0.0
        pairs = greedy_match(iou, iou_thresh)
        mt = {i for i, _ in pairs}
        md = {j for _, j in pairs}
        return (pairs, [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(dets)) if j not in md])

    def update(self, detections):
        self.frame_idx += 1
        first_frame = self.frame_idx == 1
        for t in self.tracks:
            t.predict(self.frame_dt)

        dets = [d for d in detections if d.get('confidence', 1.0) >= self.low_thresh]
        high = [d for d in dets if d.get('confidence', 1.0) >= self.high_thresh]
        low = [d for d in dets if d.get('confidence', 1.0) < self.high_thresh]
        confirmed = [t for t in self.tracks if t.confirmed]
        tentative = [t for t in self.tracks if not t.confirmed]

        # 1. confident detections vs confirmed tracks (alive or lost)
        pairs, un_t, un_d = self._associate(confirmed, high, self.match_iou)
        for i, j in pairs:
            confirmed[i].update(high[j], self.frame_idx)
            confirmed[i].last_sure = self.frame_idx
        high_left = [high[j] for j in un_d]

        # 2. low-confidence detections keep alive tracks seen last frame, for a while
        limit = math.inf if self.max_unsure_s is None else self.max_unsure_s / self.frame_dt + 1e-6
        alive = [confirmed[i] for i in un_t if confirmed[i].last_seen == self.frame_idx - 1
                 and self.frame_idx - confirmed[i].last_sure <= limit]
        pairs, _, _ = self._associate(alive, low, self.low_match_iou)
        for i, j in pairs:
            alive[i].update(low[j], self.frame_idx)

        # 3. remaining confident detections vs tentative tracks (seen once)
        pairs, un_t, un_d = self._associate(tentative, high_left, self.match_iou)
        for i, j in pairs:
            t = tentative[i]
            t.update(high_left[j], self.frame_idx)
            t.last_sure = self.frame_idx
            t.confirmed = True
            t.track_id = self._new_id()
        dead = {id(tentative[i]) for i in un_t}

        # 4. new tracks from what is left
        for j in un_d:
            d = high_left[j]
            if d.get('confidence', 1.0) < self.new_track_thresh:
                continue
            t = Track(d, self.frame_idx, self.range_noise_scale, self.accel_std, self.nis_log)
            if first_frame:
                t.confirmed = True
                t.track_id = self._new_id()
            self.tracks.append(t)

        # A lost track whose range state has coasted past the camera has
        # nothing left to re-find (and its state would be re-matched as garbage)
        self.tracks = [t for t in self.tracks if id(t) not in dead
                       and self.frame_idx - t.last_seen <= self.max_lost_frames
                       and not (t.last_seen < self.frame_idx and t.range_kf is not None
                                and t.range_kf.x[1] < MIN_RANGE_M)]

        out = []
        for t in self.tracks:
            if not (t.confirmed and t.last_seen == self.frame_idx):
                continue
            out.append(self._output(t))
        return out

    def _new_id(self):
        tid = self.next_id
        self.next_id += 1
        return tid

    def _output(self, t):
        d = dict(t.det)
        d['track_id'] = t.track_id
        d['box'] = [int(round(v)) for v in t.kf.box]
        d['box_exact'] = [float(v) for v in t.kf.box]     # for drawing at a higher resolution
        d['class_name'] = t.class_name
        d['class_id'] = t.class_id
        d['velocity'], d['velocity_sigma'] = 0.0, None
        d['lateral_velocity'], d['lateral_cov'] = 0.0, None
        # Never seen with a visible ground contact (no range filter yet): the
        # range is the raw box-bottom one, which is only an upper bound
        d['range_is_bound'] = t.range_kf is None and not d.get('contact_visible', True)
        if t.range_kf is not None:
            x, z, vx, vz = t.range_kf.x
            d['world_x'], d['world_z'] = float(x), float(z)
            d['range_sigma'] = float(math.sqrt(t.range_kf.P[1, 1]))
            if t.range_kf.n_updates >= 3:
                d['velocity'] = float(vz)
                d['velocity_sigma'] = float(math.sqrt(t.range_kf.P[3, 3]))
                d['lateral_velocity'] = float(vx)
                d['lateral_cov'] = tuple(float(t.range_kf.P[i, j]) for i, j in ((0, 0), (0, 2), (2, 2)))
            t.history.append((float(x), float(z)))
            t.history = t.history[-30:]
        # Box expansion rate (1/s) = 1/TTC from the box height alone (ScaleKF):
        # a second TTC with no geometry in it; inference/fcw.py checks the two agree.
        d['expansion_rate'] = d['expansion_sigma'] = None
        if t.scale_kf is not None and t.scale_kf.n_updates >= 3:
            zh, vh = (float(v) for v in t.scale_kf.x)
            d['expansion_rate'] = -vh / zh
            d['expansion_sigma'] = math.sqrt(float(t.scale_kf.P[1, 1])) / zh
        return d

    def apply_camera_change(self, f_px, height_old, horizon_old, height_new, horizon_new, tilt_change=0.0):
        """
        Re-express every track's range state after the camera height or
        horizon estimate changed, so a calibration update is not read as motion.
        tilt_change: by how much the horizon's slope across the image changed.

        A track at range Z was measured from a box bottom y2 whose ground range
        is G = Z + d (d = the track's contact offset), with
        y2 - v_old = f c_old / G, so under the new calibration
        G' = c_new / (c_old / G - (v_new - v_old) / f) and Z' = G' - d.
        Lateral position scales by Z' / Z. Velocities and covariances go
        through the Jacobian, dZ'/dZ = (c_old / c_new) (G' / G)^2.
        """
        if height_old == height_new and horizon_old == horizon_new and tilt_change == 0:
            return
        for t in self.tracks:
            kf = t.range_kf
            if kf is None:
                continue
            x, z, vx, vz = kf.x
            if z < MIN_RANGE_M:            # coasted past the camera: no ground range to map
                continue
            d = t.range_offset_m
            g = z + d
            dv = (horizon_new - horizon_old) / f_px + tilt_change * x / z    # at the track's column
            denom = height_old / g - dv
            if denom <= 0 or height_new / denom > MAX_RANGE_M:
                # Now at or above the horizon, where rows say nothing about distance:
                # start again from the next box rather than from a range of 500 m
                t.range_kf = None
                continue
            sg = (height_new / denom) / g  # G' / G
            z_new = g * sg - d
            s = z_new / z                  # dX'/dX
            jz = (height_old / height_new) * sg * sg   # dZ'/dZ
            J = np.diag([s, jz, s, jz])
            kf.x = np.array([x * s, z_new, vx * s, vz * jz])
            kf.P = J @ kf.P @ J.T
            t.history = [(hx * s, (hz + d) * sg - d) for hx, hz in t.history]

    # ── Accessors used by the trajectory predictor and tests ───────────────
    def _by_id(self, track_id):
        for t in self.tracks:
            if t.track_id == track_id:
                return t
        return None

    def get_history(self, track_id, max_len=20):
        t = self._by_id(track_id)
        return [] if t is None else t.history[-max_len:]

    def get_state(self, track_id):
        """(position [x, z], velocity [vx, vz], velocity covariance 2x2) or None."""
        t = self._by_id(track_id)
        if t is None or t.range_kf is None or t.range_kf.n_updates < 3:
            return None
        kf = t.range_kf
        return kf.x[:2].copy(), kf.x[2:].copy(), kf.P[2:, 2:].copy()

    def get_velocity(self, track_id, dt=None):
        """Forward relative velocity in m/s (negative = closing); dt is unused."""
        s = self.get_state(track_id)
        return 0.0 if s is None else float(s[1][1])

    def range_nis(self):
        """
        Normalised innovation squared of every range update this video. For a
        consistent filter its mean is 2 (a 2-D measurement): much higher means
        the measurement noise is understated, much lower means overstated.
        """
        return list(self.nis_log)

