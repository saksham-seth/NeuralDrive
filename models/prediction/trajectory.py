import numpy as np


class TrajectoryPredictor:
    """
    Predicts K future trajectory hypotheses for a tracked object.

    Input  : position history in world (X, Z) coordinates (metres)
    Output : K arrays of shape (T, 2), each a possible future path
    """

    def __init__(self, n_hypotheses=5, n_future_steps=12, dt=0.5):
        """
        n_hypotheses  : number of possible future paths (K)
        n_future_steps: how many timesteps to predict (T)
        dt            : seconds between steps (0.5s = 2Hz, so T=12 = 6 seconds)
        """
        self.K  = n_hypotheses
        self.T  = n_future_steps
        self.dt = dt

    def predict(self, position_history, frame_dt=None):
        """
        Predict K possible future trajectories.

        position_history : list of (world_x, world_z) tuples.
                           Needs at least 2 points to estimate velocity.

        Returns : list of K numpy arrays, each shape (T, 2)
                  Each array is one possible future: rows are timesteps,
                  cols are (world_x, world_z).
        """
        if len(position_history) == 0:
            # No history at all -- object appeared this frame, predict stationary
            return [np.zeros((self.T, 2)) for _ in range(self.K)]

        if len(position_history) == 1:
            # Only one frame of history -- can't estimate velocity
            last = np.array(position_history[-1], dtype=np.float32)
            return [np.tile(last, (self.T, 1)) for _ in range(self.K)]

        # Use the last few positions to estimate velocity
        # We use up to the last 5 positions to smooth out jitter
        recent = np.array(position_history[-5:], dtype=np.float32)

        # Velocity = displacement per second. History is sampled once per
        # *processed* frame (frame_dt seconds apart, = stride / fps), which is
        # NOT the prediction step self.dt. Mixing the two was a units bug.
        frame_dt      = frame_dt if frame_dt else self.dt
        displacements = np.diff(recent, axis=0)                  # [N-1, 2] m/frame
        v_mean        = displacements.mean(axis=0) / frame_dt    # m/s

        # Standard deviation of velocity (gives us the uncertainty spread)
        # Add a small floor (0.2 m/s) so even stationary objects have some spread
        v_std = displacements.std(axis=0) / frame_dt + 0.2      # m/s

        last_pos    = recent[-1]
        trajectories = []

        for k in range(self.K):
            # Noise scale increases with k: hypothesis 0 is "most likely",
            # hypothesis 4 is "more exploratory"
            noise_scale = 0.05 * (k + 1)

            trajectory  = []
            pos         = last_pos.copy()

            for t in range(self.T):
                # Hypothesis 0 is the deterministic constant-velocity mean (the
                # one drawn on the BEV); others are perturbed samples.
                if k == 0:
                    noise = np.zeros(2)
                else:
                    noise = np.random.normal(0.0, v_std * noise_scale, size=2)
                vel   = v_mean + noise

                # Simple forward integration: new position = old + velocity * dt
                pos   = pos + vel * self.dt
                trajectory.append(pos.copy())

            trajectories.append(np.array(trajectory, dtype=np.float32))

        return trajectories   # list of K arrays, each (T, 2)

    def predict_all_tracks(self, tracked_detections, tracker, frame_dt=None):
        """
        Convenience method: predict trajectories for every tracked object.

        tracked_detections : output of IoUTracker.update() (list of dicts with track_id)
        tracker            : the IoUTracker instance

        Returns : dict mapping track_id -> list of K trajectory arrays
        """
        results = {}
        for det in tracked_detections:
            tid     = det['track_id']
            history = tracker.get_history(tid)
            results[tid] = self.predict(history, frame_dt=frame_dt)
        return results

    def uncertainty_at_step(self, trajectories, step):
        """
        Given K trajectory hypotheses, compute the spread (uncertainty) at
        a specific future timestep. Returns the standard deviation of the
        K positions at that step (one number per axis, then take the mean).

        Useful for the risk score: if all 5 hypotheses agree, uncertainty is low.
        If they fan out wildly, uncertainty is high.
        """
        positions = np.array([traj[step] for traj in trajectories])  # [K, 2]
        return positions.std(axis=0).mean()   # scalar