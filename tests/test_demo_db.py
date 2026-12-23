"""The Gradio demo's SQLite database (platform/api/demo_db.py)."""
import importlib
import sqlite3


def test_stale_demo_database_is_moved_aside(tmp_path, monkeypatch):
    """A file from an older schema (here: risk_score, no fcw_level) is kept as
    <file>.old-schema and replaced, instead of failing on every insert."""
    db = tmp_path / 'demo.db'
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE frame_results (id INTEGER PRIMARY KEY, video_id INTEGER, '
                'frame_idx INTEGER, timestamp_s FLOAT, risk_score FLOAT NOT NULL, '
                'n_vehicles INTEGER, n_pedestrians INTEGER)')
    con.commit()
    con.close()
    monkeypatch.setenv('DEMO_DB_PATH', str(db))
    import api.demo_db as demo_db
    demo_db = importlib.reload(demo_db)
    try:
        assert demo_db._stale_tables() == ['frame_results']
        demo_db.init_demo_db()
        assert (tmp_path / 'demo.db.old-schema').exists()
        assert demo_db._stale_tables() == []
        cols = [r[1] for r in sqlite3.connect(db).execute('PRAGMA table_info(frame_results)')]
        assert 'fcw_level' in cols and 'risk_score' not in cols
        demo_db.init_demo_db()                      # current schema: left alone
        assert not (tmp_path / 'demo.db.old-schema.old-schema').exists()
    finally:
        demo_db.engine.dispose()
        monkeypatch.delenv('DEMO_DB_PATH')
        importlib.reload(demo_db)


def test_save_analysis_writes_frames_detections_and_events(tmp_path, monkeypatch):
    """The demo's save path (shared with the Celery worker via
    api.services.results_writer): one frame row per result, one detection row
    per object, and an FCW_WARNING event for a run of warning frames."""
    monkeypatch.setenv('DEMO_DB_PATH', str(tmp_path / 'demo.db'))
    import numpy as np
    import api.demo_db as demo_db
    import api.demo_storage as demo_storage
    demo_db = importlib.reload(demo_db)
    demo_storage = importlib.reload(demo_storage)
    try:
        demo_db.init_demo_db()
        car = {'class_name': 'car', 'confidence': 0.9, 'track_id': 3, 'world_x': 0.2, 'world_z': 14.0}
        results = []
        for i in range(30):
            level = 'warning' if 10 <= i < 20 else 'clear'
            results.append({'rgb': np.zeros((256, 512, 3), np.uint8), 'detections': [car],
                            'fcw': {'level': level, 'ttc_s': 1.8 if level == 'warning' else None}})
        vid, events = demo_storage.save_analysis('clip.mp4', '/tmp/clip.mp4', results, src_fps=30.0, stride=4)
        con = sqlite3.connect(tmp_path / 'demo.db')
        assert con.execute('SELECT COUNT(*) FROM frame_results WHERE video_id = ?', (vid,)).fetchone()[0] == 30
        assert con.execute('SELECT COUNT(*) FROM detections').fetchone()[0] == 30
        assert con.execute("SELECT COUNT(*) FROM frame_results WHERE fcw_level = 'warning'").fetchone()[0] == 10
        assert [e['type'] for e in events] == ['FCW_WARNING']
        assert demo_storage.get_history()[0]['Warning'] == '33% of frames'
        # A file from before 2026-12-23 holds the severities in capitals
        con.execute('UPDATE events SET severity = upper(severity)')
        con.commit()
        demo_db.init_demo_db()
        assert [e['Severity'] for e in demo_storage.get_video_events(vid)] == ['MEDIUM']
    finally:
        demo_db.engine.dispose()
        monkeypatch.delenv('DEMO_DB_PATH')
        importlib.reload(demo_db)
        importlib.reload(demo_storage)
