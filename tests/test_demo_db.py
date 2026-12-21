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
