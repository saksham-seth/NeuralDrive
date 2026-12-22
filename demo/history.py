"""
What the /history page of a local demo shows: clips analysed on this machine and
their events. A public Space doesn't have it. Storage is platform/api (SQLite).
"""
import os
import sys

sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'platform'))

from api.demo_db import init_demo_db
from api.demo_storage import get_analytics, get_history, get_video_events, save_analysis

init_demo_db()

EVENT_NAMES = {'FCW WARNING': 'Collision warning', 'CLOSE FOLLOWING': 'Close following',
               'PEDESTRIAN ALERT': 'Pedestrian near the lane'}


def save(name, path, results, fps, stride):
    save_analysis(name, path, results, fps, stride)


def data():
    """The page's rows: the 30 latest clips with their events, and the number of clips kept."""
    clips = []
    for row in get_history(limit=30):
        events = [{'name': EVENT_NAMES.get(e['Type'], e['Type']), 'start': e['Start'], 'end': e['End']}
                  for e in get_video_events(row['ID'])]
        clips.append({'name': row['Clip'], 'when': row['Analyzed'], 'length': row['Duration'],
                      'warning': row['Warning'], 'events': events})
    return {'clips': clips, 'total': get_analytics()['total_clips']}
