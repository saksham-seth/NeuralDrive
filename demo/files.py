"""The demo's files on disk: which upload may be read, and when results go."""
import os
import time


def uploaded_path(video, folder):
    """
    The path of an uploaded file, or None. A request can name any path, and the
    demo deletes the file when it is done with it, so it has to be a file in
    the folder where the server stores uploads.
    """
    path = os.path.realpath(str((video or {}).get('path') or ''))
    return path if path.startswith(os.path.realpath(folder) + os.sep) and os.path.isfile(path) else None


def forget_old(folder, max_age_s, now=None):
    """Delete the files in a folder that are older than max_age_s."""
    now = time.time() if now is None else now
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if now - os.path.getmtime(path) > max_age_s:
            os.remove(path)
