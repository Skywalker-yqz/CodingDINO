"""Reopen shared-storage files after transient ESTALE, never hide persistent errors."""
import errno,json,time

def read_json(path, attempts=5):
    for attempt in range(attempts):
        try:
            return json.loads(path.read_text())
        except OSError as exc:
            if exc.errno != errno.ESTALE or attempt == attempts-1:
                raise
            time.sleep(0.2 * (attempt+1))
