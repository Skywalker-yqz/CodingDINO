"""Fresh process launcher avoids unsafe Python preexec_fn in a threaded server."""

import json
import os
import sys


def main():
    sys.path.insert(0, os.path.dirname(__file__))
    from sandbox import child_setup

    c = json.loads(sys.argv[1])
    child_setup(c["jail"], c["job"], c["uid"], c["cpu_seconds"], c["memory_mb"])()
    os.execve(
        "/opt/blender/blender",
        [
            "/opt/blender/blender",
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--threads",
            str(c["threads"]),
            "--python-exit-code",
            "1",
            "--python",
            "/jobs/" + c["job"] + "/worker.py",
        ],
        {
            "HOME": "/jobs/" + c["job"],
            "TMPDIR": "/jobs/" + c["job"],
            "PATH": "/usr/bin:/bin",
            "LD_LIBRARY_PATH": "/opt/blender/lib",
            "BLENDER_USER_RESOURCES": "/jobs/" + c["job"] + "/user",
            "OMP_NUM_THREADS": str(c["threads"]),
        },
    )


if __name__ == "__main__":
    main()
