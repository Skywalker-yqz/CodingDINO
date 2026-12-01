"""One shared coordinator for ALL Gym HTTP workers; a lease lasts one call.

No timeout frees an ambiguous backend request. It quarantines instead, so a
retry cannot silently duplicate generation or cross a policy update boundary.
"""

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Router:
    def __init__(
        self,
        limit=64,
        per_replica=8,
        event_path=None,
        mode="dynamic",
        affinity_config=None,
        episodes_per_replica=2,
    ):
        if mode not in ("fixed", "dynamic", "hash", "soft_affinity"):
            raise ValueError(mode)
        self.limit, self.per_replica, self.mode = limit, per_replica, mode
        self.version = None
        self.urls, self.leases, self.sessions, self.history = [], {}, {}, {}
        self.last, self.seq = [], 0
        self.paused = True
        self.lock = threading.RLock()
        self.event_path = event_path
        self.affinity_config = affinity_config
        self.hints = {}
        self.episodes_per_replica = episodes_per_replica
        self.episode_bindings = {}
        self.closed_episodes = set()
        if mode == "soft_affinity" and affinity_config is None:
            raise ValueError("Soft affinity requires explicit SchedulerConfig")

    def event(self, name, **data):
        row = dict(event=name, monotonic=time.monotonic(), wall_time=time.time(), **data)
        if self.event_path:
            with open(self.event_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def pause(self):
        with self.lock:
            if self.leases:
                raise RuntimeError("Cannot refit with outstanding or ambiguous requests")
            if self.episode_bindings:
                raise RuntimeError("Cannot refit while fixed episodes still own replica slots")
            self.paused = True

    def publish(self, version, urls, ready_versions):
        with self.lock:
            if self.leases or self.episode_bindings or not self.paused:
                raise RuntimeError("Publish requires a drained, paused router")
            if not urls or len(set(urls)) != len(urls) or ready_versions != [version] * len(urls):
                raise ValueError("All distinct replicas must acknowledge the same version")
            if self.version is not None and version <= self.version:
                raise ValueError("Version must strictly increase")
            self.version, self.urls, self.last = version, list(urls), [-1] * len(urls)
            self.paused = False
            self.hints.clear()
            self.event(
                "published",
                weight_version=version,
                replicas=len(urls),
                model_concurrency=self.limit,
                per_replica=self.per_replica,
                episodes_per_replica=self.episodes_per_replica,
            )

    def acquire(self, request_id, session, input_hash, estimated_tokens, urls, prefix_blocks=None):
        with self.lock:
            if self.paused or urls != self.urls:
                raise RuntimeError("Router unpublished or endpoint identity changed")
            if request_id in self.history or request_id in self.leases:
                raise RuntimeError("Duplicate request ID")
            if session in self.sessions:
                raise RuntimeError("One in-flight model call per episode")
            if session in self.closed_episodes:
                raise RuntimeError("Episode has already ended")
            previous = self.history.get("session:" + session)
            if previous is not None and previous != self.version:
                raise RuntimeError("Episode cannot cross policy versions")
            counts, costs = [0] * len(urls), [0] * len(urls)
            for lease in self.leases.values():
                i = lease["replica"]
                counts[i] += 1
                costs[i] += lease["estimated_tokens"]
            if len(self.leases) >= self.limit:
                return {"wait": True}
            eligible = [i for i in range(len(urls)) if counts[i] < self.per_replica]
            if self.mode == "fixed":
                if session in self.episode_bindings:
                    owner = self.episode_bindings[session]
                    eligible = [owner] if owner in eligible else []
                else:
                    slots = [0] * len(urls)
                    for owner in self.episode_bindings.values():
                        slots[owner] += 1
                    eligible = [i for i in eligible if slots[i] < self.episodes_per_replica]
                    if eligible:
                        eligible = [min(eligible, key=lambda i: (slots[i], self.last[i]))]
            if self.mode == "hash":
                h = int.from_bytes(hashlib.sha256(session.encode()).digest()[:8], "big") % len(urls)
                eligible = [h] if h in eligible else []
            if not eligible:
                return {"wait": True}
            reuse = [0] * len(urls)
            if self.mode == "soft_affinity":
                cfg = self.affinity_config
                now = time.monotonic()
                self.hints = {
                    k: v for k, v in self.hints.items() if now - v[1] <= cfg.hint_ttl_seconds
                }
                for block in prefix_blocks or []:
                    if (
                        not isinstance(block["hash"], str)
                        or type(block["tokens"]) is not int
                        or block["tokens"] < 0
                    ):
                        raise ValueError("Invalid routing hint")
                    for i in eligible:
                        if (self.version, i, block["hash"]) in self.hints:
                            reuse[i] = max(reuse[i], min(block["tokens"], estimated_tokens))
                minimum = min(counts[i] for i in eligible)
                eligible = [i for i in eligible if counts[i] <= minimum + cfg.affinity_load_slack]

                def score(i):
                    credit = cfg.affinity_credit * reuse[i] / max(1, estimated_tokens)
                    backlog = min(1, costs[i] / max(1, estimated_tokens)) * 0.1
                    return (counts[i] + backlog - credit, costs[i], self.last[i])

                replica = min(eligible, key=score)
            else:
                replica = min(eligible, key=lambda i: (counts[i], costs[i], self.last[i]))
            self.seq += 1
            self.last[replica] = self.seq
            lease = dict(
                request_id=request_id,
                session=session,
                input_hash=input_hash,
                estimated_tokens=max(0, estimated_tokens),
                replica=replica,
                weight_version=self.version,
                url=urls[replica],
                prefix_blocks=prefix_blocks or [],
                estimated_reusable_tokens=reuse[replica],
            )
            self.leases[request_id] = lease
            self.sessions[session] = request_id
            if self.mode == "fixed":
                self.episode_bindings[session] = replica
            self.history["session:" + session] = self.version
            self.event("dispatched", **lease)
            return dict(lease, wait=False)

    def finish(self, request_id, terminal, detail=None):
        with self.lock:
            lease = self.leases[request_id]
            if not terminal:
                lease["quarantined"] = True
                self.paused = True
                self.event("quarantined", **lease, detail=detail)
                return {"released": False}
            if (
                self.mode == "soft_affinity"
                and isinstance(detail, dict)
                and detail.get("success") is True
            ):
                now = time.monotonic()
                for block in lease["prefix_blocks"]:
                    self.hints[(lease["weight_version"], lease["replica"], block["hash"])] = (
                        block["tokens"],
                        now,
                    )
                excess = len(self.hints) - self.affinity_config.hint_capacity
                if excess > 0:
                    for key in sorted(self.hints, key=lambda k: self.hints[k][1])[:excess]:
                        del self.hints[key]
            del self.leases[request_id]
            del self.sessions[lease["session"]]
            if lease["session"] in self.closed_episodes:
                self.episode_bindings.pop(lease["session"], None)
            self.history[request_id] = lease["weight_version"]
            self.event("terminal", **lease, detail=detail)
            return {"released": True}

    def complete_episode(self, session):
        with self.lock:
            self.closed_episodes.add(session)
            if session in self.sessions:
                # Keep the slot while an outstanding or quarantined model call
                # still owns it. A timeout/cancel is not proof of termination.
                return {"released": False, "pending_request": self.sessions[session]}
            owner = self.episode_bindings.pop(session, None)
            self.event("episode_completed", session=session, replica=owner)
            return {"released": True}

    def snapshot(self):
        with self.lock:
            return dict(
                version=self.version,
                urls=self.urls,
                paused=self.paused,
                active=list(self.leases.values()),
                mode=self.mode,
                model_concurrency=self.limit,
                per_replica=self.per_replica,
                episodes_per_replica=self.episodes_per_replica,
                episode_bindings=dict(self.episode_bindings),
            )


def serve(router, host="0.0.0.0", port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                # Publication/refit is deliberately controller-local, not HTTP.
                method = {
                    "/acquire": router.acquire,
                    "/finish": router.finish,
                    "/complete_episode": router.complete_episode,
                    "/snapshot": router.snapshot,
                }[self.path]
                data, status = method(**body), 200
            except Exception as exc:
                data, status = {"error": repr(exc)}, 409
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class Server(ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True

    server = Server((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
