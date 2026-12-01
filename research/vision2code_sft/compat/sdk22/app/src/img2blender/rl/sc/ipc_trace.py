"""CPU-only IPC progress receipts; no payload, tensor or protocol changes."""

import json
import os
import socket
import time
from pathlib import Path


class IPCTrace:
    def __init__(self, directory, role, rank, **identity):
        self.started = time.monotonic()
        self.path = Path(directory) / f"{role}-{socket.gethostname()}-{rank}-{os.getpid()}.json"
        self.data = dict(role=role, rank=rank, pid=os.getpid(), host=socket.gethostname(),
                         events=[], sent_batches=0, received_batches=0,
                         sent_bytes=0, received_bytes=0, **identity)
        self.event("entered")

    def event(self, phase):
        self.data["events"].append(dict(phase=phase, elapsed_s=time.monotonic() - self.started))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.data, indent=2) + "\n")
        temporary.replace(self.path)

    def proxy(self, wrapped):
        if self.data['role'] == 'source' and os.environ.get('BLENDER_SC_IPC_SERIAL_ACK') == '1':
            self.data['serial_actual_acks'] = True
            return SerialAckSocket(wrapped, self)
        return TracedSocket(wrapped, self)

    def milestone(self, batch):
        return batch in (1, 2, 3) or batch % 10 == 0


class TracedSocket:
    def __init__(self, wrapped, trace):
        self.wrapped, self.trace = wrapped, trace

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def send_pyobj(self, payload, *args, **kwargs):
        first = self.trace.data["sent_batches"] == 0
        if first:
            self.trace.event("first_send_started")
        result = self.wrapped.send_pyobj(payload, *args, **kwargs)
        if isinstance(payload, tuple) and len(payload) == 3:
            self.trace.data["sent_batches"] += 1
            self.trace.data["sent_bytes"] += int(payload[2])
            batch = self.trace.data['sent_batches']
            if not first and self.trace.milestone(batch):
                self.trace.event(f'batch_{batch}_send_returned')
        if first:
            self.trace.event("first_send_returned")
        return result

    def recv_pyobj(self, *args, **kwargs):
        payload = self.wrapped.recv_pyobj(*args, **kwargs)
        first = self.trace.data["received_batches"] == 0
        if isinstance(payload, tuple) and len(payload) == 3:
            self.trace.data["received_batches"] += 1
            self.trace.data["received_bytes"] += int(payload[2])
            batch = self.trace.data['received_batches']
            if not first and self.trace.milestone(batch):
                self.trace.event(f'batch_{batch}_received')
        if first:
            self.trace.event("first_receive_returned")
        return payload


class SerialAckSocket(TracedSocket):
    """Keep native framing while fencing each producer batch on its real ACK.

    Native exporters may enqueue GPU collectives while the consumer is still
    loading the prior IPC view. Do not advance the exporter in that window.
    Its later recv consumes the already received ACK exactly once.
    """
    def __init__(self, wrapped, trace, expected_ack=b'ack'):
        super().__init__(wrapped, trace)
        self.expected_ack = expected_ack
        self.pending_ack = None

    def send_pyobj(self, payload, *args, **kwargs):
        if self.pending_ack is not None:
            raise RuntimeError('Native exporter did not consume its preceding ACK')
        result = super().send_pyobj(payload, *args, **kwargs)
        first = not self.trace.data.get('actual_acks')
        if first:
            self.trace.event('first_ack_wait_started')
        elif self.trace.milestone(self.trace.data['sent_batches']):
            self.trace.event(f"batch_{self.trace.data['sent_batches']}_ack_wait_started")
        ack = self.wrapped.recv()
        if ack != self.expected_ack:
            raise RuntimeError('Native receiver returned an invalid IPC ACK')
        self.pending_ack = ack
        self.trace.data['actual_acks'] = self.trace.data.get('actual_acks', 0) + 1
        if first:
            self.trace.event('first_ack_received')
        elif self.trace.milestone(self.trace.data['sent_batches']):
            self.trace.event(f"batch_{self.trace.data['sent_batches']}_ack_received")
        return result

    def recv(self, *args, **kwargs):
        if args or kwargs or self.pending_ack is None:
            raise RuntimeError('Unexpected native exporter IPC receive')
        ack, self.pending_ack = self.pending_ack, None
        return ack
