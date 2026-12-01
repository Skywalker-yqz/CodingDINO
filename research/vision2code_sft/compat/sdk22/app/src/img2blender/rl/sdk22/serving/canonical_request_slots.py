"""Bounded request-owned cache slots; caller supplies tensor save/restore operations.
Runs at scheduling boundaries, never inside CUDA Graph capture/replay.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Entry:
    slot: int | None
    position: int
    version: str
    saved: object = None

class RequestSlots:
    def __init__(self, capacity, save, restore, reset):
        assert capacity>0
        self.capacity=capacity;self.save=save;self.restore=restore;self.reset=reset
        self.entries={};self.free=set(range(capacity));self.version=None

    def prepare(self, scheduled, finished=(), version=''):
        """scheduled maps request IDs to the exact next logical input position.
        position zero explicitly starts/recomputes a request. Nonzero orphan state
        is rejected: a cached prefix needs a separately verified restore contract.
        """
        assert version
        if len(scheduled)>self.capacity:raise ValueError('Scheduled batch exceeds slot capacity')
        if any(not isinstance(p,int) or p<0 for p in scheduled.values()):raise ValueError('Invalid logical position')
        finished=set(finished)
        # Validate before moving or modifying any cached tensors.
        for rid,pos in scheduled.items():
            old=None if rid in finished else self.entries.get(rid)
            if pos and (old is None or old.version!=version or old.position!=pos):
                raise ValueError(f'Unproven cache continuation for {rid}: requested position {pos}')
        for rid in finished:
            old=self.entries.pop(rid,None)
            if old is not None and old.slot is not None:self.free.add(old.slot)
        for rid,entry in list(self.entries.items()):
            if rid not in scheduled and entry.slot is not None:
                entry.saved=self.save(entry.slot);self.free.add(entry.slot);entry.slot=None
        result={}
        for rid,pos in scheduled.items():
            entry=self.entries.get(rid)
            if entry is None:
                entry=Entry(None,pos,version);self.entries[rid]=entry
            if entry.slot is None:
                if not self.free:raise RuntimeError('Cache ownership accounting failed')
                entry.slot=min(self.free);self.free.remove(entry.slot)
                if pos:self.restore(entry.slot,entry.saved)
            if pos==0:self.reset(entry.slot);entry.saved=None
            entry.position=pos;entry.version=version;result[rid]=entry.slot
        self.version=version
        owned=[e.slot for e in self.entries.values() if e.slot is not None]
        assert len(owned)==len(set(owned)) and set(owned).isdisjoint(self.free)
        assert len(owned)+len(self.free)==self.capacity
        return result

    def invalidate_for_weight_update(self, *, quiescent):
        """Invalidate all resident and evicted state before loading new weights.

        Caller must drain/abort the engine before this operation. This method
        does not verify a weight transfer or publish an accepted weight version.
        Reset failure deliberately leaves metadata invalid so stale continuation
        cannot proceed, even after a partially completed tensor reset.
        """
        if quiescent is not True:
            raise RuntimeError('Weight update requires a quiescent engine')
        self.entries.clear()
        self.free=set(range(self.capacity))
        self.version=None
        for slot in range(self.capacity):
            self.reset(slot)

    def commit(self, request_id, expected_position, count, version):
        entry=self.entries[request_id]
        if entry.slot is None or entry.version!=version or entry.position!=expected_position or count<=0:
            raise ValueError('Invalid cache state commit')
        entry.position+=count
