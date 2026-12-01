"""Opt-in PPU refit initialization via the classic single-ID NCCL API.

Preserve NeMo's transport, streams, buffers and watchdog. Never fall back after
a failed collective: all ranks must select this implementation before init.
"""
def install():
    from nccl.core.communicator import Communicator
    from nccl.core.utils import UniqueId
    from nccl.bindings import nccl
    import nemo_rl.distributed.stateless_process_group as target

    class ClassicSingleIdCommunicator(Communicator):
        @classmethod
        def init(cls, nranks, rank, unique_id, config=None):
            if config is not None:
                raise ValueError('PPU single-ID adapter does not discard NCCLConfig')
            if not isinstance(unique_id, UniqueId):
                raise ValueError('PPU single-ID adapter requires exactly one UniqueId')
            return cls._from_comm(nccl.comm_init_rank(int(nranks), bytearray(unique_id.as_bytes), int(rank)))

    target.Communicator=ClassicSingleIdCommunicator
    return {'init_api':'ncclCommInitRank','scope':'NeMo stateless refit only','fallback':False}
