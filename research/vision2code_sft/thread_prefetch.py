# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One-batch CPU prefetch with a consumed, rather than prefetched, cursor.

The native StatefulDataLoader has num_workers=0. Only its owner thread calls
next/state_dict. Checkpoints receive a deep copy captured after the last batch
delivered to the training loop. No model input, mask or image is rewritten.
"""
import copy
import queue
import threading


class PrefetchLoader:
    def __init__(self, loader):
        self.loader=loader
        if loader.num_workers!=0:
            raise ValueError('Thread prefetch requires a synchronous native loader')
        self._thread=None
        self._pending_state=None
        self._delivered_state=copy.deepcopy(loader.state_dict())
        self.delivered_indices=[]

    def __len__(self):
        return len(self.loader)

    @property
    def dataset(self):
        return self.loader.dataset

    @property
    def batch_size(self):
        return self.loader.batch_size

    def state_dict(self):
        # Never ask a live producer for its advanced state.
        return copy.deepcopy(self._delivered_state)

    def load_state_dict(self,state):
        self.close()
        self._pending_state=copy.deepcopy(state)
        self._delivered_state=copy.deepcopy(state)

    def __iter__(self):
        self.close()
        if self._pending_state is not None:
            self.loader.load_state_dict(self._pending_state)
            self._pending_state=None
        self._queue=queue.Queue(maxsize=1)
        self._stop=threading.Event()
        self._slot=threading.Semaphore(1)
        self._thread=threading.Thread(target=self._produce,name='v2c-cpu-prefetch',daemon=True)
        self._thread.start()
        return self

    def _put(self,kind,value,state=None):
        while not self._stop.is_set():
            try:
                self._queue.put((kind,value,state),timeout=.1)
                return True
            except queue.Full:
                pass
        return False

    def _produce(self):
        try:
            iterator=iter(self.loader)
            while not self._stop.is_set():
                if not self._slot.acquire(timeout=.1):
                    continue
                if self._stop.is_set():
                    return
                try:
                    batch=next(iterator)
                except StopIteration:
                    self._put('end',None)
                    return
                state=copy.deepcopy(self.loader.state_dict())
                if not self._put('batch',batch,state):
                    return
        except BaseException as error:
            self._put('error',error)

    def __next__(self):
        if self._thread is None:
            self.__iter__()
        kind,value,state=self._queue.get()
        if kind=='end':
            self.close()
            raise StopIteration
        if kind=='error':
            self.close()
            raise value
        self._delivered_state=state
        if 'idx' in value:
            ids=value['idx'].tolist() if hasattr(value['idx'],'tolist') else value['idx']
            self.delivered_indices.extend(int(i) for i in ids)
        self._slot.release()
        return value

    def close(self):
        if self._thread is None:
            return
        self._stop.set()
        self._slot.release()
        self._thread.join(timeout=60)
        if self._thread.is_alive():
            raise TimeoutError('CPU prefetch did not finish its current batch within 60 seconds')
        self._thread=None
        # The producer may have fetched one more batch than the consumer.
        # A subsequent iterator must start at the consumed cursor as well.
        self._pending_state=copy.deepcopy(self._delivered_state)
        while not self._queue.empty():
            self._queue.get_nowait()
