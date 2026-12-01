import time
import unittest
from thread_prefetch import PrefetchLoader


class Loader:
    num_workers=0
    batch_size=1
    dataset=None
    def __init__(self):self.cursor=0;self.fail_at=None
    def __len__(self):return 4
    def __iter__(self):return self
    def __next__(self):
        if self.cursor==self.fail_at:raise ValueError('image hash changed')
        if self.cursor==4:raise StopIteration
        i=self.cursor;self.cursor+=1
        return dict(idx=[i],value=('unaltered',i))
    def state_dict(self):return dict(cursor=self.cursor)
    def load_state_dict(self,state):self.cursor=state['cursor']


class PrefetchTests(unittest.TestCase):
    def test_exact_consumed_checkpoint_and_recovery(self):
        raw=Loader();wrapped=PrefetchLoader(raw);it=iter(wrapped)
        self.assertEqual(next(it)['idx'],[0])
        deadline=time.monotonic()+2
        while raw.cursor<2 and time.monotonic()<deadline:time.sleep(.005)
        self.assertEqual(raw.cursor,2)
        self.assertEqual(wrapped.state_dict(),dict(cursor=1))
        state=wrapped.state_dict();state['cursor']=99
        self.assertEqual(wrapped.state_dict(),dict(cursor=1))
        wrapped.close()
        self.assertEqual([b['idx'][0]for b in wrapped],[1,2,3])
        restored=PrefetchLoader(Loader());restored.load_state_dict(dict(cursor=1))
        self.assertEqual([b['idx'][0]for b in restored],[1,2,3])
        self.assertIsNone(restored._thread)

    def test_errors_are_not_silent(self):
        raw=Loader();raw.fail_at=1;wrapped=PrefetchLoader(raw);it=iter(wrapped)
        next(it)
        with self.assertRaisesRegex(ValueError,'image hash changed'):next(it)
        self.assertEqual(wrapped.state_dict(),dict(cursor=1))
        self.assertIsNone(wrapped._thread)


if __name__=='__main__':unittest.main()
