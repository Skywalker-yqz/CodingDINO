def contains_wrapper(active, expected):
    seen=set()
    while active is not None:
        if id(active) in seen:raise RuntimeError('cyclic wrapper chain')
        seen.add(id(active))
        if active is expected:return True
        active=getattr(active,'__wrapped__',None)
    return False
