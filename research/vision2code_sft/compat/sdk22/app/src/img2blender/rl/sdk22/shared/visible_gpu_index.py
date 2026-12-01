"""Resolve Ray's assigned physical identifier in a restricted CUDA namespace."""
def resolve_visible_index(assigned, visible):
    if isinstance(assigned, float) and assigned.is_integer():assigned=int(assigned)
    physical=str(assigned)
    if visible is None:
        if not physical.isdigit():raise ValueError('UUID assignment requires explicit visible devices')
        return int(physical)
    ids=[x.strip() for x in visible.split(',') if x.strip()]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate visible device identifiers')
    if physical not in ids:raise ValueError(f'Assigned GPU {physical} absent from visible devices {ids}')
    return ids.index(physical)
