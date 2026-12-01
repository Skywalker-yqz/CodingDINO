"""CPU provenance for prefixes computed since a successful cache-reset/refit.

Only used while retained requests restart. Native cache reset/restore remains
mandatory; this ledger never supplies or changes numerical state.
"""

class PrefixEpoch:
    def __init__(self):
        self.reset()

    def reset(self):
        self.version = None
        self.rows = {}

    def publish(self, version):
        self.reset()
        self.version = version

    @staticmethod
    def tokens(request, end):
        if request.prompt_token_ids is None or request.prompt_embeds is not None or request.lora_request is not None:
            raise RuntimeError("Unqualified partial prefix input representation")
        n = min(end, len(request.prompt_token_ids))
        result = request.prompt_token_ids[:n] + request.output_token_ids[:end-n]
        if len(result) != end:
            raise RuntimeError("Missing computed prefix tokens")
        return tuple(result)

    @staticmethod
    def images(request, end):
        rows = []
        for feature in request.mm_features:
            position = feature.mm_position
            if position.offset < end:
                if not feature.identifier:
                    raise RuntimeError("Missing multimodal cache identity")
                rows.append((feature.identifier, position.offset, position.length))
        return tuple(rows)

    def complete(self, request, end, version):
        if version != self.version:
            raise RuntimeError("Prefix completion weight version mismatch")
        # Snapshot CPU identities; do not retain model-runner/GPU request state.
        self.rows[request.req_id] = (self.tokens(request, end), self.images(request, end))

    def verify(self, request, position, version):
        if version != self.version:
            raise RuntimeError("Retained prefix has no published cache epoch")
        if position == 0:
            return
        tokens, images = self.tokens(request, position), self.images(request, position)
        for old_tokens, old_images in self.rows.values():
            if len(old_tokens) >= position and old_tokens[:position] == tokens:
                if tuple(row for row in old_images if row[1] < position) == images:
                    return
        raise RuntimeError("Retained partial prefix lacks current-version recomputation provenance")
