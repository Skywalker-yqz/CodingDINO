"""Diagnostic only: force captured tokens, preserving pre-processor raw logprobs."""
from vllm.v1.sample.logits_processor.interface import LogitsProcessor,MoveDirectionality

class ForceCapturedTokens(LogitsProcessor):
    def __init__(self,vllm_config,device,is_pin_memory):self.requests={}
    def is_argmax_invariant(self):return False
    def update_state(self,update):
        if update is None:return
        for i in update.removed:self.requests.pop(i,None)
        for i,params,prompt,output in update.added:
            tokens=(params.extra_args or {}).get('forced_tokens')
            if tokens is not None:self.requests[i]=(tokens,output)
            else:self.requests.pop(i,None)
        for a,b,direction in update.moved:
            if direction==MoveDirectionality.SWAP:
                left=self.requests.pop(a,None);right=self.requests.pop(b,None)
                if left is not None:self.requests[b]=left
                if right is not None:self.requests[a]=right
            else:
                self.requests.pop(b,None)
                if a in self.requests:self.requests[b]=self.requests.pop(a)
    def apply(self,logits):
        for i,(tokens,output) in self.requests.items():
            if len(output)<len(tokens):
                logits[i].fill_(float('-inf'))
                logits[i,tokens[len(output)]]=0
        return logits
