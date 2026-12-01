"""Trim Kubernetes-generated service links, preserving application configuration."""

import re


def clean_environment(environment):
    result = dict(environment)
    prefixes = {
        key[:-13]
        for key in environment
        if key.endswith("_SERVICE_HOST") and key[:-13] + "_SERVICE_PORT" in environment
    }
    removed = []
    for prefix in prefixes:
        pattern = re.compile(
            re.escape(prefix)
            + r"(?:_SERVICE_HOST|_SERVICE_PORT(?:_[A-Z0-9_]+)?|_PORT|_PORT_[0-9]+_(?:TCP|UDP|SCTP)(?:_(?:ADDR|PORT|PROTO))?)$"
        )
        for key in list(result):
            if pattern.fullmatch(key):
                removed.append(key)
                del result[key]
    return result, sorted(removed)
