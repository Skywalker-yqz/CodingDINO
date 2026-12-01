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
"""HTTP completion transport with lazy server-exact context sizing."""

import asyncio
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp

from .server_context import ServerContextLimit, parse_context_rejection


async def request_completion(session: aiohttp.ClientSession, endpoint: str, payload: dict[str, Any], headers: dict[str, str] | None = None, *, server_context_budget: bool = False) -> dict[str, Any]:
    # Reuse the identical seed and payload; no tool actions have run for this turn.
    for attempt in range(3):
        try:
            async with session.post(endpoint, json=payload, headers=headers) as response:
                if server_context_budget and response.status == 400:
                    rejection = parse_context_rejection(await response.json(content_type=None))
                    if rejection is not None:
                        if rejection.exact:
                            raise rejection
                        # vLLM may report only max_input+1 after truncating its
                        # rejection count. Count on that service only when a
                        # generation request does not fit, without sampling.
                        parts = urlsplit(endpoint)
                        path = parts.path.removesuffix('/v1/chat/completions') + '/tokenize'
                        tokenizer_endpoint = urlunsplit((parts.scheme, parts.netloc, path, '', ''))
                        token_request = {k: payload[k] for k in ('model', 'messages', 'tools', 'chat_template_kwargs') if k in payload}
                        # ChatCompletionRequest normalizes this alias, but the
                        # vLLM 0.29 tokenize endpoint does not. Preserve the same
                        # reasoning tokens without mutating the sampled history.
                        if 'messages' in token_request:
                            token_request['messages'] = [
                                dict(message, reasoning=message['reasoning_content'])
                                if message.get('reasoning') is None and message.get('reasoning_content') is not None
                                else message
                                for message in token_request['messages']
                            ]
                        async with session.post(tokenizer_endpoint, json=token_request, headers=headers) as counted:
                            body = await counted.json(content_type=None)
                            if counted.status == 400:
                                limit = parse_context_rejection(body)
                                if limit is not None and limit.prompt_tokens >= limit.context_tokens:
                                    raise limit
                            counted.raise_for_status()
                            count, maximum = body['count'], body['max_model_len']
                            if type(count) is not int or type(maximum) is not int or count < 0 or maximum <= 0:
                                raise ValueError('Invalid vLLM tokenizer context receipt')
                            raise ServerContextLimit(count, maximum)
                response.raise_for_status()
                return await response.json()
        except aiohttp.ClientConnectionError:
            if attempt == 2:
                raise
            await asyncio.sleep(1 + attempt)
        except TimeoutError as error:
            # Distinguish a transport deadline from the whole episode's wall
            # deadline. Do not silently replay a possibly sampled generation.
            raise TimeoutError('model_request_timeout') from error

