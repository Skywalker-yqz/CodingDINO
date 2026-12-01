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
"""Locate Python stdin failures in a single, unambiguous shell heredoc."""

import re


_HEADER = re.compile(r"^\s*python(?:3(?:\.\d+)?)?\s+(?:-\s+)?<<\s*(['\"])([A-Za-z_][A-Za-z_0-9]*)\1\s*$")
_STDIN_LINE = re.compile(r'File "<stdin>", line (\d+)')


def python_stdin_diagnostic(command, result):
    """Return bounded source context only when traceback and heredoc agree.

    This does not execute, rewrite, fix, or classify the submitted code. Compound
    shell commands, multiple heredocs and non-Python errors are left untouched.
    """
    if (result.get('status') != 'failed' or result.get('preview_only') is True
            or not isinstance(command, str)):
        return None
    lines = command.splitlines()
    if len(lines) < 3:
        return None
    match = _HEADER.fullmatch(lines[0])
    if match is None:
        return None
    marker = match.group(2)
    endings = [index for index, line in enumerate(lines[1:], 1) if line == marker]
    if endings != [len(lines)-1]:
        return None
    locations = _STDIN_LINE.findall(result.get('output', ''))
    if not locations:
        return None
    line = int(locations[-1])
    source = lines[1:-1]
    if not 1 <= line <= len(source):
        return None
    start, end = max(1, line-2), min(len(source), line+2)
    excerpt = '\n'.join(f'{number}: {source[number-1][:300]}' for number in range(start, end+1))
    return {'language': 'python', 'source': 'submitted shell heredoc', 'line': line,
            'excerpt': excerpt,
            'instruction': 'The command failed at this source location. Correct the cause before retrying; no automatic repair was made.'}
