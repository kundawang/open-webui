"""Fixed message-sequence factories for context compaction tests.

Two representations are exercised, matching what the compaction code receives:

- Chat Completions form: assistant messages carry ``tool_calls`` and results are
  separate ``tool`` messages (the tool-loop path in the middleware).
- Stored envelope form: an assistant reply keeps its whole turn in ``output``
  items (messages replayed from the database).
"""

from open_webui.utils.misc import TOOL_RESULT_IMAGE_MESSAGE_TEXT


def user(uid, content, *, files=None, sources=None):
    message = {'id': uid, 'role': 'user', 'content': content}
    if files:
        message['files'] = files
    if sources:
        message['sources'] = sources
    return message


def assistant(aid, content='', *, tool_calls=None):
    message = {'id': aid, 'role': 'assistant', 'content': content}
    if tool_calls:
        message['tool_calls'] = tool_calls
    return message


def tool_message(call_id, content):
    return {'role': 'tool', 'tool_call_id': call_id, 'content': content}


def tool_call(call_id, name, arguments=None):
    return {
        'id': call_id,
        'type': 'function',
        'function': {'name': name, 'arguments': arguments or '{}'},
    }


def tool_image_user(urls):
    """Synthetic user message produced when tool results contain images."""
    return {
        'role': 'user',
        'content': [
            {'type': 'text', 'text': TOOL_RESULT_IMAGE_MESSAGE_TEXT},
            *[{'type': 'image_url', 'image_url': {'url': url}} for url in urls],
        ],
    }


def plain_turns(count, *, prefix='turn'):
    """``count`` plain user/assistant turns with distinct, traceable content."""
    messages = []
    for index in range(count):
        messages.append(user(f'u{index}', f'{prefix}-user-{index}'))
        messages.append(assistant(f'a{index}', f'{prefix}-answer-{index}'))
    return messages


def tool_turn(index, *, with_image=False, result_text=None):
    """One complete Chat Completions-form user turn around a tool call."""
    call_id = f'call-{index}'
    messages = [
        user(f'tu{index}', f'tool-user-{index}'),
        assistant(
            f'ta{index}',
            tool_calls=[tool_call(call_id, 'search')],
        ),
        tool_message(call_id, result_text or f'tool-result-{index}'),
    ]
    if with_image:
        messages.append(tool_image_user([f'https://example.test/img-{index}.png']))
    messages.append(assistant(f'tf{index}', f'final-answer-{index}'))
    return messages


def tool_turns(count, **kwargs):
    messages = []
    for index in range(count):
        messages.extend(tool_turn(index, **kwargs))
    return messages


def envelope_assistant(aid, call_id, result, *, with_image=False):
    """Stored assistant envelope: call, result and final text in one message."""
    output = [
        {
            'type': 'function_call',
            'id': f'item-{call_id}',
            'call_id': call_id,
            'name': 'search',
            'arguments': '{}',
            'status': 'completed',
        },
        {
            'type': 'function_call_output',
            'id': f'item-out-{call_id}',
            'call_id': call_id,
            'output': [{'type': 'input_text', 'text': result}],
            'status': 'completed',
        },
        {
            'type': 'message',
            'id': f'item-msg-{call_id}',
            'status': 'completed',
            'content': [{'type': 'output_text', 'text': f'envelope-answer-{call_id}'}],
        },
    ]
    if with_image:
        output.insert(
            2,
            {
                'type': 'function_call_output',
                'id': f'item-img-{call_id}',
                'call_id': call_id,
                'output': [
                    {'type': 'input_text', 'text': result},
                    {'type': 'input_image', 'image_url': f'https://example.test/{call_id}.png'},
                ],
                'status': 'completed',
            },
        )
        output.pop(1)
    return {'id': aid, 'role': 'assistant', 'content': '', 'output': output}


def envelope_tool_turn(index, **kwargs):
    return [
        user(f'eu{index}', f'envelope-user-{index}'),
        envelope_assistant(f'ea{index}', f'env-call-{index}', f'envelope-result-{index}', **kwargs),
    ]
