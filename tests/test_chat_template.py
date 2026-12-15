"""Chat templates: the blocks and features the GGUF formats actually use."""

from __future__ import annotations

from yue2_comfy import chat_template


def test_generation_blocks_render_their_contents():
    template = (
        "{% for message in messages %}"
        "{% if message.role == 'assistant' %}"
        "{% generation %}{{ message.role }}: {{ message.content }}{% endgeneration %}"
        "{% else %}{{ message.role }}: {{ message.content }}{% endif %}"
        "{% endfor %}"
    )
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "idea"},
        {"role": "assistant", "content": "answer"},
    ]
    assert chat_template.render(template, messages) == (
        "system: rulesuser: ideaassistant: answer")


def test_generation_blocks_keep_whitespace_trimming():
    template = (
        "{%- for message in messages -%}"
        "{%- if message.role == 'assistant' -%}"
        "{%- generation -%}{{ message.content }}{%- endgeneration -%}"
        "{%- else -%}{{ message.content }}{%- endif -%}"
        "{%- endfor -%}"
    )
    messages = [{"role": "user", "content": " idea "},
                {"role": "assistant", "content": " answer "}]
    assert chat_template.render(template, messages) == " idea  answer "


def test_inkling_gets_a_text_reply_prompt():
    template = (
        "{% for message in messages %}"
        "{% if message.role == 'user' %}<|message_user|>{% endif %}"
        "{{ message.content }}<|end_message|>"
        "{% endfor %}"
        "<|content_image|>"
    )
    messages = [{"role": "user", "content": "idea"}]
    assert chat_template.render(template, messages).endswith(
        "<|message_model|><|content_text|>")
    assert not chat_template.render(
        template, messages, add_generation_prompt=False).endswith("<|content_text|>")
