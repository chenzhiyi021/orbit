from orbit.utils.mask_utils import MultiTurnLossMaskGenerator


class FakeChatTokenizer:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}

    def apply_chat_template(
        self,
        messages,
        add_special_tokens=False,
        tokenize=False,
        return_dict=False,
        add_generation_prompt=False,
        tools=None,
        enable_thinking=None,
    ):
        text = "".join(f"<{message['role']}>{message['content']}</{message['role']}>" for message in messages)
        if add_generation_prompt:
            text += "<assistant>"
            if enable_thinking is False:
                text += "<think></think>"
        if tokenize:
            return [ord(ch) for ch in text]
        return text

    def get_added_vocab(self):
        return {}


def test_generation_prompt_loss_mask_matches_rollout_prompt_and_appends_eos():
    tokenizer = FakeChatTokenizer()
    generator = MultiTurnLossMaskGenerator(
        tokenizer, tokenizer_type="generation_prompt", chat_template_kwargs={"enable_thinking": False}
    )
    messages = [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2"},
    ]

    token_ids, loss_mask = generator.get_loss_mask(messages)

    expected_prompt_ids = tokenizer("<user>1+1?</user><assistant><think></think>")["input_ids"]
    expected_response_ids = tokenizer("2")["input_ids"] + [tokenizer.eos_token_id]
    assert token_ids == expected_prompt_ids + expected_response_ids
    assert loss_mask == [0] * len(expected_prompt_ids) + [1] * len(expected_response_ids)


def test_generation_prompt_loss_mask_respects_step_loss_mask():
    tokenizer = FakeChatTokenizer()
    generator = MultiTurnLossMaskGenerator(tokenizer, tokenizer_type="generation_prompt")
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "step_loss_mask": 0},
    ]

    token_ids, loss_mask = generator.get_loss_mask(messages)

    assert loss_mask == [0] * len(token_ids)
