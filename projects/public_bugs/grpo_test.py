import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from projects.public_bugs.grpo import accumulate, chosen_log_probabilities, mixed_groups, movement, old_log_probabilities, rewards, sampled_answers
from reinforcement_learning.grpo import answer_log_probabilities, clipped_loss


def answer(text, verdict):
    return {"text": text, "verdict": verdict, "forced": False, "p_no": 0.5}


def row(texts, verdicts):
    return {"generated": "greedy", "verdict": "break", "p_no": 0.5, "samples": [answer(t, v) for t, v in zip(texts, verdicts)]}


def judge(reference, text):
    return text.startswith("right")


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(config).eval()


def test_a_buggy_row_pays_only_for_a_break_answer_the_judge_accepts():
    sampled = [answer("right place", "break"), answer("wrong place", "break"), answer("right but says clean", "no break")]
    assert rewards({"kind": "real", "gold": "fix"}, sampled, judge) == [1.0, 0.0, 0.0]


def test_a_clean_row_pays_for_no_break_whatever_the_text_says():
    sampled = [answer("right place", "break"), answer("nothing", "no break"), answer("unreadable", "none")]
    assert rewards({"kind": "clean", "gold": ""}, sampled, judge) == [0.0, 1.0, 0.0]


def test_the_judge_is_not_asked_about_no_break_answers():
    def refuse(reference, text):
        raise AssertionError("judged a no-break answer")

    assert rewards({"kind": "real", "gold": "fix"}, [answer("nothing", "no break")], refuse) == [0.0]


def test_only_rows_whose_answers_differ_in_reward_become_groups():
    split = [{"kind": "real", "gold": "fix"}] * 3
    rows = [row(["right a", "wrong"], ["break", "break"]), row(["wrong", "wrong"], ["break", "break"]), row(["right a", "right b"], ["break", "break"])]
    groups = mixed_groups(split, rows, judge)
    assert len(groups) == 1
    assert groups[0]["texts"] == ["right a", "wrong"]
    assert groups[0]["rewards"] == [1.0, 0.0]


def test_the_greedy_answer_is_left_out_of_the_group():
    groups = mixed_groups([{"kind": "real", "gold": "fix"}], [row(["right", "wrong"], ["break", "break"])], judge)
    assert "greedy" not in groups[0]["texts"]


def test_chosen_log_probabilities_match_the_whole_sequence_version(model):
    ids = [2, 3, 4, 5, 6, 7]
    with torch.no_grad():
        expected = answer_log_probabilities(model, torch.tensor([ids]), prompt_length=3)[0]
        assert torch.allclose(chosen_log_probabilities(model, ids, 3), expected, atol=1e-5)


def test_one_answer_at_a_time_gives_the_gradient_of_the_whole_group(model):
    encoded = [([2, 3, 4, 5, 6], 3), ([2, 3, 4, 7, 5], 3), ([2, 3, 4, 6, 6], 3)]
    advantages = torch.tensor([1.0, -0.5, -0.5])
    old = [chosen - 0.05 for chosen in old_log_probabilities(model, [encoded])[0]]

    accumulate(model, encoded, old, advantages, clip=0.2)
    separate = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()

    chosen = answer_log_probabilities(model, torch.tensor([ids for ids, _ in encoded]), prompt_length=3)
    clipped_loss(chosen, torch.stack(old), advantages, torch.ones(3, 2), 0.2).backward()
    for one, together in zip(separate, (p.grad for p in model.parameters())):
        assert torch.allclose(one, together, atol=1e-6)


def gradient_norm(model):
    return sum(p.grad.pow(2).sum().item() for p in model.parameters() if p.grad is not None) ** 0.5


def test_a_limit_no_answer_reaches_leaves_the_gradient_unchanged(model):
    encoded = [([2, 3, 4, 5, 6], 3), ([2, 3, 4, 7, 5], 3)]
    advantages = torch.tensor([1.0, -1.0])
    old = [chosen - 0.05 for chosen in old_log_probabilities(model, [encoded])[0]]
    accumulate(model, encoded, old, advantages, clip=0.2)
    plain = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    accumulate(model, encoded, old, advantages, clip=0.2, answer_norm=1e6)
    for one, other in zip(plain, (p.grad for p in model.parameters())):
        assert torch.allclose(one, other, atol=1e-6)


def test_an_answer_over_the_limit_adds_exactly_the_limit(model):
    encoded = [([2, 3, 4, 5, 6], 3)]
    advantages = torch.tensor([2.0])
    old = [chosen - 0.05 for chosen in old_log_probabilities(model, [encoded])[0]]
    accumulate(model, encoded, old, advantages, clip=0.2)
    assert gradient_norm(model) > 2e-3
    model.zero_grad()
    accumulate(model, encoded, old, advantages, clip=0.2, answer_norm=1e-3)
    assert gradient_norm(model) == pytest.approx(2e-3, rel=1e-4)


def test_a_limited_answer_adds_to_the_gradient_already_there(model):
    encoded = [([2, 3, 4, 5, 6], 3)]
    advantages = torch.tensor([1.0])
    old = [chosen - 0.05 for chosen in old_log_probabilities(model, [encoded])[0]]
    accumulate(model, encoded, old, advantages, clip=0.2, answer_norm=1e-3)
    accumulate(model, encoded, old, advantages, clip=0.2, answer_norm=1e-3)
    assert gradient_norm(model) == pytest.approx(2e-3, rel=1e-4)


def test_a_long_answer_weighs_by_its_tokens_in_the_group(model):
    encoded = [([2, 3, 4, 5, 6, 7], 3), ([2, 3, 4, 7], 3)]
    advantages = torch.tensor([1.0, -1.0])
    old = old_log_probabilities(model, [encoded])[0]
    total = accumulate(model, encoded, old, advantages, clip=0.2)
    assert total == pytest.approx(-(3 * 1.0 + 1 * -1.0) / 4, abs=1e-5)


def test_answers_with_zero_advantage_are_skipped(model):
    encoded = [([2, 3, 4, 5], 3), ([2, 3, 4, 6], 3)]
    old = old_log_probabilities(model, [encoded])[0]
    assert accumulate(model, encoded, old, torch.zeros(2), clip=0.2) == 0.0
    assert all(p.grad is None for p in model.parameters())


def test_movement_reports_rewarded_and_unrewarded_answers_apart():
    old = [[torch.tensor([-1.0, -1.0]), torch.tensor([-2.0]), torch.tensor([-3.0])]]
    new = [[torch.tensor([-0.5, -1.0]), torch.tensor([-2.5]), torch.tensor([-9.0])]]
    advantages = [torch.tensor([1.0, -1.0, 0.0])]
    assert movement(old, new, advantages) == {"raised": 0.5, "lowered": -0.5}


class Tokeniser:
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return type("Encoded", (), {"input_ids": [5, 6]})()

    def apply_chat_template(self, messages, **options):
        return [2, 3, 4]

    def decode(self, ids, skip_special_tokens=True):
        return "looked at it\n\nVerdict: no break" if len(ids) % 2 else "no conclusion"


def test_sampled_answers_have_the_fields_the_reward_reads(model):
    sampled = sampled_answers(model, Tokeniser(), {"system": "s", "prompt": "p", "answer": "a"}, count=3, max_new_tokens=4, temperature=0.7, top_p=0.95)
    assert len(sampled) == 3
    assert {answer["verdict"] for answer in sampled} <= {"no break", "none"}
    assert rewards({"kind": "clean", "gold": ""}, sampled, judge) == [float(answer["verdict"] == "no break") for answer in sampled]
