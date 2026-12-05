import torch


def group_advantages(rewards):
    mean = rewards.mean(dim=1, keepdim=True)
    spread = rewards.std(dim=1, keepdim=True)
    return (rewards - mean) / (spread + 1e-4)


def clipped_loss(chosen, old_chosen, advantages, mask, clip):
    ratio = (chosen - old_chosen).exp()
    advantages = advantages.unsqueeze(1)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip, 1 + clip) * advantages
    gain = torch.min(unclipped, clipped) * mask
    return -(gain.sum() / mask.sum())


def answer_mask(answers, end_ids):
    is_end = torch.isin(answers, torch.tensor(list(end_ids), device=answers.device))
    ends_before = is_end.cumsum(dim=1) - is_end.long()
    return (ends_before == 0).float()


def sample_group(model, prompt_ids, count, max_new_tokens, end_ids, pad_id):
    input_ids = prompt_ids.repeat(count, 1)
    with torch.no_grad():
        ids = model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            eos_token_id=list(end_ids),
            pad_token_id=pad_id,
        )
    return ids, answer_mask(ids[:, prompt_ids.shape[1]:], end_ids)


def answer_log_probabilities(model, ids, prompt_length):
    logits = model(input_ids=ids).logits[:, prompt_length - 1 : -1].float()
    log_probabilities = torch.log_softmax(logits, dim=-1)
    targets = ids[:, prompt_length:]
    return log_probabilities.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

def update(model, optimiser, prompt_ids, score, count, max_new_tokens, end_ids, pad_id, clip, passes):
    ids, mask = sample_group(model, prompt_ids, count, max_new_tokens, end_ids, pad_id)
    prompt_length = prompt_ids.shape[1]
    answers = ids[:, prompt_length:]
    rewards = torch.tensor([score(row) for row in answers], device=ids.device)
    advantages = group_advantages(rewards.unsqueeze(0))[0]
    with torch.no_grad():
        old_chosen = answer_log_probabilities(model, ids, prompt_length)
    for _ in range(passes):
        chosen = answer_log_probabilities(model, ids, prompt_length)
        loss = clipped_loss(chosen, old_chosen, advantages, mask, clip)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return rewards.mean().item()


    
    
