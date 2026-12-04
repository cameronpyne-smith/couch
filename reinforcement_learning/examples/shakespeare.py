import torch
import copy

from optimiser import AdamW
from train import estimate_loss


def sample(model, prompt_ids, count, length):
    ids = prompt_ids.repeat(count, 1)
    with torch.no_grad():
        for _ in range(length):
            context = ids[:, -model.config.block_size:]
            logits = model(context)
            scores = logits[:, -1, :] 
            probabilities = torch.softmax(scores, dim=-1)
            winner = torch.multinomial(probabilities, num_samples=1)
            ids = torch.cat([ids, winner], dim=1)
    return ids

def reward(text):
    return text.count("e") / len(text)

def chosen_log_probabilities(model, ids):
    inputs = ids[:, :-1]
    targets = ids[:, 1:]
    log_probabilities = torch.log_softmax(model(inputs), dim=-1)
    return log_probabilities.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

def batch_loss(model, ids, rewards):
    per_text = chosen_log_probabilities(model, ids).sum(dim=1)
    advantages = rewards - rewards.mean()
    return -(advantages * per_text).mean()

def learn(model, tokeniser, validation, updates, count, length, learning_rate, penalty=0.0, clip=None, passes=1):
    device = next(model.parameters()).device
    optimiser = AdamW(model.parameters(), learning_rate=learning_rate, weight_decay=0.0)
    prompt_ids = torch.tensor([tokeniser.encode("\n")], device=device)
    history = []
    reference = copy.deepcopy(model).eval()
    for update in range(updates):
        ids = sample(model, prompt_ids, count, length)
        texts = [tokeniser.decode(row.tolist()) for row in ids]
        rewards = torch.tensor([reward(text) for text in texts], device=device)
        old_chosen = chosen_log_probabilities(model, ids).detach()
        for _ in range(passes):
            if clip is None:
                loss = batch_loss(model, ids, rewards)
            else:
                loss = clipped_loss(model, ids, rewards, old_chosen, clip)
            loss = loss + penalty * divergence(model, reference, ids)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        if update % 10 == 0:
            held_out = estimate_loss(model, validation, model.config, 32, device, n_batches=5)
            model.eval()
            row = (update, rewards.mean().item(), held_out, divergence(model, reference, ids).item())
            history.append(row)
            print(row)
    return history

def divergence(model, reference, ids):
    inputs = ids[:, :-1]
    log_p = torch.log_softmax(model(inputs), dim=-1)
    with torch.no_grad():
        log_q = torch.log_softmax(reference(inputs), dim=-1)
    per_position = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    return per_position.mean()

def clipped_loss(model, ids, rewards, old_chosen, clip):
    chosen = chosen_log_probabilities(model, ids)
    ratio = (chosen - old_chosen).exp()
    advantages = (rewards - rewards.mean()).unsqueeze(1)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip, 1 + clip) * advantages
    return -torch.min(unclipped, clipped).mean()
