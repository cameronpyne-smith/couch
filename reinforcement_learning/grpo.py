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
