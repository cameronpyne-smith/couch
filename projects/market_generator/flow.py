import torch

def blend(windows, noise, time):
    return (1 - time) * windows + time * noise

def velocity(windows, noise):
    return noise - windows
