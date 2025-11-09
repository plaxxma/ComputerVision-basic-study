import torch
import torch.nn as nn
from torch.autograd import Variable

import torchvision
from torchvision.utils import save_image

def to_var(x):
    if torch.cuda.is_available():
        x = x.cuda()
    return Variable(x)

def flatten(x):
    return to_var(x.view(x.size(0), -1))

def save_image(x, path='real_image.png'):
    torchvision.utils.save_image(x, path)