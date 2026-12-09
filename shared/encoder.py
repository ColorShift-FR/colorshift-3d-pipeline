"""Shared image encoder; checkpoint layout unchanged."""
from torch import nn
class Encoder(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels,32,5,2,2),nn.GroupNorm(8,32),nn.SiLU(),
            nn.Conv2d(32,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Conv2d(64,96,3,2,1),nn.GroupNorm(8,96),nn.SiLU(),
            nn.Conv2d(96,128,3,2,1),nn.GroupNorm(8,128),nn.SiLU(),
            nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(2048,256),nn.SiLU())
    def forward(self,x):return self.net(x)
