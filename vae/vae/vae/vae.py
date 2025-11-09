import torch
import torch.nn as nn
from utils import to_var

class VAE(nn.Module):
    def __init__(self, image_size=784, h_dim=400, z_dim=20):
        super(VAE, self).__init__()

        # Encoder
        ## Your Encoder ##
        self.encoder=nn.Sequential(
          nn.Linear(image_size, h_dim),
          nn.ReLU(),
          nn.Linear(h_dim,h_dim),
          nn.ReLU(),
          nn.Linear(h_dim,z_dim*2)
        )

        # Decoder
        ## Your Decoder ##
        self.decoder=nn.Sequential(
          nn.Linear(z_dim,h_dim),
          nn.ReLU(),
          nn.Linear(h_dim,h_dim),
          nn.ReLU(),
          nn.Linear(h_dim,image_size),
          nn.Sigmoid()
        )
    
    # Reparameterization
    def reparameterize(self, mu, logvar):
        std = logvar.mul(0.5).exp_()
        esp = to_var(torch.randn(*mu.size()))
        z = mu + std * esp
        return z
    
    # Forward Function
    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = torch.chunk(h, 2, dim=1)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

