import torch
import torch.nn as nn


class MatrixFactorization(nn.Module):
    def __init__(self, num_users: int, num_items: int, latent_dim: int = 20):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, latent_dim)
        self.item_embedding = nn.Embedding(num_items, latent_dim)

        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def forward(self, user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        user_vectors = self.user_embedding(user_indices)
        item_vectors = self.item_embedding(item_indices)
        return (user_vectors * item_vectors).sum(dim=1)

    def predict_all_items(self, user_idx: int, num_items: int, device: torch.device) -> torch.Tensor:
        user_tensor = torch.tensor([user_idx], dtype=torch.long, device=device)
        item_tensor = torch.arange(num_items, dtype=torch.long, device=device)
        repeated_users = user_tensor.repeat(num_items)

        with torch.no_grad():
            predictions = self.forward(repeated_users, item_tensor)

        return predictions.cpu()
