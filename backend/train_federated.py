import copy
import math
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import MatrixFactorization


SEED = 42
LATENT_DIM = 32
BATCH_SIZE = 512
CENTRAL_LEARNING_RATE = 0.003
FEDERATED_LEARNING_RATE = 0.0015
CENTRAL_EPOCHS = 8
LOCAL_EPOCHS = 1
FEDERATED_ROUNDS = 10
NUM_CLIENTS = 10
TOP_N = 5
CHECKPOINT_NAME = "federated_model.pth"
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
CLIENT_CHECKPOINT_DIR = os.path.join(CHECKPOINT_DIR, "clients")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_data_file(filename: str) -> str:
    candidates = [os.path.join(DATA_DIR, filename)]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find {filename} in {DATA_DIR}.")


class RatingsDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, rating_column: str = "rating"):
        self.users = torch.tensor(frame["user_idx"].to_numpy(), dtype=torch.long)
        self.items = torch.tensor(frame["movie_idx"].to_numpy(), dtype=torch.long)
        self.ratings = torch.tensor(frame[rating_column].to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, index: int):
        return self.users[index], self.items[index], self.ratings[index]


def load_and_prepare_data():
    ratings_path = find_data_file("ratings.csv")
    movies_path = find_data_file("movies.csv")

    ratings = pd.read_csv(ratings_path)[["userId", "movieId", "rating"]].copy()
    movies = pd.read_csv(movies_path)[["movieId", "title"]].copy()

    unique_users = sorted(ratings["userId"].unique())
    unique_movies = sorted(ratings["movieId"].unique())

    user_to_idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
    movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(unique_movies)}
    idx_to_user = {idx: user_id for user_id, idx in user_to_idx.items()}
    idx_to_movie = {idx: movie_id for movie_id, idx in movie_to_idx.items()}

    ratings["user_idx"] = ratings["userId"].map(user_to_idx).astype(np.int64)
    ratings["movie_idx"] = ratings["movieId"].map(movie_to_idx).astype(np.int64)

    movie_titles = dict(zip(movies["movieId"], movies["title"]))
    user_history = ratings.groupby("userId")["movieId"].apply(set).to_dict()

    return ratings, movie_titles, user_history, user_to_idx, movie_to_idx, idx_to_user, idx_to_movie


def build_dataloaders(ratings: pd.DataFrame):
    train_df, test_df = train_test_split(ratings, test_size=0.2, random_state=SEED)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    global_mean_rating = float(train_df["rating"].mean())
    train_df["centered_rating"] = train_df["rating"] - global_mean_rating
    test_df["centered_rating"] = test_df["rating"] - global_mean_rating

    train_dataset = RatingsDataset(train_df, rating_column="centered_rating")
    test_dataset = RatingsDataset(test_df, rating_column="centered_rating")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_df, test_df, train_loader, test_loader, global_mean_rating


def train_one_epoch(model, data_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for users, items, ratings in data_loader:
        users = users.to(device)
        items = items.to(device)
        ratings = ratings.to(device)

        optimizer.zero_grad()
        predictions = model(users, items)
        loss = criterion(predictions, ratings)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(ratings)

    return total_loss / len(data_loader.dataset)


def evaluate_rmse(model, data_loader, device, global_mean_rating):
    model.eval()
    predictions_list = []
    targets_list = []

    with torch.no_grad():
        for users, items, ratings in data_loader:
            users = users.to(device)
            items = items.to(device)
            ratings = ratings.to(device)

            predictions = model(users, items) + global_mean_rating
            predictions = torch.clamp(predictions, min=0.5, max=5.0)
            ratings = ratings + global_mean_rating
            predictions_list.append(predictions.cpu())
            targets_list.append(ratings.cpu())

    predictions = torch.cat(predictions_list).numpy()
    targets = torch.cat(targets_list).numpy()
    return math.sqrt(np.mean((predictions - targets) ** 2))


def train_centralized_model(num_users, num_items, train_loader, test_loader, device, global_mean_rating):
    model = MatrixFactorization(num_users, num_items, LATENT_DIM).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CENTRAL_LEARNING_RATE)

    print("\nCentralized training")
    for epoch in range(1, CENTRAL_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Epoch {epoch}/{CENTRAL_EPOCHS} - Loss: {train_loss:.4f}")

    rmse = evaluate_rmse(model, test_loader, device, global_mean_rating)
    print(f"Centralized RMSE: {rmse:.4f}")
    return model, rmse


def build_client_loaders(train_df: pd.DataFrame, num_clients: int):
    user_counts = (
        train_df.groupby("userId")
        .size()
        .sort_values(ascending=False)
        .reset_index(name="rating_count")
    )

    client_user_groups = [[] for _ in range(num_clients)]
    client_sizes = [0 for _ in range(num_clients)]

    for row in user_counts.itertuples(index=False):
        target_client = int(np.argmin(client_sizes))
        client_user_groups[target_client].append(row.userId)
        client_sizes[target_client] += row.rating_count

    client_loaders = []

    for client_users in client_user_groups:
        client_df = train_df[train_df["userId"].isin(client_users)].reset_index(drop=True)
        if client_df.empty:
            continue
        client_dataset = RatingsDataset(client_df, rating_column="centered_rating")
        client_loader = DataLoader(client_dataset, batch_size=BATCH_SIZE, shuffle=True)
        client_loaders.append(
            {
                "loader": client_loader,
                "user_indices": sorted(client_df["user_idx"].unique().tolist()),
            }
        )

    return client_loaders


def local_train(global_model, client_loader, device):
    local_model = copy.deepcopy(global_model).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(local_model.parameters(), lr=FEDERATED_LEARNING_RATE)

    epoch_losses = []
    for _ in range(LOCAL_EPOCHS):
        epoch_loss = train_one_epoch(local_model, client_loader, optimizer, criterion, device)
        epoch_losses.append(epoch_loss)

    state_dict = {key: value.detach().cpu().clone() for key, value in local_model.state_dict().items()}
    return state_dict, float(np.mean(epoch_losses))


def aggregate_federated_states(global_model, client_updates):
    current_state = {key: value.detach().cpu().clone() for key, value in global_model.state_dict().items()}
    item_states = [update["state"]["item_embedding.weight"] for update in client_updates]
    current_state["item_embedding.weight"] = torch.stack(item_states, dim=0).mean(dim=0)

    merged_user_embeddings = current_state["user_embedding.weight"].clone()
    for update in client_updates:
        user_rows = update["user_indices"]
        merged_user_embeddings[user_rows] = update["state"]["user_embedding.weight"][user_rows]
    current_state["user_embedding.weight"] = merged_user_embeddings

    return current_state


def train_federated_model(num_users, num_items, client_loaders, test_loader, device, global_mean_rating):
    global_model = MatrixFactorization(num_users, num_items, LATENT_DIM).to(device)
    final_client_states = []

    print("\nFederated training")
    # FedAvg workflow:
    # 1. Start each round from the current global model.
    # 2. Every client trains locally on its own ratings only.
    # 3. The server averages the client weights to build the next global model.
    for round_idx in range(1, FEDERATED_ROUNDS + 1):
        local_states = []
        local_losses = []

        for client in client_loaders:
            client_state, client_loss = local_train(global_model, client["loader"], device)
            local_states.append(
                {
                    "state": client_state,
                    "user_indices": client["user_indices"],
                }
            )
            local_losses.append(client_loss)

        updated_state = aggregate_federated_states(global_model, local_states)
        global_model.load_state_dict(updated_state)
        final_client_states = local_states

        round_loss = float(np.mean(local_losses))
        print(f"Round {round_idx}/{FEDERATED_ROUNDS} - Average client loss: {round_loss:.4f}")

    rmse = evaluate_rmse(global_model, test_loader, device, global_mean_rating)
    print(f"Federated RMSE: {rmse:.4f}")
    return global_model, rmse, final_client_states


def recommend_top_movies(
    model,
    original_user_id,
    user_to_idx,
    idx_to_movie,
    movie_titles,
    user_history,
    top_n,
    device,
    global_mean_rating,
):
    if original_user_id not in user_to_idx:
        raise ValueError(f"User {original_user_id} is not present in the dataset.")

    model.eval()
    user_idx = user_to_idx[original_user_id]
    all_item_indices = torch.arange(len(idx_to_movie), dtype=torch.long, device=device)
    all_user_indices = torch.full_like(all_item_indices, fill_value=user_idx)

    with torch.no_grad():
        scores = model(all_user_indices, all_item_indices).cpu().numpy() + global_mean_rating

    scores = np.clip(scores, 0.5, 5.0)

    seen_movies = user_history.get(original_user_id, set())
    ranked_indices = np.argsort(-scores)

    recommendations = []
    for item_idx in ranked_indices:
        movie_id = idx_to_movie[int(item_idx)]
        if movie_id in seen_movies:
            continue

        recommendations.append(
            {
                "movieId": movie_id,
                "title": movie_titles.get(movie_id, f"Movie {movie_id}"),
                "predictedRating": float(scores[item_idx]),
            }
        )

        if len(recommendations) == top_n:
            break

    return recommendations


def save_checkpoint(
    model,
    checkpoint_path,
    num_users,
    num_items,
    user_to_idx,
    idx_to_movie,
    global_mean_rating,
):
    checkpoint = {
        "state_dict": model.state_dict(),
        "num_users": num_users,
        "num_items": num_items,
        "latent_dim": LATENT_DIM,
        "global_mean_rating": global_mean_rating,
        "user_to_idx": {str(key): value for key, value in user_to_idx.items()},
        "idx_to_movie": {str(key): value for key, value in idx_to_movie.items()},
    }
    torch.save(checkpoint, checkpoint_path)


def save_state_checkpoint(
    state_dict,
    checkpoint_path,
    num_users,
    num_items,
    user_to_idx,
    idx_to_movie,
    global_mean_rating,
    client_id=None,
    user_indices=None,
):
    checkpoint = {
        "state_dict": state_dict,
        "num_users": num_users,
        "num_items": num_items,
        "latent_dim": LATENT_DIM,
        "global_mean_rating": global_mean_rating,
        "user_to_idx": {str(key): value for key, value in user_to_idx.items()},
        "idx_to_movie": {str(key): value for key, value in idx_to_movie.items()},
    }

    if client_id is not None:
        checkpoint["client_id"] = client_id
    if user_indices is not None:
        checkpoint["user_indices"] = user_indices

    torch.save(checkpoint, checkpoint_path)


def save_client_checkpoints(
    client_states,
    checkpoint_dir,
    num_users,
    num_items,
    user_to_idx,
    idx_to_movie,
    global_mean_rating,
):
    os.makedirs(checkpoint_dir, exist_ok=True)

    for client_id, client_state in enumerate(client_states):
        checkpoint_path = os.path.join(checkpoint_dir, f"client_{client_id}.pth")
        save_state_checkpoint(
            client_state["state"],
            checkpoint_path,
            num_users,
            num_items,
            user_to_idx,
            idx_to_movie,
            global_mean_rating,
            client_id=f"client_{client_id}",
            user_indices=client_state["user_indices"],
        )


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ratings, movie_titles, user_history, user_to_idx, movie_to_idx, idx_to_user, idx_to_movie = load_and_prepare_data()
    num_users = len(user_to_idx)
    num_items = len(movie_to_idx)

    print("MovieLens data loaded")
    print(f"Ratings: {len(ratings)}")
    print(f"Users: {num_users}")
    print(f"Movies: {num_items}")
    print(f"Device: {device}")

    train_df, test_df, train_loader, test_loader, global_mean_rating = build_dataloaders(ratings)
    client_loaders = build_client_loaders(train_df, NUM_CLIENTS)

    print(f"Train ratings: {len(train_df)}")
    print(f"Test ratings: {len(test_df)}")
    print(f"Federated clients: {len(client_loaders)}")

    centralized_model, centralized_rmse = train_centralized_model(
        num_users, num_items, train_loader, test_loader, device, global_mean_rating
    )
    federated_model, federated_rmse, client_states = train_federated_model(
        num_users, num_items, client_loaders, test_loader, device, global_mean_rating
    )

    sample_user_id = sorted(user_to_idx.keys())[0]
    recommendations = recommend_top_movies(
        federated_model,
        sample_user_id,
        user_to_idx,
        idx_to_movie,
        movie_titles,
        user_history,
        TOP_N,
        device,
        global_mean_rating,
    )

    print("\nRMSE comparison")
    print(f"Centralized model RMSE: {centralized_rmse:.4f}")
    print(f"Federated model RMSE:  {federated_rmse:.4f}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(CHECKPOINT_DIR, CHECKPOINT_NAME)
    save_checkpoint(
        federated_model.cpu(),
        checkpoint_path,
        num_users,
        num_items,
        user_to_idx,
        idx_to_movie,
        global_mean_rating,
    )
    print(f"\nSaved federated checkpoint to {checkpoint_path}")

    save_client_checkpoints(
        client_states,
        CLIENT_CHECKPOINT_DIR,
        num_users,
        num_items,
        user_to_idx,
        idx_to_movie,
        global_mean_rating,
    )
    print(f"Saved {len(client_states)} client checkpoints to {CLIENT_CHECKPOINT_DIR}")

    print(f"\nTop {TOP_N} recommendations for user {sample_user_id}")
    for rank, movie in enumerate(recommendations, start=1):
        print(
            f"{rank}. {movie['title']} "
            f"(movieId={movie['movieId']}, predicted_rating={movie['predictedRating']:.3f})"
        )


if __name__ == "__main__":
    main()
