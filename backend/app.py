import os

import pandas as pd
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS

from model import MatrixFactorization


BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
CLIENT_CHECKPOINT_DIR = os.path.join(CHECKPOINT_DIR, "clients")
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "federated_model.pth")
MOVIES_PATH = os.path.join(DATA_DIR, "movies.csv")
RATINGS_PATH = os.path.join(DATA_DIR, "ratings.csv")
DEVICE = torch.device("cpu")

app = Flask(__name__)
CORS(app)


def load_movies():
    movies_df = pd.read_csv(MOVIES_PATH)[["movieId", "title", "genres"]].copy()
    return {
        int(row.movieId): {
            "title": row.title,
            "genres": row.genres,
        }
        for row in movies_df.itertuples(index=False)
    }


def load_user_history():
    ratings_df = pd.read_csv(RATINGS_PATH)[["userId", "movieId"]].copy()
    return ratings_df.groupby("userId")["movieId"].apply(set).to_dict()


def load_model_bundle():
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            "Checkpoint not found. Run `python backend/train_federated.py` first to train "
            "and save backend/checkpoints/federated_model.pth."
        )

    return load_checkpoint(CHECKPOINT_PATH)


def load_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model = MatrixFactorization(
        checkpoint["num_users"],
        checkpoint["num_items"],
        checkpoint["latent_dim"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)
    model.eval()

    user_to_idx = {int(key): value for key, value in checkpoint["user_to_idx"].items()}
    idx_to_movie = {int(key): value for key, value in checkpoint["idx_to_movie"].items()}
    global_mean_rating = float(checkpoint["global_mean_rating"])

    return model, user_to_idx, idx_to_movie, global_mean_rating


def load_client_models():
    if not os.path.isdir(CLIENT_CHECKPOINT_DIR):
        return {}

    client_models = {}
    for filename in sorted(os.listdir(CLIENT_CHECKPOINT_DIR)):
        if not filename.endswith(".pth"):
            continue

        checkpoint_path = os.path.join(CLIENT_CHECKPOINT_DIR, filename)
        client_name = os.path.splitext(filename)[0]
        client_model, _, _, _ = load_checkpoint(checkpoint_path)
        client_models[client_name] = client_model

    return client_models


MOVIES = load_movies()
USER_HISTORY = load_user_history()
MODEL, USER_TO_IDX, IDX_TO_MOVIE, GLOBAL_MEAN_RATING = load_model_bundle()
CLIENT_MODELS = load_client_models()
VALID_USER_IDS = sorted(USER_TO_IDX.keys())


def get_recommendations(model, user_id: int, count: int = 10):
    if user_id not in USER_TO_IDX:
        raise ValueError(f"User ID {user_id} not found.")

    user_idx = USER_TO_IDX[user_id]
    raw_scores = model.predict_all_items(user_idx, len(IDX_TO_MOVIE), DEVICE).numpy()
    scores = raw_scores + GLOBAL_MEAN_RATING
    scores = scores.clip(0.5, 5.0)

    seen_movies = USER_HISTORY.get(user_id, set())
    ranked_item_indices = scores.argsort()[::-1]

    recommendations = []
    for item_idx in ranked_item_indices:
        movie_id = IDX_TO_MOVIE[int(item_idx)]
        if movie_id in seen_movies:
            continue

        movie_info = MOVIES.get(movie_id, {"title": f"Movie {movie_id}", "genres": "Unknown"})
        recommendations.append(
            {
                "rank": len(recommendations) + 1,
                "movieId": int(movie_id),
                "title": movie_info["title"],
                "genres": movie_info["genres"],
                "predictedRating": round(float(scores[item_idx]), 2),
            }
        )

        if len(recommendations) >= count:
            break

    return recommendations


def build_recommendations(original_user_id: int, count: int):
    return get_recommendations(MODEL, original_user_id, count)


def build_client_recommendations(original_user_id: int, count: int):
    return {
        client_name: get_recommendations(client_model, original_user_id, count)
        for client_name, client_model in CLIENT_MODELS.items()
    }


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "users": len(USER_TO_IDX),
            "movies": len(IDX_TO_MOVIE),
            "checkpoint": os.path.basename(CHECKPOINT_PATH),
            "clientModels": len(CLIENT_MODELS),
        }
    )


@app.route("/users", methods=["GET"])
def users():
    return jsonify({"userIds": VALID_USER_IDS, "count": len(VALID_USER_IDS)})


@app.route("/recommend", methods=["GET"])
def recommend():
    raw_user_id = request.args.get("user_id")
    raw_count = request.args.get("count", "10")

    if raw_user_id is None:
        return jsonify({"error": "Missing required parameter: user_id"}), 400

    try:
        user_id = int(raw_user_id)
    except ValueError:
        return jsonify({"error": "user_id must be an integer"}), 400

    if user_id not in USER_TO_IDX:
        return jsonify(
            {
                "error": f"User ID {user_id} not found.",
                "validExampleIds": VALID_USER_IDS[:20],
            }
        ), 400

    try:
        count = max(1, min(int(raw_count), 20))
    except ValueError:
        count = 10

    global_recommendations = get_recommendations(MODEL, user_id, count)
    client_recommendations = build_client_recommendations(user_id, count)

    return jsonify(
        {
            "userId": int(user_id),
            "alreadyRated": len(USER_HISTORY.get(user_id, set())),
            "totalMovies": len(IDX_TO_MOVIE),
            "global": global_recommendations,
            "clients": client_recommendations,
        }
    )


if __name__ == "__main__":
    print("Serving recommendations on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
