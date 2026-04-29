# Movie Recommendation System

This project trains and serves a MovieLens recommendation system with PyTorch matrix factorization. The training pipeline compares a centralized baseline with a simple federated learning workflow that splits users across clients and aggregates model updates.

## Project Structure

```text
ml-cbp/
|-- backend/
|   |-- app.py
|   |-- train_federated.py
|   |-- model.py
|   |-- requirements.txt
|   |-- data/
|   |   |-- ratings.csv
|   |   |-- movies.csv
|   |   |-- links.csv
|   |   |-- tags.csv
|   |   |-- README.txt
|   |-- checkpoints/
|   |   |-- federated_model.pth
|-- frontend/
|   |-- index.html
|   |-- style.css
|   |-- app.js
|-- .gitignore
|-- README.md
```

## Setup

Install dependencies:

```powershell
cd backend
pip install -r requirements.txt
cd ..
```

## Train

Run the full training and evaluation pipeline from the project root:

```powershell
python backend/train_federated.py
```

The script loads MovieLens data from `backend/data`, trains centralized and federated models, prints RMSE metrics, and saves the federated checkpoint to `backend/checkpoints/federated_model.pth`.

## Run the API

```powershell
cd backend
python app.py
```

The Flask API runs at `http://localhost:5000`.

Useful endpoints:

- `GET /health`
- `GET /users`
- `GET /recommend?user_id=1&count=10`

## Run the Frontend

Open `frontend/index.html` in a browser after starting the backend. The frontend calls the Flask API at `http://localhost:5000`.

## How It Works

1. Matrix factorization gives each user and movie a latent vector and predicts ratings from their dot product.

2. The centralized baseline trains on the full ratings dataset with `MSELoss` and Adam.

3. The federated workflow groups users into clients, trains locally on each client, and averages the shared movie embeddings across rounds.

4. Recommendations are generated as MovieLens movie IDs and mapped back to readable titles and genres from `movies.csv`.

## Repository Notes

Generated checkpoints are ignored by git. If you clone this repo fresh, run the training command before starting the API.
