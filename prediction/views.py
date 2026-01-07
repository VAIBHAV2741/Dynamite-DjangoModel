# prediction/views.py

from django.http import JsonResponse
import numpy as np
import requests
import pandas as pd
import random
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
import pickle
import os

# Global models
MODEL_PRICE_PATH = "price_model.pkl"
MODEL_ACTION_PATH = "action_model.pkl"

model_price = LinearRegression()
model_action = DecisionTreeClassifier(random_state=42)

def generate_fake_data(samples=100):
    prices = [3000.0]
    for _ in range(samples - 1):
        change = random.uniform(-0.1, 0.15)
        new_price = prices[-1] * (1 + change) + random.uniform(-50, 50)
        prices.append(round(new_price, 2))
    volumes = [random.randint(2000000, 12000000) for _ in range(samples)]
    return prices, volumes

def get_binance_data(symbol="ETHUSDT", limit=500):
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": "1d", "limit": limit}
    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            df = pd.DataFrame(data, columns=['open_time', 'open', 'high', 'low', 'close', 'volume', ..., 'ignore'])
            df['close'] = df['close'].astype(float)
            df['volume'] = df['volume'].astype(float)
            return df['close'].values.tolist(), df['volume'].values.tolist()
    except:
        pass
    return generate_fake_data(100)

def train_models():
    prices, volumes = get_binance_data("ETHUSDT", 500)
    data = []
    for i in range(10, len(prices)):
        prev_prices = prices[i-10:i]
        volume = volumes[i]
        volatility = np.std(prev_prices) / np.mean(prev_prices) * 100 if np.mean(prev_prices) > 0 else 0
        features = prev_prices + [volume, volatility]
        target_price = prices[i]
        target_action = 'buy' if prices[i] > prices[i-1]*1.01 else 'sell' if prices[i] < prices[i-1]*0.99 else 'hold'
        data.append({'features': features, 'target_price': target_price, 'target_action': target_action})
    
    X_price = np.array([d['features'] for d in data])
    y_price = np.array([d['target_price'] for d in data])
    X_action = X_price
    y_action = np.array([d['target_action'] for d in data])
    
    global model_price, model_action
    model_price.fit(X_price, y_price)
    model_action.fit(X_action, y_action)
    
    pickle.dump(model_price, open(MODEL_PRICE_PATH, 'wb'))
    pickle.dump(model_action, open(MODEL_ACTION_PATH, 'wb'))

# Load or train on start
if os.path.exists(MODEL_PRICE_PATH) and os.path.exists(MODEL_ACTION_PATH):
    model_price = pickle.load(open(MODEL_PRICE_PATH, 'rb'))
    model_action = pickle.load(open(MODEL_ACTION_PATH, 'rb'))
else:
    train_models()

def predict_view(request):
    crypto = request.GET.get('crypto', 'ethereum').lower()
    symbol_map = {
        'ethereum': 'ETHUSDT', 'bitcoin': 'BTCUSDT', 'dogecoin': 'DOGEUSDT',
        'solana': 'SOLUSDT', 'cardano': 'ADAUSDT', 'ripple': 'XRPUSDT'
    }
    symbol = symbol_map.get(crypto, 'ETHUSDT')
    
    prices, volumes = get_binance_data(symbol, 11)
    if len(prices) < 11:
        return JsonResponse({"error": "Not enough data"}, status=500)
    
    prev_prices = prices[-10:]
    volume = volumes[-1]
    volatility = np.std(prev_prices) / np.mean(prev_prices) * 100 if np.mean(prev_prices) > 0 else 0
    features = np.array([prev_prices + [volume, volatility]])
    
    predicted_price = float(model_price.predict(features)[0])
    current_price = prices[-1]
    change_pct = round(((predicted_price - current_price) / current_price) * 100, 2)
    
    recommendation = "STRONG BUY" if change_pct > 2 else "BUY" if change_pct > 0.5 else \
                     "STRONG SELL" if change_pct < -2 else "SELL" if change_pct < -0.5 else "HOLD"
    
    return JsonResponse({
        "crypto_name": crypto.capitalize(),
        "current_price": round(current_price, 2),
        "predicted_next_price": round(predicted_price, 2),
        "expected_change_percent": change_pct,
        "recommendation": recommendation
    })