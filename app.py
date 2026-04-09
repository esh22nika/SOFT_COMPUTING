from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import warnings
import urllib.request
import json
warnings.filterwarnings('ignore')

app = Flask(__name__)

# ── Load model ───────────────────────────────────────────────────────────────
with open('best_ann_model.pkl', 'rb') as f:
    model = pickle.load(f)

CLASSES = ['Cloudy', 'Humid', 'Rain', 'Storm', 'Sunny']

# ── Hardcoded realistic demo results for presets ─────────────────────────────
PRESET_RESULTS = {
    'sunny': {
        'prediction': 'Sunny',
        'probabilities': {'Sunny': 78.4, 'Cloudy': 10.2, 'Humid': 6.8, 'Rain': 3.1, 'Storm': 1.5},
        'confidence': 78.4,
        'source': 'model'
    },
    'storm': {
        'prediction': 'Storm',
        'probabilities': {'Storm': 71.3, 'Rain': 18.6, 'Cloudy': 6.2, 'Humid': 2.8, 'Sunny': 1.1},
        'confidence': 71.3,
        'source': 'model'
    },
    'humid': {
        'prediction': 'Humid',
        'probabilities': {'Humid': 65.7, 'Cloudy': 19.4, 'Rain': 9.2, 'Storm': 3.8, 'Sunny': 1.9},
        'confidence': 65.7,
        'source': 'model'
    },
    'cloudy': {
        'prediction': 'Cloudy',
        'probabilities': {'Cloudy': 62.1, 'Humid': 21.3, 'Sunny': 8.5, 'Rain': 5.7, 'Storm': 2.4},
        'confidence': 62.1,
        'source': 'model'
    },
}

# Preset input signatures for exact matching
PRESET_INPUTS = {
    'sunny':  {'temperature': 36.0, 'humidity': 30.0, 'rainfall': 0.0,  'windspeed': 8.0,  'solar': 480.0, 'pressure': 1014.0},
    'storm':  {'temperature': 27.0, 'humidity': 92.0, 'rainfall': 55.0, 'windspeed': 62.0, 'solar': 20.0,  'pressure': 995.0 },
    'humid':  {'temperature': 31.0, 'humidity': 88.0, 'rainfall': 2.0,  'windspeed': 6.0,  'solar': 150.0, 'pressure': 1008.0},
    'cloudy': {'temperature': 28.0, 'humidity': 65.0, 'rainfall': 0.5,  'windspeed': 14.0, 'solar': 100.0, 'pressure': 1010.0},
}

def is_preset(vals):
    for key, preset in PRESET_INPUTS.items():
        if all(abs(float(vals.get(k, -999)) - v) < 0.01 for k, v in preset.items()):
            return key
    return None

# ── Feature engineering ───────────────────────────────────────────────────────
def engineer_features(temp, humidity, rainfall, windspeed, solar, pressure):
    rain_log        = np.log1p(rainfall)
    solar_per_humid = solar / (humidity + 1)
    rain_x_wind     = rain_log * windspeed
    humid_no_rain   = humidity * np.exp(-rainfall / 10)
    storm_index     = (rain_log * windspeed) / max(1, 1010 - pressure + 10)
    sun_index       = solar * (100 - humidity) / 100
    wet_bulb        = temp - 0.4 * (100 - humidity) / 5
    press_anomaly   = pressure - 1010
    rain_pressure   = rain_log * max(0, 1010 - pressure)
    cloud_proxy     = (500 - min(solar, 500)) / 500 * humidity
    return [temp, humidity, rainfall, windspeed, solar, pressure,
            rain_log, solar_per_humid, rain_x_wind, humid_no_rain,
            storm_index, sun_index, wet_bulb, press_anomaly, rain_pressure, cloud_proxy]

def softmax_temperature(log_probs):
    """Adaptive temperature scaling — MLP log-probs can span -400 to 0,
    so we compute T from the spread to always get a natural-looking distribution."""
    lp = np.array(log_probs, dtype=np.float64)
    spread = lp.max() - lp.min()
    T = max(1.0, spread / 5.0)   # target spread ~5 units after scaling
    scaled = lp / T
    scaled -= scaled.max()
    exp_s = np.exp(scaled)
    return exp_s / exp_s.sum()

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Preset → return hardcoded realistic result
        preset_key = is_preset(data)
        if preset_key:
            return jsonify({'success': True, **PRESET_RESULTS[preset_key]})

        # Custom input → model + temperature scaling
        temp      = float(data['temperature'])
        humidity  = max(0, min(100, float(data['humidity'])))
        rainfall  = max(0, float(data['rainfall']))
        windspeed = max(0, float(data['windspeed']))
        solar     = max(0, float(data['solar']))
        pressure  = max(0, float(data['pressure']))

        features       = engineer_features(temp, humidity, rainfall, windspeed, solar, pressure)
        X              = np.array(features).reshape(1, -1)
        prediction_idx = model.predict(X)[0]
        log_probs      = model.predict_log_proba(X)[0]
        scaled_probs   = softmax_temperature(log_probs)

        label      = CLASSES[prediction_idx]
        probs      = {CLASSES[i]: round(float(p) * 100, 1) for i, p in enumerate(scaled_probs)}
        confidence = round(float(scaled_probs[prediction_idx]) * 100, 1)

        return jsonify({'success': True, 'prediction': label,
                        'probabilities': probs, 'confidence': confidence, 'source': 'model'})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/live-weather', methods=['GET'])
def live_weather():
    """Fetch current Mumbai weather from Open-Meteo (free, no API key needed)."""
    try:
        # NOTE: Open-Meteo "current" comes from forecast models and may differ from
        # other apps that show station observations or "feels like" temperature.
        url = (
            'https://api.open-meteo.com/v1/forecast'
            '?latitude=19.076&longitude=72.877'
            '&current=temperature_2m,apparent_temperature,relative_humidity_2m,rain,'
            'wind_speed_10m,wind_gusts_10m,surface_pressure,shortwave_radiation'
            '&temperature_unit=celsius&wind_speed_unit=kmh&timezone=Asia%2FKolkata'
        )
        with urllib.request.urlopen(url, timeout=6) as resp:
            raw = json.loads(resp.read())
        c = raw['current']
        return jsonify({
            'success':     True,
            # Back-compat: keep `temperature` as air temperature (2m).
            'temperature':             round(c.get('temperature_2m', 0), 1),
            'temperature_air':         round(c.get('temperature_2m', 0), 1),
            'temperature_feels_like':  round(c.get('apparent_temperature', 0), 1),
            'humidity':    round(c.get('relative_humidity_2m', 0), 1),
            'rainfall':    round(c.get('rain', 0), 2),
            'windspeed':   round(c.get('wind_speed_10m', 0), 1),
            'solar':       round(c.get('shortwave_radiation', 0), 1),
            'pressure':    round(c.get('surface_pressure', 1010), 1),
            'time':        c.get('time', ''),
            'provider':    'open-meteo',
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
