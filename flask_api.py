"""
=====================================================================
REST API K-MEANS SIGMA-TA
=====================================================================
Microservice Flask untuk menjalankan K-Means di background.
Ini menggantikan eksekusi proc_open di PHP sehingga jauh lebih cepat.
=====================================================================
"""
from flask import Flask, request, jsonify
import pandas as pd
from kmeans_clustering import proses_clustering, proses_clustering_iterasi

app = Flask(__name__)

@app.route('/api/v1/clustering', methods=['POST'])
def clustering_endpoint():
    try:
        payload = request.get_json()
        if not payload:
            return jsonify({"status": "error", "pesan": "Payload kosong"}), 400
        
        k_param = payload.get("k", None)
        k_max   = int(payload.get("k_max", 10))
        data    = payload.get("data", [])
        
        if not data:
            return jsonify({"status": "error", "pesan": "Array 'data' kosong"}), 400
            
        df    = pd.DataFrame(data)
        hasil = proses_clustering(df, k=k_param, k_max=k_max)
        
        # Tambahkan sisa respons elbow ke root array seperti yg butuh di PHP jika action=elbow
        action = payload.get("action", "")
        if action == "elbow" and "elbow_data" in hasil:
            # PHP expect elbow_data ter-merge jika action=elbow (atau PHP akan handle sendiri)
            pass
            
        return jsonify(hasil)
    except Exception as exc:
        return jsonify({"status": "error", "pesan": str(exc)}), 500

@app.route('/api/v1/iterasi', methods=['POST'])
def iterasi_endpoint():
    try:
        payload = request.get_json()
        if not payload:
            return jsonify({"status": "error", "pesan": "Payload kosong"}), 400
        
        k_param = payload.get("k", 3)
        data    = payload.get("data", [])
        
        if not data:
            return jsonify({"status": "error", "pesan": "Array 'data' kosong"}), 400
            
        df    = pd.DataFrame(data)
        hasil = proses_clustering_iterasi(df, k=k_param)
        
        return jsonify(hasil)
    except Exception as exc:
        return jsonify({"status": "error", "pesan": str(exc)}), 500

if __name__ == '__main__':
    # Jalankan di port 5000
    app.run(host='127.0.0.1', port=5000, debug=False)
