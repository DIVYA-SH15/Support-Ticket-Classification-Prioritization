from flask import Flask, jsonify, request, render_template, send_from_directory
from ticket_classifier import TicketClassifier
import os

app = Flask(__name__, static_folder='static', template_folder='templates')

# Initialize the classifier and train the models
classifier = TicketClassifier(csv_path="support_tickets.csv")
classifier.train()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/status", methods=["GET"])
def get_status():
    try:
        status = classifier.get_status()
        return jsonify({"success": True, "data": status})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/classify", methods=["POST"])
def classify_ticket():
    try:
        data = request.json or {}
        ticket_text = data.get("ticket", "").strip()
        if not ticket_text:
            return jsonify({"success": False, "error": "Ticket text is required"}), 400
        
        result = classifier.classify(ticket_text)
        return jsonify({"success": True, "data": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/add_ticket", methods=["POST"])
def add_ticket():
    try:
        data = request.json or {}
        ticket_text = data.get("ticket", "").strip()
        category = data.get("category", "").strip()
        priority = data.get("priority", "").strip()
        
        if not ticket_text or not category or not priority:
            return jsonify({"success": False, "error": "Ticket, category, and priority are required"}), 400
            
        updated_status = classifier.add_ticket_and_retrain(ticket_text, category, priority)
        return jsonify({"success": True, "data": updated_status})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/retrain", methods=["POST"])
def retrain_model():
    try:
        classifier.train()
        updated_status = classifier.get_status()
        return jsonify({"success": True, "data": updated_status})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
