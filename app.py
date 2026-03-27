from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import pickle
import io
import warnings
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from reportlab.lib import colors

warnings.filterwarnings('ignore') # ignore warnings from versions of sklearn

app = Flask(__name__)

# Load the model
try:
    with open("construction_model.pkl", "rb") as f:
        model = pickle.load(f)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Features expected by model.py
feature_names = ["Area", "Floors", "Location", "Material"]

def cost_breakdown(total_cost):
    return {
        "Foundation": total_cost * 0.15,
        "Superstructure": total_cost * 0.35,
        "Finishing": total_cost * 0.20,
        "Electrical & Plumbing": total_cost * 0.15,
        "Roofing & Flooring": total_cost * 0.15
    }

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"success": False, "error": "Model not loaded properly."})
        
    try:
        data = request.json
        u_area = float(data.get("area", 0))
        u_floors = int(data.get("floors", 1))
        u_loc = int(data.get("location", 0))
        u_mat = int(data.get("material", 1))

        # Format user input for model prediction
        user_input = pd.DataFrame([[u_area, u_floors, u_loc, u_mat]], columns=feature_names)
        
        # Predict
        predicted_cost = float(model.predict(user_input)[0])
        
        # Calculate Mock Manual / SOR Estimate for comparison
        # 0: Economy, 1: Standard, 2: Premium
        sor_rates = {0: 1500, 1: 1800, 2: 2400}
        sor_rate = sor_rates.get(u_mat, 1800)
        sor_estimate = u_area * sor_rate
        
        # Breakdown
        breakdown_data = cost_breakdown(predicted_cost)
        
        return jsonify({
            "success": True,
            "total_cost": round(predicted_cost, 2),
            "sor_estimate": round(sor_estimate, 2),
            "breakdown": {k: round(v, 2) for k, v in breakdown_data.items()}
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/download_pdf", methods=["POST"])
def download_pdf():
    try:
        data = request.json
        total_cost = data.get("total_cost", 0)
        breakdown = data.get("breakdown", {})
        inputs = data.get("inputs", {})
        
        # Create an in-memory byte buffer
        buffer = io.BytesIO()
        
        # Create PDF document
        c = canvas.Canvas(buffer, pagesize=letter)
        c.setFont("Helvetica-Bold", 24)
        c.setFillColorRGB(0.88, 0.36, 0.16) # Brick Brain Accent Color
        c.drawString(1 * inch, 10 * inch, "BrickBrain AI Estimate Report")
        
        c.setFont("Helvetica", 12)
        c.setFillColor(colors.black)
        c.drawString(1 * inch, 9.4 * inch, "Project Parameters:")
        
        c.setFont("Helvetica", 10)
        y = 9.1 * inch
        for k, v in inputs.items():
            c.drawString(1.5 * inch, y, f"{k}: {v}")
            y -= 0.25 * inch
            
        y -= 0.3 * inch
        c.setFont("Helvetica-Bold", 16)
        c.setFillColorRGB(0, 0.5, 0.5) 
        c.drawString(1 * inch, y, f"Total Estimated Cost: Rs. {total_cost:,.2f}")
        
        y -= 0.6 * inch
        c.setFont("Helvetica-Bold", 14)
        c.setFillColor(colors.black)
        c.drawString(1 * inch, y, "Cost Breakdown:")
        
        y -= 0.4 * inch
        c.setFont("Helvetica", 12)
        for component, amount in breakdown.items():
            c.drawString(1.5 * inch, y, f"• {component}")
            c.drawRightString(6 * inch, y, f"Rs. {amount:,.2f}")
            y -= 0.3 * inch
            
        y -= 1 * inch
        c.setFont("Helvetica-Oblique", 10)
        c.setFillColor(colors.gray)
        c.drawString(1 * inch, y, "Disclaimer: This is an AI-generated predictive estimate based on historical data.")
        c.drawString(1 * inch, y - 0.2*inch, "Actual costs may vary significantly due to market conditions, contractors, and specific materials.")
        
        c.showPage()
        c.save()
        
        buffer.seek(0)
        return send_file(
            buffer,
            as_attachment=True,
            download_name="BrickBrain_Estimate.pdf",
            mimetype="application/pdf"
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
