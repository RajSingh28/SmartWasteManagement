from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image
import os
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from database import (
    create_database,
    save_classification,
    get_history,
    get_statistics,
    get_distribution
)


# ============================================================
# FLASK CONFIGURATION
# ============================================================

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ============================================================
# DATABASE
# ============================================================

create_database()


# ============================================================
# AI MODEL
# ============================================================

MODEL_NAME = "prithivMLmods/Augmented-Waste-Classifier-SigLIP2"

print("\n==============================================")
print("Loading AI Waste Classification Model...")
print("Model:", MODEL_NAME)
print("==============================================\n")


# Use Apple GPU (MPS) if available, otherwise CPU
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("Using Apple Silicon GPU (MPS)")
else:
    DEVICE = torch.device("cpu")
    print("Using CPU")


processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME
)

model.to(DEVICE)
model.eval()


# Get labels directly from the model configuration
ID2LABEL = {
    int(key): value
    for key, value in model.config.id2label.items()
}

print("\nAI MODEL CLASSES:")
for key, value in ID2LABEL.items():
    print(f"{key} -> {value}")

print("\nAI MODEL READY!\n")


# ============================================================
# SMART BIN DATA
# ============================================================

# These are simulated smart-bin fill levels
# for the software prototype.

SMART_BINS = {
    "plastic": {
        "name": "Plastic Bin",
        "level": 82
    },

    "paper": {
        "name": "Paper Bin",
        "level": 43
    },

    "glass": {
        "name": "Glass Bin",
        "level": 29
    },

    "metal": {
        "name": "Metal Bin",
        "level": 51
    },

    "cardboard": {
        "name": "Cardboard Bin",
        "level": 37
    },

    "trash": {
        "name": "General Waste Bin",
        "level": 61
    }
}


# ============================================================
# BIN STATUS
# ============================================================

def get_bin_status(level):

    if level >= 80:
        return "Attention Required", "danger"

    elif level >= 60:
        return "Monitor", "warning"

    else:
        return "Normal", "normal"


# Add status information to every smart bin

for category, bin_data in SMART_BINS.items():

    status, status_class = get_bin_status(bin_data["level"])

    bin_data["status"] = status
    bin_data["status_class"] = status_class


# ============================================================
# WASTE → SMART BIN MAPPING
# ============================================================

def get_bin(category):

    category = category.lower()

    if category == "plastic":
        return "Plastic Bin"

    elif category == "paper":
        return "Paper Bin"

    elif category == "glass":
        return "Glass Bin"

    elif category == "metal":
        return "Metal Bin"

    elif category == "cardboard":
        return "Cardboard Bin"

    elif category == "trash":
        return "General Waste Bin"

    # Additional classes from the new model
    elif category == "battery":
        return "General Waste Bin"

    elif category == "biological":
        return "General Waste Bin"

    elif category == "clothes":
        return "General Waste Bin"

    elif category == "shoes":
        return "General Waste Bin"

    else:
        return "General Waste Bin"


# ============================================================
# FIND BIN DETAILS
# ============================================================

def get_bin_details(category):

    category = category.lower()

    # Map additional categories to general waste
    if category in [
        "battery",
        "biological",
        "clothes",
        "shoes"
    ]:
        category = "trash"

    if category not in SMART_BINS:
        category = "trash"

    return SMART_BINS[category]


# ============================================================
# AI CLASSIFICATION
# ============================================================

def classify_waste(image_path):

    print("\n==============================================")
    print("AI CLASSIFICATION STARTED")
    print("Image:", image_path)
    print("==============================================")

    try:

        # Open image
        image = Image.open(image_path).convert("RGB")

        # Prepare image
        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        # Move tensors to selected device
        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        # AI inference
        with torch.no_grad():

            outputs = model(**inputs)

            logits = outputs.logits

            probabilities = torch.softmax(
                logits,
                dim=-1
            )[0]

        # Get top prediction
        prediction_index = torch.argmax(
            probabilities
        ).item()

        category = ID2LABEL[prediction_index]

        confidence = (
            probabilities[prediction_index].item()
            * 100
        )

        # ====================================================
        # TOP 3 PREDICTIONS
        # ====================================================

        top_values, top_indices = torch.topk(
            probabilities,
            min(3, len(probabilities))
        )

        print("\nAI PREDICTIONS:")

        for value, index in zip(
            top_values,
            top_indices
        ):

            label = ID2LABEL[index.item()]

            percentage = value.item() * 100

            print(
                f"{label} -> {percentage:.2f}%"
            )

        print(
            f"\nFINAL RESULT: {category}"
        )

        print(
            f"CONFIDENCE: {confidence:.2f}%"
        )

        print("==============================================\n")

        return category.lower(), confidence

    except Exception as e:

        print("\nAI CLASSIFICATION ERROR:")
        print(e)
        print("==============================================\n")

        return "trash", 0.0


# ============================================================
# MAIN DASHBOARD
# ============================================================

@app.route("/", methods=["GET", "POST"])
def index():

    result = None

    # ========================================================
    # IMAGE UPLOAD
    # ========================================================

    if request.method == "POST":

        if "wasteImage" not in request.files:

            return render_dashboard()

        file = request.files["wasteImage"]

        if file.filename == "":

            return render_dashboard()

        # Secure filename
        filename = secure_filename(
            file.filename
        )

        # Save image
        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(filepath)

        print("\nImage uploaded:")
        print(filepath)

        # ====================================================
        # AI CLASSIFICATION
        # ====================================================

        category, confidence = classify_waste(
            filepath
        )

        # ====================================================
        # SMART BIN
        # ====================================================

        recommended_bin = get_bin(
            category
        )

        bin_details = get_bin_details(
            category
        )

        # ====================================================
        # SAVE TO DATABASE
        # ====================================================

        save_classification(
            category,
            confidence,
            recommended_bin
        )

        # ====================================================
        # RESULT FOR DASHBOARD
        # ====================================================

        result = {

            "category": category.title(),

            "confidence": round(
                confidence,
                2
            ),

            "bin": recommended_bin,

            "bin_level": bin_details["level"],

            "bin_status": bin_details["status"],

            "bin_status_class":
                bin_details["status_class"]
        }

    return render_dashboard(result)


# ============================================================
# DASHBOARD DATA
# ============================================================

def render_dashboard(result=None):

    history = get_history()

    stats = get_statistics()

    distribution = get_distribution()

    # Calculate bins requiring attention
    attention_count = 0

    for bin_data in SMART_BINS.values():

        if bin_data["level"] >= 80:
            attention_count += 1

    # Add attention count to statistics
    stats["attention"] = attention_count

    return render_template(
        "index.html",

        result=result,

        history=history,

        stats=stats,

        distribution=distribution,

        smart_bins=SMART_BINS
    )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n==============================================")
    print("SMART WASTE MANAGEMENT SYSTEM")
    print("==============================================")

    print("Dashboard:")
    print("http://127.0.0.1:5000")

    print("==============================================\n")

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )