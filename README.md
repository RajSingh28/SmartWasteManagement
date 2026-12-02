
# SmartWaste AI
## AI-Based Smart Waste Classification and Bin Monitoring System

SmartWaste AI is a web-based application that uses a pretrained deep-learning model to classify waste images and recommend suitable waste disposal bins.

### Features
- AI-based waste image classification
- Automatic waste category detection
- Category-to-bin recommendations
- Classification history
- SQLite database integration
- Smart bin monitoring dashboard
- Waste statistics and visualisation

### Technologies Used
- Python
- Flask
- PyTorch
- Hugging Face Transformers
- SigLIP2
- HTML, CSS and JavaScript
- SQLite

### Installation

1. Clone the repository:
   `git clone YOUR_GITHUB_REPOSITORY_URL`

2. Open the project folder:
   `cd SmartWasteManagement`

3. Create a virtual environment:
   `python -m venv venv`

4. Activate it (Mac/Linux):
   `source venv/bin/activate`

5. Install dependencies:
   `pip install -r requirements.txt`

### Run the Application

`python app.py`

Open the local address displayed in the terminal in your browser.

### Note
The application downloads its pretrained classification model from Hugging Face on first use. An internet connection is required. Bin-fill values in the current prototype are simulated and are not readings from physical IoT sensors.
