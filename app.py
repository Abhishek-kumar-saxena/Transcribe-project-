from flask import Flask, render_template, request
import whisper
from transformers import pipeline
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load models
whisper_model = whisper.load_model("base")
sentiment_model = pipeline("sentiment-analysis")

@app.route("/", methods=["GET", "POST"])
def index():

    transcription = ""
    sentiment = ""

    if request.method == "POST":

        audio = request.files["audio"]

        if audio:
            filepath = os.path.join(UPLOAD_FOLDER, audio.filename)
            audio.save(filepath)

            # Transcribe audio
            result = whisper_model.transcribe(filepath)
            transcription = result["text"]

            # Sentiment analysis
            sentiment_result = sentiment_model(transcription)

            sentiment = sentiment_result[0]["label"]

    return render_template("index.html", transcription=transcription, sentiment=sentiment)

if __name__ == "__main__":
    app.run(debug=True)