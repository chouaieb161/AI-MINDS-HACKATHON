from typing import Dict
import whisper

# Load model once
whisper_model = whisper.load_model("medium")  # or "small" if GPU limited

def process_audio(file_path: str) -> Dict:
    """
    Input: path to audio file
    Output: dict with 'text', 'category'
    """
    result = whisper_model.transcribe(file_path)
    text = result["text"]
    return {"text": text}


#print(process_audio("harvard.wav"))