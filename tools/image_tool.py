from typing import Dict
import ollama
import os

def process_image(file_path: str) -> Dict:
    """
    Input: path to image
    Output: dict with 'text' describing the image
    """
    if not os.path.exists(file_path):
        return {"text": f"File not found: {file_path}"}

    # Prompt for the VLM
    prompt = f"""
You are an AI assistant. Describe everything in the image at {file_path}.
Extract text.
"""

    # Call Ollama model directly (VLM)
    # Example VLM model: "" or any VLM installed locally
    response = ollama.chat(
        model="qwen2.5vl:3b",  # replace with your VLM model
        messages=[{"role": "user", "content": "hi"}]
    )
    response = ollama.chat(
        model="qwen2.5vl:3b",  # replace with your VLM model
        messages=[{"role": "user", "content": prompt}]
    )

    text_output = response['message']['content']

    return {"text": text_output}


# # Example usage
# if __name__ == "__main__":
#     result = process_image(f"C:\\Users\\Mahdi Mzari\\Desktop\\hackathon_ai_minds\\image.png")
#     print(result["text"])

