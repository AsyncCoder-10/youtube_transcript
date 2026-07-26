#!/usr/bin/env python3
"""
YouTube Transcript Summarizer.

Fetches a YouTube video's transcript, then summarizes it using DistilBART.

Install dependencies first:
    pip install gradio youtube-transcript-api transformers torch

Run:
    python youtube_summarizer.py
"""

import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
import gradio as gr

# ---------------------------
# 1. Load model + tokenizer once
# ---------------------------
MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="cuda" if torch.cuda.is_available() else "cpu",
)


# ---------------------------
# 2. Transcript fetching
# ---------------------------
def extract_video_id(url: str) -> str:
    """Extract the video ID from various YouTube URL formats."""
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract video ID from URL: {url}")


def get_transcript(url: str, languages=("en",)) -> str:
    video_id = extract_video_id(url)
    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id, languages=languages)
    return "\n".join(snippet.text for snippet in fetched)


# ---------------------------
# 3. Summarization logic
# ---------------------------
def summarize(text: str) -> str:
    """Summarize the given text using the loaded model."""
    if not text.strip():
        return "No transcript text to summarize."

    inputs = tokenizer(text, truncation=True, return_tensors="pt", max_length=1024).to(
        model.device
    )

    summary_ids = model.generate(
        inputs["input_ids"],
        num_beams=4,
        min_length=30,
        max_length=130,
        early_stopping=True,
    )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


# ---------------------------
# 4. Combined pipeline: URL -> transcript + summary
# ---------------------------
def process(url: str):
    if not url or not url.strip():
        return "Please enter a YouTube URL.", ""

    try:
        transcript = get_transcript(url.strip())
    except (TranscriptsDisabled, NoTranscriptFound):
        return "No transcript available for this video.", ""
    except ValueError as e:
        return str(e), ""
    except Exception as e:
        return f"Error fetching transcript: {e}", ""

    try:
        summary = summarize(transcript)
    except Exception as e:
        summary = f"Error summarizing: {e}"

    return transcript, summary


# ---------------------------
# 5. Build the web UI with Gradio
# ---------------------------
with gr.Blocks(title="YouTube Transcript Summarizer") as demo:
    gr.Markdown("## YouTube Transcript Summarizer")
    url_input = gr.Textbox(
        label="YouTube URL", placeholder="https://www.youtube.com/watch?v=VIDEO_ID"
    )
    submit_btn = gr.Button("Get Transcript & Summary")

    with gr.Row():
        transcript_output = gr.Textbox(label="Transcript", lines=20)
        summary_output = gr.Textbox(label="Summary", lines=20)

    submit_btn.click(
        fn=process, inputs=url_input, outputs=[transcript_output, summary_output]
    )
    url_input.submit(
        fn=process, inputs=url_input, outputs=[transcript_output, summary_output]
    )

if __name__ == "__main__":
    demo.launch()
