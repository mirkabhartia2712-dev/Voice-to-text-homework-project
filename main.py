"""
Voice Recorder + Transcriber
- Records audio when you run the script
- Press Enter to stop recording
- Saves audio as my_audio.wav
- Transcribes using Google Speech (free, no API key needed)
- Shows waveform of your voice

Install dependencies first:
    pip install sounddevice scipy SpeechRecognition matplotlib numpy
"""

import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import speech_recognition as sr
import matplotlib.pyplot as plt
import threading
import sys
import itertools
import time


SAMPLE_RATE = 16000          # 16 kHz — good for speech
OUTPUT_FILE  = "my_audio.wav"
TRANSCRIPT_FILE = "my_transcript.txt"



def spinner(stop_event):
    frames = itertools.cycle(["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"])
    while not stop_event.is_set():
        sys.stdout.write(f"\r🎙  Recording... {next(frames)}  (press Enter to stop)")
        sys.stdout.flush()
        time.sleep(0.1)
    sys.stdout.write("\r" + " " * 50 + "\r")   # clear spinner line



    frames = []

    def callback(indata, frame_count, time_info, status):
        frames.append(indata.copy())

    stop_event = threading.Event()
    spin_thread = threading.Thread(target=spinner, args=(stop_event,), daemon=True)

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="int16", callback=callback):
        spin_thread.start()
        input()               # blocks until you press Enter
        stop_event.set()

    audio = np.concatenate(frames, axis=0)
    return audio


 
def save_and_transcribe(audio):
    # Save WAV
    write(OUTPUT_FILE, SAMPLE_RATE, audio)
    print(f"✅ Saved audio → {OUTPUT_FILE}")

    # Transcribe
    print("🔍 Transcribing (Google Speech)…")
    recognizer = sr.Recognizer()
    with sr.AudioFile(OUTPUT_FILE) as source:
        audio_data = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio_data)
        print(f"\n📝 Transcript:\n   {text}\n")
        with open(TRANSCRIPT_FILE, "w") as f:
            f.write(text)
        print(f"✅ Saved transcript → {TRANSCRIPT_FILE}")
    except sr.UnknownValueError:
        text = "[Could not understand audio]"
        print("⚠️  Could not understand audio — try speaking more clearly or louder.")
    except sr.RequestError as e:
        text = f"[API error: {e}]"
        print(f"❌ Google Speech API error: {e}")

    return text

def show_waveform(audio):
    audio_flat = audio.flatten().astype(np.float32) / 32768.0  # normalize to [-1, 1]
    duration   = len(audio_flat) / SAMPLE_RATE
    time_axis  = np.linspace(0, duration, num=len(audio_flat))

    plt.figure(figsize=(10, 3))
    plt.plot(time_axis, audio_flat, color="#2196F3", linewidth=0.5)
    plt.fill_between(time_axis, audio_flat, alpha=0.2, color="#2196F3")
    plt.title("🎵 Your Voice Waveform", fontsize=13)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.ylim(-1, 1)
    plt.tight_layout()
    plt.savefig("waveform.png", dpi=150)
    print("✅ Saved waveform → waveform.png")
    plt.show()



if __name__ == "__main__":
    print("=" * 50)
    print("  Voice Recorder & Transcriber")
    print("=" * 50)
    print("▶  Recording will start now.")
    print("   Press  Enter  to stop.\n")

    audio   = record_audio()
    text    = save_and_transcribe(audio)
    show_waveform(audio)

    print("\nDone! Files created:")
    print(f"  • {OUTPUT_FILE}       — raw audio")
    print(f"  • {TRANSCRIPT_FILE}  — transcription")
    print(f"  • waveform.png       — waveform image")