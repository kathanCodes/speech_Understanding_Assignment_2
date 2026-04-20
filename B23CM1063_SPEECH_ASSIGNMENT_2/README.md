# Advanced Code-Switched Speech Processing Pipeline

This repository contains a comprehensive, end-to-end speech processing pipeline designed for academic lecture audio. It implements robust transcription for code-switched Hinglish, phonetic mapping, zero-shot voice cloning into low-resource languages (Santhali), and evaluates the system's resilience against adversarial attacks and voice spoofing.

## Pipeline Architecture

The system is divided into four primary components:

### Part I: Robust Code-Switched Transcription (STT)
* **Denoising:** Cleans input lecture audio using DeepFilterNet with a conservative Spectral Subtraction fallback to maintain a positive SNR.
* **Language Identification (LID):** Utilizes an RBF-SVM trained on frame-level features (MFCC, Chroma, F0, and spectral statistics) to detect English/Hindi code-switching boundaries.
* **Constrained STT:** Leverages OpenAI's `Whisper-medium` combined with an N-gram language model and a custom forward-hook logit bias to accurately transcribe domain-specific technical terminology.

### Part II: Phonetic Mapping and Translation
* **G2P Conversion:** Converts English and Hinglish text into the International Phonetic Alphabet (IPA) utilizing `espeak-ng`, supplemented by a hand-crafted fallback mapping for Hinglish.
* **Low-Resource Translation:** Translates technical vocabulary from English to Santhali using a custom parallel corpus containing over 500 entries.

### Part III: Zero-Shot Cross-Lingual Voice Cloning (TTS)
* **Speaker Embedding:** Extracts a 768-dimensional D-vector from a reference audio clip of the target student's voice.
* **Prosody Warping:** Employs Dynamic Time Warping (DTW) to align and transfer the fundamental frequency (F0) and energy contours from the professor's lecture to the cloned student voice.
* **Synthesis:** Generates the final output using Coqui YourTTS (with VITS, gTTS, and DSP-PSOLA fallbacks) and applies spectral envelope matching to ensure high-fidelity voice transfer.

### Part IV: Adversarial Robustness & Spoofing Detection
* **Anti-Spoofing:** Implements an SVM classifier trained on LFCC and CQCC features to differentiate between bona-fide speech and synthesized spoof audio, optimized for a low Equal Error Rate (EER).
* **Adversarial Attack (FGSM):** Applies a spectral-domain Fast Gradient Sign Method (FGSM) attack designed to flip the LID classifier's language predictions while remaining completely inaudible (SNR > 40 dB).

## Environment Setup

This pipeline is optimized for execution in a **Linux/Ubuntu** environment equipped with a CUDA-compatible GPU (e.g., Google Colab with a T4 GPU).

**1. System Dependencies** The phonetic mapping module requires `espeak-ng` to be installed at the system level.
```bash
sudo apt-get update
sudo apt-get install -qq -y espeak-ng libespeak-ng-dev
