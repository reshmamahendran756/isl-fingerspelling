"""Print the Python version, key packages and GPU/CUDA availability.

Run it locally and on Colab/Kaggle to confirm the environment is ready:
    python tools/check_env.py
"""
import importlib
import platform
import sys

PACKAGES = ["torch", "torchaudio", "mediapipe", "cv2", "numpy", "pandas",
            "sklearn", "jiwer", "yaml", "streamlit", "whisper", "gtts"]


def main():
    print(f"Python   : {sys.version.split()[0]} ({platform.system()})")
    if sys.version_info >= (3, 13):
        print("  WARNING: Python 3.13+ is too new for MediaPipe. Use 3.10 or 3.11.")

    # Check which packages import, and their versions
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"{name:10s}: {getattr(mod, '__version__', 'installed')}")
        except Exception:
            print(f"{name:10s}: NOT INSTALLED")

    # GPU check (only possible if torch is installed)
    try:
        import torch
        if torch.cuda.is_available():
            print(f"GPU      : {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
        else:
            print("GPU      : none (CPU only) - train on Colab/Kaggle")
    except ImportError:
        print("GPU      : unknown (torch not installed)")


if __name__ == "__main__":
    main()
