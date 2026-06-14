#!/usr/bin/env python3
"""
Setup validation script for Multimodal Emotion Recognition System.
Run this to verify your installation is correct.
"""

import sys
import importlib
from pathlib import Path

def check_package(package_name: str, import_name: str = None) -> bool:
    """Check if a package is installed."""
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        print(f"✓ {package_name} installed")
        return True
    except ImportError:
        print(f"✗ {package_name} NOT installed")
        return False

def check_directory(path: str) -> bool:
    """Check if a directory exists."""
    if Path(path).exists():
        print(f"✓ Directory {path} exists")
        return True
    else:
        print(f"✗ Directory {path} missing")
        return False

def main():
    """Run all checks."""
    print("=" * 60)
    print("Multimodal Emotion Recognition System - Setup Validation")
    print("=" * 60)
    
    # Check Python version
    print("\n[1] Python Version")
    py_version = sys.version_info
    if py_version.major >= 3 and py_version.minor >= 9:
        print(f"✓ Python {py_version.major}.{py_version.minor} (OK)")
    else:
        print(f"✗ Python {py_version.major}.{py_version.minor} (needs 3.9+)")
        return False
    
    # Check essential packages
    print("\n[2] Essential ML Packages")
    essential = [
        ("TensorFlow", "tensorflow"),
        ("OpenCV", "cv2"),
        ("NumPy", "numpy"),
        ("Pandas", "pandas"),
    ]
    
    essential_ok = all(check_package(name, imp) for name, imp in essential)
    
    # Check ML packages
    print("\n[3] ML & Audio Packages")
    ml_packages = [
        ("Librosa", "librosa"),
        ("Scikit-learn", "sklearn"),
        ("SciPy", "scipy"),
    ]
    
    ml_ok = all(check_package(name, imp) for name, imp in ml_packages)
    
    # Check NLP packages
    print("\n[4] NLP Packages")
    nlp_packages = [
        ("Transformers", "transformers"),
        ("NLTK", "nltk"),
    ]
    
    nlp_ok = all(check_package(name, imp) for name, imp in nlp_packages)
    
    # Check GUI packages
    print("\n[5] GUI Packages")
    gui_packages = [
        ("PyQt5", "PyQt5"),
        ("Matplotlib", "matplotlib"),
        ("Seaborn", "seaborn"),
    ]
    
    gui_ok = all(check_package(name, imp) for name, imp in gui_packages)
    
    # Check project structure
    print("\n[6] Project Structure")
    dirs = [
        "src",
        "src/models",
        "src/gui",
        "src/utils",
        "configs",
        "data",
        ".github",
    ]
    
    struct_ok = all(check_directory(d) for d in dirs)
    
    # Check config files
    print("\n[7] Configuration Files")
    files = [
        "requirements.txt",
        "configs/config.yaml",
        "configs/model_config.json",
        "src/main.py",
        "README.md",
    ]
    
    files_ok = all(Path(f).exists() for f in files)
    for f in files:
        if Path(f).exists():
            print(f"✓ {f}")
        else:
            print(f"✗ {f} missing")
    
    # Summary
    print("\n" + "=" * 60)
    if essential_ok and struct_ok and files_ok:
        print("✓ Setup validation PASSED!")
        print("\nYou can now run: python src/main.py")
        print("=" * 60)
        return True
    else:
        print("✗ Setup validation FAILED!")
        print("\nMissing components:")
        if not essential_ok:
            print("  - Essential ML packages")
        if not struct_ok:
            print("  - Project structure")
        if not files_ok:
            print("  - Configuration files")
        print("\nRun: pip install -r requirements.txt")
        print("=" * 60)
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
