import tkinter as tk
from tkinter import filedialog
import scipy.io as sio
import numpy as np
import sys

# This forces the print statements to appear immediately
sys.stdout.reconfigure(line_buffering=True)

print("--- STARTING INSPECTOR TOOL ---")
print("Waiting for you to select the file...")

# 1. Ask user to pick the file using a window
root = tk.Tk()
root.withdraw() # Hide the tiny main window
filename = filedialog.askopenfilename(title="Select your .mat File", filetypes=[("MAT Files", "*.mat")])

if not filename:
    print("❌ No file selected. You cancelled.")
else:
    print(f"\n--- ANALYZING: {filename} ---")
    try:
        # 2. Load the file
        mat_contents = sio.loadmat(filename)
        print(f"✅ Successfully loaded! Scanning contents...\n")
        
        for key, val in mat_contents.items():
            if key.startswith('__'): continue # Skip internal headers
            
            print(f"[KEY FOUND]: '{key}'")
            print(f"   Type: {type(val)}")
            
            if isinstance(val, np.ndarray):
                print(f"   Shape: {val.shape}")
                print(f"   Dtype: {val.dtype}")
                
                # Check for the "void" structure error
                if val.dtype.names:
                    print(f"   ⚠️ COMPLEX STRUCTURE FOUND! Fields: {val.dtype.names}")
            print("-" * 30)

    except Exception as e:
        print(f"❌ CRITICAL ERROR: {e}")

print("\n--- DONE ---")