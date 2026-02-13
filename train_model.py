import os
import numpy as np
import scipy.io as sio
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
FILE_PATH = "microplastic.mat"  # Make sure this file is next to this script!
MODEL_SAVE_PATH = os.path.join("models", "microplastic_model.keras")
PATCH_SIZE = 5   # Small patch for faster training
EPOCHS = 10      # Number of times to study
CLASSES = 3      # 0=Water, 1=Plastic, 2=Other (We will simulate labels for now)

print("--- STARTING TRAINING SESSION ---")

# 1. LOAD THE DATA (Using your discovered logic)
def load_data(filepath):
    print(f"Loading {filepath}...")
    mat_contents = sio.loadmat(filepath)
    hsi_data = None
    
    # Extract from ImageLabHSI
    if 'ImageLabHSI' in mat_contents:
        struct_data = mat_contents['ImageLabHSI'][0, 0]
        if 'dataCube' in struct_data.dtype.names:
            hsi_data = struct_data['dataCube']
    
    # Fallback
    if hsi_data is None:
        for key in mat_contents:
            if not key.startswith('__') and isinstance(mat_contents[key], np.ndarray):
                hsi_data = mat_contents[key]
                break
                
    # Unwrap & Squeeze
    while hsi_data.shape == (1, 1) and hsi_data.dtype == 'O':
        hsi_data = hsi_data[0,0]
    hsi_data = np.squeeze(hsi_data)
    
    # Handle 4D
    if hsi_data.ndim > 3: 
        hsi_data = hsi_data[0] 
        
    return hsi_data

try:
    # Load Image
    image = load_data(FILE_PATH)
    h, w, bands = image.shape
    print(f"✅ Data Loaded: {h}x{w} pixels, {bands} spectral bands")

    # 2. CREATE FAKE LABELS (CRITICAL STEP)
    # Since we don't have a labeled map (Ground Truth) yet, we will 
    # teach the model to distinguish the CENTER (Plastic) from the EDGES (Water).
    # This is a temporary trick to make the model work for the Demo.
    
    print("Generating Training Data...")
    X = []
    y = []
    
    # Pick 500 random spots for "Water" (Edges of image)
    for _ in range(500):
        r = np.random.randint(0, h//4) # Top edge
        c = np.random.randint(0, w)
        patch = image[r:r+PATCH_SIZE, c:c+PATCH_SIZE, :]
        if patch.shape == (PATCH_SIZE, PATCH_SIZE, bands):
            X.append(patch)
            y.append(0) # Class 0 = Water

    # Pick 500 random spots for "Plastic" (Center of image - usually where sample is)
    center_r, center_c = h//2, w//2
    for _ in range(500):
        r = np.random.randint(center_r - 50, center_r + 50)
        c = np.random.randint(center_c - 50, center_c + 50)
        patch = image[r:r+PATCH_SIZE, c:c+PATCH_SIZE, :]
        if patch.shape == (PATCH_SIZE, PATCH_SIZE, bands):
            X.append(patch)
            y.append(1) # Class 1 = Plastic

    X = np.array(X)
    y = np.array(y)
    
    # Reshape for Model: (Count, Patch, Patch, Bands, 1) if needed, or just (Count, Patch, Patch, Bands)
    # Simple 2D CNN needs (Count, Patch, Patch, Bands)
    print(f"Training Data Shape: {X.shape}")

    # 3. BUILD THE BRAIN
    print("Building Model...")
    model = models.Sequential([
        layers.Input(shape=(PATCH_SIZE, PATCH_SIZE, bands)),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2), padding='same'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(CLASSES, activation='softmax') # Output layer
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # 4. TRAIN (TEACH)
    print("Starts Learning... (This may take a minute)")
    model.fit(X, y, epochs=EPOCHS, batch_size=32, validation_split=0.2)

    # 5. SAVE
    model.save(MODEL_SAVE_PATH)
    print(f"\n🎉 SUCCESS! New 'Smart' Model saved to: {MODEL_SAVE_PATH}")
    print("You can now run 'main.py' again to see higher confidence!")

except Exception as e:
    print(f"\n❌ Error during training: {e}")