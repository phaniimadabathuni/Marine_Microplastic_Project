import tkinter as tk
from tkinter import filedialog, messagebox
import tensorflow as tf
import numpy as np
import scipy.io as sio
import os
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
from scipy.ndimage import median_filter 

# --- CONFIGURATION ---
MODEL_PATH = os.path.join("models", "microplastic_model.keras")
PATCH_SIZE = 5

class MicroplasticDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Marine Microplastic Detection System (Eco-Analysis)") 
        self.root.geometry("1150x780")
        self.root.configure(bg="#f4f4f4")

        self.filepath = None
        self.model = self.load_ai_model()
        self.hsi_data = None 
        self.current_figure = None

        # --- GUI LAYOUT ---
        # Header
        header_frame = tk.Frame(root, bg="#004d40", pady=20) # Dark Teal (Eco-Friendly Color)
        header_frame.pack(fill="x")
        title = tk.Label(header_frame, text="Marine Microplastic Detection & Impact Analysis", 
                         font=("Segoe UI", 22, "bold"), fg="white", bg="#004d40")
        title.pack()
        subtitle = tk.Label(header_frame, text="Environmental Monitoring Interface", 
                           font=("Segoe UI", 11), fg="#b2dfdb", bg="#004d40")
        subtitle.pack()

        # Main Content
        content_frame = tk.Frame(root, bg="#f4f4f4")
        content_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # Left Panel
        left_panel = tk.Frame(content_frame, bg="white", bd=1, relief="solid")
        left_panel.pack(side="left", fill="y", padx=(0, 20), ipadx=10, ipady=10)
        
        lbl_step1 = tk.Label(left_panel, text="1. Data Input", font=("Segoe UI", 12, "bold"), bg="white", fg="#004d40")
        lbl_step1.pack(anchor="w", padx=10, pady=(10, 5))
        
        self.btn_browse = tk.Button(left_panel, text="📂 Import HSI Data (.MAT)", command=self.browse_file, 
                                    bg="white", font=("Segoe UI", 10), width=28, relief="groove")
        self.btn_browse.pack(padx=10, pady=5)
        self.file_label = tk.Label(left_panel, text="No file loaded", fg="gray", bg="white", font=("Segoe UI", 9))
        self.file_label.pack(padx=10)

        tk.Frame(left_panel, height=2, bg="#ddd").pack(fill="x", pady=15) 

        lbl_step2 = tk.Label(left_panel, text="2. Environmental Analysis", font=("Segoe UI", 12, "bold"), bg="white", fg="#004d40")
        lbl_step2.pack(anchor="w", padx=10, pady=(10, 5))

        self.btn_id = tk.Button(left_panel, text="🔍 Check Center Sample", command=self.run_center_id, 
                                state="disabled", bg="#e0e0e0", fg="#555", font=("Segoe UI", 10), width=28)
        self.btn_id.pack(padx=10, pady=5)

        self.btn_map = tk.Button(left_panel, text="🗺️ Generate Pollution Map", command=self.run_map_generation, 
                                 state="disabled", bg="#e0e0e0", fg="#555", font=("Segoe UI", 10), width=28)
        self.btn_map.pack(padx=10, pady=5)

        # ECO-METRICS SECTION
        self.metrics_frame = tk.Frame(left_panel, bg="#f9f9f9", bd=1, relief="sunken", padx=5, pady=5)
        self.metrics_frame.pack(fill="x", padx=10, pady=20)
        
        tk.Label(self.metrics_frame, text="Contamination Report:", bg="#f9f9f9", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.lbl_percent = tk.Label(self.metrics_frame, text="-- %", font=("Segoe UI", 24, "bold"), bg="#f9f9f9", fg="#ccc")
        self.lbl_percent.pack()
        self.lbl_status = tk.Label(self.metrics_frame, text="Waiting for analysis...", font=("Segoe UI", 10), bg="#f9f9f9", fg="#666")
        self.lbl_status.pack()

        self.btn_save = tk.Button(left_panel, text="💾 Save Impact Report", command=self.save_map, 
                                 state="disabled", bg="#e0e0e0", fg="#555", font=("Segoe UI", 10, "bold"), width=28)
        self.btn_save.pack(side="bottom", padx=10, pady=20)

        # Right Panel
        self.vis_frame = tk.Frame(content_frame, bg="white", bd=1, relief="solid")
        self.vis_frame.pack(side="right", fill="both", expand=True)
        self.placeholder_text = tk.Label(self.vis_frame, text="Map Visualization Area", bg="white", fg="#ccc", font=("Segoe UI", 16))
        self.placeholder_text.place(relx=0.5, rely=0.5, anchor="center")

    def load_ai_model(self):
        try: return tf.keras.models.load_model(MODEL_PATH)
        except: return None

    def browse_file(self):
        filename = filedialog.askopenfilename(filetypes=(("Matlab Files", "*.mat"), ("All Files", "*.*")))
        if filename:
            self.filepath = filename
            self.file_label.config(text=os.path.basename(filename)[:25]+"...", fg="black")
            self.load_hsi_data()

    def load_hsi_data(self):
        try:
            mat_contents = sio.loadmat(self.filepath)
            data = None
            if 'ImageLabHSI' in mat_contents:
                struct = mat_contents['ImageLabHSI'][0, 0]
                if 'dataCube' in struct.dtype.names: data = struct['dataCube']
            if data is None:
                for key in mat_contents:
                    if not key.startswith('__') and isinstance(mat_contents[key], np.ndarray):
                        data = mat_contents[key]; break

            while data.shape == (1, 1) and data.dtype == 'O': data = data[0,0]
            data = np.squeeze(data)
            if data.ndim > 3: data = data[0]

            self.hsi_data = data
            h, w, b = self.hsi_data.shape
            self.lbl_status.config(text=f"Loaded: {h}x{w} px", fg="black")
            self.btn_id.config(state="normal", bg="#4CAF50", fg="white")
            self.btn_map.config(state="normal", bg="#009688", fg="white") # Teal color

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def run_center_id(self):
        if self.hsi_data is None: return
        h, w, b = self.hsi_data.shape
        r, c = h // 2, w // 2
        patch = self.hsi_data[r:r+PATCH_SIZE, c:c+PATCH_SIZE, :]
        
        input_data = patch.reshape(1, PATCH_SIZE, PATCH_SIZE, b)
        prediction = self.model.predict(input_data)
        class_idx = np.argmax(prediction)
        
        res = "Plastic" if class_idx == 1 else "Water"
        messagebox.showinfo("ID Result", f"Center Point: {res}")

    def run_map_generation(self):
        if self.hsi_data is None: return
        self.lbl_status.config(text="Analyzing pollution...", fg="orange")
        self.root.update()

        h, w, b = self.hsi_data.shape
        stride = 5 
        map_h, map_w = h // stride, w // stride
        
        batch_input = []
        coords = []
        for i in range(map_h):
            for j in range(map_w):
                r, c = i * stride, j * stride
                if r+PATCH_SIZE < h and c+PATCH_SIZE < w:
                    patch = self.hsi_data[r:r+PATCH_SIZE, c:c+PATCH_SIZE, :]
                    batch_input.append(patch)
                    coords.append((i, j))

        if not batch_input: return

        batch_input = np.array(batch_input)
        predictions = self.model.predict(batch_input, batch_size=64, verbose=0)
        classes = np.argmax(predictions, axis=1)

        raw_map = np.zeros((map_h, map_w))
        for idx, (i, j) in enumerate(coords):
            raw_map[i, j] = classes[idx]

        clean_map = median_filter(raw_map, size=3) 
        self.display_map(clean_map)
        
        # --- CALCULATE ENVIRONMENTAL IMPACT ---
        total_pixels = clean_map.size
        plastic_pixels = np.sum(clean_map == 1) # Assuming 1 is plastic
        contamination_level = (plastic_pixels / total_pixels) * 100
        
        self.lbl_percent.config(text=f"{contamination_level:.1f}%")
        
        if contamination_level < 1:
            self.lbl_status.config(text="Status: SAFE (Low Impact)", fg="green")
        elif contamination_level < 10:
             self.lbl_status.config(text="Status: WARNING (Moderate)", fg="orange")
        else:
             self.lbl_status.config(text="Status: CRITICAL (High Pollution)", fg="red")

        self.btn_save.config(state="normal", bg="#FF9800", fg="white")

    def display_map(self, data_map):
        for widget in self.vis_frame.winfo_children(): widget.destroy()
        self.current_figure = Figure(figsize=(6, 5), dpi=100)
        ax = self.current_figure.add_subplot(111)
        im = ax.imshow(data_map, cmap='coolwarm', interpolation='gaussian') 
        ax.set_title("Microplastic Density Map", fontsize=12, fontweight='bold')
        ax.axis('off')
        patches = [mpatches.Patch(color='blue', label='Clean Water'),
                   mpatches.Patch(color='red', label='Contaminated Zone')]
        ax.legend(handles=patches, loc='lower right', fontsize=8)
        canvas = FigureCanvasTkAgg(self.current_figure, master=self.vis_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

    def save_map(self):
        if self.current_figure:
            file_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
            if file_path: self.current_figure.savefig(file_path, dpi=300)

if __name__ == "__main__":
    root = tk.Tk()
    app = MicroplasticDetectorApp(root)
    root.mainloop()