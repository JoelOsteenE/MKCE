import cv2
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image, ImageTk
import tkinter as tk
import os

# Check device availability
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load YOLOv8 model
model = YOLO("yolov8m.pt")

# List of video files to process
video_files = [
    "./videos/8th-main-street-coimbatore.mp4",
    "./videos/main-road-palayamkotttai.mp4",
    "./videos/Skcet-main-hall.mp4",
    "./videos/cctv4.mp4",
    "./videos/cctv-12th-street.mp4"
]

if not video_files:
    print("⚠️ No video files found! Please check the directory.")
    exit()

video_index = 0
dog_count_report = {}  # Stores unique dog counts per video

# Tkinter GUI
root = tk.Tk()
root.title("Stray Dog Detection System")

video_label = tk.Label(root)
video_label.pack()

count_label = tk.Label(root, text="Live Dogs: 0", font=("Arial", 14))
count_label.pack()

progress_label = tk.Label(root, text="Processing: 0 / 0", font=("Arial", 12))
progress_label.pack()

skip_video_flag = False

# Function to process the next video
def process_next_video():
    global video_index, cap, frame_counter, skip_video_flag

    if video_index >= len(video_files):
        show_final_report()
        return

    video_filename = video_files[video_index]
    place_name = os.path.splitext(os.path.basename(video_filename))[0]

    print(f"\n🎥 Processing: {video_filename} ({place_name})")

    cap = cv2.VideoCapture(video_filename)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    # Unique dog IDs storage
    unique_dog_ids = set()
    frame_counter = 0

    progress_label.config(text=f"Processing: {video_index + 1} / {len(video_files)}")

    def process_video():
        global frame_counter, skip_video_flag, video_index

        if skip_video_flag:
            cap.release()
            dog_count_report[place_name] = len(unique_dog_ids)
            video_index += 1
            skip_video_flag = False
            process_next_video()
            return

        ret, frame = cap.read()
        if not ret:
            cap.release()
            dog_count_report[place_name] = len(unique_dog_ids)
            video_index += 1
            process_next_video()
            return

        frame = cv2.resize(frame, (800, 600))

        if frame_counter % 3 == 0:
            results = model.track(frame, device=device, conf=0.3, classes=[16], persist=True)

            if results:
                for result in results:
                    if hasattr(result, 'boxes') and result.boxes is not None:
                        # Extract unique track IDs
                        if hasattr(result.boxes, 'id') and result.boxes.id is not None:
                            track_ids = result.boxes.id.cpu().numpy()
                            unique_dog_ids.update(track_ids)

                        bboxes = np.array(result.boxes.xyxy.cpu(), dtype="int")
                        for bbox in bboxes:
                            x, y, x2, y2 = bbox
                            cv2.rectangle(frame, (x, y), (x2, y2), (0, 0, 255), 2)

        cv2.putText(frame, f"Live Dogs: {len(unique_dog_ids)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img_tk = ImageTk.PhotoImage(image=img)

        video_label.img_tk = img_tk
        video_label.configure(image=img_tk)
        count_label.config(text=f"Unique Dogs: {len(unique_dog_ids)}")

        frame_counter += 1
        root.after(int(1000 / fps), process_video)

    process_video()

# Show final report
def show_final_report():
    report_window = tk.Toplevel(root)
    report_window.title("Final Stray Dog Detection Report")

    tk.Label(report_window, text="🌊 Final Report", font=("Arial", 16, "bold")).pack(pady=10)

    for place, count in dog_count_report.items():
        tk.Label(report_window, text=f"📍 {place}: {count} unique dogs detected", font=("Arial", 12)).pack()

    close_button = tk.Button(report_window, text="Close", command=root.quit)
    close_button.pack(pady=10)

# Handle ESC key to skip video
def on_key_press(event):
    global skip_video_flag
    if event.keysym == "Escape":
        skip_video_flag = True

root.bind("<KeyPress>", on_key_press)

start_button = tk.Button(root, text="▶️Start", command=process_next_video)
start_button.pack()

exit_button = tk.Button(root, text="⏹️Exit", command=show_final_report)
exit_button.pack()

root.mainloop()
