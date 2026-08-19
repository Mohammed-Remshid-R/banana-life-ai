"""
Simple GUI for the Banana Object Identifier.

Features:
- Upload an image
- Take a photo using webcam
- Check whether image is a banana
"""

import tkinter as tk
from tkinter import filedialog, messagebox

import cv2

from PIL import Image, ImageTk

from src.predict import ImagePredictor

from config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT
)


class BananaIdentifierGUI:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "🍌 Banana Object Identifier"
        )

        self.root.geometry(
            "800x700"
        )

        self.root.resizable(
            False,
            False
        )

        # Load model once.
        self.predictor = ImagePredictor()

        # Store current image.
        self.current_image = None

        self.create_gui()

    # --------------------------------------------------
    # GUI
    # --------------------------------------------------

    def create_gui(self):

        # Title
        title = tk.Label(
            self.root,
            text="🍌 Banana Object Identifier",
            font=(
                "Arial",
                24,
                "bold"
            )
        )

        title.pack(
            pady=(25, 5)
        )

        # Subtitle
        subtitle = tk.Label(
            self.root,
            text=(
                "Upload an image or take a photo "
                "to check whether it is a banana"
            ),
            font=(
                "Arial",
                12
            )
        )

        subtitle.pack(
            pady=(0, 20)
        )

        # Image display
        self.image_label = tk.Label(
            self.root,
            text="No image selected",
            font=(
                "Arial",
                14
            ),
            width=60,
            height=20,
            relief="solid"
        )

        self.image_label.pack(
            padx=30,
            pady=10
        )

        # Button frame
        button_frame = tk.Frame(
            self.root
        )

        button_frame.pack(
            pady=20
        )

        # Upload button
        upload_button = tk.Button(
            button_frame,
            text="📁 Upload Image",
            font=(
                "Arial",
                12,
                "bold"
            ),
            width=18,
            height=2,
            command=self.upload_image
        )

        upload_button.grid(
            row=0,
            column=0,
            padx=10
        )

        # Camera button
        camera_button = tk.Button(
            button_frame,
            text="📷 Take Photo",
            font=(
                "Arial",
                12,
                "bold"
            ),
            width=18,
            height=2,
            command=self.take_photo
        )

        camera_button.grid(
            row=0,
            column=1,
            padx=10
        )

        # Check button
        check_button = tk.Button(
            self.root,
            text="🔍 Check Image",
            font=(
                "Arial",
                13,
                "bold"
            ),
            width=25,
            height=2,
            command=self.check_image
        )

        check_button.pack(
            pady=10
        )

        # Result
        self.result_label = tk.Label(
            self.root,
            text="",
            font=(
                "Arial",
                18,
                "bold"
            )
        )

        self.result_label.pack(
            pady=15
        )

        # Confidence
        self.confidence_label = tk.Label(
            self.root,
            text="",
            font=(
                "Arial",
                12
            )
        )

        self.confidence_label.pack()

    # --------------------------------------------------
    # Upload Image
    # --------------------------------------------------

    def upload_image(self):

        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                (
                    "Image Files",
                    "*.jpg *.jpeg *.png *.bmp *.webp"
                )
            ]
        )

        if not file_path:
            return

        try:

            image = cv2.imread(
                file_path
            )

            if image is None:

                messagebox.showerror(
                    "Error",
                    "Could not open image."
                )

                return

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            self.current_image = Image.fromarray(
                image
            )

            self.display_image(
                self.current_image
            )

            self.result_label.config(
                text=""
            )

            self.confidence_label.config(
                text=""
            )

        except Exception as e:

            messagebox.showerror(
                "Error",
                str(e)
            )

    # --------------------------------------------------
    # Take Photo
    # --------------------------------------------------

    def take_photo(self):

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():

            messagebox.showerror(
                "Camera Error",
                "Could not access the camera."
            )

            return

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        messagebox.showinfo(
            "Camera",
            "Camera opened.\n\n"
            "Press SPACE to capture.\n"
            "Press ESC to cancel."
        )

        while True:

            ret, frame = camera.read()

            if not ret:
                break

            cv2.imshow(
                "Camera - Press SPACE to capture",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            # SPACE
            if key == 32:

                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                self.current_image = (
                    Image.fromarray(
                        frame_rgb
                    )
                )

                break

            # ESC
            elif key == 27:

                self.current_image = None

                break

        camera.release()

        cv2.destroyAllWindows()

        if self.current_image is not None:

            self.display_image(
                self.current_image
            )

            self.result_label.config(
                text=""
            )

            self.confidence_label.config(
                text=""
            )

    # --------------------------------------------------
    # Display Image
    # --------------------------------------------------

    def display_image(
        self,
        image
    ):

        display_image = image.copy()

        display_image.thumbnail(
            (600, 400)
        )

        photo = ImageTk.PhotoImage(
            display_image
        )

        self.image_label.config(
            image=photo,
            text=""
        )

        self.image_label.image = photo

    # --------------------------------------------------
    # Check Image
    # --------------------------------------------------

    def check_image(self):

        if self.current_image is None:

            messagebox.showwarning(
                "No Image",
                "Please upload an image "
                "or take a photo first."
            )

            return

        try:

            result = (
                self.predictor
                .predict_pil_image(
                    self.current_image
                )
            )

            confidence = (
                result["banana_confidence"]
                * 100
            )

            if result["is_banana"]:

                self.result_label.config(
                    text="🍌 BANANA DETECTED",
                    fg="green"
                )

            else:

                self.result_label.config(
                    text="❌ NOT A BANANA",
                    fg="red"
                )

            self.confidence_label.config(
                text=(
                    f"Banana confidence: "
                    f"{confidence:.2f}%"
                )
            )

        except Exception as e:

            messagebox.showerror(
                "Prediction Error",
                str(e)
            )


def run_gui():

    root = tk.Tk()

    app = BananaIdentifierGUI(
        root
    )

    root.mainloop()