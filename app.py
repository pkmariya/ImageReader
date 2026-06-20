import gradio as gr
import easyocr
import cv2
import numpy as np
from PIL import Image

# Initialize OCR once during startup
reader = easyocr.Reader(['en'], gpu=False)


def extract_text(image):
    """
    Extract text from uploaded image.
    """

    if image is None:
        return None, "Please upload an image."

    # Convert PIL Image to OpenCV format
    image_np = np.array(image)

    if len(image_np.shape) == 3:
        image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    else:
        image_cv = image_np

    # OCR
    results = reader.readtext(image_cv)

    extracted_lines = []

    for result in results:
        text = result[1]
        confidence = result[2]

        extracted_lines.append(
            f"{text}   (Confidence: {confidence:.2f})"
        )

    if len(extracted_lines) == 0:
        output_text = "No text detected."
    else:
        output_text = "\n".join(extracted_lines)

    return image, output_text


with gr.Blocks(title="OCR Text Extractor") as demo:

    gr.Markdown(
        """
        # OCR Text Extractor

        Upload an image and extract all visible text.
        """
    )

    with gr.Row():

        with gr.Column():
            input_image = gr.Image(
                type="pil",
                label="Upload Image"
            )

            extract_btn = gr.Button(
                "Extract Text",
                variant="primary"
            )

        with gr.Column():
            output_image = gr.Image(
                label="Uploaded Image"
            )

            output_text = gr.Textbox(
                label="Extracted Text",
                lines=20,
                # show_copy_button=True
            )

    extract_btn.click(
        fn=extract_text,
        inputs=input_image,
        outputs=[output_image, output_text]
    )

    gr.Examples(
        examples=[
            ["sample1.jpg"],
            ["sample2.jpg"]
        ],
        inputs=input_image
    )

if __name__ == "__main__":
    demo.launch()