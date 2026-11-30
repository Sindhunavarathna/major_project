"""Gradio Demo Application for Multilingual Manuscript OCR & Translation.

Provides:
- Upload file or live camera photo capture
- Displays:
    1. Detected Language & Script
    2. Overall Confidence
    3. Which Engine was Used (Trained CRNN vs Fallback)
    4. Recognized Manuscript Text
    5. English Translation
    6. Operational Flags (auto-rotation, meaning drift, etc.)
"""

import os
import gradio as gr
from src.pipeline import process_image

EXAMPLES = [
    ["data/real_test/kannada/kannada_writer_01_sample_01.png", 0.40],
    ["data/real_test/tamil/tamil_writer_01_sample_01.png", 0.40],
    ["data/real_test/telugu/telugu_writer_01_sample_01.png", 0.40],
    ["data/real_test/german/german_sample_01.png", 0.40],
    ["data/real_test/arabic/arabic_sample_01.png", 0.40],
    ["sample_data/sample_kuvempu_kannada.jpg", 0.40],
]
# Filter to existing files
VALID_EXAMPLES = [ex for ex in EXAMPLES if os.path.exists(ex[0])]


def gradio_predict(image_path, confidence_threshold):
    """Callback invoking process_image."""
    if image_path is None:
        return "No image provided", 0.0, "None", "", "", []

    try:
        res = process_image(image_path, confidence_threshold=float(confidence_threshold))
        return (
            res["language"],
            res["confidence"],
            res["engine_used"],
            res["recognized_text"],
            res["english_translation"],
            res["flags"],
        )
    except Exception as exc:
        return "Error", 0.0, "Failed", str(exc), "", [str(exc)]


def build_app():
    with gr.Blocks(title="Multilingual Manuscript OCR & Translation") as demo:
        gr.Markdown(
            """
            # 📜 Multilingual Manuscript OCR & Translation System
            **Languages Supported:** Kannada (`kn`), Tamil (`ta`), Telugu (`te`), German (`de`), Arabic (`ar`) $\\rightarrow$ **English** (`en`)
            
            This application runs our end-to-end trained neural recognizers with automatic Tesseract fallback gating,
            script classification, morphological preprocessing, and NLLB translation with meaning-drift analysis.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="filepath",
                    label="Manuscript Image Input (Upload or Camera)",
                    sources=["upload", "webcam"],
                )
                threshold_slider = gr.Slider(
                    minimum=0.10,
                    maximum=0.90,
                    value=0.40,
                    step=0.05,
                    label="Fallback Confidence Threshold",
                    info="If trained CRNN confidence is below this value, Tesseract fallback is evaluated.",
                )
                run_btn = gr.Button("🚀 Process Manuscript", variant="primary", size="lg")

            with gr.Column(scale=1):
                with gr.Group():
                    with gr.Row():
                        out_lang = gr.Textbox(label="Detected Language", scale=2)
                        out_conf = gr.Number(label="Confidence", scale=1)
                    out_engine = gr.Textbox(label="Engine Used")

                out_rec_text = gr.Textbox(
                    label="Recognized Text (Post-Processed)",
                    lines=4,
                    placeholder="Transcription appears here...",
                )
                out_trans = gr.Textbox(
                    label="English Translation",
                    lines=4,
                    placeholder="English translation appears here...",
                )
                out_flags = gr.JSON(label="Pipeline Flags & Diagnostics")

        run_btn.click(
            fn=gradio_predict,
            inputs=[image_input, threshold_slider],
            outputs=[out_lang, out_conf, out_engine, out_rec_text, out_trans, out_flags],
        )

        if VALID_EXAMPLES:
            gr.Examples(
                examples=VALID_EXAMPLES,
                inputs=[image_input, threshold_slider],
                outputs=[out_lang, out_conf, out_engine, out_rec_text, out_trans, out_flags],
                fn=gradio_predict,
                cache_examples=False,
            )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)
