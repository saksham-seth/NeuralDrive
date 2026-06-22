import os
import sys
import tempfile

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import gradio as gr
from collections import Counter

from inference.engine          import DriveEngine
from inference.video           import process_video
from visualization.composer    import compose_video
from models.bev.projection     import BEVProjector

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

CHECKPOINT   = os.environ.get('MODEL_PATH', 'checkpoints/best_model.pt')
MAX_FRAMES   = 80       # cap input at ~4 seconds @20fps to keep processing time under 3 min
OUTPUT_FPS   = 12       # output video framerate
DEVICE       = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')

# Example clips placed in demo/sample_clips/
# See "Getting sample clips" section at the bottom of this file
EXAMPLE_CLIPS = [
    ['demo/sample_clips/highway.mp4'],
    ['demo/sample_clips/urban.mp4'],
    ['demo/sample_clips/night.mp4'],
]

# ------------------------------------------------------------------
# Load model once at startup (shared across all users)
# ------------------------------------------------------------------

print(f"Loading DriveEngine on {DEVICE}...")
_engine = DriveEngine(checkpoint_path=CHECKPOINT, device=torch.device(DEVICE))
_bev    = BEVProjector()
print("Ready.")


# ------------------------------------------------------------------
# Core processing function
# ------------------------------------------------------------------

def _write_video_from_frames(frames, fps, path):
    """Save a list of RGB numpy arrays as an MP4 file."""
    if not frames:
        return
    h, w = frames[0].shape[:2]
    out  = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()


def _compute_stats(results):
    """Summarise key stats across all processed frames."""
    risks       = [r['risk_score'] for r in results]
    all_classes = []
    for r in results:
        all_classes.extend(d['class_name'] for d in r['detections'])

    counts  = Counter(all_classes)
    top3    = counts.most_common(3)
    det_str = "  ".join(f"{cls}: {n}" for cls, n in top3) or "none"

    avg_risk = np.mean(risks)
    max_risk = max(risks)
    risk_col = "green" if avg_risk < 35 else "orange" if avg_risk < 70 else "red"

    summary = (
        f"**Average risk**: <span style='color:{risk_col}'>{avg_risk:.0f}%</span>   "
        f"**Peak risk**: {max_risk:.0f}%\n\n"
        f"**Objects detected**: {det_str or 'none'}\n\n"
        f"**Frames processed**: {len(results)}"
    )
    return summary


def process(video_path, show_seg, show_det, show_unc, conf_threshold, progress=gr.Progress()):
    """
    Main processing pipeline called by Gradio on button click.

    Returns four video file paths (camera, BEV, depth, uncertainty)
    and a statistics markdown string.
    """
    if video_path is None:
        return None, None, None, None, "No video uploaded."

    progress(0, desc="Loading video...")
    results, src_fps = process_video(video_path, _engine, max_frames=MAX_FRAMES)

    if not results:
        return None, None, None, None, "Could not read video."

    progress(0.55, desc="Rendering visualizations...")
    options = {
        'show_seg':       show_seg,
        'show_det':       show_det,
        'show_unc':       show_unc,
        'conf_threshold': float(conf_threshold),
    }
    rendered = compose_video(results, _bev, options)

    progress(0.85, desc="Saving output videos...")
    tmp     = tempfile.mkdtemp()
    paths   = {}
    for key in ('camera', 'bev', 'depth', 'uncertainty'):
        path  = os.path.join(tmp, f"{key}.mp4")
        _write_video_from_frames(rendered[key], OUTPUT_FPS, path)
        paths[key] = path

    progress(0.95, desc="Computing stats...")
    stats = _compute_stats(results)

    progress(1.0, desc="Done.")
    return paths['camera'], paths['bev'], paths['depth'], paths['uncertainty'], stats


# ------------------------------------------------------------------
# Custom CSS for dark, professional look
# ------------------------------------------------------------------

CSS = """
.gradio-container {
    max-width: 1400px;
    margin: auto;
}
.title-block {
    text-align: center;
    padding: 16px 0 4px 0;
}
.title-block h1 {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #818cf8, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 0.92rem;
    margin-bottom: 16px;
}
.stat-box {
    background: #1e293b;
    border-radius: 8px;
    padding: 12px;
    font-size: 0.88rem;
}
"""

# ------------------------------------------------------------------
# Gradio interface
# ------------------------------------------------------------------

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue=gr.themes.colors.violet,
        neutral_hue=gr.themes.colors.slate,
    ),
    css=CSS,
    title="NeuralDrive"
) as demo:

    # Header
    gr.HTML("""
    <div class='title-block'>
        <h1>NeuralDrive</h1>
    </div>
    <p class='subtitle'>
        Autonomous driving perception &mdash;
        segmentation &bull; detection &bull; depth &bull; BEV mapping &bull; trajectory prediction &bull; uncertainty
    </p>
    """)

    with gr.Row():

        # ---- Left column: controls ----
        with gr.Column(scale=1, min_width=260):

            video_in = gr.Video(
                label="Upload dashcam video",
                height=180,
            )

            gr.Examples(
                examples=EXAMPLE_CLIPS,
                inputs=video_in,
                label="Or try a sample clip",
                examples_per_page=3,
            )

            gr.Markdown("### Display options")

            show_seg = gr.Checkbox(label="Segmentation overlay", value=True)
            show_det = gr.Checkbox(label="Detection boxes + track IDs", value=True)
            show_unc = gr.Checkbox(label="Uncertainty heatmap", value=False)

            conf_slider = gr.Slider(
                minimum=0.10, maximum=0.90, value=0.35, step=0.05,
                label="Detection confidence threshold",
                info="Lower = more boxes, including uncertain ones"
            )

            run_btn = gr.Button("Analyze video", variant="primary", size="lg")

            stats_md = gr.Markdown(
                value="Run analysis to see statistics here.",
                elem_classes=["stat-box"],
            )

        # ---- Right column: outputs ----
        with gr.Column(scale=2):
            with gr.Tabs():

                with gr.Tab("Camera"):
                    cam_out = gr.Video(
                        label="Camera view — segmentation + detection + risk score",
                        autoplay=True, height=320,
                    )
                    gr.Markdown(
                        "Segmentation overlay shows scene classes (road, sky, vehicles, people). "
                        "Coloured boxes are tracked detections. Top-left shows live risk score.",
                        elem_classes=["subtitle"]
                    )

                with gr.Tab("Bird's Eye View"):
                    bev_out = gr.Video(
                        label="Top-down view — trajectory prediction",
                        autoplay=True, height=320,
                    )
                    gr.Markdown(
                        "Top-down occupancy map. Ego vehicle (white) at bottom centre. "
                        "Coloured arcs = 5 trajectory hypotheses per tracked object. "
                        "Rings = 10 m, 25 m, 50 m.",
                        elem_classes=["subtitle"]
                    )

                with gr.Tab("Depth"):
                    dep_out = gr.Video(
                        label="Monocular depth estimation (MiDaS)",
                        autoplay=True, height=320,
                    )
                    gr.Markdown(
                        "Warm colours (red/yellow) = close. Cool colours (blue) = far. "
                        "Estimated by MiDaS-small, a pretrained zero-shot depth model.",
                        elem_classes=["subtitle"]
                    )

                with gr.Tab("Uncertainty"):
                    unc_out = gr.Video(
                        label="Epistemic uncertainty — MC Dropout (T=20)",
                        autoplay=True, height=320,
                    )
                    gr.Markdown(
                        "Bright red = model is uncertain. Usually highest at class boundaries, "
                        "moving objects, and unusual scene elements. "
                        "Computed via 20 stochastic forward passes.",
                        elem_classes=["subtitle"]
                    )

    run_btn.click(
        fn=process,
        inputs=[video_in, show_seg, show_det, show_unc, conf_slider],
        outputs=[cam_out, bev_out, dep_out, unc_out, stats_md],
    )


# ------------------------------------------------------------------
# Local run
# ------------------------------------------------------------------

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,       # set True to get a public gradio.live URL
    )