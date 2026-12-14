# %% Cell 1: Import libraries
import os
import cv2
import numpy as np
import gradio as gr

# %% Cell 2: Helper functions
PADDING = {
    "Reflect": cv2.BORDER_REFLECT,
    "Reflect 101": cv2.BORDER_REFLECT_101,
    "Replicate": cv2.BORDER_REPLICATE,
    "Zero": cv2.BORDER_CONSTANT,
    "Wrap": cv2.BORDER_WRAP,
}

def to_gray(img):
    # convert to grayscale only if image is colour
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

def is_binary(img):
    # binary image has one channel with only 0 and 255
    return img.ndim == 2 and np.all((img == 0) | (img == 255))

def with_padding(img, k, pad_type, func):
    # add border, apply filter, then remove border
    p = k // 2
    padded = cv2.copyMakeBorder(img, p, p, p, p, PADDING[pad_type], value=0)
    out = func(padded)
    return out[p:p + img.shape[0], p:p + img.shape[1]]

# %% Cell 3: Image processing operations
# ---------- Task 1: basic filters ----------
def box_filter(img, k, pad):
    return with_padding(img, k, pad, lambda x: cv2.blur(x, (k, k)))

def gaussian_filter(img, k, pad):
    return with_padding(img, k, pad, lambda x: cv2.GaussianBlur(x, (k, k), 0))

def median_filter(img, k, pad):
    return with_padding(img, k, pad, lambda x: cv2.medianBlur(x, k))

def laplacian_sharpen(img, pad):
    # sharpened = original - laplacian (kernel centre is negative)
    lap = with_padding(img, 3, pad, lambda x: cv2.Laplacian(x, cv2.CV_64F, ksize=1))
    return np.clip(img.astype(np.float64) - lap, 0, 255).astype(np.uint8)

def canny_edges(img, low, high, pad):
    return with_padding(to_gray(img), 3, pad, lambda x: cv2.Canny(x, low, high))

def binary_threshold(img, t):
    _, out = cv2.threshold(to_gray(img), t, 255, cv2.THRESH_BINARY)
    return out

# ---------- Task 2: morphology ----------
def morphology(img, name, k, pad):
    kernel = np.ones((k, k), np.uint8)
    # opening and closing are two steps, so padding is made twice as wide
    ops = {
        "Erosion": lambda x: cv2.erode(x, kernel),
        "Dilation": lambda x: cv2.dilate(x, kernel),
        "Opening": lambda x: cv2.morphologyEx(x, cv2.MORPH_OPEN, kernel),
        "Closing": lambda x: cv2.morphologyEx(x, cv2.MORPH_CLOSE, kernel),
    }
    return with_padding(img, 2 * k - 1, pad, ops[name])

def convex_hull(img):
    # find each white object and fill its convex hull
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(img)
    hulls = [cv2.convexHull(c) for c in contours]
    cv2.drawContours(out, hulls, -1, 255, thickness=cv2.FILLED)
    return out

# ---------- Task 4: additional features ----------
def gamma_correction(img, g):
    return (255 * (img / 255.0) ** g).astype(np.uint8)

def log_transform(img):
    c = 255 / np.log(256)
    return (c * np.log1p(img.astype(np.float64))).astype(np.uint8)

def hist_equalize(img):
    if img.ndim == 2:
        return cv2.equalizeHist(img)
    # equalize only brightness so colours do not change
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    ycc[:, :, 0] = cv2.equalizeHist(ycc[:, :, 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)

def sobel_edges(img):
    g = to_gray(img)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1)
    return np.clip(np.hypot(gx, gy), 0, 255).astype(np.uint8)

def salt_pepper(img, amount=0.05):
    out = img.copy()
    r = np.random.random(img.shape[:2])
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out

def draw_histogram(img):
    # histogram of gray levels drawn on a white image
    hist = cv2.calcHist([to_gray(img)], [0], None, [256], [0, 256]).ravel()
    hist = (hist / hist.max() * 190).astype(int)
    canvas = np.full((200, 512), 255, np.uint8)
    for i, h in enumerate(hist):
        if h > 0:
            cv2.rectangle(canvas, (2 * i, 200 - int(h)), (2 * i + 1, 199), 0, -1)
    return canvas

OPERATIONS = [
    "Box Filter", "Gaussian Filter", "Median Filter", "Laplacian Sharpening",
    "Canny Edge Detection", "Binary Threshold", "Otsu Threshold",
    "Erosion", "Dilation", "Opening", "Closing", "Convex Hull",
    "Grayscale", "Negative", "Log Transform", "Gamma Correction",
    "Histogram Equalization", "Sobel Edges", "Salt and Pepper Noise",
    "Rotate 90", "Flip Horizontal",
]

def process(img, op, k, pad, t, low, high, gamma):
    k, t = int(k), int(t)
    if op == "Box Filter": return box_filter(img, k, pad)
    if op == "Gaussian Filter": return gaussian_filter(img, k, pad)
    if op == "Median Filter": return median_filter(img, k, pad)
    if op == "Laplacian Sharpening": return laplacian_sharpen(img, pad)
    if op == "Canny Edge Detection": return canny_edges(img, low, high, pad)
    if op == "Binary Threshold": return binary_threshold(img, t)
    if op == "Otsu Threshold":
        return cv2.threshold(to_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if op in ["Erosion", "Dilation", "Opening", "Closing", "Convex Hull"]:
        if not is_binary(img):
            raise gr.Error("First convert the image to binary.")
        return convex_hull(img) if op == "Convex Hull" else morphology(img, op, k, pad)
    if op == "Grayscale": return to_gray(img)
    if op == "Negative": return 255 - img
    if op == "Log Transform": return log_transform(img)
    if op == "Gamma Correction": return gamma_correction(img, gamma)
    if op == "Histogram Equalization": return hist_equalize(img)
    if op == "Sobel Edges": return sobel_edges(img)
    if op == "Salt and Pepper Noise": return salt_pepper(img)
    if op == "Rotate 90": return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return cv2.flip(img, 1)

def local_filter(img, mask, name, k, pad):
    # Task 3: keep filtered pixels only inside the mask
    funcs = {"Box": box_filter, "Gaussian": gaussian_filter, "Median": median_filter}
    out = img.copy()
    out[mask] = funcs[name](img, int(k), pad)[mask]
    return out

# %% Cell 4: GUI event functions
# history is a list of (image, operation name), last item is the current output
def show(history):
    img = history[-1][0]
    steps = " -> ".join(name for _, name in history)
    return history, img, steps, draw_histogram(img)

def load_image(img):
    if img is None:
        return [], None, "", None
    return show([(img, "Original")])

def apply_op(history, mode, op, k, pad, t, low, high, gamma):
    if not history:
        raise gr.Error("Please load an image first.")
    if mode == "Original image":
        history = history[:1]
    out = process(history[-1][0], op, k, pad, t, low, high, gamma)
    return show(history + [(out, op)])

def undo(history):
    if not history:
        raise gr.Error("Nothing to undo.")
    return show(history[:-1] if len(history) > 1 else history)

def reset(history):
    if not history:
        raise gr.Error("Please load an image first.")
    return show(history[:1])

def click_filter(history, name, k, pad, radius, evt: gr.SelectData):
    # mouse click: filter a circle around the clicked point
    if not history:
        raise gr.Error("Please load an image first.")
    img = history[-1][0]
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(mask, (int(evt.index[0]), int(evt.index[1])), int(radius), 1, -1)
    out = local_filter(img, mask.astype(bool), name, k, pad)
    return show(history + [(out, "Local " + name)])

def send_to_canvas(history):
    if not history:
        raise gr.Error("Please load an image first.")
    return history[-1][0]

def drag_filter(history, editor, name, k, pad):
    # mouse drag: filter only the painted area
    if not history or editor is None or not editor["layers"]:
        raise gr.Error("Send the image to the canvas and paint on it first.")
    img = history[-1][0]
    mask = np.zeros(img.shape[:2], bool)
    for layer in editor["layers"]:
        alpha = cv2.resize(layer[:, :, 3], (img.shape[1], img.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        mask |= alpha > 0
    if not mask.any():
        raise gr.Error("Paint on the image first.")
    out = local_filter(img, mask, name, k, pad)
    return show(history + [(out, "Painted " + name)])

# %% Cell 5: Build and launch the GUI
with gr.Blocks(title="DIP Design Project") as app:
    gr.Markdown("# Digital Image Processing Toolbox (EEN-452)")
    history = gr.State([])

    with gr.Row():
        input_img = gr.Image(label="Input Image (upload here)", type="numpy",
                             image_mode="RGB")
        output_img = gr.Image(label="Output Image (click for local filter)",
                              type="numpy", format="png", interactive=False)

    steps = gr.Textbox(label="Applied operations", interactive=False)

    with gr.Tab("Operations"):
        with gr.Row():
            op = gr.Dropdown(OPERATIONS, value="Box Filter", label="Operation")
            mode = gr.Radio(["Current output", "Original image"],
                            value="Current output", label="Apply on")
        with gr.Row():
            ksize = gr.Slider(3, 31, value=5, step=2, label="Filter / kernel size")
            pad = gr.Dropdown(list(PADDING), value="Reflect", label="Padding")
            thresh = gr.Slider(0, 255, value=127, step=1, label="Binary threshold")
        with gr.Row():
            low = gr.Slider(0, 255, value=100, step=1, label="Canny low")
            high = gr.Slider(0, 255, value=200, step=1, label="Canny high")
            gamma = gr.Slider(0.1, 3.0, value=1.0, step=0.1, label="Gamma")
        with gr.Row():
            apply_btn = gr.Button("Apply", variant="primary")
            undo_btn = gr.Button("Undo")
            reset_btn = gr.Button("Reset")

    with gr.Tab("Mouse Local Filter"):
        gr.Markdown("**Click:** click on the output image. "
                    "**Drag:** send image to canvas, paint with brush, then apply.")
        with gr.Row():
            local_name = gr.Radio(["Box", "Gaussian", "Median"],
                                  value="Gaussian", label="Smoothing filter")
            local_k = gr.Slider(3, 31, value=15, step=2, label="Filter size")
            radius = gr.Slider(10, 200, value=50, step=5, label="Click radius (pixels)")
        send_btn = gr.Button("Send current output to canvas")
        editor = gr.ImageEditor(label="Paint canvas", type="numpy",
                                brush=gr.Brush(colors=["#FF0000"], default_size=30))
        drag_btn = gr.Button("Apply to painted area", variant="primary")

    with gr.Tab("Histogram"):
        hist_img = gr.Image(label="Histogram of output", interactive=False)

    outputs = [history, output_img, steps, hist_img]
    input_img.upload(load_image, input_img, outputs)
    input_img.clear(lambda: ([], None, "", None), None, outputs)
    apply_btn.click(apply_op, [history, mode, op, ksize, pad, thresh, low, high, gamma], outputs)
    undo_btn.click(undo, history, outputs)
    reset_btn.click(reset, history, outputs)
    output_img.select(click_filter, [history, local_name, local_k, pad, radius], outputs)
    send_btn.click(send_to_canvas, history, editor)
    drag_btn.click(drag_filter, [history, editor, local_name, local_k, pad], outputs)

app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
