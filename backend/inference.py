
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from pathlib import Path

from backend.model_architectures import create_models


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

HEIGHT = 128
WIDTH = 800

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATHS = {
    "b2": BASE_DIR / "Models" / "best_segformer_b2.zip",
    "b4": BASE_DIR / "Models" / "best_segformer_b4.zip",
    "unet": BASE_DIR / "Models" / "best_unet_scratch.zip"
}

CLASS_NAMES = [
    "defect_a",
    "defect_b",
    "defect_c",
    "defect_d"
]

THRESHOLDS = [0.25, 0.15, 0.45, 0.50]

ENSEMBLE_WEIGHTS = {
    "b2": 0.24,
    "b4": 0.56,
    "unet": 0.20
}


# Load models
def load_models():

    b2, b4, unet = create_models()

    b2.load_state_dict(
        torch.load(
            MODEL_PATHS["b2"],
            map_location=DEVICE,
            weights_only=True
        )
    )

    b4.load_state_dict(
        torch.load(
            MODEL_PATHS["b4"],
            map_location=DEVICE,
            weights_only=True
        )
    )

    unet.load_state_dict(
        torch.load(
            MODEL_PATHS["unet"],
            map_location=DEVICE,
            weights_only=True
        )
    )

    models = {
        "b2": b2.to(DEVICE).eval(),
        "b4": b4.to(DEVICE).eval(),
        "unet": unet.to(DEVICE).eval()
    }

    return models


# Image preprocessing
def preprocess_image(image_path):

    image = Image.open(image_path).convert("L")

    image = image.resize(
        (WIDTH, HEIGHT),
        Image.Resampling.BILINEAR
    )

    # Convert grayscale image into 3 channels
    image = np.array(image).astype(np.float32) / 255.0
    image = np.repeat(image[:, :, None], 3, axis=2)

    # ImageNet normalization
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    tensor = torch.from_numpy(
        image.transpose(2, 0, 1)
    ).float()

    tensor = normalize(tensor)

    return tensor.unsqueeze(0).to(DEVICE)


# Get model probabilities
def predict_model(model, images, is_segformer=False):

    if is_segformer:
        logits = model(
            pixel_values=images
        ).logits
    else:
        logits = model(images)

    logits = F.interpolate(
        logits,
        size=(HEIGHT, WIDTH),
        mode="bilinear",
        align_corners=False
    )

    return torch.sigmoid(logits)


# Ensemble with horizontal flip TTA
@torch.no_grad()
def predict(image_path, models):

    # models = load_models()
    images = preprocess_image(image_path)

    predictions = {}

    for name, model in models.items():

        is_segformer = name in ["b2", "b4"]

        original_prediction = predict_model(
            model, images, is_segformer
        )

        flipped_images = torch.flip(images, dims=[3])

        flipped_prediction = predict_model(
            model, flipped_images, is_segformer
        )

        # Restore the original horizontal orientation
        flipped_prediction = torch.flip(
            flipped_prediction, dims=[3]
        )

        predictions[name] = (
            original_prediction + flipped_prediction
        ) / 2

    # Weighted ensemble
    ensemble_probability = (
        predictions["b2"] * ENSEMBLE_WEIGHTS["b2"]
        + predictions["b4"] * ENSEMBLE_WEIGHTS["b4"]
        + predictions["unet"] * ENSEMBLE_WEIGHTS["unet"]
    )

    
    results = {}
    masks = {}

    print("\nMAXIMUM PROBABILITY PER CLASS")

    for i, class_name in enumerate(CLASS_NAMES):

        probabilities = ensemble_probability[0, i]

        print(
            class_name,
            "| Max:", probabilities.max().item(),
            "| Mean:", probabilities.mean().item(),
            "| Threshold:", THRESHOLDS[i]
        )

        # Generate binary mask
        mask = probabilities >= THRESHOLDS[i]

        # Count detected pixels
        pixel_count = int(mask.sum().item())

        # Store results
        results[class_name] = {
            "detected": pixel_count > 0,
            "pixel_count": pixel_count
        }

        # Store mask
        masks[class_name] = mask.cpu().numpy()

    return results, masks



if __name__ == "__main__":

    image_path = "test_image.jpg"

    results, masks = predict(image_path)

    print("\nDEFECT DETECTION RESULTS")

    for class_name, result in results.items():
        print(
            class_name,
            "| Detected:", result["detected"],
            "| Pixels:", result["pixel_count"]
        )

    np.savez("predicted_masks.npz", **masks)

    print("\nMasks saved to predicted_masks.npz")




    image = Image.open("test_image.jpg").convert("L")
    image = image.resize((800, 128))

    fig, axes = plt.subplots(2, 3, figsize=(18, 8))

    axes[0, 0].imshow(image, cmap="gray")
    axes[0, 0].set_title("Original Image")

    for i, class_name in enumerate(CLASS_NAMES):

        row = (i + 1) // 3
        col = (i + 1) % 3

        axes[row, col].imshow(masks[class_name], cmap="gray")
        axes[row, col].set_title(
            f"{class_name}: {int(masks[class_name].sum())} pixels"
        )

    combined_mask = np.zeros((128, 800), dtype=np.uint8)

    for mask in masks.values():
        combined_mask |= mask.astype(np.uint8)

    axes[1, 2].imshow(image, cmap="gray")
    axes[1, 2].imshow(
        combined_mask,
        cmap="autumn",
        alpha=0.5
    )
    axes[1, 2].set_title("Combined Defect Overlay")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.show()
