
const API_URL = "/predict";

const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("originalPreview");
const predictButton = document.getElementById("predictButton");
const statusText = document.getElementById("status");

let selectedImage = null;

const classColors = {
    defect_a: [255, 0, 0],
    defect_b: [0, 180, 255],
    defect_c: [255, 210, 0],
    defect_d: [0, 220, 100]
};


// Select image
imageInput.addEventListener("change", () => {

    selectedImage = imageInput.files[0];

    if (!selectedImage) return;

    preview.src = URL.createObjectURL(selectedImage);
    preview.style.display = "block";

    predictButton.disabled = false;

    statusText.textContent = "Image selected successfully.";

    document.getElementById("resultsSection").hidden = true;
});


// Upload image and predict
predictButton.addEventListener("click", async () => {

    if (!selectedImage) return;

    const formData = new FormData();

    formData.append("file", selectedImage);

    predictButton.disabled = true;
    statusText.textContent = "Running defect detection...";

    try {

        const response = await fetch(API_URL, {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed");
        }

        displayResults(data);

        statusText.textContent = "Prediction completed successfully.";

    } catch (error) {

        statusText.textContent = "Error: " + error.message;

    } finally {

        predictButton.disabled = false;
    }
});


// Display defect category results
function displayResults(data) {

    const summary = document.getElementById("summaryCards");

    summary.innerHTML = "";

    for (const [className, result] of Object.entries(data.results)) {

        const card = document.createElement("div");

        card.className = "result-card";

        if (result.detected) {
            card.classList.add("detected");
        }

        const title = document.createElement("h3");
        title.textContent = className;

        const status = document.createElement("p");
        status.textContent = result.detected
            ? "Defect detected"
            : "No defect detected";

        const pixels = document.createElement("p");
        pixels.textContent =
            `Detected pixels: ${result.pixel_count.toLocaleString()}`;

        card.append(title, status, pixels);

        summary.appendChild(card);
    }

    displayMasks(data.masks);

    drawCombinedOverlay(data.masks);

    document.getElementById("resultsSection").hidden = false;
}


// Display individual binary masks
function displayMasks(masks) {

    const container = document.getElementById("maskResults");

    container.innerHTML = "";

    for (const [className, base64] of Object.entries(masks)) {

        const card = document.createElement("div");
        card.className = "mask-card";

        const title = document.createElement("h3");
        title.textContent = className;

        const image = document.createElement("img");
        image.src = `data:image/png;base64,${base64}`;
        image.alt = `${className} segmentation mask`;

        card.append(title, image);

        container.appendChild(card);
    }
}


// Create combined colored overlay

async function drawCombinedOverlay(masks) {

    const canvas = document.getElementById("overlayCanvas");
    const ctx = canvas.getContext("2d");

    const width = 800;
    const height = 128;

    canvas.width = width;
    canvas.height = height;

    try {

        // Wait until the original image is fully loaded
        await preview.decode();

        // Draw original image
        ctx.clearRect(0, 0, width, height);
        ctx.drawImage(preview, 0, 0, width, height);

        // Process each defect mask separately
        for (const [className, base64] of Object.entries(masks)) {

            const color = classColors[className];

            if (!color) continue;

            const maskImage = new Image();

            maskImage.src = `data:image/png;base64,${base64}`;

            await new Promise((resolve, reject) => {
                maskImage.onload = resolve;
                maskImage.onerror = reject;
            });

            // Create a temporary canvas for this mask
            const tempCanvas = document.createElement("canvas");

            tempCanvas.width = width;
            tempCanvas.height = height;

            const tempCtx = tempCanvas.getContext("2d");

            tempCtx.drawImage(maskImage, 0, 0, width, height);

            const maskData = tempCtx.getImageData(
                0, 0, width, height
            );

            const overlay = tempCtx.createImageData(width, height);

            for (let i = 0; i < maskData.data.length; i += 4) {

                const isDefect = maskData.data[i] > 127;

                if (isDefect) {

                    overlay.data[i] = color[0];
                    overlay.data[i + 1] = color[1];
                    overlay.data[i + 2] = color[2];
                    overlay.data[i + 3] = 150;
                }
            }

            // Apply mask to temporary canvas
            tempCtx.putImageData(overlay, 0, 0);

            // Blend colored mask with original image
            ctx.drawImage(tempCanvas, 0, 0);
        }

    } catch (error) {

        console.error("Overlay generation failed:", error);
        statusText.textContent =
            "Prediction completed, but overlay generation failed.";
    }
}

