# download_model.py
import gdown
import os

print("Downloading pre-trained deepfake detection model...")

# Download pre-trained MesoNet model (lightweight, accurate)
url = "https://drive.google.com/uc?id=1FU8hduXxtu0lh5pTjVzV2rVXMxGwBnvL"
output = "mesonet_model.h5"

if not os.path.exists(output):
    gdown.download(url, output, quiet=False)
    print("✅ Model downloaded!")
else:
    print("✅ Model already exists!")
