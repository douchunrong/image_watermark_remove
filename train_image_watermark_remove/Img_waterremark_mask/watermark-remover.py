import torch
import segmentation_models_pytorch as smp
from huggingface_hub import hf_hub_download

# Download weights
weights_path = hf_hub_download(
    repo_id="christophernavas/watermark-remover",
    filename="segmenter.pth"
)

# Load model
model = smp.UnetPlusPlus(
    encoder_name="efficientnet-b4",
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None,
)
model.load_state_dict(torch.load(weights_path, map_location="cpu"))
model.eval()
