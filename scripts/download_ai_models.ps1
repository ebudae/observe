param(
    [string]$ModelsDir = ""
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($ModelsDir)) {
    $ModelsDir = Join-Path $env:APPDATA "Observe\models"
}
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

$Models = @(
    @{
        Name = "upernet_convnext_tiny_ade20k.onnx"
        Url  = "https://huggingface.co/JElvis/upernet-convnext-tiny-ade-onnx/resolve/main/model.onnx"
        Desc = "UPerNet-ConvNeXt-Tiny ADE20K (150 classes, MIT License)"
    },
    @{
        Name = "mobile_sam_image_encoder.onnx"
        Url  = "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx"
        Desc = "MobileSAM Image Encoder (Apache-2.0 / MIT License)"
    },
    @{
        Name = "sam_mask_decoder_single.onnx"
        Url  = "https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_single.onnx"
        Desc = "MobileSAM Mask Decoder (Apache-2.0 / MIT License)"
    },
    @{
        Name = "depth_anything_v2_vits.onnx"
        Url  = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
        Desc = "Depth Anything V2 Small (Monocular Depth, Apache-2.0 License)"
    }
)

foreach ($m in $Models) {
    $dest = Join-Path $ModelsDir $m.Name
    if ((Test-Path $dest) -and ((Get-Item $dest).Length -gt 1000000)) {
        Write-Host "[Observe AI] Ready: $($m.Name) ($([math]::Round((Get-Item $dest).Length / 1MB, 1)) MB)"
        continue
    }
    Write-Host "[Observe AI] Downloading $($m.Desc)..."
    $tmp = "$dest.part"
    & curl.exe -L --fail --silent --show-error -o $tmp $m.Url
    if ($LASTEXITCODE -ne 0) {
        Remove-Item -Force $tmp -ErrorAction SilentlyContinue
        throw "Failed to download $($m.Url)"
    }
    Move-Item -Force $tmp $dest
    Write-Host "[Observe AI] Saved: $dest ($([math]::Round((Get-Item $dest).Length / 1MB, 1)) MB)"
}
Write-Host "[Observe AI] All models ready in $ModelsDir"
