param(
    [string]$Version = "1.22.1",
    [string]$TargetDir = "$PSScriptRoot\..\third_party\onnxruntime"
)

$ErrorActionPreference = "Stop"
$TargetDir = [System.IO.Path]::GetFullPath($TargetDir)
$MarkerFile = Join-Path $TargetDir "include\onnxruntime_cxx_api.h"
$DmlHeader = Join-Path $TargetDir "include\dml_provider_factory.h"
$LibFile = Join-Path $TargetDir "lib\onnxruntime.lib"
$DllFile = Join-Path $TargetDir "bin\onnxruntime.dll"
$DmlDllFile = Join-Path $TargetDir "bin\DirectML.dll"

if ((Test-Path $MarkerFile) -and (Test-Path $DmlHeader) -and (Test-Path $LibFile) -and (Test-Path $DllFile) -and (Test-Path $DmlDllFile)) {
    Write-Host "[Observe] ONNX Runtime DirectML already present in $TargetDir"
    exit 0
}

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
$TmpZip = Join-Path $env:TEMP "Microsoft.ML.OnnxRuntime.DirectML.$Version.nupkg.zip"
$TmpExtract = Join-Path $env:TEMP "ort_dml_$Version"
$Url = "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/$Version"

Write-Host "[Observe] Downloading Microsoft.ML.OnnxRuntime.DirectML v$Version (MIT license)..."
& curl.exe -L --fail --silent --show-error -o $TmpZip $Url
if ($LASTEXITCODE -ne 0) { throw "Failed to download $Url" }

if (Test-Path $TmpExtract) { Remove-Item -Recurse -Force $TmpExtract }
Expand-Archive -Path $TmpZip -DestinationPath $TmpExtract -Force

New-Item -ItemType Directory -Force -Path (Join-Path $TargetDir "include") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $TargetDir "lib") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $TargetDir "bin") | Out-Null

Copy-Item -Path (Join-Path $TmpExtract "build\native\include\*") -Destination (Join-Path $TargetDir "include") -Recurse -Force
Copy-Item -Path (Join-Path $TmpExtract "runtimes\win-x64\native\*.lib") -Destination (Join-Path $TargetDir "lib") -Force
Copy-Item -Path (Join-Path $TmpExtract "runtimes\win-x64\native\*.dll") -Destination (Join-Path $TargetDir "bin") -Force

# Also fetch matching Microsoft.AI.DirectML runtime DLL so DirectML GPU works on all Windows 10/11 builds
$DmlVersion = "1.15.4"
$DmlZip = Join-Path $env:TEMP "Microsoft.AI.DirectML.$DmlVersion.nupkg.zip"
$DmlExtract = Join-Path $env:TEMP "ms_dml_$DmlVersion"
$DmlUrl = "https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/$DmlVersion"
Write-Host "[Observe] Downloading Microsoft.AI.DirectML v$DmlVersion..."
& curl.exe -L --fail --silent --show-error -o $DmlZip $DmlUrl
if ($LASTEXITCODE -ne 0) { throw "Failed to download $DmlUrl" }
if (Test-Path $DmlExtract) { Remove-Item -Recurse -Force $DmlExtract }
Expand-Archive -Path $DmlZip -DestinationPath $DmlExtract -Force
Copy-Item -Path (Join-Path $DmlExtract "bin\x64-win\DirectML.dll") -Destination (Join-Path $TargetDir "bin") -Force
if (Test-Path (Join-Path $DmlExtract "include\DirectML.h")) {
    Copy-Item -Path (Join-Path $DmlExtract "include\DirectML.h") -Destination (Join-Path $TargetDir "include") -Force
}

Remove-Item -Force $TmpZip, $DmlZip -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force $TmpExtract, $DmlExtract -ErrorAction SilentlyContinue

Write-Host "[Observe] ONNX Runtime DirectML v$Version installed cleanly into $TargetDir"
