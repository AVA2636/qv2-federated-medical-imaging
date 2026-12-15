$ErrorActionPreference = 'Stop'

$source = 'C:\Users\寻塔17\Desktop\小样本\downloads\ISIC2018_clean'
$destination = 'E:\ISIC2018_Task1'
$logPath = 'C:\Users\寻塔17\Desktop\小样本\downloads\ISIC2018_usb_copy_verified.log'

$files = @(
    'ISIC2018_Task1_Validation_GroundTruth.zip',
    'ISIC2018_Task1_Test_GroundTruth.zip',
    'ISIC2018_Task1_Training_GroundTruth.zip',
    'ISIC2018_Task1-2_Validation_Input.zip',
    'ISIC2018_Task1-2_Test_Input.zip',
    'ISIC2018_Task1-2_Training_Input.zip'
)

New-Item -ItemType Directory -Force -Path $destination | Out-Null
"$(Get-Date -Format o) COPY_START" | Set-Content -LiteralPath $logPath

foreach ($name in $files) {
    if (-not (Test-Path -LiteralPath 'E:\')) {
        throw 'USB drive E: disappeared'
    }
    $src = Join-Path $source $name
    $dst = Join-Path $destination $name
    $srcInfo = Get-Item -LiteralPath $src
    "$(Get-Date -Format o) FILE_START $name bytes=$($srcInfo.Length)" | Add-Content -LiteralPath $logPath

    Copy-Item -LiteralPath $src -Destination $dst -Force

    $dstInfo = Get-Item -LiteralPath $dst
    if ($dstInfo.Length -ne $srcInfo.Length) {
        throw "Size mismatch for ${name}: $($dstInfo.Length) != $($srcInfo.Length)"
    }
    "$(Get-Date -Format o) HASH_START $name" | Add-Content -LiteralPath $logPath
    $srcHash = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash
    $dstHash = (Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash
    if ($srcHash -ne $dstHash) {
        throw "SHA256 mismatch for $name"
    }
    "$(Get-Date -Format o) FILE_OK $name sha256=$srcHash" | Add-Content -LiteralPath $logPath
}

"$(Get-Date -Format o) ALL_FILES_COPIED_AND_HASHED" | Add-Content -LiteralPath $logPath
