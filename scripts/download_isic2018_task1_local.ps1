$ErrorActionPreference = 'Stop'

$destination = 'E:\ISIC2018_Task1'
$logPath = Join-Path $destination 'download.log'
New-Item -ItemType Directory -Force -Path $destination | Out-Null

$urls = @(
    'https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Training_Input.zip',
    'https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Training_GroundTruth.zip',
    'https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Validation_Input.zip',
    'https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Validation_GroundTruth.zip',
    'https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Test_Input.zip',
    'https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Test_GroundTruth.zip'
)

foreach ($url in $urls) {
    $name = Split-Path -Leaf $url
    $output = Join-Path $destination $name
    "$(Get-Date -Format o) START $name" | Add-Content -Path $logPath
    do {
        $curlArgs = @(
            '-L', '--fail', '--connect-timeout', '30', '--continue-at', '-',
            '--output', $output, $url
        )
        $curlProcess = Start-Process -FilePath 'curl.exe' `
            -ArgumentList $curlArgs -WindowStyle Hidden -PassThru
        $lastSize = if (Test-Path -LiteralPath $output) {
            (Get-Item -LiteralPath $output).Length
        } else { 0L }
        $unchangedChecks = 0
        while (-not $curlProcess.HasExited) {
            Start-Sleep -Seconds 30
            $curlProcess.Refresh()
            $size = if (Test-Path -LiteralPath $output) {
                (Get-Item -LiteralPath $output).Length
            } else { 0L }
            if ($size -eq $lastSize) {
                $unchangedChecks++
            } else {
                $unchangedChecks = 0
                $lastSize = $size
            }
            if ($unchangedChecks -ge 4 -and -not $curlProcess.HasExited) {
                "$(Get-Date -Format o) STALLED $name bytes=$size; reconnecting" | Add-Content -Path $logPath
                Stop-Process -Id $curlProcess.Id -Force
                $curlProcess.WaitForExit()
                break
            }
        }
        $curlProcess.Refresh()
        $exitCode = if ($curlProcess.HasExited) { $curlProcess.ExitCode } else { -1 }
        if ($exitCode -ne 0) {
            "$(Get-Date -Format o) RECONNECT $name exit=$exitCode" | Add-Content -Path $logPath
            Start-Sleep -Seconds 5
        }
    } while ($exitCode -ne 0)
    $bytes = (Get-Item -LiteralPath $output).Length
    "$(Get-Date -Format o) DONE $name bytes=$bytes" | Add-Content -Path $logPath
}

"$(Get-Date -Format o) ALL_DOWNLOADS_COMPLETE" | Add-Content -Path $logPath
