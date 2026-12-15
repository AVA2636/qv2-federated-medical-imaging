$ErrorActionPreference = 'Stop'

$destination = 'C:\Users\寻塔17\Desktop\小样本\downloads\ISIC2018_clean'
$logPath = Join-Path $destination 'download_local_clean.log'
$proxy = 'http://127.0.0.1:10808'
New-Item -ItemType Directory -Force -Path $destination | Out-Null

$downloads = @(
    @{ Name='ISIC2018_Task1-2_Training_Input.zip'; Bytes=11165358566L },
    @{ Name='ISIC2018_Task1_Training_GroundTruth.zip'; Bytes=27402895L },
    @{ Name='ISIC2018_Task1-2_Validation_Input.zip'; Bytes=239231159L },
    @{ Name='ISIC2018_Task1_Validation_GroundTruth.zip'; Bytes=759706L },
    @{ Name='ISIC2018_Task1-2_Test_Input.zip'; Bytes=2370457338L },
    @{ Name='ISIC2018_Task1_Test_GroundTruth.zip'; Bytes=9680101L }
)

foreach ($download in $downloads) {
    $url = "http://isic-archive.s3.amazonaws.com/challenges/2018/$($download.Name)"
    $output = Join-Path $destination $download.Name
    "$(Get-Date -Format o) START $($download.Name)" | Add-Content -LiteralPath $logPath

    while ($true) {
        $current = if (Test-Path -LiteralPath $output) {
            (Get-Item -LiteralPath $output).Length
        } else { 0L }

        if ($current -eq $download.Bytes) { break }
        if ($current -gt $download.Bytes) {
            throw "Oversized file: $output ($current > $($download.Bytes))"
        }

        $args = @(
            '-L', '--fail', '--silent', '--show-error',
            '--proxy', $proxy,
            '--connect-timeout', '30', '--max-time', '0',
            '--continue-at', '-', '--output', $output, $url
        )
        $process = Start-Process -FilePath 'curl.exe' -ArgumentList $args `
            -WindowStyle Hidden -PassThru
        $lastSize = $current
        $unchangedChecks = 0

        while (-not $process.HasExited) {
            Start-Sleep -Seconds 30
            $process.Refresh()
            $size = if (Test-Path -LiteralPath $output) {
                (Get-Item -LiteralPath $output).Length
            } else { 0L }

            if ($size -lt $lastSize) {
                Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
                throw "File length decreased: $output ($size < $lastSize)"
            }
            if ($size -eq $lastSize) {
                $unchangedChecks++
            } else {
                $unchangedChecks = 0
                $lastSize = $size
            }
            if ($unchangedChecks -ge 4 -and -not $process.HasExited) {
                "$(Get-Date -Format o) STALLED $($download.Name) bytes=$size" | Add-Content -LiteralPath $logPath
                Stop-Process -Id $process.Id -Force
                $process.WaitForExit()
                break
            }
        }

        $after = if (Test-Path -LiteralPath $output) {
            (Get-Item -LiteralPath $output).Length
        } else { 0L }
        if ($after -lt $current) {
            throw "File length decreased after curl exit: $output ($after < $current)"
        }
        if ($after -ne $download.Bytes) {
            "$(Get-Date -Format o) RECONNECT $($download.Name) bytes=$after" | Add-Content -LiteralPath $logPath
            Start-Sleep -Seconds 5
        }
    }

    "$(Get-Date -Format o) DONE $($download.Name) bytes=$($download.Bytes)" | Add-Content -LiteralPath $logPath
}

"$(Get-Date -Format o) ALL_DOWNLOADS_COMPLETE" | Add-Content -LiteralPath $logPath
