$ErrorActionPreference = 'Stop'

$destination = 'E:\ISIC2018_Task1'
$logPath = Join-Path $destination 'repair_large_inputs.log'
$proxy = 'http://127.0.0.1:12000'
$downloads = @(
    @{
        Url = 'https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Training_Input.zip'
        Name = 'ISIC2018_Task1-2_Training_Input.zip'
        Bytes = 11165358566L
    },
    @{
        Url = 'https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Test_Input.zip'
        Name = 'ISIC2018_Task1-2_Test_Input.zip'
        Bytes = 2370457338L
    }
)

foreach ($download in $downloads) {
    $output = Join-Path $destination $download.Name
    "$(Get-Date -Format o) START $($download.Name)" | Add-Content -LiteralPath $logPath
    while ($true) {
        $current = if (Test-Path -LiteralPath $output) {
            (Get-Item -LiteralPath $output).Length
        } else { 0L }
        if ($current -eq $download.Bytes) { break }
        if ($current -gt $download.Bytes) {
            throw "Oversized partial file: $output ($current > $($download.Bytes))"
        }

        $args = @(
            '-L', '--fail', '--proxy', $proxy,
            '--connect-timeout', '30', '--max-time', '0',
            '--retry', '5', '--retry-delay', '5', '--retry-all-errors',
            '--continue-at', '-', '--output', $output, $download.Url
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
            if ($size -eq $lastSize) { $unchangedChecks++ } else {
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
        $process.Refresh()
        if ($process.HasExited -and $process.ExitCode -ne 0) {
            "$(Get-Date -Format o) RETRY $($download.Name) exit=$($process.ExitCode)" | Add-Content -LiteralPath $logPath
            Start-Sleep -Seconds 5
        }
    }
    "$(Get-Date -Format o) DONE $($download.Name) bytes=$($download.Bytes)" | Add-Content -LiteralPath $logPath
}

"$(Get-Date -Format o) ALL_LARGE_INPUTS_COMPLETE" | Add-Content -LiteralPath $logPath
