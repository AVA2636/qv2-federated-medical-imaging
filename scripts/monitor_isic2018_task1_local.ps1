$ErrorActionPreference = 'SilentlyContinue'

$destination = 'E:\ISIC2018_Task1'
$logPath = Join-Path $destination 'download.log'
$expected = [ordered]@{
    'ISIC2018_Task1-2_Training_Input.zip' = 11165358566L
    'ISIC2018_Task1_Training_GroundTruth.zip' = 27402895L
    'ISIC2018_Task1-2_Validation_Input.zip' = 239231159L
    'ISIC2018_Task1_Validation_GroundTruth.zip' = 759706L
    'ISIC2018_Task1-2_Test_Input.zip' = 2370457338L
    'ISIC2018_Task1_Test_GroundTruth.zip' = 9680101L
}

$lastBytes = -1L
$unchangedChecks = 0
while ($true) {
    $totalBytes = 0L
    $completeFiles = 0
    $activeNames = @()
    $speedBytes = 0L
    $aria2 = Get-Process aria2c -ErrorAction SilentlyContinue
    $rpcItems = @()
    if ($aria2) {
        $rpcRequests = @(
            '{"jsonrpc":"2.0","id":"active","method":"aria2.tellActive","params":[]}',
            '{"jsonrpc":"2.0","id":"waiting","method":"aria2.tellWaiting","params":[0,100]}',
            '{"jsonrpc":"2.0","id":"stopped","method":"aria2.tellStopped","params":[0,100]}'
        )
        foreach ($body in $rpcRequests) {
            $response = Invoke-RestMethod -Uri 'http://127.0.0.1:6800/jsonrpc' `
                -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 10
            $rpcItems += @($response.result)
        }
    }
    if ($rpcItems.Count -gt 0) {
        foreach ($entry in $expected.GetEnumerator()) {
            $item = $rpcItems | Where-Object {
                (Split-Path -Leaf $_.files[0].path) -eq $entry.Key
            } | Select-Object -First 1
            if ($item) {
                $totalBytes += [int64]$item.completedLength
                $speedBytes += [int64]$item.downloadSpeed
                if ($item.status -eq 'complete') {
                    $completeFiles++
                } elseif ($item.status -eq 'active') {
                    $activeNames += $entry.Key
                }
            }
        }
    } else {
        foreach ($entry in $expected.GetEnumerator()) {
            $path = Join-Path $destination $entry.Key
            $size = if (Test-Path -LiteralPath $path) {
                [math]::Min((Get-Item -LiteralPath $path).Length, $entry.Value)
            } else { 0L }
            $totalBytes += $size
            if ($size -eq $entry.Value) {
                $completeFiles++
            } elseif ($activeNames.Count -eq 0) {
                $activeNames += $entry.Key
            }
        }
    }
    $expectedTotal = ($expected.Values | Measure-Object -Sum).Sum
    $percent = 100.0 * $totalBytes / $expectedTotal
    $downloader = Get-CimInstance Win32_Process | Where-Object {
        $_.CommandLine -like '*download_isic2018_task1_local.ps1*' -and
        $_.ProcessId -ne $PID
    } | Select-Object -First 1
    $curl = Get-Process curl -ErrorAction SilentlyContinue
    if ($totalBytes -eq $lastBytes) { $unchangedChecks++ } else { $unchangedChecks = 0 }
    $lastBytes = $totalBytes
    Write-Output ("{0:o} bytes={1} percent={2:N2} complete_files={3}/6 active={4} speed_mbps={5:N2} downloader={6} curl={7} aria2={8} unchanged_checks={9}" -f `
        (Get-Date), $totalBytes, $percent, $completeFiles, ($activeNames -join ','), `
        ($speedBytes / 1MB), [bool]$downloader, [bool]$curl, [bool]$aria2, $unchangedChecks)

    if ($completeFiles -eq $expected.Count) {
        Write-Output 'MONITOR_COMPLETE'
        exit 0
    }
    if (-not $downloader -and -not $curl -and -not $aria2) {
        Write-Output 'MONITOR_ATTENTION downloader_missing'
        exit 2
    }
    Start-Sleep -Seconds 30
}
