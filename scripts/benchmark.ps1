param(
    [Parameter(Mandatory = $true)][string]$Executable,
    [int[]]$ThreadCounts = @(1, 2, 4, 8)
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$exePath = (Resolve-Path -LiteralPath $Executable).Path
$resultsPath = Join-Path $root 'results'
New-Item -ItemType Directory -Force $resultsPath | Out-Null
foreach ($size in @(10000, 100000)) {
    foreach ($layout in @('uniform', 'shuffled', 'clustered')) {
        $name = "${layout}_$size"
        $graph = Join-Path $root "data/$name.txt"
        foreach ($threads in $ThreadCounts) {
            $rows = & $exePath --bench $graph $threads
            if ($LASTEXITCODE -ne 0 -or $rows.Count -ne 81) {
                throw "Benchmark failed for $name at $threads threads."
            }
            $rows | Set-Content -Encoding ascii (Join-Path $resultsPath "${name}_t$threads.csv")
        }
    }
}
$maxThreads = ($ThreadCounts | Measure-Object -Maximum).Maximum
$diagnostics = & $exePath --diagnose (Join-Path $root 'data/clustered_100000.txt') $maxThreads
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic run failed.' }
$diagnostics | Set-Content -Encoding ascii (Join-Path $resultsPath 'thread_diagnostics.csv')
