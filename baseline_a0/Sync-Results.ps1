param(
    [switch]$Commit
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$remoteResults = 'school-gpu:/home/user/multiband_a0_reproduction_20261207/results'
$resultScratch = Join-Path $PSScriptRoot 'results.transfer'
New-Item -ItemType Directory -Path $resultScratch -Force | Out-Null
scp -q -r $remoteResults $resultScratch
if ($LASTEXITCODE -ne 0) {
    throw 'Could not download the server results.'
}
New-Item -ItemType Directory -Path 'results' -Force | Out-Null
Get-ChildItem -LiteralPath (Join-Path $resultScratch 'results') | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination 'results' -Recurse -Force
}

if ($Commit) {
    git add -- results
    if ($LASTEXITCODE -ne 0) { throw 'Could not stage the result files.' }
    git diff --cached --quiet
    if ($LASTEXITCODE -eq 1) {
        git commit -m 'Record A0 reproduction results from school-gpu'
        if ($LASTEXITCODE -ne 0) { throw 'Could not commit the result files.' }
    } elseif ($LASTEXITCODE -ne 0) {
        throw 'Could not check the staged result files.'
    }
}
