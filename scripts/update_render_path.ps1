param(
    [Parameter(Mandatory=$true)][string]$RenderScript,
    [Parameter(Mandatory=$true)][string]$NewConfigPath
)

$content = Get-Content $RenderScript -Raw -Encoding UTF8
$pattern = '--config-path\s+"[^"]+"'
$replacement = '--config-path "' + $NewConfigPath + '"'
$content = [regex]::Replace($content, $pattern, $replacement)
[IO.File]::WriteAllText($RenderScript, $content)
Write-Host "Updated config-path to: $NewConfigPath"
