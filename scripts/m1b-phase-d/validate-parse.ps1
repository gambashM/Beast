# Parse-validate the Phase D PowerShell scripts with the running engine's
# Parser.ParseFile. Usage: powershell|pwsh -NoProfile -File validate-parse.ps1
param([string[]]$Files = @(
    "C:\Beast\runtime\scripts\m1b-phase-d\prepare.ps1",
    "C:\Beast\runtime\scripts\m1b-phase-d\run-distributed.ps1",
    "C:\Beast\runtime\tools\beast-check\monitor.ps1"
))
foreach ($f in $Files) {
    $tokens = $null; $errors = $null; $warnings = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$tokens, [ref]$errors)
    Write-Host ("FILE {0}" -f $f)
    Write-Host ("  engine : {0} (PS {1})" -f $PSVersionTable.PSVersion.ToString(), $PSVersionTable.PSVersion.Major)
    Write-Host ("  errors : {0}" -f $errors.Count)
    foreach ($e in $errors) { Write-Host ("    ERR  line {0}: {1}" -f $e.Extent.StartLineNumber, $e.Message) }
    Write-Host ("  warnings: {0}" -f ($warnings.Count))
    foreach ($w in $warnings) { Write-Host ("    WARN line {0}: {1}" -f $w.Extent.StartLineNumber, $w.Message) }
}