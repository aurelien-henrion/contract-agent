<#
.SYNOPSIS
    Delete everything created by deploy_azure.ps1 by deleting its resource group.

.DESCRIPTION
    Deleting the resource group deletes the container app, its environment, the Log
    Analytics workspace and the container registry with all its images. The costs stop
    once the deletion is finished. This cannot be undone, so the script lists what is
    in the group and asks you to type its name before deleting anything.

    Works with Windows PowerShell 5.1 (the one installed with Windows) and PowerShell 7.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File deploy\teardown_azure.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File deploy\teardown_azure.ps1 -ResourceGroup rg-contract-agent
#>
[CmdletBinding()]
param(
    [string] $ResourceGroup = 'rg-contract-agent'
)

# Stop at the first error.
$ErrorActionPreference = 'Stop'

# The Azure CLI is a Python program: force UTF-8 output on the Windows console.
$env:PYTHONIOENCODING = 'utf-8'


function Invoke-Az {
    # Run one Azure CLI command and stop the script if it fails (same helper as deploy_azure.ps1).
    param([string[]] $Arguments)

    # Only inside this function: az warnings on stderr must not stop the script.
    $ErrorActionPreference = 'Continue'
    & az @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command 'az $($Arguments[0]) $($Arguments[1])' failed (exit code $LASTEXITCODE). See the Azure error above."
    }
}


if (-not (Get-Command az -ErrorAction SilentlyContinue)) {
    throw "Azure CLI not found. Install it with 'winget install -e --id Microsoft.AzureCLI', then run 'az login'."
}

try {
    $subscription = Invoke-Az @('account', 'show', '--query', 'name', '--output', 'tsv')
}
catch {
    throw "You are not logged in to Azure. Run 'az login', then run this script again."
}
Write-Host "Subscription: $subscription"

$groupExists = Invoke-Az @('group', 'exists', '--name', $ResourceGroup)
if ($groupExists -ne 'true') {
    Write-Host "Resource group $ResourceGroup does not exist: nothing to delete."
    return
}

Write-Host ''
Write-Host "Resources in the group $ResourceGroup"
Invoke-Az @('resource', 'list', '--resource-group', $ResourceGroup, '--query', '[].{name:name,type:type}', '--output', 'table')

Write-Host ''
Write-Warning "This permanently deletes the resource group $ResourceGroup and everything in it."
$answer = Read-Host 'Type the resource group name to confirm'
if ($answer -ne $ResourceGroup) {
    Write-Host 'The name does not match: nothing was deleted.'
    return
}

Write-Host 'Deleting (this takes a few minutes)...'
# --yes: do not ask again, we already asked above.
Invoke-Az @('group', 'delete', '--name', $ResourceGroup, '--yes')
Write-Host "Deleted $ResourceGroup. Check that nothing is left with: az group list --output table" -ForegroundColor Green
