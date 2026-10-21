<#
.SYNOPSIS
    Build the contract-agent image in Azure and deploy it to Azure Container Apps.

.DESCRIPTION
    Steps, in order:
      1. check that the Azure CLI is installed and that you are logged in;
      2. register the Azure resource providers it needs (only slow the first time);
      3. read the settings from the local .env file (secret values are never printed);
      4. create the resource group and an Azure Container Registry (ACR, Basic tier);
      5. build the image IN AZURE with `az acr build` (no local Docker needed);
      6. create the Container Apps environment (with a Log Analytics workspace for logs);
      7. create the container app, or update it if it already exists;
      8. print the public URL.

    Running the script again is safe: existing resources are reused, a new image is
    built with a new tag and the app moves to a new revision with that image.

    How the app pulls its image: with its system-assigned managed identity
    (`--registry-identity system`). The Azure CLI turns the identity on and gives it
    the AcrPull role on the registry. So the registry admin account stays disabled and
    there is no registry password to store anywhere.

    Works with Windows PowerShell 5.1 (the one installed with Windows) and PowerShell 7.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File deploy\deploy_azure.ps1 -AcrName contractagentjdoe

.EXAMPLE
    # Another region, if your subscription does not allow francecentral:
    powershell -ExecutionPolicy Bypass -File deploy\deploy_azure.ps1 -AcrName contractagentjdoe -Location swedencentral

.EXAMPLE
    # Deploy an image already built elsewhere and public (no ACR at all):
    powershell -ExecutionPolicy Bypass -File deploy\deploy_azure.ps1 -Image ghcr.io/<user>/contract-agent:latest
#>
[CmdletBinding()]
param(
    # Resource group that holds every resource (deleting it deletes everything).
    [string] $ResourceGroup = 'rg-contract-agent',

    # Azure region. Some student subscriptions only allow a few regions (see deploy/README.md).
    [string] $Location = 'francecentral',

    # Container registry name: globally unique in Azure, 5 to 50 lowercase letters or digits.
    # Required, unless -Image is given.
    [string] $AcrName = '',

    [string] $AppName = 'contract-agent',

    [string] $EnvName = 'cae-contract-agent',

    # Tag of the image built by this run. Default: date and time, so each run is a new revision.
    [string] $ImageTag = (Get-Date -Format 'yyyyMMdd-HHmmss'),

    # Optional: full name of an existing PUBLIC image to deploy instead of building one in ACR
    # (for example built by GitHub Actions and pushed to ghcr.io). Skips steps 4 and 5.
    [string] $Image = '',

    # .env file to read. Default: the .env file at the root of the project.
    [string] $EnvFile = ''
)

# Stop at the first error instead of carrying on with a half-done deployment.
$ErrorActionPreference = 'Stop'

# The Azure CLI is a Python program. On a Windows console it can crash while printing
# build logs that contain non-ASCII characters (UnicodeEncodeError): force UTF-8.
$env:PYTHONIOENCODING = 'utf-8'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $EnvFile) {
    $EnvFile = Join-Path $ProjectRoot '.env'
}

# Settings copied from .env to the app as plain environment variables (not secret).
$PlainSettings = @(
    'LLM_PROVIDER',
    'AZURE_OPENAI_ENDPOINT',
    'AZURE_OPENAI_DEPLOYMENT',
    'OPENAI_API_VERSION',
    'ANTHROPIC_MODEL',
    'MAX_DAILY_TOKENS',
    'LLM_PRICE_INPUT_PER_MTOK',
    'LLM_PRICE_OUTPUT_PER_MTOK'
)

# Settings stored as Container Apps secrets: .env name -> secret name. The app sees them
# as normal environment variables through `NAME=secretref:<secret name>`, but their values
# never appear in the app configuration, in the portal or in this script's output.
$SecretSettings = [ordered]@{
    'AZURE_OPENAI_API_KEY' = 'azure-openai-api-key'
    'ANTHROPIC_API_KEY'    = 'anthropic-api-key'
    'APP_ACCESS_CODE'      = 'app-access-code'
}


function Write-Step {
    param([string] $Message)
    Write-Host ''
    Write-Host "== $Message" -ForegroundColor Cyan
}


function Invoke-Az {
    # Run one Azure CLI command and stop the script if it fails.
    # The output is returned to the caller, or shown on screen if the caller does not keep it.
    # The error message names the command only, never its arguments: they can contain secrets.
    param([string[]] $Arguments)

    # This change only applies inside the function: az prints warnings on stderr,
    # and a warning must not stop the script. We check the exit code instead.
    $ErrorActionPreference = 'Continue'
    & az @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command 'az $($Arguments[0]) $($Arguments[1])' failed (exit code $LASTEXITCODE). See the Azure error above."
    }
}


function Read-DotEnvFile {
    # Read KEY=VALUE lines from a .env file into a hashtable.
    # Blank lines, comments (#) and keys with an empty value are skipped.
    # Inline comments after a value are not supported. Values are never printed.
    param([string] $Path)

    $values = @{}
    if (-not (Test-Path -LiteralPath $Path)) {
        return $values
    }
    foreach ($rawLine in Get-Content -LiteralPath $Path -Encoding UTF8) {
        $line = $rawLine.Trim()
        if ($line -eq '' -or $line.StartsWith('#')) {
            continue
        }
        $separator = $line.IndexOf('=')
        if ($separator -lt 1) {
            continue
        }
        $key = $line.Substring(0, $separator).Trim()
        $value = $line.Substring($separator + 1).Trim()
        # Remove optional quotes around the value: KEY="value" or KEY='value'.
        if ($value.Length -ge 2) {
            $first = $value.Substring(0, 1)
            $last = $value.Substring($value.Length - 1, 1)
            if (($first -eq '"' -or $first -eq "'") -and $first -eq $last) {
                $value = $value.Substring(1, $value.Length - 2)
            }
        }
        if ($value -ne '') {
            $values[$key] = $value
        }
    }
    return $values
}


function Assert-SafeValue {
    # On Windows, `az` is a .cmd file, so cmd.exe reads the command line again.
    # Characters such as & | < > ^ % " or spaces would break the command, and could even
    # print part of a secret in an error message. We refuse them, naming only the key.
    param([string] $Name, [string] $Value)

    if ($Value -notmatch '^[A-Za-z0-9._:/+=@~-]+$') {
        throw "The value of $Name in .env contains characters that cannot be passed safely to az on Windows (allowed: letters, digits and . _ : / + = @ ~ -)."
    }
}


# ---------------------------------------------------------------------------
Write-Step '1/8 Checking parameters and the Azure CLI'

if (-not $Image) {
    if (-not $AcrName) {
        throw 'Pass -AcrName <name>: a globally unique registry name, for example contractagent<yourname>.'
    }
    # -cnotmatch is case-sensitive: uppercase letters are refused.
    if ($AcrName -cnotmatch '^[a-z0-9]{5,50}$') {
        throw "-AcrName must be 5 to 50 lowercase letters or digits (got '$AcrName')."
    }
}

if (-not (Get-Command az -ErrorAction SilentlyContinue)) {
    throw "Azure CLI not found. Install it with 'winget install -e --id Microsoft.AzureCLI', open a NEW terminal, run 'az login', then run this script again."
}

try {
    $subscription = Invoke-Az @('account', 'show', '--query', 'name', '--output', 'tsv')
}
catch {
    throw "You are not logged in to Azure. Run 'az login', then run this script again."
}
Write-Host "Subscription: $subscription"

# The `az containerapp` commands come from a CLI extension: install it or update it.
Invoke-Az @('extension', 'add', '--name', 'containerapp', '--upgrade', '--only-show-errors')


# ---------------------------------------------------------------------------
Write-Step '2/8 Registering resource providers (only slow the first time)'

foreach ($namespace in @('Microsoft.App', 'Microsoft.OperationalInsights', 'Microsoft.ContainerRegistry')) {
    $state = Invoke-Az @('provider', 'show', '--namespace', $namespace, '--query', 'registrationState', '--output', 'tsv')
    if ($state -eq 'Registered') {
        Write-Host "$namespace is registered."
    }
    else {
        Write-Host "Registering $namespace (can take a few minutes)..."
        Invoke-Az @('provider', 'register', '--namespace', $namespace, '--wait')
    }
}


# ---------------------------------------------------------------------------
Write-Step "3/8 Reading settings from $EnvFile"

$dotenv = Read-DotEnvFile $EnvFile
if ($dotenv.Count -eq 0) {
    Write-Warning "No settings found in $EnvFile. The app will start, but the agent cannot call any LLM."
}

# Always seed the demo registry from the CUAD gold labels (see docker/entrypoint.sh).
$envVars = @('DEMO_SEED_REGISTRY=true')
$secrets = @()

foreach ($key in $PlainSettings) {
    if ($dotenv.ContainsKey($key)) {
        Assert-SafeValue $key $dotenv[$key]
        $envVars += "$key=$($dotenv[$key])"
        Write-Host "  $key=$($dotenv[$key])"
    }
}

foreach ($key in $SecretSettings.Keys) {
    if ($dotenv.ContainsKey($key)) {
        $secretName = $SecretSettings[$key]
        Assert-SafeValue $key $dotenv[$key]
        $secrets += "$secretName=$($dotenv[$key])"
        $envVars += "$key=secretref:$secretName"
        Write-Host "  $key -> secret '$secretName' (value hidden)"
    }
}

# Warn early if the key of the chosen provider is missing.
$provider = 'azure_openai'
if ($dotenv.ContainsKey('LLM_PROVIDER')) {
    $provider = $dotenv['LLM_PROVIDER'].ToLower()
}
$providerKey = 'AZURE_OPENAI_API_KEY'
if ($provider -eq 'anthropic') {
    $providerKey = 'ANTHROPIC_API_KEY'
}
if (-not $dotenv.ContainsKey($providerKey)) {
    Write-Warning "LLM_PROVIDER is '$provider' but $providerKey is empty: the app will start, but the agent will not be able to call the model."
}

# A public URL without an access code lets anyone spend your LLM credits.
if (-not $dotenv.ContainsKey('APP_ACCESS_CODE')) {
    Write-Warning 'APP_ACCESS_CODE is not set: anyone who finds the public URL could use the agent and spend your LLM credits.'
    $answer = Read-Host 'Deploy without an access code anyway? (y/N)'
    if ($answer -ne 'y') {
        throw 'Stopped. Add APP_ACCESS_CODE=<a code of your choice> to .env, then run the script again.'
    }
}


# ---------------------------------------------------------------------------
Write-Step "4/8 Resource group '$ResourceGroup' and container registry"

$groupExists = Invoke-Az @('group', 'exists', '--name', $ResourceGroup)
if ($groupExists -eq 'true') {
    Write-Host "Resource group $ResourceGroup already exists: reusing it."
}
else {
    Invoke-Az @('group', 'create', '--name', $ResourceGroup, '--location', $Location, '--output', 'none')
    Write-Host "Created resource group $ResourceGroup in $Location."
}

if ($Image) {
    Write-Host "Using the existing public image $Image (no registry, no build)."
    $fullImage = $Image
}
else {
    $registryServer = "$AcrName.azurecr.io"
    $existingAcr = Invoke-Az @('acr', 'list', '--resource-group', $ResourceGroup, '--query', "[?name=='$AcrName'].name", '--output', 'tsv')
    if ($existingAcr) {
        Write-Host "Registry $AcrName already exists: reusing it."
    }
    else {
        # Registry names are global: check that nobody else in Azure uses this one.
        $available = Invoke-Az @('acr', 'check-name', '--name', $AcrName, '--query', 'nameAvailable', '--output', 'tsv')
        if ($available -ne 'true') {
            throw "The registry name '$AcrName' is already used in Azure. Choose another -AcrName."
        }
        Invoke-Az @('acr', 'create', '--resource-group', $ResourceGroup, '--name', $AcrName, '--location', $Location, '--sku', 'Basic', '--admin-enabled', 'false', '--output', 'none')
        Write-Host "Created registry $registryServer (Basic tier, admin account disabled)."
    }

    # -----------------------------------------------------------------------
    Write-Step "5/8 Building image contract-agent:$ImageTag in Azure (about 5 to 10 minutes)"

    # `az acr build` uploads the project folder (minus what .dockerignore excludes),
    # runs the Dockerfile on an Azure build machine and pushes the image to the registry.
    Invoke-Az @('acr', 'build', '--registry', $AcrName, '--image', "contract-agent:$ImageTag", $ProjectRoot)
    $fullImage = "$registryServer/contract-agent:$ImageTag"
}


# ---------------------------------------------------------------------------
Write-Step "6/8 Container Apps environment '$EnvName'"

$existingEnv = Invoke-Az @('containerapp', 'env', 'list', '--resource-group', $ResourceGroup, '--query', "[?name=='$EnvName'].name", '--output', 'tsv')
if ($existingEnv) {
    Write-Host "Environment $EnvName already exists: reusing it."
}
else {
    Write-Host 'Creating the environment and its Log Analytics workspace (a few minutes)...'
    Invoke-Az @('containerapp', 'env', 'create', '--name', $EnvName, '--resource-group', $ResourceGroup, '--location', $Location, '--output', 'none')
}


# ---------------------------------------------------------------------------
Write-Step "7/8 Container app '$AppName' with image $fullImage"

# 1 vCPU / 2 GiB is enough for Streamlit + Chroma + the ONNX embedding model.
# min 0 replicas: the app scales to zero when nobody uses it (no compute cost when idle).
# max 1 replica: the registry is one SQLite file, so a single writer is safer.
$sizeArgs = @('--cpu', '1.0', '--memory', '2.0Gi', '--min-replicas', '0', '--max-replicas', '1')

$existingApp = Invoke-Az @('containerapp', 'list', '--resource-group', $ResourceGroup, '--query', "[?name=='$AppName'].name", '--output', 'tsv')
if ($existingApp) {
    Write-Host 'The app already exists: updating it (new revision).'
    if ($secrets.Count -gt 0) {
        $secretArgs = @('containerapp', 'secret', 'set', '--name', $AppName, '--resource-group', $ResourceGroup, '--secrets') + $secrets + @('--output', 'none')
        Invoke-Az $secretArgs
    }
    if (-not $Image) {
        # Normally `containerapp create` already told the app how to pull from our registry.
        # If an earlier run stopped half-way, that setting can be missing: add it now.
        $knownRegistry = Invoke-Az @('containerapp', 'show', '--name', $AppName, '--resource-group', $ResourceGroup, '--query', "properties.configuration.registries[?server=='$registryServer'].server", '--output', 'tsv')
        if (-not $knownRegistry) {
            Invoke-Az @('containerapp', 'registry', 'set', '--name', $AppName, '--resource-group', $ResourceGroup, '--server', $registryServer, '--identity', 'system', '--output', 'none')
        }
    }
    # --replace-env-vars: the app gets exactly the variables listed now (old ones are removed).
    $updateArgs = @('containerapp', 'update', '--name', $AppName, '--resource-group', $ResourceGroup, '--image', $fullImage) + $sizeArgs + @('--replace-env-vars') + $envVars + @('--output', 'none')
    Invoke-Az $updateArgs
}
else {
    Write-Host 'Creating the app (a few minutes)...'
    # --ingress external: public HTTPS URL; Container Apps forwards the traffic to port 8501.
    $createArgs = @('containerapp', 'create', '--name', $AppName, '--resource-group', $ResourceGroup, '--environment', $EnvName, '--image', $fullImage, '--ingress', 'external', '--target-port', '8501') + $sizeArgs
    if (-not $Image) {
        $createArgs += @('--registry-server', $registryServer, '--registry-identity', 'system')
    }
    if ($secrets.Count -gt 0) {
        $createArgs += @('--secrets') + $secrets
    }
    $createArgs += @('--env-vars') + $envVars
    $createArgs += @('--output', 'none')
    Invoke-Az $createArgs
}


# ---------------------------------------------------------------------------
Write-Step '8/8 Done'

$fqdn = Invoke-Az @('containerapp', 'show', '--name', $AppName, '--resource-group', $ResourceGroup, '--query', 'properties.configuration.ingress.fqdn', '--output', 'tsv')
Write-Host "App URL: https://$fqdn" -ForegroundColor Green
Write-Host 'The first visit after a quiet period can take up to a minute: the app starts from zero replicas.'
Write-Host "Logs:     az containerapp logs show --name $AppName --resource-group $ResourceGroup --follow"
Write-Host "Clean up: powershell -ExecutionPolicy Bypass -File deploy\teardown_azure.ps1 -ResourceGroup $ResourceGroup"
