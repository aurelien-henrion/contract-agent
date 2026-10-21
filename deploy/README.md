# Deploying the demo to Azure Container Apps

This folder puts the Streamlit demo online with a public HTTPS URL, from a Windows PC
that has **neither Docker nor anything else installed except the Azure CLI**. It was
written for an *Azure for Students* subscription, and works with any Azure subscription.

| File | Role |
|---|---|
| `../Dockerfile` | Recipe of the container image (Python 3.13, uv, project, vector index built at build time). |
| `../.dockerignore` | What is never sent to the build: `.env*`, `.streamlit/secrets.toml`, `.git`, `.venv`, local data. |
| `../docker/entrypoint.sh` | Start script: seeds the demo registry, then starts Streamlit on `0.0.0.0:8501` (`uv run streamlit run streamlit_app.py` on your PC stays on `localhost`, see `.streamlit/config.toml`). |
| `deploy_azure.ps1` | Creates (or updates) everything in Azure and prints the app URL. |
| `teardown_azure.ps1` | Deletes everything (the whole resource group), after confirmation. |

## How it works

```
 your PC                         Azure (one resource group: rg-contract-agent)
 -------                         ------------------------------------------------
 deploy_azure.ps1
   |  az acr build  --upload-->  Container Registry (ACR, Basic)
   |   (source code, no .env)       |  ACR Tasks runs the Dockerfile on an Azure
   |                                |  build machine and stores the image
   |                                v
   |  az containerapp create --> Container Apps environment (+ Log Analytics for logs)
   |   (settings + secrets)         |
   |                                v
   |                             Container app "contract-agent"
   |                                - pulls the image with its managed identity
   |                                - 0 to 1 replica, 1 vCPU / 2 GiB
   v                                - public HTTPS URL -> port 8501 (Streamlit)
 prints https://contract-agent.<random>.<region>.azurecontainerapps.io
```

Design choices, and why:

- **The image is built in Azure** with `az acr build` (ACR Tasks): no local Docker needed.
- **No password for the registry.** The registry admin account stays disabled. The app
  pulls its image with its *system-assigned managed identity*
  (`--registry-identity system`): the Azure CLI turns the identity on and gives it the
  `AcrPull` role on the registry. This needs the right to create role assignments,
  which you have as the owner of your own subscription.
- **Explicit `az` commands instead of `az containerapp up`.** `up` is a single command, but
  it does not take secrets and chooses some resource names itself. The script uses one
  clear command per resource, and checks first if the resource already exists, so it can
  be run again safely.
- **No secret in the image, ever.** The script reads your local `.env` and gives the
  values to the app at runtime. API keys and the access code become *Container Apps
  secrets*. The app sees them as normal environment variables
  (`AZURE_OPENAI_API_KEY=secretref:azure-openai-api-key`), but their values are not
  visible in the app configuration, and the script never prints them. `.env` and
  `.streamlit/secrets.toml` (Streamlit's usual place for keys) are excluded by both
  `.dockerignore` and `.gitignore`, so they reach neither the image nor the repository.
- **Scale to zero.** `--min-replicas 0`: when nobody uses the app, no replica runs and
  compute costs nothing. `--max-replicas 1`: the registry is one SQLite file, so a single
  replica (a single writer) is the safe choice.
- **Fast start.** The vector index of the 60 contracts and the embedding model are built
  into the image (`RUN python scripts/ingest.py`), so a new container does not need to
  index anything.

## Prerequisites (once)

1. **An Azure subscription.** With Azure for Students, check that it is active on
   <https://portal.azure.com> ("Subscriptions").

2. **Install the Azure CLI**, then open a **new** terminal (so that `az` is on the PATH):

   ```powershell
   winget install -e --id Microsoft.AzureCLI
   ```

3. **Log in** (a browser window opens). If you have several subscriptions, select the right one:

   ```powershell
   az login
   az account show --output table
   az account set --subscription "Azure for Students"   # only if the wrong one is selected
   ```

4. **Add the Container Apps extension and register the resource providers.** The deploy
   script also does this, but doing it once by hand shows errors early:

   ```powershell
   az extension add --name containerapp --upgrade
   az provider register --namespace Microsoft.App --wait
   az provider register --namespace Microsoft.OperationalInsights --wait
   az provider register --namespace Microsoft.ContainerRegistry --wait
   ```

5. **Fill your `.env`** at the root of the project (copy of `.env.example`): the LLM
   provider and its key, as for a local run. **Set `APP_ACCESS_CODE`**: the URL will be
   public, and without a code anyone who finds it can use the agent and spend your LLM
   credits. The script asks for confirmation if it is empty.

   For Azure OpenAI: `AZURE_OPENAI_ENDPOINT` is the base URL of the resource,
   `https://<resource>.services.ai.azure.com/` or `https://<resource>.openai.azure.com/`,
   never the Foundry project URL (the one with `/api/projects/...`).
   `AZURE_OPENAI_DEPLOYMENT` is the name of your deployment (this project uses a
   `gpt-5-mini` deployment). `OPENAI_API_VERSION=v1` (the default) uses Azure's current
   OpenAI-compatible API; a dated version such as `2024-10-21` switches the app to the
   older Azure-specific client. Test these settings with a local run first
   (`uv run streamlit run streamlit_app.py`): the container uses the same values.

   Values are passed to `az` on the command line, which on Windows goes through `cmd.exe`.
   So the script only accepts values made of letters, digits and `. _ : / + = @ ~ -`
   (API keys, endpoints and model names always are). Choose an access code with these
   characters only, for example `demo-2026-xyz`.

6. **Replace the placeholders** listed in the "Before publishing" section of the main
   [README](../README.md#before-publishing), in particular `GITHUB_URL` in
   `src/contract_agent/app.py`: the app sidebar shows it as a "Source code on GitHub"
   button, which would lead to a 404 page with the placeholder. The image is built from
   your local files, so change it before running the script.

## Deploy, step by step

From the root of the project, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File deploy\deploy_azure.ps1 -AcrName contractagent<yourname>
```

- `-ExecutionPolicy Bypass` only applies to this one run. Windows blocks `.ps1` scripts by
  default, and this does not change that setting.
- `-AcrName` is the only required parameter: the registry name must be **unique in the
  whole of Azure**, 5 to 50 **lowercase letters or digits** (no dash), for example
  `contractagentjdoe`.

Optional parameters (defaults in brackets):

| Parameter | Default | Meaning |
|---|---|---|
| `-Location` | `francecentral` | Azure region of every resource. |
| `-ResourceGroup` | `rg-contract-agent` | Group that holds everything. |
| `-AppName` | `contract-agent` | Name of the container app (part of the URL). |
| `-EnvName` | `cae-contract-agent` | Name of the Container Apps environment. |
| `-ImageTag` | date and time | Tag of the image built by this run. |
| `-EnvFile` | `.env` at the project root | Settings file to read. |
| `-Image` | (none) | Deploy an existing **public** image instead of building one (see "Without ACR" below). |

What you will see: 8 numbered steps. The build (step 5) takes about 5 to 10 minutes,
creating the environment and the app a few minutes more the first time. At the end the
script prints the URL:

```
App URL: https://contract-agent.<random>.francecentral.azurecontainerapps.io
```

The first visit after a quiet period can take up to a minute: the app starts from zero
replicas, then Streamlit loads. On a fresh container the demo registry is seeded from
the CUAD gold labels (records marked `cuad-gold-seed`), so the registry queries work at once.

### Settings sent to the app

| From `.env` | In the app |
|---|---|
| `LLM_PROVIDER`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `OPENAI_API_VERSION`, `ANTHROPIC_MODEL`, `MAX_DAILY_TOKENS`, `LLM_PRICE_INPUT_PER_MTOK`, `LLM_PRICE_OUTPUT_PER_MTOK` | plain environment variables (only those that have a value) |
| `AZURE_OPENAI_API_KEY` | secret `azure-openai-api-key` |
| `ANTHROPIC_API_KEY` | secret `anthropic-api-key` |
| `APP_ACCESS_CODE` | secret `app-access-code` |
| (always) | `DEMO_SEED_REGISTRY=true`; `DATA_DIR=/app/data` is set in the image |

A setting that is missing or empty in `.env` is not sent, so the app uses its default
(for example `OPENAI_API_VERSION=v1`).

## Expected cost

Approximate pay-as-you-go prices at the time of writing; check the
[Azure pricing calculator](https://azure.microsoft.com/pricing/calculator/) for current ones.

| Resource | Cost |
|---|---|
| Container Registry, Basic tier | about **5 USD per month** (billed per day) **as long as it exists**, even if unused. Includes 10 GB of storage. |
| Image builds (ACR Tasks) | billed per second of build time: a few cents per build. |
| Container Apps, consumption plan | a **free monthly grant** per subscription (180,000 vCPU-seconds, 360,000 GiB-seconds and 2 million requests). With 1 vCPU and 2 GiB that is about **50 hours of running replica per month for free**, then roughly 0.11 USD per extra hour. **Nothing while scaled to zero.** |
| Log Analytics (logs) | billed per GB ingested, with a monthly free allowance (5 GB per billing account). This demo writes a few MB. |
| LLM calls | billed by Azure OpenAI or Anthropic, not by this deployment. Capped by `MAX_DAILY_TOKENS` (see the limitations below). |

So a demo that is used a few hours per month costs about **5 USD per month**, almost all
of it for the registry. To bring that to zero, delete everything when you do not need
the demo (`teardown_azure.ps1`), or use a public image without ACR (see below).

Note: an open Streamlit tab keeps a live connection (WebSocket) to the app, which can keep
the replica awake. Close the tab when you are done.

An Azure for Students subscription has no credit card attached: when the credit is used up,
the services are stopped instead of billed. You can follow your spending in the portal,
in "Cost Management", and create a budget alert there.

## View the logs

```powershell
# Live application logs (what Streamlit and Python print):
az containerapp logs show --name contract-agent --resource-group rg-contract-agent --follow --tail 100

# Platform events (image pull, start, scaling, crashes):
az containerapp logs show --name contract-agent --resource-group rg-contract-agent --type system

# Revisions (one per deployment) and their state:
az containerapp revision list --name contract-agent --resource-group rg-contract-agent --output table

# Image builds and their logs:
az acr task list-runs --registry <AcrName> --output table
az acr task logs --registry <AcrName> --run-id <run id from the list>
```

Older logs are in Log Analytics: in the portal, open the container app, then
"Monitoring" > "Logs", and run for example:

```
ContainerAppConsoleLogs_CL
| where ContainerAppName_s == "contract-agent"
| project TimeGenerated, Log_s
| order by TimeGenerated desc
```

## Update the app

Change the code or `.env`, then **run the same command again**:

```powershell
powershell -ExecutionPolicy Bypass -File deploy\deploy_azure.ps1 -AcrName contractagent<yourname>
```

The script reuses the existing resources, builds a new image with a new tag, updates the
secrets and the environment variables (exactly the ones of your current `.env`), and the
app moves to a new revision. The URL does not change.

Every run adds an image to the registry. To free space (10 GB included in Basic):

```powershell
az acr repository show-tags --name <AcrName> --repository contract-agent --output table
az acr repository delete --name <AcrName> --image contract-agent:<old tag> --yes
```

## Tear down

```powershell
powershell -ExecutionPolicy Bypass -File deploy\teardown_azure.ps1
```

The script lists the resources of `rg-contract-agent`, asks you to type the group name,
then deletes the whole group: app, environment, Log Analytics workspace, registry and
images. Costs stop once the deletion is finished (a few minutes). Check that nothing is
left with `az group list --output table`.

## Troubleshooting

**`az` is not recognized** after installing the CLI: close the terminal and open a new
one (the PATH is read when the terminal starts).

**"running scripts is disabled on this system"**: start the script with
`powershell -ExecutionPolicy Bypass -File ...` as shown above.

**Region refused: `RequestDisallowedByAzure` or `RequestDisallowedByPolicy`.** Many
student subscriptions can only deploy to a few regions, and the error does not always
say which ones. If the restriction is an "Allowed locations" policy of your
subscription, this lists the allowed regions (an empty or `null` result means the
restriction is not visible as a policy):

```powershell
az policy assignment list --query "[].{policy:displayName, allowed:parameters.listOfAllowedLocations.value}" --output json
```

Otherwise, run the deploy script again with another region until one is accepted, for
example `-Location swedencentral` (other common ones: `westeurope`, `northeurope`,
`germanywestcentral`, `uksouth`, `eastus`). Only pick regions where Container Apps
exist:

```powershell
az provider show --namespace Microsoft.App --query "resourceTypes[?resourceType=='managedEnvironments'].locations" --output json
```

If the resource group was already created, it is reused (a group only stores metadata,
its resources can be in another region). To start from a clean state, run
`teardown_azure.ps1` first.

**`MissingSubscriptionRegistration` / "The subscription is not registered to use
namespace Microsoft.App"**: register the providers (prerequisite 4), wait until
`az provider show --namespace Microsoft.App --query registrationState` says
`Registered`, then run the script again.

**`TasksOperationsNotAllowed` during step 5** (or another error saying that ACR Tasks
are not allowed): Microsoft has paused ACR Tasks on some free-credit subscriptions.
Either open a support request in the portal, or build the image elsewhere and use
`-Image` (see "Without ACR" below).

**"The registry name is already used in Azure"**: registry names are global. Choose
another `-AcrName`.

**Quota or limit errors** (for example on the number of Container Apps environments
or on cores in a region): list and delete environments you no longer use
(`az containerapp env list --output table`), or try another region. A student
subscription usually cannot request a quota increase.

**The app does not start, image pull `unauthorized` just after the first deployment**:
the `AcrPull` role given to the app identity can take a minute or two to apply. Wait,
then run the deploy script again (it updates the app and pulls again).

**`AuthorizationFailed` on `roleAssignments/write`**: your account cannot create role
assignments (for example in a subscription managed by a school). Fall back to the
registry admin account (a password stored as an app secret):

```powershell
az acr update --name <AcrName> --admin-enabled true
az containerapp registry set --name contract-agent --resource-group rg-contract-agent --server <AcrName>.azurecr.io
```

Without `--identity`, the CLI reads the admin credentials of the registry itself. Then
run the deploy script again: it keeps the registry setting it finds on the app.

**The revision is "Failed" or the page never loads**: read the system logs and the app
logs (see "View the logs"). A Python error at start-up appears in the app logs.

**`UnicodeEncodeError` while the build logs are printed**: the script already sets
`PYTHONIOENCODING=utf-8`. If it still happens, add `--no-logs` to the `az acr build`
command in the script and read the build log with `az acr task logs`.

## Limitations of this demo deployment

- **The container disk is not persistent.** The registry (`registry.sqlite`) and the token
  log (`usage.jsonl`) live in `/app/data` inside the container. A new revision, a restart
  or a scale from zero starts again from the CUAD seed: records you validate in the
  public demo are lost later. This is acceptable for a demo; a real deployment would put
  the registry in a managed database (or on an Azure Files volume, but SQLite does not
  like network file shares).
- **Because of that, `MAX_DAILY_TOKENS` counts per container, not per day**: it is reset
  when a new container starts. Protect your credits with `APP_ACCESS_CODE`, a low
  rate limit (tokens per minute) on your Azure OpenAI deployment or a monthly spend
  limit in the Anthropic console, and a budget alert in Azure Cost Management.
- **One replica only.** Fine for a demo, and required by the SQLite registry.

## Without ACR: build with GitHub Actions, deploy with `-Image`

This is the path used for this project (a free-trial subscription, where ACR Tasks are often
blocked, and no 5 USD per month for a registry). The `image` job of
[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every push to `main`, after the
tests pass: it builds the image on GitHub (free for public repositories) and publishes it to the
GitHub Container Registry as `ghcr.io/<owner>/contract-agent:latest` and
`ghcr.io/<owner>/contract-agent:<commit sha>`. The image contains no secret, so it can be public.

After the first run, make the package public, once: GitHub > your profile > "Packages" >
`contract-agent` > "Package settings" > "Change visibility" > Public. Then deploy it:

```powershell
powershell -ExecutionPolicy Bypass -File deploy\deploy_azure.ps1 -Location swedencentral -Image ghcr.io/aurelien-henrion/contract-agent:<commit sha>
```

With `-Image`, the script creates no registry and does not build anything. Use the new commit
SHA as tag for every update, so that Container Apps pulls the new image.

## Test the image locally (optional, needs Docker)

```powershell
docker build -t contract-agent .
docker run --rm -p 8501:8501 --env-file .env -e DEMO_SEED_REGISTRY=true contract-agent
# then open http://localhost:8501
```

`docker run --env-file` keeps quotes as part of the values: write `KEY=value` without
quotes in `.env` for this test.
