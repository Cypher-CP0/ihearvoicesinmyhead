# Local demo with AWS SAM CLI

Relay sends English and Japanese text to the Lambda Invoke API on `127.0.0.1:3001`. AWS SAM CLI runs QuickMT inside a local Linux container. Whisper, speaker matching and Qwen run in the Windows speech worker. SAM calls are unsigned and the SDK bypasses proxies. A local connection failure stops the session.

On Windows, start Docker Desktop in Linux container mode. Run these commands once from `desktop` after installing Relay's speech models. Adjust the speech directory for a portable build. The preparation script verifies the two QuickMT model sets and copies them into the local runtime directory. Allow about 1 GB for that directory plus Docker and CLI storage.

```powershell
py -3.12 -m venv sam-cli
.\sam-cli\Scripts\python.exe -m pip install aws-sam-cli==1.175.0
.\speech\engine\Scripts\python.exe -m pip install --only-binary=:all: --target .\speech\aws-sdk "boto3[crt]==1.45.5"
docker pull public.ecr.aws/lambda/python:3.12-x86_64
.\speech\engine\Scripts\python.exe -B aws\build.py .\Relay-SAM\relay-quickmt.zip --local-models .\speech
```

1. Open **Relay-SAM → Start Relay SAM.cmd**. Wait for the local Lambda service on port 3001. Leave the window open for the demo.
2. Open Relay, select **Qwen3 + SAM local** and **Local preview**, then **Start live translation**. The first two requests warm both models. Wait for the subtitle overlay to show **AWS SAM local**.
3. Say “Can you hear me clearly?” and show the English caption, Japanese translation and spoken response. The SAM window prints the direction, character count and invocation status. The four-second translated mic test uses the same function.
4. Stop Relay and press Ctrl+C in the SAM window to stop the local service.

For an integration test with synthetic audio, set `RELAY_TEST_MODELS` to the speech directory and `RELAY_TEST_PCM` to a short 16 kHz mono signed 16-bit English PCM sample. Run `cargo test --locked --manifest-path src-tauri/Cargo.toml sam_ -- --ignored --test-threads=1 --nocapture` with SAM running.

# Private Lambda translation

Select **Qwen3 + AWS text** only after deploying the function. This option resets to local on launch. It sends text from both sides of a live session over the authenticated AWS SDK. Audio, speaker matching, and the four-second microphone test stay on Windows. Close unrelated audio sources and get consent from participants first. Local modes work without any AWS account.

The function uses QuickMT on a CPU. Each new Lambda environment downloads pinned model files from Hugging Face into temporary storage and checks their hashes. Relay warms both directions before capture. Large downloads can delay startup. Network calls can increase delay during a call. This deployment does not accelerate the local GPU or change recognition accuracy.

## Setup

Use the same Python 3.12 environment as the Windows build. From the desktop directory, with the default speech installation and a current AWS CLI v2, run the following in PowerShell. For a portable build, adjust the speech path to the folder next to the executable. Use a dedicated AWS profile for the project.

```powershell
.\speech\engine\Scripts\python.exe -m pip install --only-binary=:all: --target .\speech\aws-sdk "boto3[crt]==1.45.5"
aws login --profile relay
$env:AWS_PROFILE = "relay"
.\speech\engine\Scripts\python.exe -B aws\deploy.py
```

Verify the selected region matches your project. The read-only check requires freetier:GetAccountPlanState and stops unless the account reports an active Free Plan with a positive USD balance. No step upgrades the plan. If AWS reports a different plan or denies the check, review the console before proceeding.

## Package and create

The first command builds a Linux x86_64 Python 3.12 ZIP from pinned wheels. The second creates a new IAM execution role and a private Lambda function, then tests English and Japanese. Calls and storage consume applicable allowances or credits. Run only in the intended account. No public endpoint is created.

```powershell
.\speech\engine\Scripts\python.exe -B aws\build.py $env:TEMP\relay-quickmt.zip
.\speech\engine\Scripts\python.exe -B aws\deploy.py --create $env:TEMP\relay-quickmt.zip
```

The deploying identity needs permission to create and pass the dedicated role, create and check the function, and invoke it. The runtime role trusts Lambda only and has no AWS data access policies. The caller running Relay needs lambda:InvokeFunction on relay-quickmt. Launch Relay with the selected AWS profile and region in its environment. If a session expires, sign in again. Never package credentials or speech samples.

The helper deliberately avoids overwriting existing functions or roles. After a failed create, inspect the account for partial resources. To clean up, delete only this deployment's relay-quickmt function and then its relay-quickmt-runtime role. There is no provisioned concurrency.

## Verify offline

Run the following with the SDK installed. Tests use local weights and mock AWS network calls. Only a successful deployment and live invocation verify the Lambda runtime.

```powershell
$env:RELAY_TEST_MODELS = (Resolve-Path .\speech).Path
.\speech\engine\Scripts\python.exe -B aws\test_cloud.py
```
