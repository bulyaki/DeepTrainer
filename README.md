# DeepTrainer 0.8.1 Community Research Preview

DeepTrainer is an open-source desktop application and Python framework for studying how neural networks make predictions. Inspect a transformer, change one component and compare the result with the original run. You can also compare checkpoints, study image and video representations, and split supported models across computers.

This preview is distributed as source under [Apache 2.0](LICENSE). It targets Apple silicon Macs and 64-bit Windows PCs. The built-in TINY model runs offline after setup. You can use the desktop and SDK without a service account. Signed installers and pretrained checkpoints are outside this preview.

## Install the desktop application

Both packages build the native extension locally and install the Python dependencies into an isolated environment. The initial download includes PyTorch and Qt. Run `deeptrainer` to open the desktop. For SDK development, follow [Run from source](#run-from-source).

### Homebrew on Apple silicon

Install the Xcode Command Line Tools first. The [Homebrew formula](https://github.com/bulyaki/homebrew-tap/blob/main/Formula/deeptrainer.rb) declares Python 3.12, Rust and uv as dependencies.

```sh
brew install bulyaki/tap/deeptrainer
deeptrainer --version
deeptrainer
```

### Scoop on Windows x64

Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with **Desktop development with C++**, including the MSVC x64 tools and a Windows SDK. Skip the first command if you already added the bucket. The [Scoop manifest](https://github.com/bulyaki/scoop-bucket/blob/main/bucket/deeptrainer.json) uses Rust and uv from the main bucket.

```powershell
scoop bucket add bulyaki https://github.com/bulyaki/scoop-bucket
scoop install bulyaki/deeptrainer
deeptrainer --version
deeptrainer
```

## Upgrading from 0.8.0

This preview changes the Python package, project format and network protocol. Keep the [0.8.0 source](https://github.com/bulyaki/DeepTrainer/tree/v0.8.0) and your original project folders together if you need to revisit earlier runs.

1. Install the new desktop package or rebuild the native extension using the instructions below. For source builds, launch with `python -m deeptrainer` and update SDK imports to `deeptrainer`.
2. Use the `DEEPTRAINER_` prefix for project settings such as `DEEPTRAINER_LIBRARY`, `DEEPTRAINER_RESEARCH_PYTHON` and `DEEPTRAINER_HF_TOKEN`. The [Model Lab guide](Universal.md) lists optional services.
3. Start a new project and import the original model files. The default project is `Research.deeptrainer`. Earlier project journals are protected from writes. Renaming a folder cannot convert its run identifiers or exported data.
4. Update all network clients together. Regenerate saved plans and exports and update [plugin manifests](Plugins.md) to `DEEPTRAINER.analysis/1`.

## Run from source

Install 64-bit Python 3.12, Rust 1.94 with Cargo, and a native linker (Xcode Command Line Tools on macOS or Visual Studio C++ Build Tools on Windows). The first build downloads Python and Rust dependencies. Use a writable build directory outside the checkout. Replace the example build path if needed.

### macOS

```sh
git clone https://github.com/bulyaki/DeepTrainer.git
cd DeepTrainer
export DEEPTRAINER_BUILD_DIR="$HOME/DeepTrainer-build"
python3.12 -m venv "$DEEPTRAINER_BUILD_DIR/venv"
source "$DEEPTRAINER_BUILD_DIR/venv/bin/activate"
python -m pip install -r requirements-dev.txt
python scripts/build_native.py "$DEEPTRAINER_BUILD_DIR"
export PYTHONPATH="$PWD:$DEEPTRAINER_BUILD_DIR/python"
python -m deeptrainer
```

For subsequent launches, activate the environment and run `./scripts/run` from the checkout with `DEEPTRAINER_BUILD_DIR` set. It builds the native extension if necessary. Run `./scripts/check tests/test_inference.py` for a focused offline check.

### Windows PowerShell

```powershell
git clone https://github.com/bulyaki/DeepTrainer.git
Set-Location DeepTrainer
$env:DEEPTRAINER_BUILD_DIR = Join-Path $HOME 'DeepTrainer-build'
py -3.12 -m venv "$env:DEEPTRAINER_BUILD_DIR/venv"
$python = "$env:DEEPTRAINER_BUILD_DIR/venv/Scripts/python.exe"
& $python -m pip install -r requirements-dev.txt
& $python scripts/build_native.py $env:DEEPTRAINER_BUILD_DIR
if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
$env:PYTHONPATH = "$PWD;$env:DEEPTRAINER_BUILD_DIR/python"
& $python -m deeptrainer
```

Run the remaining examples from the checkout with the same environment and Python path. In PowerShell use `& $python` in place of `python`.

## Try an experiment

Choose **Explore TINY**, enter `1 3 7` and select **Analyze prompt**. Open **Attention**, choose a head and select **Test without this head**. DeepTrainer zeroes that head’s output for this run and keeps the original weights intact.

To repeat the comparison for all four heads, close the desktop and run these commands.

```sh
python examples/head_ablation.py
python examples/tiny_reference.py
python scripts/benchmark.py --runs 5
```

On the reference input, removing layer 0, head 1 lowers the probability of token 7 from 15.49% to 14.09%. Token 7 remains the most likely next token. The second script independently reconstructs the 1,448 synthetic weights and five reference arrays. The benchmark includes the worker and project overhead. TINY has no text vocabulary. Use a trained checkpoint and independent inputs to study learned behaviour.

## Guides

- [First experiment](GettingStarted.md) and [desktop guide](Desktop.md)
- [Model Lab and supported runtimes](Universal.md)
- [Visual experiments and causal interventions](Studio.md)
- [JEPA, checkpoint comparisons and MCP access](Research.md)
- [Analysis plugins](Plugins.md)

## Python SDK

The Python package is available from this directory. Use a separate project or close the desktop writer before running the SDK. The process start guard is required on both platforms.

```python
from deeptrainer.workspace import Project
from deeptrainer.sdk import Client

if __name__ == "__main__":
    with Client(Project.create("Study.deeptrainer", "Study")) as client:
        info = client.run("import_model", {"model": ""})
        result = client.run("infer", {"ids": [1, 3, 7], "max_new_tokens": 1})
        print(info["parameters"], result["generated"])
```

For private MCP stdio, the host may call `serve(GrantSession(client.project, "reviewer", results=[job_id], fields=["parameters"]))` from `deeptrainer.sdk`. Scope grants to specific records or exact plans and set the trial and expiry limits. No generic shell or file endpoint is provided. A Python caller retains the OS permissions of its account.

## Preview limits

Model inspection covers more formats than inference or training. Check the [capability notes](Desktop.md#data-and-capabilities) before downloading a model. Optional adapters have their own [research environment](requirements-research.txt). Keep projects, tokens and remote endpoints private. Use network features only on trusted systems.

See [contributing](CONTRIBUTING.md), [security](SECURITY.md), [notices](NOTICE) and [third-party terms](THIRD_PARTY.md). The [DeepTrainer blog](https://deeptrainer.com/#/blog) also contains archived work on the earlier C++ library.
