# DeepTrainer 0.8.1 Community Research Preview

[![CI](https://github.com/bulyaki/DeepTrainer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/bulyaki/DeepTrainer/actions/workflows/ci.yml)

DeepTrainer is an open-source desktop application and Python framework for studying how neural networks make predictions. You can follow a token through a transformer, switch off an attention head and measure how the next-token probabilities change.

**[Try the interactive playground](https://deeptrainer.com/#playground)** · [Install the desktop app](#install-the-desktop-application) · [Run from source](#run-from-source) · [Python SDK](#python-sdk)

The playground runs TINY, a two-layer teaching transformer, entirely in your browser. Start with `1 3 7` and select **Layer 1, head 2 off**. The probability of token `7` falls from 15.49% to 14.09%. Change the input to see whether the same head still matters. No installation or account is required.

## What changes when you switch off one attention head?

Given “The cat sat on the mat and the dog sat on the”, Pythia-70M predicts **“mat”** with 19.92% probability. When we zeroed the output of layer 3, head 2 at every position, “mat” fell to 5.55% and **“floor”** became the most likely continuation at 18.03%.

[![DeepTrainer showing Pythia-70M’s six layers and next-token probabilities with all heads active](docs/screenshots/pythia.png)](https://raw.githubusercontent.com/bulyaki/DeepTrainer/main/docs/screenshots/pythia.png)

These results are specific to this prompt. [Explore all 49 recorded runs and download the reproduction script](https://deeptrainer.com/#method), or [repeat the experiment with TINY in Python](examples/head_ablation.py).

## More desktop experiments

| Context in 3D | JEPA Lab |
| --- | --- |
| [![A 3D projection of 980 token representations with “that” and its neighbours selected](docs/screenshots/context.png)](https://raw.githubusercontent.com/bulyaki/DeepTrainer/main/docs/screenshots/context.png) | [![I-JEPA analysing Earth with nine masked patches, eight feature groups and a layer similarity matrix](docs/screenshots/jepa.png)](https://raw.githubusercontent.com/bulyaki/DeepTrainer/main/docs/screenshots/jepa.png) |
| Select a token in the 3D projection and compare its neighbours in Pythia’s original 512-dimensional space. | Mask part of an image and compare how I-JEPA represents the remaining patches across layers. |

Click any screenshot for the full image. [See more screenshots](https://deeptrainer.com/#screenshots), including checkpoint comparisons, training runs and the distributed inference timeline.

The JEPA example uses [The Blue Marble](https://science.nasa.gov/resource/the-blue-marble/) by the Apollo 17 crew, NASA Johnson Space Center, and [Meta’s I-JEPA ViT-H/14](https://huggingface.co/facebook/ijepa_vith14_1k).

## Install the desktop application

The free desktop can act as a controller or as a paired inference worker. See [Mac App Store packaging](scripts/packaging/mac-store.md), [Microsoft Store packaging](scripts/packaging/windows-store.md) and the [headless Homebrew client](Desktop.md#run-a-headless-mac-worker). The Store packages are development candidates. The [desktop research interface](Research.md#drive-the-open-project-through-mcp) includes local MCP access in both editions.

This [Apache 2.0](LICENSE) preview ships as source. Both packages compile the Rust extension locally and install Python dependencies, including PyTorch and Qt, in an isolated environment. After setup, TINY runs offline. Signed installers and pretrained checkpoints are not included.

| Platform | Support in 0.8.1 |
| --- | --- |
| macOS on Apple silicon | [Homebrew](#homebrew-on-apple-silicon) or source build. Requires Xcode Command Line Tools. |
| Windows x64 | [Scoop](#scoop-on-windows-x64) or source build. Requires MSVC and a Windows SDK. Zooming large graphs may briefly pause the UI. |
| Linux, Intel Macs and Windows on Arm | No tested installation path or supported package in this preview. The [browser playground](https://deeptrainer.com/#playground) is available without the desktop app. |

For SDK development, follow [Run from source](#run-from-source).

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

The Python example numbers layers and heads from zero. On the reference input, removing layer 0, head 1 lowers the probability of token 7 from 15.49% to 14.09%. Token 7 remains the most likely next token. The second script independently reconstructs the 1,448 synthetic weights and five reference arrays. The benchmark includes the worker and project overhead. TINY has no text vocabulary. Use a trained checkpoint and independent inputs to study learned behaviour.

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
