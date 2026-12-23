# Your first DeepTrainer experiment

After [installing with Homebrew or Scoop](README.md#install-the-desktop-application), run `deeptrainer`. If you [built from source](README.md#run-from-source), run `python -m deeptrainer` in the checkout. DeepTrainer uses `Research.deeptrainer` for the default project. For existing work, see [upgrading from 0.8.0](README.md#upgrading-from-080).

The first normal launch opens a local project and the **Getting started** guide. Reopen it from **Help → Getting started**. Closing the guide leaves the project open. The guide waits for the local worker, and opening it never contacts a model service.

## Inspect TINY offline

1. Choose **Explore TINY**. TINY is a teaching model with two layers, two attention heads per layer and 1,448 parameters. Its vocabulary consists of 16 numbered tokens. The fixed weights and example inputs ship with DeepTrainer so you can repeat this exercise offline.
2. Enter `1 3 7` in **Token IDs** and select **Analyze prompt**. The three tokens occupy separate positions. Choose the last position to inspect the next prediction.
3. Choose **Attention** and change the head or layer. The chart shows how attention weights are distributed over the input positions. A high weight alone does not establish how much that token changed the prediction.
4. Choose **Head effects**, then **Test without this head**. Compare the new prediction with the original. Choose **Restore baseline** to undo this experiment. The checkpoint stays unchanged.

TINY demonstrates mechanisms. Its predictions are not evidence of language ability.

## Inspect an existing model

Choose **Import file** and select a `.safetensors` file. For a sharded checkpoint choose the `.safetensors.index.json` file next to all its shards. **Project → Import model folder** also accepts a model directory. When prediction is unavailable, open a weight in the Workbench to inspect its shape and values. Model format support and executable architectures are listed in the [Model Lab guide](Universal.md).

## Download a trained text example

1. Review [EleutherAI’s Pythia-70M model card](https://huggingface.co/EleutherAI/pythia-70m) and the terms for your use. Opening that link contacts Hugging Face. The pinned revision can report an unspecified licence. Resolve any uncertainty before proceeding.
2. Choose **Prepare sample**. Model Lab opens a draft plan for `EleutherAI/pythia-70m` at revision `de3e4e2d6cbb3b1a51f90fe153ea51fcd8c7c852`. Leave authentication off. No files transfer when you open this form.
3. Select **Run** to request the file list and checksums from Hugging Face. Check the revision and transfer size of about 284 MB. Close the window here to skip the transfer.
4. Choose **Review transfer**, then **Run** to approve the download to your local library. Use **Cancel** to interrupt it. Running the same plan again resumes the transfer and verifies the files.
5. After verification choose **Import checkpoint**, open **Explore** and type a short text prompt. Repeat the attention experiment. Use **Project → TINY** to return to the offline example.

The checkpoint is stored separately from the app. Keep the library in place while a project references it. You can reopen the completed download from the Model Lab run history.
