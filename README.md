# LLMOps Assignment 2: ModelOps

Assignment 2 builds on PromptOps from Assignment 1 by adapting a lightweight Hugging Face language model with parameter-efficient LoRA fine-tuning.

## Objective

You will build the workflow:

```text
Dataset -> Prepare -> Tokenize -> Fine-Tune -> Save Model -> Evaluate -> Compare
```

The task is software issue classification using a small labeled dataset. The instructor-selected starter model is configured as `sshleifer/tiny-gpt2` in `src/config.py`. Do not replace it unless instructed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

Start by running the tests. The starter repository intentionally contains real failing tests because many functions contain `# TODO: STUDENT IMPLEMENT` placeholders.

```bash
make test
```

Then:

1. Read each failing test.
2. Find the associated TODO in `src/`.
3. Ask GitHub Copilot to explain or implement the missing behavior.
4. Implement and review the code.
5. Run `make test` again.
6. Run linting and the complete check.

Unit tests use small fakes and mocks where possible. They should not download a model or perform a training run.

## Required Commands

```bash
make install
make test
make lint
make check
make train
make evaluate
```

Run `make check` before submitting. All tests and Ruff checks must pass.

## Assignment Tasks

Complete the TODOs in:

- `src/config.py`: return training settings.
- `src/data.py`: load, validate, and tokenize examples.
- `src/model.py`: load the model and tokenizer, configure PEFT/LoRA, and prepare the model.
- `src/train.py`: create a Trainer, run training, and save adapter artifacts.
- `src/evaluate.py`: load the adapter, predict labels, and calculate evaluation results.
- `tests/`: complete or improve the tests marked with TODOs as part of your engineering work.

Use LoRA/PEFT rather than full-model fine-tuning. Keep the dataset and training settings small enough for modest hardware.

## Evaluation Report

After training and evaluation, record your results here:

```text
Base Model
Accuracy: 0% (0/6)

Fine-Tuned Model
Accuracy: 0% (0/6)
```

Answer briefly:

1. Did fine-tuning improve the results?
   No. Both models scored 0/6 and produced the same outputs ("stairs" or "factors") for every test issue. The training loss stayed at about 10.8, roughly the loss of a uniform guess over GPT-2's 50K-token vocabulary, so the adapter learned almost nothing. With 6 examples, 1 epoch (3 optimizer steps) and only 128 trainable LoRA parameters on a model with a hidden size of 2, this was expected. The pipeline itself worked: it trained, saved the adapter, reloaded it and evaluated it.

2. Which examples were difficult?
   All six, because the model never produced a label word. Even with a stronger model, some would be hard. "The deployed service cannot connect to its cache" (networking) mentions deployment. "The application crashes while starting the new release" (deployment) looks like a runtime failure. "Requests become slow when many users connect" (performance) shares vocabulary with networking. Examples like these sit on the boundary between two classes.

3. What effect did the training data have?
   Almost none that we could measure. With one example per class, the model sees each label only once per epoch, which is not enough signal to learn a mapping from issue text to label. At best it could memorize surface patterns from those six sentences, and the test sentences are worded differently.

4. What would you change in the dataset?
   Add many more examples per class (at least tens), with varied wording. Include hard cases that sit between two categories, keep the classes balanced, and hold out a separate validation set. Some labels, such as networking versus deployment, should also get clearer definitions so that the annotations are consistent.

5. What are the limitations of this experiment?
   - `sshleifer/tiny-gpt2` is a test model with random weights and about 100K parameters, so it cannot model language at all.
   - The datasets are tiny: 6 training and 6 test examples, so accuracy moves in steps of about 17%.
   - Training is a single short run with no hyperparameter search and no repeated seeds.
   - Labels are produced by free text generation and exact matching, so any formatting difference counts as wrong. Constrained decoding, or scoring each candidate label, would be a fairer test.
   - The results say nothing about how a real model would do. They only show that the ModelOps workflow runs end to end.

The goal is to understand the ModelOps workflow, not to achieve a particular accuracy target.

## Copilot Policy

GitHub Copilot may help explain Hugging Face, datasets, PEFT/LoRA, Trainer, test failures, and Ruff errors. You remain responsible for reviewing, understanding, and validating the generated code.
