# Dataset License Notices & Attribution

| Dataset | Split Usage | License | Notes |
|---|---|---|---|
| `openai/gsm8k` | `train` (calibration/Wake/Screen/Select); `test` (VAULT_V2 only) | `MIT` | Training and evaluation splits strictly disjoint; operand tuples tracked. |
| `apple/GSM-Symbolic` | Evaluation-only (VAULT_V2) | `CC-BY-NC-ND-4.0` | **Non-commercial, No-Derivatives evaluation only.** Never redistributed or used for commercial training/fine-tuning. |
| `google-research-datasets/mbpp` | `train`/`prompt` (calibration/Wake/Screen/Select) | `CC-BY-4.0` | `test` split held strictly disjoint for evaluation. |
| `evalplus/humanevalplus` & `evalplus/mbppplus` | Evaluation-only (VAULT_V2, excluding 95 legacy CHAP IDs) | `Apache-2.0` / `MIT` | Held-out multi-assertion code synthesis evaluation. |
| `fchollet/ARC-AGI` / `ARC-AGI-2` | `training` (calibration/Wake/Screen/Select); `evaluation` (VAULT_V2 only) | `Apache-2.0` | Training and public evaluation grids strictly separated. |
| `Salesforce/wikitext` (`wikitext-103-raw-v1`) | `train` (calibration/retrieval corpus); disjoint passages for `H_select`/`H_test` | `CC-BY-SA-3.0` | Independent retrieval corpus decoupled from question generation. |
| `OpenAssistant/oasst1` | `train` (multi-turn dialogue stratification) | `Apache-2.0` | Permissive dialogue split. |
| `SimpleQA` / `mandarjoshi/trivia_qa` | Evaluation-only (VAULT_V2, strictly excluding 750 legacy CHAP SimpleQA IDs) | `MIT` / `Apache-2.0` | Legacy overlap purged; untouched rows only. |
| `bigcode/bigcodebench` (`v0.1.4`) | Evaluation-only (VAULT_V2 & public grader validation) | `Apache-2.0` | Code synthesis tasks executed inside offline `bwrap` Python 3.10 sandbox. |
| `DigitalLearningGmbH/MATH-lighteval` | `train` (calibration/Wake/Screen/Select); `test` (VAULT_V2 only) | `MIT` | Competition math problems; train and test splits kept strictly disjoint. |
| `google-research-datasets/nq_open` | `train` (calibration/Wake/Screen/Select); `validation` (VAULT_V2 only) | `Apache-2.0` / `CC-BY-SA-3.0` | Open-domain QA derived from Natural Questions (dataset wrapper Apache-2.0; Wikipedia text CC-BY-SA-3.0). |
| `papluca/language-identification` | `train` (multilingual calibration/Select/Test stratification) | `ODC-BY` / upstream dataset terms | Multilingual text stratification (upstream source attributions preserved; non-VAULT calibration & perplexity splits). |
| Procedural geometric/chart image-text pairs | Local deterministic multimodal ViT+LM calibration | `CC0-1.0` | Generated deterministically via numpy/PIL. |
