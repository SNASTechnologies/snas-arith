# Experiment Log

## ADD-2-disjoint-5k

Date: 2026-07-08

Goal: Test whether a tiny decoder-only transformer can learn 2-digit reversed addition on a disjoint train/val/test split.

Dataset:
- Operation: ADD
- Digit width: 2
- Total possible ordered examples: 10,000
- Train: 8,000
- Validation: 1,000
- Test: 1,000
- Reversed digits: yes
- Split seed: 123

Model:
- Parameters: 405,504
- Layers: 2
- d_model: 128
- Heads: 4
- d_mlp: 512

Training:
- Steps: 5,000
- Batch size: 256
- Learning rate: 3e-4
- Optimizer: AdamW
- Device: RTX 4090

Observation:
- Loss plateaued around 0.5 until about step 1,000.
- Loss then rapidly collapsed.
- Final validation loss: approximately 0.0000.

Evaluation:
- Test exact accuracy: 1000/1000 = 100%
- EOS rate: 1000/1000 = 100%

Conclusion:
The model learned 2-digit reversed addition well enough to generalize to held-out operand pairs.

## ADDSUB-2-disjoint-5k

Goal: Test whether one tiny decoder-only transformer can jointly learn 2-digit reversed addition and subtraction.

Dataset:
- ADD train: 8,000
- SUB train: 4,000
- Combined train: 12,000
- Combined validation: 1,500
- Combined test: 1,500
- Reversed digits: yes

Model:
- Parameters: 405,504
- Layers: 2
- d_model: 128
- Heads: 4
- d_mlp: 512

Training:
- Steps: 5,000
- Batch size: 256
- Learning rate: 3e-4
- Optimizer: AdamW

Evaluation:
- Combined ADD/SUB exact accuracy: 1500/1500 = 100%
- ADD-only exact accuracy: 1000/1000 = 100%
- SUB-only exact accuracy: 500/500 = 100%
- EOS rate: 100%

Conclusion:
The model jointly learned 2-digit reversed addition and subtraction and generalized perfectly to held-out operand pairs for both operations.

## MUL-2-disjoint-20k

Goal: Positive control. Test whether the tiny decoder-only transformer can learn 2-digit reversed multiplication when given many multiplication examples.

Dataset:

* Operation: MUL
* Digit width: 2
* Total possible ordered examples: 10,000
* Train: 8,000
* Validation: 1,000
* Test: 1,000
* Reversed digits: yes
* Split seed: 123

Model:

* Parameters: 405,504
* Layers: 2
* d_model: 128
* Heads: 4
* d_mlp: 512

Training:

* Steps: 20,000
* Batch size: 256
* Learning rate: 3e-4
* Optimizer: AdamW
* Device: RTX 4090

Training dynamics:

* The model improved gradually through the first 10,000 steps.
* Around step 11,000, training loss collapsed to approximately zero.
* Final validation loss: 0.0082.

Evaluation:

* Train exact accuracy: 8000/8000 = 100%
* Test exact accuracy: 991/1000 = 99.1%
* Test EOS rate: 1000/1000 = 100%

Observation:
The model perfectly fit the multiplication training set and generalized very strongly to held-out multiplication examples, but it still made 9 errors on the 1,000-example test set. The failures were arithmetic digit errors rather than formatting errors, since the EOS rate was 100%.

Conclusion:
This architecture can learn 2-digit reversed multiplication very well when given dense multiplication supervision. However, unlike ADD and SUB, multiplication did not reach perfect held-out generalization in this small-model configuration. The train/test gap suggests that the model memorized the training set completely while still having a small amount of imperfect algorithmic generalization on unseen multiplication pairs.

## MUL-2-disjoint-medium-10k-best

Goal: Test whether increasing model capacity improves 2-digit reversed multiplication generalization.

Dataset:

* Operation: MUL
* Digit width: 2
* Total possible ordered examples: 10,000
* Train: 8,000
* Validation: 1,000
* Test: 1,000
* Reversed digits: yes
* Split seed: 123

Model:

* Parameters: 3,176,960
* Layers: 4
* d_model: 256
* Heads: 8
* d_mlp: 1024

Training:

* Steps: 10,000
* Batch size: 256
* Learning rate: 3e-4
* Optimizer: AdamW
* Best validation checkpoint saved during training.

Evaluation:

* Best checkpoint step: 8,500
* Best validation loss: 0.0118
* Best-checkpoint test exact accuracy: 986/1000 = 98.6%
* Final-checkpoint test exact accuracy: 986/1000 = 98.6%
* Train exact accuracy: 8000/8000 = 100%
* EOS rate: 100%

Observation:
The medium model perfectly memorized the multiplication training set, but held-out multiplication accuracy was lower than the smaller 2-layer model’s 99.1% result. Saving the best validation checkpoint did not improve test accuracy in this run.

Conclusion:
Increasing model capacity did not automatically improve algorithmic generalization on 2-digit multiplication. In this setup, the smaller model remains the better multiplication positive-control baseline.

